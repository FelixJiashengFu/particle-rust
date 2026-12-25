//! Totals of the particles as a series along a run.

use hive_core::{GpuStatsOut, StatsSample};

use super::series::{slot, Recorder, SampledBatch, SeriesStaging};
use super::GpuSimulation;

/// Collects the totals after every `every`-th completed step.
struct StatsRecorder<'a> {
    staging: SeriesStaging<GpuStatsOut>,
    every: u64,
    first_step: u64,
    first_time: f64,
    series: &'a mut Vec<StatsSample>,
}

impl Recorder for StatsRecorder<'_> {
    fn every(&self) -> u64 {
        self.every
    }

    fn needs_stats(&self) -> bool {
        true
    }

    fn encode(
        &self,
        sim: &GpuSimulation,
        encoder: &mut wgpu::CommandEncoder,
        step: u64,
        _dyn_offset: u32,
    ) {
        let bytes = std::mem::size_of::<GpuStatsOut>() as u64;
        let offset = slot(step) as u64 * bytes;
        encoder.copy_buffer_to_buffer(
            &sim.buffers.stats_out,
            0,
            self.staging.buffer(),
            offset,
            bytes,
        );
    }

    fn finish_batch(&self, sim: &GpuSimulation, encoder: &mut wgpu::CommandEncoder) {
        self.staging.encode_counter(encoder, sim.health.counter());
    }

    fn swap(&mut self) -> usize {
        self.staging.swap()
    }

    fn collect(&mut self, sim: &GpuSimulation, batch: SampledBatch) -> anyhow::Result<()> {
        let slots = sim.read_series(&self.staging, &batch)?;
        let dt = f64::from(sim.effective_config.simulation.dt);
        self.series
            .extend(batch.steps.iter().map(|&step| StatsSample {
                step: step + 1,
                sim_time: self.first_time + dt * (step + 1 - self.first_step) as f64,
                box_size: batch.box_size,
                stats: slots[slot(step)],
            }));
        Ok(())
    }
}

impl GpuSimulation {
    /// Advances `passes` steps like [`Self::step`] and appends the totals after every step whose
    /// number is a multiple of `every`, before a volume move that is due there. The program waits
    /// for the GPU once per batch and not once per sample, so frequent samples cost little.
    pub fn step_recording_stats(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<StatsSample>,
    ) -> anyhow::Result<()> {
        let every = u64::from(every.max(1));
        let (first_step, first_time) = (self.step_count, self.sim_time);
        if self.particle_count == 0 {
            self.step(passes);
            let s = &self.effective_config.simulation;
            series.extend(
                (first_step + 1..=self.step_count)
                    .filter(|step| step.is_multiple_of(every))
                    .map(|step| StatsSample {
                        step,
                        sim_time: first_time + f64::from(s.dt) * (step - first_step) as f64,
                        box_size: s.size,
                        stats: GpuStatsOut::default(),
                    }),
            );
            return Ok(());
        }
        let mut recorder = StatsRecorder {
            staging: SeriesStaging::new(&self.device, "stats_series"),
            every,
            first_step,
            first_time,
            series,
        };
        self.advance(passes, Some(&mut recorder))
    }
}
