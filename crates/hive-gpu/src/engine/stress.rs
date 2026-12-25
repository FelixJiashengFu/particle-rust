//! Pressure tensor samples from the GPU, one at a time or as a series along a run.

use hive_core::PressureTensor;

use crate::compute::stages::stress::{StressPasses, StressPipelines};

use super::series::{slot, Recorder, SampledBatch, SeriesStaging};
use super::GpuSimulation;

/// `SymmetricTensor` of `stress.wgsl`.
type TensorSlot = [f32; 8];

/// Collects the pressure tensor after every `every`-th completed step.
struct StressRecorder<'a> {
    passes: StressPasses,
    staging: SeriesStaging<TensorSlot>,
    every: u64,
    series: &'a mut Vec<PressureTensor>,
}

impl Recorder for StressRecorder<'_> {
    fn every(&self) -> u64 {
        self.every
    }

    fn needs_stats(&self) -> bool {
        false
    }

    fn encode(
        &self,
        sim: &GpuSimulation,
        encoder: &mut wgpu::CommandEncoder,
        _step: u64,
        dyn_offset: u32,
    ) {
        self.passes.encode(encoder, dyn_offset, sim.particle_count);
    }

    fn finish_batch(&self, sim: &GpuSimulation, encoder: &mut wgpu::CommandEncoder) {
        self.passes.encode_copy(encoder, self.staging.buffer());
        self.staging.encode_counter(encoder, sim.health.counter());
    }

    fn swap(&mut self) -> usize {
        self.staging.swap()
    }

    fn collect(&mut self, sim: &GpuSimulation, batch: SampledBatch) -> anyhow::Result<()> {
        self.series.extend(sim.read_stress(&self.staging, &batch)?);
        Ok(())
    }
}

impl GpuSimulation {
    fn stress_passes(&mut self) -> StressPasses {
        let pipelines = self
            .stress_pipelines
            .get_or_insert_with(|| StressPipelines::new(&self.device));
        StressPasses::new(&self.device, pipelines, &self.buffers, self.particle_count)
    }

    fn read_stress(
        &self,
        staging: &SeriesStaging<TensorSlot>,
        batch: &SampledBatch,
    ) -> anyhow::Result<Vec<PressureTensor>> {
        let is_3d = self.effective_config.simulation.three_dimensions;
        let volume = batch.box_size.volume_f64(is_3d);
        let slots = self.read_series(staging, batch)?;
        batch
            .steps
            .iter()
            .map(|&step| {
                let [xx, yy, zz, overflow, xy, xz, yz, _] = slots[slot(step)];
                anyhow::ensure!(
                    overflow == 0.0,
                    "{overflow} particles have more than 32 Stillinger-Weber neighbors, too many for the pressure tensor on the GPU; use the CPU backend"
                );
                Ok(PressureTensor(
                    [xx, yy, zz, xy, xz, yz].map(|v| f64::from(v) / volume),
                ))
            })
            .collect()
    }

    /// Instantaneous pressure tensor `(Σ m·v⊗v + Σ r⊗f)/V`; see
    /// [`hive_core::CpuSimulation::pressure_tensor`].
    pub fn pressure_tensor(&mut self) -> anyhow::Result<PressureTensor> {
        if self.particle_count == 0 {
            return Ok(PressureTensor::default());
        }
        self.write_uniforms(&self.build_step_uniforms(self.step_count));
        let passes = self.stress_passes();
        let staging = SeriesStaging::new(&self.device, "stress_staging");
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_refresh_grid_if_dirty(&mut encoder);
        if self.effective_config.requires_local_count() && !self.local_count_fresh {
            self.encode_local_count_pass(&mut encoder);
        }
        let part_wg = self.particle_count.div_ceil(64).max(1);
        self.encode_sw_bonds(&mut encoder, 0, part_wg);
        passes.encode(&mut encoder, 0, self.particle_count);
        self.health
            .encode_steps(&mut encoder, &self.buffers.particles_a, 1);
        passes.encode_copy(&mut encoder, staging.buffer());
        staging.encode_counter(&mut encoder, self.health.counter());
        let batch = SampledBatch {
            steps: vec![self.step_count],
            box_size: self.effective_config.simulation.size,
            staging: 0,
            submission: self.queue.submit(Some(encoder.finish())),
            steps_submitted: self.health.submitted(),
        };
        let sample = self.read_stress(&staging, &batch)?;
        Ok(sample[0])
    }

    /// Advances `passes` steps like [`Self::step`] and appends the pressure tensor after every
    /// step whose number is a multiple of `every`, before a volume move that is due there.
    pub fn step_recording_stress(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<PressureTensor>,
    ) -> anyhow::Result<()> {
        let every = u64::from(every.max(1));
        if self.particle_count == 0 {
            let due = |step: u64| step / every;
            let first = self.step_count;
            self.step(passes);
            let samples = due(self.step_count) - due(first);
            series.extend((0..samples).map(|_| PressureTensor::default()));
            return Ok(());
        }
        let mut recorder = StressRecorder {
            passes: self.stress_passes(),
            staging: SeriesStaging::new(&self.device, "stress_staging"),
            every,
            series,
        };
        self.advance(passes, Some(&mut recorder))
    }
}
