//! Pressure tensor samples from the GPU, one at a time or as a series along a run.

use hive_core::PressureTensor;

use crate::compute::stages::stress::{StressPasses, StressPipelines};
use crate::compute::BATCH_UNIFORM_SLOTS;
use crate::readback::map_buffer_read_sync;

use super::GpuSimulation;

/// Collects the pressure tensor after every `every`-th completed step.
pub(super) struct StressRecorder<'a> {
    passes: StressPasses,
    every: u64,
    series: &'a mut Vec<PressureTensor>,
}

impl StressRecorder<'_> {
    pub(super) fn is_due(&self, completed_step: u64) -> bool {
        completed_step.is_multiple_of(self.every)
    }

    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32, count: u32) {
        self.passes.encode(encoder, dyn_offset, count);
    }

    pub(super) fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        self.passes.encode_copy(encoder);
    }

    /// Appends the samples of a submitted batch that started after `first_step` steps.
    pub(super) fn collect(
        &mut self,
        sim: &GpuSimulation,
        first_step: u64,
        steps: u32,
    ) -> anyhow::Result<()> {
        let sampled: Vec<u64> = (first_step..first_step + u64::from(steps))
            .filter(|step| self.is_due(step + 1))
            .collect();
        if sampled.is_empty() {
            return Ok(());
        }
        self.series.extend(sim.read_stress(&self.passes, &sampled)?);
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

    /// Reads the samples written with the uniforms of the given steps.
    fn read_stress(
        &self,
        passes: &StressPasses,
        steps: &[u64],
    ) -> anyhow::Result<Vec<PressureTensor>> {
        let s = &self.effective_config.simulation;
        let volume = s.size.volume_f64(s.three_dimensions);
        map_buffer_read_sync(&self.device, &passes.staging, "stress_staging", |data| {
            let slots: &[[f32; 8]] = bytemuck::try_cast_slice(data)
                .map_err(|err| anyhow::anyhow!("GPU stress readback cast failed: {err}"))?;
            steps
                .iter()
                .map(|step| {
                    let [xx, yy, zz, overflow, xy, xz, yz, _] =
                        slots[(step % BATCH_UNIFORM_SLOTS as u64) as usize];
                    anyhow::ensure!(
                        overflow == 0.0,
                        "{overflow} particles have more than 32 Stillinger-Weber neighbors, too many for the pressure tensor on the GPU; use the CPU backend"
                    );
                    Ok(PressureTensor(
                        [xx, yy, zz, xy, xz, yz].map(|v| f64::from(v) / volume),
                    ))
                })
                .collect()
        })
    }

    /// Instantaneous pressure tensor `(Σ m·v⊗v + Σ r⊗f)/V`; see
    /// [`hive_core::CpuSimulation::pressure_tensor`].
    pub fn pressure_tensor(&mut self) -> anyhow::Result<PressureTensor> {
        if self.particle_count == 0 {
            return Ok(PressureTensor::default());
        }
        self.write_uniforms(&self.build_step_uniforms(self.step_count));
        let passes = self.stress_passes();
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_refresh_grid_if_dirty(&mut encoder);
        if self.effective_config.requires_local_count() && !self.local_count_fresh {
            self.encode_local_count_pass(&mut encoder);
        }
        let part_wg = self.particle_count.div_ceil(64).max(1);
        self.encode_sw_bonds(&mut encoder, 0, part_wg);
        passes.encode(&mut encoder, 0, self.particle_count);
        passes.encode_copy(&mut encoder);
        self.queue.submit(Some(encoder.finish()));
        let sample = self.read_stress(&passes, &[self.step_count])?;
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
            every,
            series,
        };
        self.advance(passes, Some(&mut recorder))
    }
}
