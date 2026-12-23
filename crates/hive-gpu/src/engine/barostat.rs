//! Constant-pressure volume moves on the GPU.
//!
//! The rule and its random draws are those of [`hive_core::barostat`]. The particles stay on the
//! GPU: a move reads two 16-byte reductions, one before and one after the rescaling.

use hive_core::barostat::{
    box_fits_range, interaction_range, volume_move_draws, Barostat, BarostatCounts, BoxState,
    VolumeMove,
};
use hive_core::potentials::PairCutoff;
use hive_core::{AuxParticleGpu, BoxSize, GpuStatsOut, ParticleGpu};

use crate::compute::PreparedBufferTransition;

use super::step::StepPlan;
use super::GpuSimulation;

/// Move counters and the GPU copies that a refused volume move returns to.
#[derive(Default)]
pub(super) struct VolumeMoves {
    pub(super) counts: BarostatCounts,
    saved: Option<SavedParticles>,
}

struct SavedParticles {
    capacity: usize,
    particles: wgpu::Buffer,
    aux: wgpu::Buffer,
    virial: wgpu::Buffer,
}

impl SavedParticles {
    fn new(device: &wgpu::Device, capacity: usize) -> Self {
        let buffer = |label, stride: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (capacity * stride) as u64,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            capacity,
            particles: buffer("saved_particles", std::mem::size_of::<ParticleGpu>()),
            aux: buffer("saved_aux", std::mem::size_of::<AuxParticleGpu>()),
            virial: buffer("saved_virial", std::mem::size_of::<f32>()),
        }
    }
}

/// The barostat with the interaction range that limits how far the box may shrink.
#[derive(Clone, Copy)]
pub(super) struct ActiveBarostat {
    pub(super) barostat: Barostat,
    range: PairCutoff,
}

impl GpuSimulation {
    /// Volume moves made since the run started.
    pub fn barostat_counts(&self) -> BarostatCounts {
        self.volume_moves.counts
    }

    pub(super) fn active_barostat(&self) -> Option<ActiveBarostat> {
        let barostat = Barostat::from_config(&self.effective_config)?;
        // The table was built from this configuration before, so an error cannot occur here.
        let table = self.effective_config.try_to_gpu_pair_table().ok()?;
        Some(ActiveBarostat {
            barostat,
            range: interaction_range(&table),
        })
    }

    fn box_state(&self, stats: &GpuStatsOut) -> BoxState {
        let s = &self.effective_config.simulation;
        BoxState {
            volume: s.size.volume_f64(s.three_dimensions),
            kinetic: f64::from(stats.sum_ke),
            potential: f64::from(stats.sum_pe),
            virial: f64::from(stats.sum_virial),
        }
    }

    /// Makes `size` the live box and resizes the cell grid to match.
    pub(super) fn set_live_box(&mut self, size: BoxSize) -> anyhow::Result<()> {
        let old = std::mem::replace(&mut self.effective_config.simulation.size, size);
        let (_, cells) = self.effective_config.effective_grid();
        let total_cells = cells[0].saturating_mul(cells[1]).saturating_mul(cells[2]);
        match self
            .buffers
            .prepare_prefix_sum_dispatch(&self.device, &self.pipelines, total_cells)
        {
            Ok(prefix_sum) => {
                self.commit_buffer_transition(PreparedBufferTransition::Reuse {
                    prefix_sum,
                    sw: crate::compute::SwTransition::Keep,
                });
                self.grid_dirty = true;
                Ok(())
            }
            Err(err) => {
                self.effective_config.simulation.size = old;
                Err(err)
            }
        }
    }

    /// Tries one volume move from the statistics of the step that just finished. Unwrapped
    /// coordinates keep accumulating `∫v·dt` and are not rescaled.
    pub(super) fn try_volume_move(&mut self, plan: &StepPlan, active: &ActiveBarostat) {
        self.volume_moves.counts.attempted += 1;
        // A failed readback is logged where it happens. The box then keeps its size.
        let Ok(before) = self.readback_stats() else {
            return;
        };
        let barostat = &active.barostat;
        let (target_v2, _) = self
            .effective_config
            .resolve_thermostat_targets(self.step_count, &self.overrides);
        let kt = f64::from(target_v2) / barostat.dimensions;
        let (normal, uniform) = volume_move_draws(self.rng_seed, self.step_count);
        let Some(proposal) = barostat.propose(self.box_state(&before), kt, normal) else {
            return;
        };
        let is_3d = self.effective_config.simulation.three_dimensions;
        let old_size = self.effective_config.simulation.size;
        let new_size = old_size.scaled(proposal.scale as f32, is_3d);
        // A frame loaded with a box below the limit may still grow out of it.
        if proposal.scale < 1.0 && !box_fits_range(&new_size, is_3d, active.range) {
            self.volume_moves.counts.too_small += 1;
            return;
        }
        if let Err(err) = self.set_live_box(new_size) {
            log::error!("Volume move skipped: {err:#}");
            return;
        }
        self.submit_rescaling(plan, &proposal);
        let accepted = self
            .readback_stats()
            .is_ok_and(|after| barostat.accepts(&proposal, &self.box_state(&after), uniform));
        if accepted {
            self.volume_moves.counts.accepted += 1;
        } else {
            self.undo_rescaling(plan, old_size, &before);
        }
    }

    /// Saves the particles, scales them into the live box and refreshes forces and statistics.
    fn submit_rescaling(&mut self, plan: &StepPlan, proposal: &VolumeMove) {
        let mut uniforms = self.build_step_uniforms(self.step_count);
        uniforms.thermo_params[3] = proposal.scale as f32;
        self.write_uniforms(&uniforms);

        let capacity = self.buffers.particle_cap;
        if self
            .volume_moves
            .saved
            .as_ref()
            .is_none_or(|saved| saved.capacity != capacity)
        {
            self.volume_moves.saved = Some(SavedParticles::new(&self.device, capacity));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(saved) = &self.volume_moves.saved {
            for (live, copy, bytes) in self.saved_pairs(plan, saved) {
                encoder.copy_buffer_to_buffer(live, 0, copy, 0, bytes);
            }
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("barostat_rescale"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.barostat_rescale);
            cpass.set_bind_group(0, &self.buffers.bg_reduce, &[0]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }
        self.encode_spatial_hash(&mut encoder, 0);
        self.encode_force_evaluation(
            &mut encoder,
            plan.part_wg,
            plan.need_local,
            plan.sw_enabled,
            plan.a_bytes,
        );
        self.encode_reduce_stats(&mut encoder, 0);
        self.queue.submit(Some(encoder.finish()));
        self.grid_dirty = false;
    }

    fn undo_rescaling(&mut self, plan: &StepPlan, size: BoxSize, stats: &GpuStatsOut) {
        if let Err(err) = self.set_live_box(size) {
            // This grid was in use a moment ago, so only a lost device can refuse it.
            log::error!("Could not restore the box after a refused volume move: {err:#}");
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        if let Some(saved) = &self.volume_moves.saved {
            for (live, copy, bytes) in self.saved_pairs(plan, saved) {
                encoder.copy_buffer_to_buffer(copy, 0, live, 0, bytes);
            }
        }
        self.queue
            .write_buffer(&self.buffers.stats_out, 0, bytemuck::bytes_of(stats));
        self.write_uniforms(&self.build_step_uniforms(self.step_count));
        self.queue.submit(Some(encoder.finish()));
    }

    /// Live buffers, their saved copies and the bytes in use.
    fn saved_pairs<'a>(
        &'a self,
        plan: &StepPlan,
        saved: &'a SavedParticles,
    ) -> [(&'a wgpu::Buffer, &'a wgpu::Buffer, u64); 3] {
        let virial_bytes = u64::from(self.particle_count) * std::mem::size_of::<f32>() as u64;
        [
            (&self.buffers.particles_a, &saved.particles, plan.p_bytes),
            (&self.buffers.aux_a, &saved.aux, plan.a_bytes),
            (&self.buffers.virial, &saved.virial, virial_bytes),
        ]
    }
}

#[cfg(test)]
mod tests;
