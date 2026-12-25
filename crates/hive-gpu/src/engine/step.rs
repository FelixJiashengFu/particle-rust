use hive_core::{AuxParticleGpu, IntegratorMode, ParticleGpu, SimUniformsGpu, ThermostatMode};

use crate::compute::BATCH_UNIFORM_SLOTS;

use super::series::{Recorder, SampledBatch};
use super::GpuSimulation;

/// Rounds in which particles that lost their partner look for another one in the same step. For
/// 4096 particles that all react on contact, sixteen rounds found no pair that eight had missed.
const REACTION_ROUNDS: u32 = 8;

pub(super) struct StepPlan {
    pub(super) part_wg: u32,
    pub(super) p_bytes: u64,
    pub(super) a_bytes: u64,
    pub(super) need_local: bool,
    pub(super) sw_enabled: bool,
    need_thermostat: bool,
    need_thermostat_stats: bool,
    has_rxns: bool,
    can_mutate_species: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SubstepStatsSchedule {
    pub(super) reduce_before_thermostat: bool,
    pub(super) compute_thermostat_scale: bool,
    pub(super) reduce_after_thermostat: bool,
}

#[inline]
pub(super) fn is_final_substep(remaining: u32, chunk: u32, substep_idx: u32) -> bool {
    remaining == chunk && substep_idx + 1 == chunk
}

#[inline]
pub(super) fn substep_stats_schedule(
    need_thermostat: bool,
    need_thermostat_stats: bool,
    final_substep: bool,
) -> SubstepStatsSchedule {
    SubstepStatsSchedule {
        reduce_before_thermostat: need_thermostat_stats || (!need_thermostat && final_substep),
        compute_thermostat_scale: need_thermostat_stats,
        reduce_after_thermostat: need_thermostat && final_substep,
    }
}

impl GpuSimulation {
    fn encode_pre_step_force_refresh(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
    ) {
        if self.grid_dirty {
            self.encode_spatial_hash(encoder, 0);
            self.grid_dirty = false;
        } else {
            encoder.copy_buffer_to_buffer(
                &self.buffers.particles_a,
                0,
                &self.buffers.particles_b,
                0,
                plan.p_bytes,
            );
            encoder.copy_buffer_to_buffer(
                &self.buffers.aux_a,
                0,
                &self.buffers.aux_b,
                0,
                plan.a_bytes,
            );
        }
        self.encode_force_evaluation(
            encoder,
            plan.part_wg,
            plan.need_local,
            plan.sw_enabled,
            plan.a_bytes,
        );
        self.forces_dirty = false;
        #[cfg(test)]
        {
            self.pre_step_force_refreshes += 1;
        }
    }

    pub(super) fn prepare_step_plan(&self) -> StepPlan {
        let integrator = self.effective_config.simulation.integrator;
        let thermostat = self.effective_config.simulation.thermostat;
        let need_thermostat = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen | ThermostatMode::NoseHoover | ThermostatMode::Langevin
            );
        // Only Berendsen / Nose-Hoover read the reduced kinetic energy every substep; otherwise
        // the stats reduction runs once, on the final substep, where readbacks see it.
        let need_thermostat_stats = integrator == IntegratorMode::VelocityVerlet
            && matches!(
                thermostat,
                ThermostatMode::Berendsen | ThermostatMode::NoseHoover
            );
        let has_rxns = !self.effective_config.reactions.is_empty();
        StepPlan {
            part_wg: self.particle_count.div_ceil(64).max(1),
            p_bytes: (self.particle_count as u64) * (std::mem::size_of::<ParticleGpu>() as u64),
            a_bytes: (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64),
            need_local: self.effective_config.requires_local_count(),
            sw_enabled: self.effective_config.has_stillinger_weber(),
            need_thermostat,
            need_thermostat_stats,
            has_rxns,
            can_mutate_species: has_rxns || self.has_convert_to,
        }
    }

    fn upload_step_chunk_uniforms(&mut self, chunk: u32) {
        let stride = self.buffers.uniform_stride as usize;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>();
        let required_len = BATCH_UNIFORM_SLOTS * stride;
        if self.ring_staging.len() != required_len {
            self.ring_staging.resize(required_len, 0);
        }
        for i in 0..chunk {
            let u = self.build_step_uniforms(self.step_count + i as u64);
            let off = (i as usize) * stride;
            self.ring_staging[off..off + sim_u_sz].copy_from_slice(bytemuck::bytes_of(&u));
        }
        self.queue.write_buffer(
            &self.buffers.uniform_ring,
            0,
            &self.ring_staging[..(chunk as usize) * stride],
        );
    }

    fn encode_thermostat_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_off: u32,
        part_wg: u32,
        stats_schedule: SubstepStatsSchedule,
    ) {
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("thermostat"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.buffers.bg_reduce, &[dyn_off]);
            if stats_schedule.compute_thermostat_scale {
                cpass.set_pipeline(&self.pipelines.thermostat_compute_scale);
                cpass.dispatch_workgroups(1, 1, 1);
            }
            cpass.set_pipeline(&self.pipelines.thermostat_apply);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
        if stats_schedule.reduce_after_thermostat {
            self.encode_reduce_stats(encoder, dyn_off);
        }
    }

    fn encode_reaction_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        dyn_off: u32,
        with_stats: bool,
    ) {
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_a,
            0,
            &self.buffers.particles_b,
            0,
            plan.p_bytes,
        );
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("reactions"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &self.buffers.bg_reactions, &[dyn_off]);
            cpass.set_pipeline(&self.pipelines.zero_claims);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
            if plan.has_rxns {
                for round in 0..REACTION_ROUNDS {
                    if round > 0 {
                        cpass.set_pipeline(&self.pipelines.clear_bids);
                        cpass.dispatch_workgroups(plan.part_wg, 1, 1);
                    }
                    cpass.set_pipeline(&self.pipelines.propose_reactions);
                    cpass.dispatch_workgroups(plan.part_wg, 1, 1);
                    cpass.set_pipeline(&self.pipelines.apply_pair_reactions);
                    cpass.dispatch_workgroups(plan.part_wg, 1, 1);
                }
            }
            if self.has_convert_to {
                cpass.set_pipeline(&self.pipelines.apply_convert_to);
                cpass.dispatch_workgroups(plan.part_wg, 1, 1);
            }
        }
        // The grid order still matches the unchanged positions. Refresh the
        // sorted force input with the new species and inverse masses.
        encoder.copy_buffer_to_buffer(
            &self.buffers.particles_a,
            0,
            &self.buffers.particles_b,
            0,
            plan.p_bytes,
        );
        if plan.sw_enabled {
            self.encode_sw_three_body_indirect(encoder, dyn_off);
        }
        {
            let mut refresh = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_product_forces"),
                timestamp_writes: None,
            });
            refresh.set_pipeline(&self.pipelines.compute_forces_only);
            refresh.set_bind_group(0, &self.buffers.bg_forces, &[dyn_off]);
            refresh.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        if with_stats {
            self.encode_reduce_stats(encoder, dyn_off);
        }
    }

    /// Encodes one step. `with_stats` leaves the totals of the finished step in `stats_out`.
    fn encode_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        dyn_off: u32,
        cur_step: u64,
        with_stats: bool,
    ) {
        let reaction_step = plan.can_mutate_species
            && self
                .effective_config
                .should_run_reactions_at_step(cur_step.saturating_add(1));
        let stats_schedule = substep_stats_schedule(
            plan.need_thermostat,
            plan.need_thermostat_stats,
            with_stats && !reaction_step,
        );

        // 1. Half-step / drift / BAOAB / Minimize
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("verlet_half"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.verlet_half);
            cpass.set_bind_group(0, &self.buffers.bg_verlet, &[dyn_off]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }

        // 2. Spatial hash + multi-level Blelloch prefix sum + scatter
        self.encode_spatial_hash(encoder, dyn_off);

        // 3. Optional local coordination count (Tersoff) and 3-body Stillinger-Weber
        if plan.need_local {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("local_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.local_count);
            cpass.set_bind_group(0, &self.buffers.bg_local_count, &[dyn_off]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }
        if plan.sw_enabled {
            self.encode_sw_three_body(encoder, dyn_off, plan.part_wg);
        }

        // 4. Pairwise + external forces + SoftWall + brush + 2nd half-kick
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("forces_and_step"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.compute_forces_and_step);
            cpass.set_bind_group(0, &self.buffers.bg_forces, &[dyn_off]);
            cpass.dispatch_workgroups(plan.part_wg, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, plan.a_bytes);

        // 5-7. Stats reduction, thermostat, and chemical reactions
        if stats_schedule.reduce_before_thermostat {
            self.encode_reduce_stats(encoder, dyn_off);
        }
        if plan.need_thermostat {
            self.encode_thermostat_substep(encoder, dyn_off, plan.part_wg, stats_schedule);
        }
        if reaction_step {
            self.encode_reaction_substep(encoder, plan, dyn_off, with_stats);
        }
    }

    /// Advances the simulation by `passes` physics timesteps on the GPU. After an error it does
    /// nothing, and the next readback returns that error; see [`Self::fault`].
    pub fn step(&mut self, passes: u32) {
        // The log has the error already.
        let _ = self.advance(passes, None);
    }

    pub(super) fn advance(
        &mut self,
        passes: u32,
        mut recorder: Option<&mut dyn Recorder>,
    ) -> anyhow::Result<()> {
        if passes == 0 {
            return Ok(());
        }
        let dt = self.effective_config.simulation.dt as f64;
        if self.particle_count == 0 {
            self.step_count = self.step_count.saturating_add(passes as u64);
            self.sim_time += dt * (passes as f64);
            return Ok(());
        }

        let plan = self.prepare_step_plan();
        let barostat = self.active_barostat();
        let stride = self.buffers.uniform_stride;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;

        // Samples are read while the next batch runs.
        let mut unread: Option<SampledBatch> = None;
        let start_time = self.sim_time;
        let mut remaining = passes;
        while remaining > 0 {
            if let Err(err) = self.pacer.make_room(&self.device) {
                self.health.record(&err);
            }
            self.health.ensure_sound()?;
            let mut chunk = remaining.min(self.pacer.steps());
            // A volume move changes the uniforms of every later step, so the batch ends there.
            let mut volume_move = None;
            if let Some(active) = &barostat {
                let until_due = active.barostat.steps_until_due(self.step_count);
                if until_due <= u64::from(chunk) {
                    chunk = until_due as u32;
                    volume_move = Some(active);
                }
            }
            // Statistics are reduced on the last step of the call and before a volume move.
            let until_stats = if volume_move.is_some() {
                chunk
            } else {
                remaining
            };
            self.upload_step_chunk_uniforms(chunk);

            let mut encoder = self.device.create_command_encoder(&Default::default());
            if self.forces_dirty {
                self.encode_pre_step_force_refresh(&mut encoder, &plan);
            }
            let mut sampled = Vec::new();
            for i in 0..chunk {
                let dyn_off = i * (stride as u32);
                let step = self.step_count + i as u64;
                let due = recorder.as_ref().filter(|r| r.is_due(step + 1));
                self.encode_substep(
                    &mut encoder,
                    &plan,
                    dyn_off,
                    step,
                    is_final_substep(until_stats, chunk, i)
                        || due.is_some_and(|recorder| recorder.needs_stats()),
                );
                if let Some(recorder) = due {
                    recorder.encode(self, &mut encoder, step, dyn_off);
                    sampled.push(step);
                }
            }

            let last_off = ((chunk - 1) as u64) * stride;
            encoder.copy_buffer_to_buffer(
                &self.buffers.uniform_ring,
                last_off,
                &self.buffers.uniform_static,
                0,
                sim_u_sz,
            );

            self.health
                .encode_steps(&mut encoder, &self.buffers.particles_a, chunk);
            if let Some(recorder) = recorder.as_ref().filter(|_| !sampled.is_empty()) {
                recorder.finish_batch(self, &mut encoder);
            }
            let submission = self.health.submit_batch(&self.queue, encoder.finish());
            self.pacer.submitted(&self.queue, submission.clone(), chunk);
            self.step_count = self.step_count.saturating_add(chunk as u64);
            remaining -= chunk;
            // One product instead of a sum over batches, whose lengths differ between runs.
            self.sim_time = start_time + dt * f64::from(passes - remaining);
            self.grid_dirty = false;
            self.local_count_fresh = plan.need_local;
            self.invalidate_visual_cache(false);
            if let Some(recorder) = recorder.as_mut().filter(|_| !sampled.is_empty()) {
                let batch = SampledBatch {
                    steps: sampled,
                    box_size: self.effective_config.simulation.size,
                    staging: recorder.swap(),
                    submission,
                    steps_submitted: self.health.submitted(),
                };
                if let Some(previous) = unread.replace(batch) {
                    recorder.collect(self, previous)?;
                }
            }
            if let Some(active) = volume_move {
                self.try_volume_move(&plan, active);
            }
        }
        match (recorder, unread) {
            (Some(recorder), Some(last)) => recorder.collect(self, last),
            _ => Ok(()),
        }
    }
}
