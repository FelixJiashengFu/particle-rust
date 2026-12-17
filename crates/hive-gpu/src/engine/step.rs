use hive_core::{
    AuxParticleGpu, GpuStatsOut, IntegratorMode, ParticleGpu, SimUniformsGpu, ThermostatMode,
};

use crate::compute::BATCH_UNIFORM_SLOTS;

use super::GpuSimulation;

struct StepPlan {
    part_wg: u32,
    p_bytes: u64,
    a_bytes: u64,
    need_local: bool,
    sw_enabled: bool,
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
    pub(super) fn encode_spatial_hash(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let cell_wg = self.buffers.total_cells.div_ceil(64).max(1);
        let part_wg = self.particle_count.div_ceil(64).max(1);
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial_hash_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.zero_cells);
            cpass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            cpass.dispatch_workgroups(cell_wg, 1, 1);

            if self.particle_count > 0 {
                cpass.set_pipeline(&self.pipelines.count_cells);
                cpass.dispatch_workgroups(part_wg, 1, 1);
            }
        }

        // The dispatch was validated when the buffers were sized; a failure here means the grid
        // was left unscanned for this pass, which the log records.
        if let Err(err) = self
            .pipelines
            .prefix_sum
            .encode(encoder, &self.buffers.prefix_sum_dispatch)
        {
            log::error!("GPU prefix sum skipped: {err}");
        }

        if self.particle_count > 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spatial_hash_scatter"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.scatter_particles);
            cpass.set_bind_group(0, &self.buffers.bg_spatial_hash, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
    }

    fn encode_sw_three_body(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dyn_offset: u32,
        part_wg: u32,
    ) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sw_build_neighbors"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_build_neighbors);
            cpass.set_bind_group(0, &sw.bg_sw_build, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sw_eval_three_body"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_eval_three_body);
            cpass.set_bind_group(0, &sw.bg_sw_eval, &[dyn_offset]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }
    }

    fn encode_sw_three_body_indirect(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let Some(sw) = self.buffers.sw.as_ref() else {
            return;
        };
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_sw_build_neighbors"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_build_neighbors);
            cpass.set_bind_group(0, &sw.bg_sw_build, &[dyn_offset]);
            cpass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_sw_eval_three_body"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.sw_eval_three_body);
            cpass.set_bind_group(0, &sw.bg_sw_eval, &[dyn_offset]);
            cpass.dispatch_workgroups_indirect(&self.buffers.reaction_claims, 0);
        }
    }

    fn encode_reduce_stats(&self, encoder: &mut wgpu::CommandEncoder, dyn_offset: u32) {
        let wg_256 = self.particle_count.div_ceil(256).max(1);
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("reduce_stats"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipelines.reduce_particles);
        cpass.set_bind_group(0, &self.buffers.bg_reduce, &[dyn_offset]);
        cpass.dispatch_workgroups(wg_256, 1, 1);

        cpass.set_pipeline(&self.pipelines.reduce_partials);
        cpass.dispatch_workgroups(1, 1, 1);
    }

    pub(super) fn refresh_snapshot_stats(&self) {
        if self.particle_count == 0 {
            return;
        }
        // Snapshots carry velocity and potential energy, but no pair virials. Discard
        // any virials left over from the previous state before reducing the upload.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&self.buffers.virial, 0, None);
        self.encode_reduce_stats(&mut encoder, 0);
        self.queue.submit(Some(encoder.finish()));
    }

    pub(super) fn initialize_forces(&mut self) {
        if self.particle_count == 0 {
            self.queue.write_buffer(
                &self.buffers.stats_out,
                0,
                bytemuck::bytes_of(&GpuStatsOut::default()),
            );
            self.grid_dirty = false;
            return;
        }
        let u0 = self.build_step_uniforms(self.step_count);
        self.queue
            .write_buffer(&self.buffers.uniform_ring, 0, bytemuck::bytes_of(&u0));
        self.queue
            .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u0));

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.encode_spatial_hash(&mut encoder, 0);

        let part_wg = self.particle_count.div_ceil(64).max(1);
        let need_local = self.effective_config.requires_local_count();
        if need_local {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_local_count"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.local_count);
            cpass.set_bind_group(0, &self.buffers.bg_local_count, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        if self.effective_config.has_stillinger_weber() {
            self.encode_sw_three_body(&mut encoder, 0, part_wg);
        }

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init_forces"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipelines.compute_forces_only);
            cpass.set_bind_group(0, &self.buffers.bg_forces, &[0]);
            cpass.dispatch_workgroups(part_wg, 1, 1);
        }

        let a_bytes = (self.particle_count as u64) * (std::mem::size_of::<AuxParticleGpu>() as u64);
        encoder.copy_buffer_to_buffer(&self.buffers.aux_b, 0, &self.buffers.aux_a, 0, a_bytes);
        self.encode_reduce_stats(&mut encoder, 0);

        self.queue.submit(Some(encoder.finish()));
        self.grid_dirty = false;
        self.local_count_fresh = need_local;
    }

    fn prepare_step_plan(&self) -> StepPlan {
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
        final_substep: bool,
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
                cpass.set_pipeline(&self.pipelines.apply_pair_reactions);
                cpass.dispatch_workgroups(plan.part_wg, 1, 1);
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
        if final_substep {
            self.encode_reduce_stats(encoder, dyn_off);
        }
    }

    fn encode_substep(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        plan: &StepPlan,
        dyn_off: u32,
        cur_step: u64,
        final_substep: bool,
    ) {
        let reaction_step = plan.can_mutate_species
            && self
                .effective_config
                .should_run_reactions_at_step(cur_step.saturating_add(1));
        let stats_schedule = substep_stats_schedule(
            plan.need_thermostat,
            plan.need_thermostat_stats,
            final_substep && !reaction_step,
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
            self.encode_reaction_substep(encoder, plan, dyn_off, final_substep);
        }
    }

    /// Advances the simulation by `passes` physics timesteps on the GPU.
    pub fn step(&mut self, passes: u32) {
        if passes == 0 {
            return;
        }
        let dt = self.effective_config.simulation.dt as f64;
        if self.particle_count == 0 {
            self.step_count = self.step_count.saturating_add(passes as u64);
            self.sim_time += dt * (passes as f64);
            return;
        }

        let plan = self.prepare_step_plan();
        let stride = self.buffers.uniform_stride;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;

        let mut remaining = passes;
        while remaining > 0 {
            let chunk = remaining.min(BATCH_UNIFORM_SLOTS as u32);
            self.upload_step_chunk_uniforms(chunk);

            let mut encoder = self.device.create_command_encoder(&Default::default());
            for i in 0..chunk {
                self.encode_substep(
                    &mut encoder,
                    &plan,
                    i * (stride as u32),
                    self.step_count + i as u64,
                    is_final_substep(remaining, chunk, i),
                );
            }

            let last_off = ((chunk - 1) as u64) * stride;
            encoder.copy_buffer_to_buffer(
                &self.buffers.uniform_ring,
                last_off,
                &self.buffers.uniform_static,
                0,
                sim_u_sz,
            );

            self.queue.submit(Some(encoder.finish()));
            self.step_count = self.step_count.saturating_add(chunk as u64);
            self.sim_time += dt * (chunk as f64);
            remaining -= chunk;
        }

        self.grid_dirty = false;
        self.local_count_fresh = plan.need_local;
        self.invalidate_visual_cache(false);
    }
}
