use hive_core::{
    pack_snapshot_particles, AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu,
    ParticleSnapshot, ReactionRuleGpu, SpeciesGpu, SwTripletGpu, MAX_PARTICLE_COUNT,
};

use crate::compute::{GpuBufferAllocDesc, GpuBuffers, PreparedBufferTransition};
use crate::limits::GpuLimitsValidator;
use crate::types::ThermoStateGpu;

use super::GpuSimulation;

impl GpuSimulation {
    /// Validates all GPU limits and prepares any buffer reallocation, prefix-sum update, or
    /// Stillinger-Weber buffer transition without mutating `self` or writing GPU uniform buffers.
    pub(super) fn prepare_buffer_transition(
        &self,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        sw_enabled: bool,
    ) -> anyhow::Result<PreparedBufferTransition> {
        let validator = GpuLimitsValidator::from_device(&self.device);
        let sw_cap_oversized = sw_enabled
            && validator
                .validate_sw_buffers(self.buffers.particle_cap, self.buffers.species_cap)
                .is_err();
        let need_realloc = particle_count > self.buffers.particle_cap
            || species_count > self.buffers.species_cap
            || reaction_count > self.buffers.reaction_cap
            || sw_cap_oversized;

        if need_realloc {
            let buffers = GpuBuffers::allocate_uncommitted(
                &self.device,
                &self.pipelines,
                GpuBufferAllocDesc {
                    particle_count,
                    species_count,
                    reaction_count,
                    total_cells,
                    sw_enabled,
                },
            )?;
            Ok(PreparedBufferTransition::Replace(Box::new(buffers)))
        } else {
            let prefix_sum = self.buffers.prepare_prefix_sum_dispatch(
                &self.device,
                &self.pipelines,
                total_cells,
            )?;
            let sw =
                self.buffers
                    .prepare_sw_transition(&self.device, &self.pipelines, sw_enabled)?;
            Ok(PreparedBufferTransition::Reuse { prefix_sum, sw })
        }
    }

    /// Commits a previously validated [`PreparedBufferTransition`] infallibly, updating
    /// GPU scan uniforms and `PrefixSumPipeline::cached_count` only after all checks passed.
    /// Returns `true` if buffers or `total_cells` changed.
    pub(super) fn commit_buffer_transition(
        &mut self,
        transition: PreparedBufferTransition,
    ) -> bool {
        match transition {
            PreparedBufferTransition::Replace(new_buffers) => {
                self.pipelines
                    .prefix_sum
                    .commit_dispatch(&self.queue, &new_buffers.prefix_sum_dispatch);
                self.buffers = *new_buffers;
                self.invalidate_visual_cache(true);
                true
            }
            PreparedBufferTransition::Reuse { prefix_sum, sw } => {
                let grid_changed = if let Some((dispatch, total_cells)) = prefix_sum {
                    self.pipelines
                        .prefix_sum
                        .commit_dispatch(&self.queue, &dispatch);
                    self.buffers.prefix_sum_dispatch = dispatch;
                    self.buffers.total_cells = total_cells;
                    true
                } else {
                    false
                };
                self.buffers.apply_sw_transition(sw);
                grid_changed
            }
        }
    }

    /// Uploads a CPU `ParticleSnapshot` (positions, velocities, forces, types, and metadata)
    /// directly into GPU buffers without stepping the GPU engine.
    pub fn upload_snapshot(&mut self, snapshot: &ParticleSnapshot) -> anyhow::Result<()> {
        let (particles, aux, next_orig_id) =
            pack_snapshot_particles(&self.effective_config, snapshot);
        let mut live_config = self.effective_config.clone();
        if let Some(size) = snapshot.live_box(&live_config) {
            live_config.simulation.size = size;
        }
        // The default centers of traps and vortices depend on the box.
        let species_data = live_config.to_gpu_species();
        let pair_data = live_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = live_config.try_to_gpu_sw_triplets()?;
        let rxn_data = live_config.to_gpu_reactions();
        let (_, grid_cells) = live_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let transition = self.prepare_buffer_transition(
            particles.len(),
            species_data.len(),
            rxn_data.len(),
            total_cells,
            live_config.has_stillinger_weber(),
        )?;
        self.commit_buffer_transition(transition);
        self.effective_config = live_config;

        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);

        self.particle_count = particles.len() as u32;
        self.next_orig_id = next_orig_id;
        self.step_count = snapshot.step;
        self.sim_time = snapshot.sim_time;
        self.grid_dirty = true;
        self.forces_dirty = true;
        self.local_count_fresh = false;
        self.forget_previous_run();

        self.upload_initial_buffers(
            &particles,
            &aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        self.refresh_snapshot_stats();
        self.invalidate_visual_cache(true);
        Ok(())
    }

    /// Before a complete new state is uploaded: its steps may cost more than those before, and
    /// an error in the old state no longer matters.
    pub(super) fn forget_previous_run(&mut self) {
        self.pacer.restart();
        self.health.restart(&self.queue);
    }

    pub(super) fn upload_initial_buffers(
        &self,
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        species: &[SpeciesGpu],
        pair_table: &[PairInteractionGpu],
        sw_triplets: &[SwTripletGpu],
        reactions: &[ReactionRuleGpu],
    ) {
        if !particles.is_empty() {
            self.queue.write_buffer(
                &self.buffers.particles_a,
                0,
                bytemuck::cast_slice(particles),
            );
            self.queue
                .write_buffer(&self.buffers.aux_a, 0, bytemuck::cast_slice(aux));
        }
        if !species.is_empty() {
            self.queue
                .write_buffer(&self.buffers.species, 0, bytemuck::cast_slice(species));
        }
        if !pair_table.is_empty() {
            self.queue.write_buffer(
                &self.buffers.pair_table,
                0,
                bytemuck::cast_slice(pair_table),
            );
        }
        if let Some(sw) = self.buffers.sw.as_ref() {
            if !sw_triplets.is_empty() {
                self.queue
                    .write_buffer(&sw.sw_triplets, 0, bytemuck::cast_slice(sw_triplets));
            }
        }
        if !reactions.is_empty() {
            self.queue
                .write_buffer(&self.buffers.reactions, 0, bytemuck::cast_slice(reactions));
        }
        self.queue.write_buffer(
            &self.buffers.thermo_state,
            0,
            bytemuck::bytes_of(&ThermoStateGpu::default()),
        );
        self.queue.write_buffer(
            &self.buffers.stats_out,
            0,
            bytemuck::bytes_of(&GpuStatsOut::default()),
        );
        let u0 = self.build_step_uniforms(self.step_count);
        self.write_uniforms(&u0);
        self.clear_overlay_buffers();
    }

    fn clamp_spawn_pos_vel(&self, pos: [f32; 3], vel: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let is_3d = self.effective_config.simulation.three_dimensions;
        let mut p_pos = pos;
        let mut p_vel = vel;
        if !is_3d {
            p_pos[2] = 0.0;
            p_vel[2] = 0.0;
        }
        if self.effective_config.simulation.boundary == hive_core::BoundaryMode::Periodic {
            p_pos = self.effective_config.wrap_position(p_pos);
        } else {
            let box_arr = self.effective_config.simulation.size.as_array(is_3d);
            p_pos[0] = p_pos[0].clamp(1e-4, box_arr[0] - 1e-4);
            p_pos[1] = p_pos[1].clamp(1e-4, box_arr[1] - 1e-4);
            if is_3d {
                p_pos[2] = p_pos[2].clamp(1e-4, box_arr[2] - 1e-4);
            }
        }
        (p_pos, p_vel)
    }

    fn grow_particle_buffers_for_spawn(
        &mut self,
        old_count: usize,
        new_count: usize,
        max_cap: usize,
        sw_enabled: bool,
    ) -> bool {
        let new_cap = (self.buffers.particle_cap.saturating_mul(2))
            .max(new_count)
            .min(max_cap);
        let new_buffers = match GpuBuffers::allocate(
            &self.device,
            &self.queue,
            &mut self.pipelines,
            GpuBufferAllocDesc {
                particle_count: new_cap,
                species_count: self.buffers.species_cap,
                reaction_count: self.buffers.reaction_cap,
                total_cells: self.buffers.total_cells,
                sw_enabled,
            },
        ) {
            Ok(buffers) => buffers,
            Err(err) => {
                log::error!(
                    "Failed to grow GPU buffers to capacity {new_cap} during spawn_particle: {err:#}"
                );
                return false;
            }
        };
        let old_buffers = std::mem::replace(&mut self.buffers, new_buffers);
        if old_count > 0 {
            let p_bytes = (old_count * std::mem::size_of::<ParticleGpu>()) as u64;
            let a_bytes = (old_count * std::mem::size_of::<AuxParticleGpu>()) as u64;
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(
                &old_buffers.particles_a,
                0,
                &self.buffers.particles_a,
                0,
                p_bytes,
            );
            encoder.copy_buffer_to_buffer(&old_buffers.aux_a, 0, &self.buffers.aux_a, 0, a_bytes);
            self.submit_update(encoder);
        }
        drop(old_buffers);
        self.invalidate_readback_rings();
        let species_data = self.effective_config.to_gpu_species();
        let pair_data = self.effective_config.to_gpu_pair_table();
        let sw_triplet_data = self.effective_config.to_gpu_sw_triplets();
        let rxn_data = self.effective_config.to_gpu_reactions();
        self.upload_initial_buffers(
            &[],
            &[],
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        true
    }

    fn write_spawned_particle(
        &mut self,
        slot: usize,
        sid: usize,
        orig_id: u32,
        p_pos: [f32; 3],
        p_vel: [f32; 3],
    ) {
        let def = &self.effective_config.particles[sid].def;
        let inv_mass = 1.0 / def.mass.max(1e-4);
        let new_p = ParticleGpu {
            pos_radius: [p_pos[0], p_pos[1], p_pos[2], def.radius.max(0.0)],
            vel_inv_mass: [p_vel[0], p_vel[1], p_vel[2], inv_mass],
            force_pot: [0.0, 0.0, 0.0, 0.0],
            meta: [sid as u32, orig_id, u32::MAX, 0],
        };
        let new_a = AuxParticleGpu {
            unwrapped_local: [p_pos[0], p_pos[1], p_pos[2], 0.0],
        };
        let p_offset = (slot * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_offset = (slot * std::mem::size_of::<AuxParticleGpu>()) as u64;
        self.queue.write_buffer(
            &self.buffers.particles_a,
            p_offset,
            bytemuck::bytes_of(&new_p),
        );
        self.queue
            .write_buffer(&self.buffers.aux_a, a_offset, bytemuck::bytes_of(&new_a));
    }

    /// Spawns an additional particle at `pos` with velocity `vel`, returning its assigned `orig_id`.
    pub fn spawn_particle(&mut self, species_idx: usize, pos: [f32; 3], vel: [f32; 3]) -> u32 {
        let sp_count = self.effective_config.species_count();
        if sp_count == 0 {
            return 0;
        }
        let sid = species_idx.min(sp_count - 1);
        let (p_pos, p_vel) = self.clamp_spawn_pos_vel(pos, vel);

        let orig_id = self.next_orig_id;
        self.next_orig_id = self.next_orig_id.saturating_add(1);
        let old_count = self.particle_count as usize;
        let new_count = old_count + 1;
        let sw_enabled = self.effective_config.has_stillinger_weber();
        let max_cap = GpuLimitsValidator::from_device(&self.device)
            .max_particle_cap(sw_enabled)
            .min(MAX_PARTICLE_COUNT as usize);
        if new_count > max_cap {
            log::warn!(
                "Cannot spawn particle: count {new_count} exceeds device maximum ({max_cap}) for {} simulation",
                if sw_enabled { "Stillinger-Weber" } else { "pairwise" }
            );
            self.next_orig_id = orig_id;
            return 0;
        }

        if new_count > self.buffers.particle_cap
            && !self.grow_particle_buffers_for_spawn(old_count, new_count, max_cap, sw_enabled)
        {
            self.next_orig_id = orig_id;
            return 0;
        }

        self.write_spawned_particle(old_count, sid, orig_id, p_pos, p_vel);
        self.particle_count = new_count as u32;
        self.grid_dirty = true;
        self.forces_dirty = true;
        self.local_count_fresh = false;
        let u = self.build_step_uniforms(self.step_count);
        self.write_uniforms(&u);
        self.invalidate_visual_cache(true);
        orig_id
    }
}
