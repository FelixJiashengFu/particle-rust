use hive_core::barostat::updated_live_config;
use hive_core::{
    pack_snapshot_particles, try_init_particles, BarostatCounts, OverrideUpdateError,
    PairInteractionGpu, ParticleSnapshot, ReactionRuleGpu, RuntimeOverrides, SimulationConfig,
    SpeciesGpu, SwTripletGpu, ValidatedConfig,
};

use crate::compute::PreparedBufferTransition;
use crate::types::BrushState;

use super::GpuSimulation;

struct PreparedOverrideTables {
    effective: SimulationConfig,
    pair_table: Vec<PairInteractionGpu>,
    sw_triplets: Vec<SwTripletGpu>,
    total_cells: u32,
}

impl GpuSimulation {
    fn prepare_override_tables(
        &self,
        overrides: &RuntimeOverrides,
    ) -> Result<PreparedOverrideTables, OverrideUpdateError> {
        let requested = updated_live_config(
            &self.base_config,
            &self.overrides,
            overrides,
            self.effective_config.simulation.size,
        );
        let effective = ValidatedConfig::try_new(requested)
            .map_err(|err| {
                log::warn!(
                    "Rejected invalid RuntimeOverrides in GpuSimulation::update_overrides: {err}"
                );
                OverrideUpdateError::InvalidConfig(err)
            })?
            .into_inner();
        let pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let sw_triplets = effective
            .try_to_gpu_sw_triplets()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let (_, cells) = effective.effective_grid();
        let total_cells = cells[0].saturating_mul(cells[1]).saturating_mul(cells[2]);
        Ok(PreparedOverrideTables {
            effective,
            pair_table,
            sw_triplets,
            total_cells,
        })
    }

    fn pack_override_species(&self, effective: &SimulationConfig) -> Vec<SpeciesGpu> {
        // Uploaded frames can carry their own mass and radius. Preserve each cached
        // field until an override actually changes that field for this species.
        let mut species = effective.to_gpu_species();
        for ((packed, old), new) in species
            .iter_mut()
            .zip(&self.effective_config.particles)
            .zip(&effective.particles)
        {
            packed.convert_meta[2] = i32::from(old.def.radius != new.def.radius);
            packed.convert_meta[3] = i32::from(old.def.mass != new.def.mass);
        }
        species
    }

    fn upload_config_tables(
        &self,
        species: &[SpeciesGpu],
        pair_table: &[PairInteractionGpu],
        sw_triplets: &[SwTripletGpu],
        reactions: &[ReactionRuleGpu],
    ) {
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
    }

    pub fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        if self.overrides == *overrides {
            return Ok(());
        }
        let prepared = self.prepare_override_tables(overrides)?;
        let refresh_forces = self
            .effective_config
            .force_parameters_differ(&prepared.effective);

        // Validate and prepare both prefix-sum and Stillinger-Weber buffer transitions before
        // mutating `self.overrides`, `self.buffers.total_cells`, `self.grid_dirty`, or GPU uniforms.
        let prefix_sum = self
            .buffers
            .prepare_prefix_sum_dispatch(&self.device, &self.pipelines, prepared.total_cells)
            .map_err(|err| {
                log::warn!("Rejected RuntimeOverrides exceeding GPU limits: {err:#}");
                OverrideUpdateError::GpuLimitExceeded(format!("{err:#}"))
            })?;
        let sw_transition = self
            .buffers
            .prepare_sw_transition(
                &self.device,
                &self.pipelines,
                prepared.effective.has_stillinger_weber(),
            )
            .map_err(|err| {
                log::warn!("Rejected RuntimeOverrides exceeding GPU SW limits: {err:#}");
                OverrideUpdateError::GpuLimitExceeded(format!("{err:#}"))
            })?;

        let species = self.pack_override_species(&prepared.effective);
        let reactions = prepared.effective.to_gpu_reactions();

        // All fallible checks and allocations succeeded; commit atomically.
        if self.commit_buffer_transition(PreparedBufferTransition::Reuse {
            prefix_sum,
            sw: sw_transition,
        }) {
            self.grid_dirty = true;
        }
        self.overrides = overrides.clone();
        self.effective_config = prepared.effective;

        self.upload_config_tables(
            &species,
            &prepared.pair_table,
            &prepared.sw_triplets,
            &reactions,
        );
        if refresh_forces {
            self.pacer.restart();
            self.initialize_forces();
        } else {
            let u = self.build_step_uniforms(self.step_count);
            self.queue
                .write_buffer(&self.buffers.uniform_static, 0, bytemuck::bytes_of(&u));
        }
        self.invalidate_visual_cache(false);
        Ok(())
    }

    pub fn reload_config(&mut self, config: &SimulationConfig, seed: u64) -> anyhow::Result<()> {
        let (overrides, effective_config) = Self::resolve_reload_overrides(
            config,
            &self.overrides,
            "GpuSimulation::reload_config",
        )?;
        self.reload_effective(config, effective_config, overrides, seed, false)
    }

    fn resolve_reload_overrides(
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        context: &'static str,
    ) -> anyhow::Result<(RuntimeOverrides, SimulationConfig)> {
        match ValidatedConfig::try_new(config.apply_overrides(overrides)) {
            Ok(eff) => Ok((overrides.clone(), eff.into_inner())),
            Err(err) if *overrides != RuntimeOverrides::default() => {
                log::warn!("Clearing incompatible RuntimeOverrides in {context}: {err}");
                Ok((
                    RuntimeOverrides::default(),
                    ValidatedConfig::try_new(config.clone())?.into_inner(),
                ))
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Atomically replaces the base configuration, runtime overrides, and RNG seed in place,
    /// reusing the existing GPU device, compute pipelines, and (when capacities suffice) buffers.
    pub fn reload_config_with_overrides(
        &mut self,
        base_config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        seed: u64,
    ) -> anyhow::Result<()> {
        let effective_config =
            ValidatedConfig::try_new(base_config.apply_overrides(overrides))?.into_inner();
        self.reload_effective(base_config, effective_config, overrides.clone(), seed, true)
    }

    fn reload_effective(
        &mut self,
        base_config: &SimulationConfig,
        effective_config: SimulationConfig,
        overrides: RuntimeOverrides,
        seed: u64,
        reset_brush: bool,
    ) -> anyhow::Result<()> {
        let init = try_init_particles(&effective_config, seed)?;
        let species_data = effective_config.to_gpu_species();
        let pair_data = effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = effective_config.to_gpu_reactions();
        let (_, grid_cells) = effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let transition = self.prepare_buffer_transition(
            init.particles.len(),
            species_data.len(),
            rxn_data.len(),
            total_cells,
            effective_config.has_stillinger_weber(),
        )?;
        self.commit_buffer_transition(transition);

        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);

        self.base_config = base_config.clone();
        self.effective_config = effective_config;
        self.overrides = overrides;
        if reset_brush {
            self.brush = BrushState::default();
        }
        self.particle_count = init.particles.len() as u32;
        self.next_orig_id = self.particle_count;
        self.has_convert_to = self
            .effective_config
            .particles
            .iter()
            .any(|p| p.def.convert_to.is_some());
        self.step_count = 0;
        self.sim_time = 0.0;
        self.volume_moves.counts = BarostatCounts::default();
        self.rng_seed = hive_core::potentials::derive_rng_seed(seed);
        self.grid_dirty = true;
        self.forces_dirty = true;
        self.local_count_fresh = false;
        self.forget_previous_run();

        self.upload_initial_buffers(
            &init.particles,
            &init.aux,
            &species_data,
            &pair_data,
            &sw_triplet_data,
            &rxn_data,
        );
        self.initialize_forces();
        self.invalidate_visual_cache(true);
        Ok(())
    }

    /// Continues from `snapshot`: its particles, box, step and time, with forces evaluated anew.
    /// The random numbers are those that a run started with `seed` would use from this step on.
    pub fn restart_from_snapshot(
        &mut self,
        config: &SimulationConfig,
        snapshot: &ParticleSnapshot,
        seed: u64,
    ) -> anyhow::Result<()> {
        self.reload_config_with_snapshot(config, &RuntimeOverrides::default(), snapshot)?;
        self.rng_seed = hive_core::potentials::derive_rng_seed(seed);
        self.initialize_forces();
        Ok(())
    }

    /// Atomically reloads `config` (with `overrides`) and uploads `snapshot` as the initial state.
    /// On failure, the previous simulation state, overrides, buffers, and GPU uniforms remain unchanged.
    pub fn reload_config_with_snapshot(
        &mut self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        snapshot: &ParticleSnapshot,
    ) -> anyhow::Result<()> {
        let (next_overrides, mut effective_config) = Self::resolve_reload_overrides(
            config,
            overrides,
            "GpuSimulation::reload_config_with_snapshot",
        )?;
        if let Some(size) = snapshot.live_box(&effective_config) {
            effective_config.simulation.size = size;
        }
        let (particles, aux, next_orig_id) = pack_snapshot_particles(&effective_config, snapshot);
        let species_data = effective_config.to_gpu_species();
        let pair_data = effective_config.try_to_gpu_pair_table()?;
        let sw_triplet_data = effective_config.try_to_gpu_sw_triplets()?;
        let rxn_data = effective_config.to_gpu_reactions();
        let (_, grid_cells) = effective_config.effective_grid();
        let total_cells = grid_cells[0]
            .saturating_mul(grid_cells[1])
            .saturating_mul(grid_cells[2]);

        let transition = self.prepare_buffer_transition(
            particles.len(),
            species_data.len(),
            rxn_data.len(),
            total_cells,
            effective_config.has_stillinger_weber(),
        )?;
        self.commit_buffer_transition(transition);

        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);

        self.base_config = config.clone();
        self.effective_config = effective_config;
        self.overrides = next_overrides;
        self.particle_count = particles.len() as u32;
        self.next_orig_id = next_orig_id;
        self.has_convert_to = self
            .effective_config
            .particles
            .iter()
            .any(|p| p.def.convert_to.is_some());
        self.step_count = snapshot.step;
        self.sim_time = snapshot.sim_time;
        self.volume_moves.counts = BarostatCounts::default();
        self.rng_seed = hive_core::potentials::derive_rng_seed(snapshot.step);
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
}
