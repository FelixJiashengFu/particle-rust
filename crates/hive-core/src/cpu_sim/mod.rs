mod barostat;
mod checkpoint;
mod forces;
mod integrator;
mod ordered_sum;
mod reactions;
mod recording;
mod spatial_grid;

use glam::Vec3;

use crate::barostat::updated_live_config;
use crate::config::{RuntimeOverrides, SimulationConfig};
use crate::gpu_types::{
    AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SpeciesGpu,
    SwTripletGpu,
};
use crate::init::{init_particles, try_init_particles};
use crate::state::{pack_snapshot_particles, ParticleSnapshot};
use crate::yaml_compat::{OverrideUpdateError, ValidatedConfig};

use self::barostat::VolumeMoves;
use self::forces::{CpuPairCache, ForceChunkScratch};
use self::spatial_grid::SpatialGrid;

pub use self::recording::StatsSample;
pub(crate) use self::spatial_grid::pos_to_cell_id;

/// Rayon-parallel CPU molecular dynamics reference simulator.
pub struct CpuSimulation {
    base_config: SimulationConfig,
    effective_config: SimulationConfig,
    overrides: RuntimeOverrides,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    grid: SpatialGrid,
    force_scratch: Vec<[f32; 4]>,
    chunk_scratch: Vec<ForceChunkScratch>,
    species_gpu: Vec<SpeciesGpu>,
    pair_table: Vec<PairInteractionGpu>,
    pair_cache: CpuPairCache,
    sw_triplets: Vec<SwTripletGpu>,
    reactions_gpu: Vec<ReactionRuleGpu>,
    step: u64,
    sim_time: f64,
    seed: u64,
    nose_hoover_xi: f32,
    last_virial: f32,
    volume_moves: VolumeMoves,
}

#[forbid(unsafe_code)]
impl CpuSimulation {
    pub fn new(config: &SimulationConfig, seed: u64) -> Self {
        Self::try_new(config, seed).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Creates a `CpuSimulation` while enforcing particle/species limits and fallible allocations.
    pub fn try_new(config: &SimulationConfig, seed: u64) -> anyhow::Result<Self> {
        let init = try_init_particles(config, seed)?;
        Self::try_from_particles(config, init.particles, init.aux, seed)
    }

    /// Creates a `CpuSimulation` from explicit particle buffers (deterministic test setups).
    pub fn from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
    ) -> Self {
        Self::try_from_particles(config, particles, aux, seed).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Continues from `snapshot`: its particles, box, step and time, with forces evaluated anew.
    /// The random numbers are those that a run started with `seed` would use from this step on.
    pub fn from_snapshot(
        config: &SimulationConfig,
        snapshot: &ParticleSnapshot,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let (particles, aux, _) = pack_snapshot_particles(config, snapshot);
        let mut live = config.clone();
        if let Some(size) = snapshot.live_box(config) {
            live.simulation.size = size;
        }
        let mut sim = Self::try_from_particles(&live, particles, aux, seed)?;
        sim.base_config = config.clone();
        sim.step = snapshot.step;
        sim.sim_time = snapshot.sim_time;
        Ok(sim)
    }

    fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let pair_table = config.try_to_gpu_pair_table()?;
        let sw_triplets = config.try_to_gpu_sw_triplets()?;
        let mut sim = Self {
            base_config: config.clone(),
            effective_config: config.clone(),
            overrides: RuntimeOverrides::default(),
            particles,
            aux,
            grid: SpatialGrid::new(),
            force_scratch: Vec::new(),
            chunk_scratch: Vec::new(),
            species_gpu: config.to_gpu_species(),
            pair_cache: CpuPairCache::from_pair_table(&pair_table, config.particles.len()),
            pair_table,
            sw_triplets,
            reactions_gpu: config.to_gpu_reactions(),
            step: 0,
            sim_time: 0.0,
            seed,
            nose_hoover_xi: 0.0,
            last_virial: 0.0,
            volume_moves: VolumeMoves::default(),
        };
        sim.initialize_forces();
        Ok(sim)
    }

    /// The configuration in effect. Its box is the live one, also while a barostat moves it.
    pub fn config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    pub fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    pub fn particle_count(&self) -> u32 {
        self.particles.len() as u32
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn sim_time(&self) -> f64 {
        self.sim_time
    }

    pub fn update_overrides(
        &mut self,
        overrides: &RuntimeOverrides,
    ) -> Result<(), OverrideUpdateError> {
        if self.overrides == *overrides {
            return Ok(());
        }
        let requested = updated_live_config(
            &self.base_config,
            &self.overrides,
            overrides,
            self.effective_config.simulation.size,
        );
        let effective = ValidatedConfig::try_new(requested)
            .map_err(|err| {
                log::warn!(
                    "Rejected invalid RuntimeOverrides in CpuSimulation::update_overrides: {err}"
                );
                OverrideUpdateError::InvalidConfig(err)
            })?
            .into_inner();
        let refresh_forces = self.effective_config.force_parameters_differ(&effective);
        let refresh_particle_phys = self.effective_config.particles.len()
            != effective.particles.len()
            || self
                .effective_config
                .particles
                .iter()
                .zip(effective.particles.iter())
                .any(|(prev, next)| {
                    prev.def.radius != next.def.radius || prev.def.mass != next.def.mass
                });
        let pair_table = effective
            .try_to_gpu_pair_table()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        let sw_triplets = effective
            .try_to_gpu_sw_triplets()
            .map_err(|err| OverrideUpdateError::InteractionTable(format!("{err:#}")))?;
        self.overrides = overrides.clone();
        self.effective_config = effective;
        self.species_gpu = self.effective_config.to_gpu_species();
        self.pair_table = pair_table;
        self.pair_cache = CpuPairCache::from_pair_table(&self.pair_table, self.species_gpu.len());
        self.sw_triplets = sw_triplets;
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        if refresh_particle_phys {
            let species_gpu = &self.species_gpu;
            for p in &mut self.particles {
                if let Some(sp) = species_gpu.get(p.meta[0] as usize) {
                    p.pos_radius[3] = sp.phys[0];
                    p.vel_inv_mass[3] = sp.phys[2];
                }
            }
        }
        if refresh_forces {
            self.initialize_forces();
        }
        Ok(())
    }

    pub fn reload_config(&mut self, config: &SimulationConfig, seed: u64) {
        self.base_config = config.clone();
        self.effective_config =
            match ValidatedConfig::try_new(config.apply_overrides(&self.overrides)) {
                Ok(eff) => eff.into_inner(),
                Err(err) => {
                    log::warn!(
                    "Clearing incompatible RuntimeOverrides in CpuSimulation::reload_config: {err}"
                );
                    self.overrides.clear();
                    config.clone()
                }
            };
        self.seed = seed;
        let init = init_particles(&self.effective_config, seed);
        self.particles = init.particles;
        self.aux = init.aux;
        self.species_gpu = self.effective_config.to_gpu_species();
        self.pair_table = self.effective_config.to_gpu_pair_table();
        self.pair_cache = CpuPairCache::from_pair_table(&self.pair_table, self.species_gpu.len());
        self.sw_triplets = self.effective_config.to_gpu_sw_triplets();
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        self.step = 0;
        self.sim_time = 0.0;
        self.nose_hoover_xi = 0.0;
        self.last_virial = 0.0;
        self.volume_moves = VolumeMoves::default();
        if self.effective_config.requires_local_count()
            && !self.effective_config.has_stillinger_weber()
        {
            self.chunk_scratch.clear();
        } else {
            self.force_scratch.clear();
        }
        self.initialize_forces();
    }

    /// Rebuilds the grid and cached forces before integrating from the current positions.
    fn initialize_forces(&mut self) {
        self.grid
            .rebuild(&mut self.particles, &mut self.aux, &self.effective_config);
        if self.particles.is_empty() {
            self.force_scratch.clear();
            self.chunk_scratch.clear();
            return;
        }
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();
    }

    pub fn step(&mut self, passes: u32) {
        self.advance(passes, |_| {});
    }

    /// Advances `passes` steps and calls `sample` after each, before a volume move that is due.
    fn advance(&mut self, passes: u32, mut sample: impl FnMut(&Self)) {
        for _ in 0..passes {
            if self.particles.is_empty() {
                self.step = self.step.saturating_add(1);
                self.sim_time += self.effective_config.simulation.dt as f64;
                sample(self);
            } else {
                self.single_step();
                sample(self);
                self.apply_barostat();
            }
        }
    }

    fn effective_target_thermostat(&self) -> (f32, f32) {
        self.effective_config
            .resolve_thermostat_targets(self.step, &self.overrides)
    }

    pub fn stats(&self) -> GpuStatsOut {
        let mut sum_v2 = 0.0f64;
        let mut sum_ke = 0.0f64;
        let mut sum_pe = 0.0f64;
        for p in &self.particles {
            let vx = p.vel_inv_mass[0] as f64;
            let vy = p.vel_inv_mass[1] as f64;
            let vz = p.vel_inv_mass[2] as f64;
            let v2 = vx * vx + vy * vy + vz * vz;
            if v2.is_finite() {
                let inv_m = f64::from(p.vel_inv_mass[3]);
                let mass = 1.0 / inv_m;
                let ke = 0.5 * mass * v2;
                sum_v2 += v2;
                if ke.is_finite() {
                    sum_ke += ke;
                }
            }
            let pe = p.force_pot[3] as f64;
            if pe.is_finite() {
                sum_pe += pe;
            }
        }
        GpuStatsOut {
            sum_v2: sum_v2 as f32,
            sum_ke: sum_ke as f32,
            sum_pe: sum_pe as f32,
            sum_virial: if self.last_virial.is_finite() {
                self.last_virial
            } else {
                0.0
            },
        }
    }

    pub fn snapshot(&self) -> ParticleSnapshot {
        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let box_size = cfg.simulation.size.as_array(is_3d);
        let n = self.particles.len();
        let mut positions = Vec::with_capacity(n);
        let mut velocities = Vec::with_capacity(n);
        let mut forces = Vec::with_capacity(n);
        let mut potential_energies = Vec::with_capacity(n);
        let mut unwrapped_positions = Vec::with_capacity(n);
        let mut types = Vec::with_capacity(n);
        let mut orig_ids = Vec::with_capacity(n);
        let mut local_counts = Vec::with_capacity(n);
        let mut cluster_ids = Vec::with_capacity(n);
        let mut any_cluster = false;

        for (p, a) in self.particles.iter().zip(self.aux.iter()) {
            positions.push([p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]]);
            velocities.push([p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]]);
            forces.push([p.force_pot[0], p.force_pot[1], p.force_pot[2]]);
            potential_energies.push(p.force_pot[3]);
            unwrapped_positions.push([
                a.unwrapped_local[0],
                a.unwrapped_local[1],
                a.unwrapped_local[2],
            ]);
            types.push(p.meta[0]);
            orig_ids.push(p.meta[1]);
            local_counts.push(a.unwrapped_local[3]);
            if p.meta[2] != u32::MAX {
                any_cluster = true;
            }
            cluster_ids.push(p.meta[2]);
        }

        ParticleSnapshot {
            positions,
            velocities,
            forces,
            potential_energies,
            unwrapped_positions,
            types,
            orig_ids,
            local_counts,
            cluster_ids: if any_cluster { Some(cluster_ids) } else { None },
            step: self.step,
            sim_time: self.sim_time,
            box_size,
            is_3d,
            boundary: cfg.simulation.boundary,
            species_names: cfg.species_names().into(),
            species_masses: cfg.particles.iter().map(|s| s.def.mass).collect(),
            species_radii: cfg.particles.iter().map(|s| s.def.radius).collect(),
        }
    }
}

#[forbid(unsafe_code)]
#[inline]
fn sanitize_vec3(v: Vec3) -> Vec3 {
    if v.is_finite() {
        v
    } else {
        Vec3::ZERO
    }
}

#[forbid(unsafe_code)]
#[inline]
fn clamp_vec3_finite(v: Vec3, max_len: f32) -> Vec3 {
    if !v.is_finite() {
        return Vec3::ZERO;
    }
    let max_comp = v.x.abs().max(v.y.abs()).max(v.z.abs());
    if max_comp == 0.0 {
        return v;
    }
    let scaled = v / max_comp;
    let s_len = scaled.length();
    let len = s_len * max_comp;
    if !len.is_finite() {
        return if s_len > 0.0 && s_len.is_finite() {
            (scaled / s_len) * max_len
        } else {
            Vec3::ZERO
        };
    }
    if len > max_len {
        (scaled / s_len) * max_len
    } else {
        v
    }
}

#[cfg(test)]
#[forbid(unsafe_code)]
mod tests;
