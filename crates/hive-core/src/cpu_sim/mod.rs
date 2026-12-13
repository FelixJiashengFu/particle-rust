mod forces;
mod integrator;
mod reactions;
mod spatial_grid;

use glam::Vec3;

use crate::config::{RuntimeOverrides, SimulationConfig};
use crate::gpu_types::{
    AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu, SpeciesGpu,
};
use crate::init::{init_particles, try_init_particles};
use crate::state::ParticleSnapshot;
use crate::yaml_compat::ValidatedConfig;

use self::forces::ForceChunkScratch;
use self::spatial_grid::SpatialGrid;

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
    reactions_gpu: Vec<ReactionRuleGpu>,
    step: u64,
    sim_time: f64,
    seed: u64,
    nose_hoover_xi: f32,
    last_virial: f32,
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

    fn try_from_particles(
        config: &SimulationConfig,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        let pair_table = config.try_to_gpu_pair_table()?;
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
            pair_table,
            reactions_gpu: config.to_gpu_reactions(),
            step: 0,
            sim_time: 0.0,
            seed,
            nose_hoover_xi: 0.0,
            last_virial: 0.0,
        };
        sim.initialize_forces();
        Ok(sim)
    }

    pub fn config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    pub fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    pub fn step_count(&self) -> u64 {
        self.step
    }

    pub fn sim_time(&self) -> f64 {
        self.sim_time
    }

    pub fn update_overrides(&mut self, overrides: &RuntimeOverrides) {
        if self.overrides == *overrides {
            return;
        }
        let Ok(effective) = ValidatedConfig::try_new(self.base_config.apply_overrides(overrides))
        else {
            log::warn!("Rejected invalid RuntimeOverrides in CpuSimulation::update_overrides");
            return;
        };
        let effective = effective.into_inner();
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
        self.overrides = overrides.clone();
        self.effective_config = effective;
        self.species_gpu = self.effective_config.to_gpu_species();
        self.pair_table = self.effective_config.to_gpu_pair_table();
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
        self.reactions_gpu = self.effective_config.to_gpu_reactions();
        self.step = 0;
        self.sim_time = 0.0;
        self.nose_hoover_xi = 0.0;
        self.last_virial = 0.0;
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
        if self.particles.is_empty() {
            for _ in 0..passes {
                self.step = self.step.saturating_add(1);
                self.sim_time += self.effective_config.simulation.dt as f64;
            }
            return;
        }

        for _ in 0..passes {
            self.single_step();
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
            species_names: cfg.species_names(),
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
mod tests {
    use super::*;
    use crate::yaml_compat::parse_yaml_config;

    #[test]
    fn clamp_vec3_finite_handles_large_vectors_and_non_finite_values() {
        let huge = Vec3::new(3e25, 4e25, 0.0);
        let clamped = clamp_vec3_finite(huge, 10.0);
        assert!(clamped.is_finite());
        assert!((clamped.length() - 10.0).abs() < 1e-4, "{clamped:?}");
        assert!((clamped.x - 6.0).abs() < 1e-4 && (clamped.y - 8.0).abs() < 1e-4);

        let near_max = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
        let clamped_max = clamp_vec3_finite(near_max, 5.0);
        assert!(clamped_max.is_finite());
        assert!((clamped_max.length() - 5.0).abs() < 1e-4, "{clamped_max:?}");

        assert_eq!(
            clamp_vec3_finite(Vec3::new(f32::NAN, 1.0, 0.0), 10.0),
            Vec3::ZERO
        );
        assert_eq!(
            clamp_vec3_finite(Vec3::new(f32::INFINITY, 1.0, 0.0), 10.0),
            Vec3::ZERO
        );
        assert_eq!(
            clamp_vec3_finite(Vec3::new(1.0, f32::NEG_INFINITY, 0.0), 10.0),
            Vec3::ZERO
        );
    }

    #[test]
    fn cpu_sim_zeroes_injected_nan_and_protects_thermostats() {
        for thermostat in ["berendsen", "noseHoover"] {
            let yaml = format!(
                r#"
simulation:
  count: 16
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: {thermostat}
  targetVelocity: 2.0
  targetVelocityStrength: 5.0
  initTemperature: 0.8
  size: {{ width: 40, height: 40, depth: 40 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 1.0 }}
"#
            );
            let cfg = parse_yaml_config(&yaml).unwrap();
            let mut sim = CpuSimulation::new(&cfg, 42);
            sim.particles[0].vel_inv_mass[0] = f32::NAN;
            sim.particles[1].force_pot[1] = f32::NAN;
            sim.particles[2].vel_inv_mass[0] = 1e25;
            sim.particles[2].vel_inv_mass[1] = 1e25;

            sim.step(5);

            assert!(sim.nose_hoover_xi.is_finite());
            let stats = sim.stats();
            assert!(
                stats.sum_v2.is_finite()
                    && stats.sum_ke.is_finite()
                    && stats.sum_pe.is_finite()
                    && stats.sum_virial.is_finite(),
                "non-finite stats under {thermostat}: {stats:?}"
            );
            let snap = sim.snapshot();
            for i in 0..snap.len() {
                for d in 0..3 {
                    assert!(
                        snap.positions[i][d].is_finite(),
                        "{thermostat}: non-finite pos at {i}[{d}]"
                    );
                    assert!(
                        snap.velocities[i][d].is_finite(),
                        "{thermostat}: non-finite vel at {i}[{d}]"
                    );
                    assert!(
                        snap.forces[i][d].is_finite(),
                        "{thermostat}: non-finite force at {i}[{d}]"
                    );
                }
                assert!(snap.potential_energies[i].is_finite());
            }
        }
    }

    #[test]
    fn update_overrides_syncs_cached_mass_and_radius_and_preserves_state() {
        let yaml = r#"
simulation:
  count: 16
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.5
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.5, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 123);
        sim.step(5);

        let before_step = sim.step_count();
        let before_time = sim.sim_time();
        let mut before_by_orig = vec![([0.0f32; 3], [0.0f32; 3]); sim.particles.len()];
        for p in &sim.particles {
            let oid = p.meta[1] as usize;
            before_by_orig[oid] = (
                [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
                [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
            );
        }

        let mut mass_only = RuntimeOverrides::default();
        mass_only.params.insert("particles.A.mass".into(), 4.0);
        assert!(cfg.force_parameters_differ(&cfg.apply_overrides(&mass_only)));
        let mut radius_only = RuntimeOverrides::default();
        radius_only.params.insert("particles.B.radius".into(), 2.75);
        assert!(cfg.force_parameters_differ(&cfg.apply_overrides(&radius_only)));

        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert("particles.A.mass".into(), 4.0);
        overrides.params.insert("particles.B.radius".into(), 2.75);
        sim.update_overrides(&overrides);

        assert_eq!(sim.step_count(), before_step);
        assert_eq!(sim.sim_time(), before_time);

        let mut expected_ke = 0.0f64;
        for p in &sim.particles {
            let oid = p.meta[1] as usize;
            let (prev_pos, prev_vel) = before_by_orig[oid];
            assert_eq!(
                [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
                prev_pos
            );
            assert_eq!(
                [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
                prev_vel
            );
            let v2 = (prev_vel[0] as f64).powi(2)
                + (prev_vel[1] as f64).powi(2)
                + (prev_vel[2] as f64).powi(2);
            let (exp_r, exp_inv_m, exp_m) = match p.meta[0] {
                0 => (1.0f32, 0.25f32, 4.0f64),
                1 => (2.75f32, 0.5f32, 2.0f64),
                other => panic!("unexpected species id {other}"),
            };
            assert!((p.pos_radius[3] - exp_r).abs() < 1e-6);
            assert!((p.vel_inv_mass[3] - exp_inv_m).abs() < 1e-6);
            expected_ke += 0.5 * exp_m * v2;
        }

        let stats = sim.stats();
        assert!(
            (stats.sum_ke as f64 - expected_ke).abs() <= 1e-4 * expected_ke.max(1.0),
            "KE mismatch after live mass override: stats={} expected={}",
            stats.sum_ke,
            expected_ke
        );

        overrides.params.insert("particles.A.mass".into(), 0.0);
        sim.update_overrides(&overrides);
        for p in &sim.particles {
            if p.meta[0] == 0 {
                assert!(p.vel_inv_mass[3].is_finite());
                assert!((p.vel_inv_mass[3] - 1e4).abs() < 1e-1);
            }
        }
    }

    #[test]
    fn cpu_gravity_after_live_mass_override_accelerates_at_g() {
        let yaml = r#"
simulation:
  count: 1
  minGridSize: 10.0
  dT: 0.01
  maxVelocity: 100.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 50, height: 50, depth: 50 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  gravity:
    global: { gy: -9.8 }
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 7);
        sim.step(2);

        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert("particles.A.mass".into(), 5.0);
        sim.update_overrides(&overrides);

        let vy_before = sim.particles[0].vel_inv_mass[1];
        let fy = sim.particles[0].force_pot[1];
        assert!(
            (fy - (-9.8 * 5.0)).abs() < 1e-4,
            "expected gravitational force -49.0, got {fy}"
        );

        let steps = 10u32;
        sim.step(steps);
        let vy_after = sim.particles[0].vel_inv_mass[1];
        let accel_y = (vy_after - vy_before) / (steps as f32 * cfg.simulation.dt);
        assert!(
            (accel_y - (-9.8)).abs() < 1e-3,
            "expected vertical acceleration -9.8 after mass override, got {accel_y}"
        );
    }
}
