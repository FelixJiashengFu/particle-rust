use hive_core::{ParticleSnapshot, SimulationConfig};
use serde::{Deserialize, Serialize};

use crate::spatial::effective_box_volume;

const DEFAULT_HISTORY_CAPACITY: usize = 2048;
const MAX_THERMO_SPECIES: usize = 256;

/// Thermodynamic summary computed from a particle snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoPoint {
    pub step: u64,
    pub time: f64,
    pub kinetic_energy: f32,
    pub potential_energy: f32,
    pub total_energy: f32,
    pub temperature: f32,
    pub msqv: f32,
    pub pressure: f32,
    pub per_species_msqv: Vec<f32>,
    #[serde(default)]
    pub per_species_counts: Vec<usize>,
}

/// Bounded buffer of thermodynamic time-series samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoHistory {
    points: Vec<ThermoPoint>,
    capacity: usize,
}

impl Default for ThermoHistory {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY_CAPACITY)
    }
}

impl ThermoHistory {
    /// Creates a new history buffer retaining at most `capacity` recent points.
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            points: Vec::with_capacity(cap.min(4096)),
            capacity: cap,
        }
    }

    pub fn push(&mut self, point: ThermoPoint) {
        if let Some(last) = self.points.last() {
            if point.step < last.step || point.time < last.time {
                // Step or time moved backward: a reset or a new preset.
                self.points.clear();
            } else if point.step <= last.step && point.time <= last.time {
                return;
            }
        }
        self.points.push(point);
        if self.points.len() > self.capacity {
            let excess = self.points.len() - self.capacity;
            self.points.drain(0..excess);
        }
    }

    pub fn clear(&mut self) {
        self.points.clear();
    }

    /// Removes all thermodynamic samples strictly after `max_step` (used when branching from a historical frame).
    pub fn truncate_after_step(&mut self, max_step: u64) {
        self.points.retain(|p| p.step <= max_step);
    }

    pub fn points(&self) -> &[ThermoPoint] {
        &self.points
    }

    pub fn latest(&self) -> Option<&ThermoPoint> {
        self.points.last()
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity.max(1);
        if self.points.len() > self.capacity {
            let excess = self.points.len() - self.capacity;
            self.points.drain(0..excess);
        }
    }
}

/// Computes instantaneous kinetic/potential/total energy, temperature, mean-squared velocity,
/// per-species mean-squared velocities, and virial pressure in reduced MD units (`k_B = 1`).
pub fn compute_thermo(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    virial: f32,
) -> ThermoPoint {
    let n = snapshot.len();
    let max_type = snapshot
        .types
        .iter()
        .copied()
        .max()
        .map_or(0, |t| (t as usize).saturating_add(1));
    let num_species = snapshot
        .species_names
        .len()
        .max(config.species_count())
        .max(max_type)
        .min(MAX_THERMO_SPECIES);

    let mut sp_v2_sum = vec![0.0f64; num_species];
    let mut sp_counts = vec![0usize; num_species];
    let mut sum_ke = 0.0f64;
    let mut sum_v2 = 0.0f64;
    let mut sum_pe = 0.0f64;

    for i in 0..n {
        let v = snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]);
        let v2 = if snapshot.is_3d {
            (v[0] as f64) * (v[0] as f64)
                + (v[1] as f64) * (v[1] as f64)
                + (v[2] as f64) * (v[2] as f64)
        } else {
            (v[0] as f64) * (v[0] as f64) + (v[1] as f64) * (v[1] as f64)
        };

        let type_id = snapshot.types.get(i).copied().unwrap_or(0) as usize;
        let mass = snapshot
            .species_masses
            .get(type_id)
            .copied()
            .or_else(|| config.species_def(type_id).map(|d| d.mass))
            .unwrap_or(1.0)
            .max(1e-6) as f64;

        let ke_i = 0.5 * mass * v2;
        if v2.is_finite() && ke_i.is_finite() {
            sum_v2 += v2;
            sum_ke += ke_i;
            if type_id < num_species {
                sp_v2_sum[type_id] += v2;
                sp_counts[type_id] += 1;
            }
        }
        if let Some(&pe) = snapshot.potential_energies.get(i) {
            if pe.is_finite() {
                sum_pe += pe as f64;
            }
        }
    }

    let dim = if snapshot.is_3d { 3.0f64 } else { 2.0f64 };
    let dof = dim * (n as f64);
    let temperature = if dof > 0.0 {
        (2.0 * sum_ke / dof) as f32
    } else {
        0.0
    };
    let msqv = if n > 0 {
        (sum_v2 / n as f64) as f32
    } else {
        0.0
    };

    let per_species_msqv = sp_v2_sum
        .iter()
        .zip(sp_counts.iter())
        .map(|(&s, &c)| if c > 0 { (s / c as f64) as f32 } else { 0.0 })
        .collect();

    let vol = effective_box_volume(snapshot, config.simulation.size.volume(snapshot.is_3d)) as f64;
    let vir = if virial.is_finite() {
        virial as f64
    } else {
        0.0
    };
    let pressure = if vol > 0.0 && n > 0 {
        ((2.0 * sum_ke + vir) / (dim * vol)) as f32
    } else {
        0.0
    };

    let ke = sum_ke as f32;
    let pe = sum_pe as f32;

    ThermoPoint {
        step: snapshot.step,
        time: snapshot.sim_time,
        kinetic_energy: ke,
        potential_energy: pe,
        total_energy: ke + pe,
        temperature,
        msqv,
        pressure,
        per_species_msqv,
        per_species_counts: sp_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::compute_thermo;
    use hive_core::{parse_yaml_config, CpuSimulation, RuntimeOverrides};

    #[test]
    fn compute_thermo_matches_cpu_stats_after_live_mass_override() {
        let yaml = r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 99);
        sim.step(5);

        let mut overrides = RuntimeOverrides::default();
        overrides
            .params
            .insert("particles.A.mass".into(), 2_000_000.0);
        sim.update_overrides(&overrides).expect("valid overrides");

        let snap = sim.snapshot();
        let stats = sim.stats();
        let thermo = compute_thermo(&snap, sim.config(), stats.sum_virial);
        assert!(
            (thermo.kinetic_energy - stats.sum_ke).abs() <= 1e-4 * thermo.kinetic_energy.max(1.0),
            "thermo KE {} != cpu stats KE {}",
            thermo.kinetic_energy,
            stats.sum_ke
        );
    }
}
