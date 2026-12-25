use hive_core::{GpuStatsOut, ParticleSnapshot, SimulationConfig};
use serde::{Deserialize, Serialize};

use crate::health::{FrameHealth, HealthLog};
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
    /// Box volume (area in 2D), recorded for runs at constant pressure only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume: Option<f64>,
}

impl ThermoPoint {
    /// Number density, for runs at constant pressure only. The count belongs to the sample, since
    /// particles can be added later; `particles` stands in where it was not recorded.
    pub fn density(&self, particles: usize) -> Option<f64> {
        let recorded: usize = self.per_species_counts.iter().sum();
        let count = if recorded > 0 { recorded } else { particles };
        self.volume.map(|volume| count as f64 / volume)
    }
}

/// Bounded buffer of thermodynamic time-series samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoHistory {
    points: Vec<ThermoPoint>,
    capacity: usize,
    /// Written by runs that check their frames, empty otherwise.
    #[serde(default, skip_serializing_if = "HealthLog::is_empty")]
    health: HealthLog,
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
            health: HealthLog::default(),
        }
    }

    /// Counts the particles of a full frame that are at a cap of `config` or not finite.
    pub fn record_health(&mut self, snapshot: &ParticleSnapshot, config: &SimulationConfig) {
        self.health.record(snapshot, config);
    }

    pub fn health(&self) -> &HealthLog {
        &self.health
    }

    /// Puts back what [`Self::health`] held when a run was interrupted.
    pub fn restore_health(&mut self, frames: Vec<FrameHealth>) {
        self.health = HealthLog(frames);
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
        self.push_bounded(point);
    }

    /// Appends `point` only when it advances monotonically past the latest sample.
    /// Out-of-order or duplicate samples are ignored instead of clearing history;
    /// callers must use [`Self::clear`] for explicit resets.
    pub fn push_monotonic(&mut self, point: ThermoPoint) -> bool {
        if let Some(last) = self.points.last() {
            if point.step < last.step
                || point.time < last.time
                || (point.step == last.step && point.time == last.time)
            {
                return false;
            }
        }
        self.push_bounded(point);
        true
    }

    fn push_bounded(&mut self, point: ThermoPoint) {
        self.points.push(point);
        if self.points.len() > self.capacity {
            let excess = self.points.len() - self.capacity;
            self.points.drain(0..excess);
        }
    }

    pub fn clear(&mut self) {
        self.points.clear();
        self.health.clear();
    }

    /// Removes all thermodynamic samples strictly after `max_step` (used when branching from a historical frame).
    pub fn truncate_after_step(&mut self, max_step: u64) {
        self.points.retain(|p| p.step <= max_step);
        self.health.truncate_after_step(max_step);
    }

    pub fn points(&self) -> &[ThermoPoint] {
        &self.points
    }

    pub fn latest(&self) -> Option<&ThermoPoint> {
        self.points.last()
    }

    /// Returns the sample nearest to `time`, clamping to the first or last retained sample
    /// when `time` is out of range, or `None` when empty or `time` is non-finite.
    pub fn at_time(&self, time: f64) -> Option<&ThermoPoint> {
        if !time.is_finite() || self.points.is_empty() {
            return None;
        }
        let idx = self.points.partition_point(|p| p.time < time);
        if idx == 0 {
            Some(&self.points[0])
        } else if idx >= self.points.len() {
            self.points.last()
        } else {
            let prev = &self.points[idx - 1];
            let next = &self.points[idx];
            if (time - prev.time) <= (next.time - time) {
                Some(prev)
            } else {
                Some(next)
            }
        }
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
        volume: recorded_volume(config, vol),
    }
}

fn recorded_volume(config: &SimulationConfig, volume: f64) -> Option<f64> {
    (!config.simulation.barostat.is_none()).then_some(volume)
}

/// Computes an instantaneous [`ThermoPoint`] directly from `snapshot` using kinetic-only pressure
/// (excluding any full-system interaction virial), suitable for active-selection particle subsets.
pub fn compute_thermo_kinetic_only(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
) -> ThermoPoint {
    compute_thermo(snapshot, config, 0.0)
}

/// Computes a [`ThermoPoint`] directly from the 16-byte GPU/CPU reduction summary
/// [`GpuStatsOut`] without requiring a full particle snapshot.
///
/// For single-species configurations (`config.species_count() == 1`), `per_species_msqv`
/// is populated as `vec![msqv]`, matching [`compute_thermo`]. Multi-species runs require
/// a full snapshot via [`compute_thermo`] to compute per-species `<v^2>` columns.
pub fn compute_thermo_from_stats(
    stats: GpuStatsOut,
    step: u64,
    time: f64,
    particle_count: usize,
    config: &SimulationConfig,
) -> ThermoPoint {
    let is_3d = config.simulation.three_dimensions;
    let dim = if is_3d { 3.0f64 } else { 2.0f64 };
    let n = particle_count;

    let sum_v2 = if stats.sum_v2.is_finite() {
        stats.sum_v2 as f64
    } else {
        0.0
    };
    let sum_ke = if stats.sum_ke.is_finite() {
        stats.sum_ke as f64
    } else {
        0.0
    };
    let sum_pe = if stats.sum_pe.is_finite() {
        stats.sum_pe as f64
    } else {
        0.0
    };
    let vir = if stats.sum_virial.is_finite() {
        stats.sum_virial as f64
    } else {
        0.0
    };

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

    let per_species_msqv = if config.species_count() == 1 {
        vec![msqv]
    } else {
        Vec::new()
    };

    let vol = config.simulation.size.volume(is_3d).max(1e-6) as f64;
    let pressure = if vol > 0.0 && n > 0 {
        ((2.0 * sum_ke + vir) / (dim * vol)) as f32
    } else {
        0.0
    };

    let ke = sum_ke as f32;
    let pe = sum_pe as f32;

    ThermoPoint {
        step,
        time,
        kinetic_energy: ke,
        potential_energy: pe,
        total_energy: ke + pe,
        temperature,
        msqv,
        pressure,
        per_species_counts: if config.species_count() == 1 {
            vec![n]
        } else {
            Vec::new()
        },
        per_species_msqv,
        volume: recorded_volume(config, vol),
    }
}

#[cfg(test)]
mod tests;
