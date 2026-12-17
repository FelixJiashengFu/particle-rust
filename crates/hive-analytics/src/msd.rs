use std::collections::HashMap;

use hive_core::ParticleSnapshot;
use serde::{Deserialize, Serialize};

const DEFAULT_MSD_CAPACITY: usize = 4096;
const MAX_MSD_SPECIES: usize = 256;

/// Single mean-squared displacement sample and Einstein self-diffusion coefficient `D`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsdPoint {
    pub time: f64,
    pub msd: f32,
    pub diffusion_coeff: f32,
    #[serde(default)]
    pub per_species_msd: Vec<f32>,
    #[serde(default)]
    pub per_species_diffusion: Vec<f32>,
}

/// Tracks unwrapped particle displacements keyed by persistent `orig_id` across spatial-hash sorts.
#[derive(Debug, Clone)]
pub struct MsdTracker {
    t0: f64,
    is_3d: bool,
    initialized: bool,
    initial_coords: HashMap<u32, [f32; 3]>,
    history: Vec<MsdPoint>,
    capacity: usize,
}

impl Default for MsdTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MsdTracker {
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MSD_CAPACITY)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            t0: 0.0,
            is_3d: false,
            initialized: false,
            initial_coords: HashMap::new(),
            history: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// Stores the reference unwrapped coordinates from `snapshot` and clears recorded history.
    pub fn reset(&mut self, snapshot: &ParticleSnapshot) {
        self.t0 = snapshot.sim_time;
        self.is_3d = snapshot.is_3d;
        self.initialized = true;
        self.history.clear();
        self.initial_coords.clear();
        self.initial_coords.reserve(snapshot.len());

        let coords = snapshot_unwrapped_or_pos(snapshot);
        for (idx, &pos) in coords.iter().enumerate() {
            let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
            self.initial_coords.insert(oid, pos);
        }
    }

    /// Clears both the reference coordinates and recorded MSD history.
    pub fn clear(&mut self) {
        self.initialized = false;
        self.t0 = 0.0;
        self.initial_coords.clear();
        self.history.clear();
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Computes MSD relative to the stored reference frame and appends an [`MsdPoint`] to history.
    pub fn sample(&mut self, snapshot: &ParticleSnapshot) -> MsdPoint {
        let max_type = snapshot
            .types
            .iter()
            .copied()
            .max()
            .map_or(0, |t| (t as usize).saturating_add(1));
        let num_species = snapshot
            .species_names
            .len()
            .max(max_type)
            .min(MAX_MSD_SPECIES);

        if !self.initialized {
            self.reset(snapshot);
            let pt = MsdPoint {
                time: snapshot.sim_time,
                msd: 0.0,
                diffusion_coeff: 0.0,
                per_species_msd: vec![0.0; num_species],
                per_species_diffusion: vec![0.0; num_species],
            };
            self.push_point(pt.clone());
            return pt;
        }

        if let Some(last) = self.history.last() {
            if snapshot.sim_time <= last.time {
                return last.clone();
            }
        }

        let coords = snapshot_unwrapped_or_pos(snapshot);
        let mut sum_dr2 = 0.0f64;
        let mut matched = 0usize;
        let mut sp_dr2_sum = vec![0.0f64; num_species];
        let mut sp_matched = vec![0usize; num_species];

        for (idx, &pos) in coords.iter().enumerate() {
            let oid = snapshot.orig_ids.get(idx).copied().unwrap_or(idx as u32);
            if let Some(&p0) = self.initial_coords.get(&oid) {
                let dx = (pos[0] - p0[0]) as f64;
                let dy = (pos[1] - p0[1]) as f64;
                let dz = if self.is_3d && snapshot.is_3d {
                    (pos[2] - p0[2]) as f64
                } else {
                    0.0
                };
                let dr2 = dx * dx + dy * dy + dz * dz;
                if dr2.is_finite() {
                    sum_dr2 += dr2;
                    matched += 1;
                    let type_id = snapshot.types.get(idx).copied().unwrap_or(0) as usize;
                    if type_id < num_species {
                        sp_dr2_sum[type_id] += dr2;
                        sp_matched[type_id] += 1;
                    }
                }
            }
        }

        let msd = if matched > 0 {
            sum_dr2 / matched as f64
        } else {
            0.0
        };
        let dim = if snapshot.is_3d { 3.0 } else { 2.0 };
        let dt_elapsed = snapshot.sim_time - self.t0;
        let diffusion_coeff = if dt_elapsed > 1e-12 {
            (msd / (2.0 * dim * dt_elapsed)) as f32
        } else {
            0.0
        };

        let mut per_species_msd = Vec::with_capacity(num_species);
        let mut per_species_diffusion = Vec::with_capacity(num_species);
        for s in 0..num_species {
            let sp_msd = if sp_matched[s] > 0 {
                sp_dr2_sum[s] / sp_matched[s] as f64
            } else {
                0.0
            };
            let sp_diff = if dt_elapsed > 1e-12 && sp_matched[s] > 0 {
                (sp_msd / (2.0 * dim * dt_elapsed)) as f32
            } else {
                0.0
            };
            per_species_msd.push(sp_msd as f32);
            per_species_diffusion.push(sp_diff);
        }

        let pt = MsdPoint {
            time: snapshot.sim_time,
            msd: msd as f32,
            diffusion_coeff,
            per_species_msd,
            per_species_diffusion,
        };
        self.push_point(pt.clone());
        pt
    }

    pub fn origin_time(&self) -> f64 {
        self.t0
    }

    pub fn history(&self) -> &[MsdPoint] {
        &self.history
    }

    pub fn latest(&self) -> Option<&MsdPoint> {
        self.history.last()
    }

    /// Appends a precomputed [`MsdPoint`] (for example from a background analytics worker)
    /// while respecting the tracker's history capacity, origin time, and monotonic timestamps.
    pub fn push_sample(&mut self, pt: MsdPoint) {
        if !pt.time.is_finite() || (self.initialized && pt.time < self.t0) {
            return;
        }
        if let Some(last) = self.history.last() {
            if pt.time <= last.time {
                return;
            }
        }
        self.push_point(pt);
    }

    fn push_point(&mut self, pt: MsdPoint) {
        self.history.push(pt);
        if self.history.len() > self.capacity {
            let excess = self.history.len() - self.capacity;
            self.history.drain(0..excess);
        }
    }
}

#[inline]
fn snapshot_unwrapped_or_pos(snapshot: &ParticleSnapshot) -> &[[f32; 3]] {
    if snapshot.unwrapped_positions.len() == snapshot.positions.len() {
        &snapshot.unwrapped_positions
    } else {
        &snapshot.positions
    }
}
