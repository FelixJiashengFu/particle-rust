mod cutoff;
mod psi2d;
mod steinhardt3d;
#[cfg(test)]
mod tests;

use std::collections::HashSet;

use hive_core::ParticleSnapshot;
use serde::{Deserialize, Serialize};

use crate::spatial::{bounded_orig_id_len, is_finite_pos};

pub use cutoff::{OrderCutoffCache, ORDER_CUTOFF_REFRESH_EVERY};

/// Default minimum neighbor count required for a particle to contribute to order metrics.
pub const DEFAULT_MIN_NEIGHBORS: usize = 3;

/// Options controlling order-parameter calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrderOptions {
    /// Explicit neighbor cutoff radius; when `None`, estimated automatically from `1.30 * median_d_min`.
    pub cutoff: Option<f32>,
    /// Optional list of species indices to include; `None` includes all particles.
    pub species_filter: Option<Vec<u32>>,
    /// Minimum number of neighbors required for a particle to contribute to local and global order.
    pub min_neighbors: usize,
}

impl Default for OrderOptions {
    fn default() -> Self {
        Self {
            cutoff: None,
            species_filter: None,
            min_neighbors: DEFAULT_MIN_NEIGHBORS,
        }
    }
}

/// Which order metric to remap by `orig_id` for GPU coloring/upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderKind {
    Psi4,
    Psi6,
    Q4,
    Q6,
    /// Automatically selects `Psi6` in 2D and `Q6` in 3D.
    Primary,
}

/// 2D bond-orientational (`psi_4`, `psi_6`) and 3D Steinhardt (`q_4`, `q_6`) order parameters.
///
/// All `per_particle_*` vectors are indexed in **snapshot order** (`0..snapshot.len()`), matching
/// `snapshot.positions`, `snapshot.types`, and `snapshot.orig_ids`. Use [`OrderMetrics::by_orig_id`]
/// or [`OrderMetrics::primary_by_orig_id`] to remap into persistent `orig_id` order for GPU upload.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrderMetrics {
    pub psi4_global: f32,
    pub psi6_global: f32,
    pub q4_global: f32,
    pub q6_global: f32,
    /// Mean of per-particle `|psi_4|` over all active particles (2D).
    #[serde(default)]
    pub psi4_local_mean: f32,
    /// Mean of per-particle `|psi_6|` over all active particles (2D).
    #[serde(default)]
    pub psi6_local_mean: f32,
    /// Mean of per-particle Steinhardt `q_4` over all active particles (3D).
    #[serde(default)]
    pub q4_local_mean: f32,
    /// Mean of per-particle Steinhardt `q_6` over all active particles (3D).
    #[serde(default)]
    pub q6_local_mean: f32,
    /// Neighbor cutoff radius actually used for this computation.
    #[serde(default)]
    pub cutoff_used: f32,
    /// Fraction of active particles meeting `min_neighbors`.
    #[serde(default)]
    pub qualified_fraction: f32,
    /// Mean neighbor count within `cutoff_used` across all active particles.
    #[serde(default)]
    pub mean_neighbors: f32,
    /// Per-particle `|psi_4|` in snapshot index order.
    pub per_particle_psi4: Vec<f32>,
    /// Per-particle `|psi_6|` in snapshot index order.
    pub per_particle_psi6: Vec<f32>,
    /// Per-particle Steinhardt `q_4` in snapshot index order.
    pub per_particle_q4: Vec<f32>,
    /// Per-particle Steinhardt `q_6` in snapshot index order.
    pub per_particle_q6: Vec<f32>,
}

impl OrderMetrics {
    /// Remaps any snapshot-ordered `values` slice into persistent `orig_id`-indexed order.
    pub fn values_by_orig_id(snapshot: &ParticleSnapshot, values: &[f32]) -> Vec<f32> {
        Self::remap(&snapshot.orig_ids, values, bounded_orig_id_len(snapshot))
    }

    /// Build a bounded lookup for detached trajectory IDs, matching GPU upload limits.
    pub fn values_by_ids(ids: &[u32], values: &[f32]) -> Vec<f32> {
        Self::remap(ids, values, crate::spatial::bounded_id_len(ids, ids.len()))
    }

    fn remap(ids: &[u32], values: &[f32], len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        for (idx, &val) in values.iter().enumerate() {
            let oid = ids.get(idx).copied().unwrap_or(idx as u32) as usize;
            if oid < out.len() {
                out[oid] = val;
            }
        }
        out
    }

    pub fn psi4_by_orig_id(&self, snapshot: &ParticleSnapshot) -> Vec<f32> {
        Self::values_by_orig_id(snapshot, &self.per_particle_psi4)
    }

    pub fn psi6_by_orig_id(&self, snapshot: &ParticleSnapshot) -> Vec<f32> {
        Self::values_by_orig_id(snapshot, &self.per_particle_psi6)
    }

    pub fn q4_by_orig_id(&self, snapshot: &ParticleSnapshot) -> Vec<f32> {
        Self::values_by_orig_id(snapshot, &self.per_particle_q4)
    }

    pub fn q6_by_orig_id(&self, snapshot: &ParticleSnapshot) -> Vec<f32> {
        Self::values_by_orig_id(snapshot, &self.per_particle_q6)
    }

    /// Returns `psi6` in 2D or `q6` in 3D, indexed by persistent `orig_id`.
    pub fn primary_by_orig_id(&self, snapshot: &ParticleSnapshot) -> Vec<f32> {
        if snapshot.is_3d {
            self.q6_by_orig_id(snapshot)
        } else {
            self.psi6_by_orig_id(snapshot)
        }
    }

    pub fn by_orig_id(&self, snapshot: &ParticleSnapshot, kind: OrderKind) -> Vec<f32> {
        match kind {
            OrderKind::Psi4 => self.psi4_by_orig_id(snapshot),
            OrderKind::Psi6 => self.psi6_by_orig_id(snapshot),
            OrderKind::Q4 => self.q4_by_orig_id(snapshot),
            OrderKind::Q6 => self.q6_by_orig_id(snapshot),
            OrderKind::Primary => self.primary_by_orig_id(snapshot),
        }
    }
}

/// Computes 2D (`psi_4`, `psi_6`) or 3D Steinhardt (`q_4`, `q_6`) order metrics (MIC-aware).
pub fn compute_order_metrics(snapshot: &ParticleSnapshot, cutoff: Option<f32>) -> OrderMetrics {
    compute_order_metrics_with_options(
        snapshot,
        &OrderOptions {
            cutoff,
            ..Default::default()
        },
    )
}

/// Computes only the primary global order scalar (`q6_global` in 3D, `psi6_global` in 2D)
/// without allocating per-particle buffers or evaluating `l = 4` harmonics.
pub fn compute_primary_global_order(snapshot: &ParticleSnapshot, cutoff: Option<f32>) -> f32 {
    compute_primary_global_order_with_cutoff(snapshot, cutoff).0
}

/// Returns the measured order and the neighbor cutoff used. A time series can
/// reuse the estimate between refreshes without computing a separate RDF.
pub fn compute_primary_global_order_with_cutoff(
    snapshot: &ParticleSnapshot,
    cutoff: Option<f32>,
) -> (f32, Option<f32>) {
    let n = snapshot.len();
    if n < 2 {
        return (0.0, None);
    }

    let active_indices: Vec<usize> = (0..n)
        .filter(|&i| is_finite_pos(snapshot.positions[i], snapshot.is_3d))
        .collect();
    if active_indices.len() < 2 {
        return (0.0, None);
    }

    let Some((cutoff, grid)) = cutoff::resolve_cutoff_and_grid(snapshot, &active_indices, cutoff)
    else {
        return (0.0, None);
    };

    let min_neighbors = DEFAULT_MIN_NEIGHBORS.max(1);
    let cutoff_sq = (cutoff as f64) * (cutoff as f64);

    let primary = if snapshot.is_3d {
        steinhardt3d::compute_primary_3d_order(
            snapshot,
            &grid,
            &active_indices,
            cutoff_sq,
            min_neighbors,
        )
    } else {
        psi2d::compute_primary_2d_order(snapshot, &grid, &active_indices, cutoff_sq, min_neighbors)
    };
    (primary, Some(cutoff))
}

/// Computes order metrics with optional species filtering and explicit or automatic cutoff.
pub fn compute_order_metrics_with_options(
    snapshot: &ParticleSnapshot,
    options: &OrderOptions,
) -> OrderMetrics {
    let n = snapshot.len();
    let empty_metrics = || OrderMetrics {
        per_particle_psi4: vec![0.0f32; n],
        per_particle_psi6: vec![0.0f32; n],
        per_particle_q4: vec![0.0f32; n],
        per_particle_q6: vec![0.0f32; n],
        ..Default::default()
    };

    if n < 2 {
        return empty_metrics();
    }

    let filter_set: Option<HashSet<u32>> = options
        .species_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());
    let active_indices: Vec<usize> = (0..n)
        .filter(|&i| {
            is_finite_pos(snapshot.positions[i], snapshot.is_3d)
                && filter_set
                    .as_ref()
                    .is_none_or(|set| snapshot.types.get(i).is_some_and(|t| set.contains(t)))
        })
        .collect();

    if active_indices.len() < 2 {
        return empty_metrics();
    }

    let Some((cutoff, grid)) =
        cutoff::resolve_cutoff_and_grid(snapshot, &active_indices, options.cutoff)
    else {
        return empty_metrics();
    };

    let min_neighbors = options.min_neighbors.max(1);
    let cutoff_sq = (cutoff as f64) * (cutoff as f64);

    if snapshot.is_3d {
        steinhardt3d::compute_3d_order_metrics(
            snapshot,
            &grid,
            &active_indices,
            cutoff,
            cutoff_sq,
            min_neighbors,
        )
    } else {
        psi2d::compute_2d_order_metrics(
            snapshot,
            &grid,
            &active_indices,
            cutoff,
            cutoff_sq,
            min_neighbors,
        )
    }
}
