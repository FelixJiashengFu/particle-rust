use std::collections::HashSet;

use hive_core::ParticleSnapshot;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::spatial::{bounded_orig_id_len, effective_box_volume, is_finite_pos, SpatialGrid};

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

/// Number of order samples between automatic first-shell cutoff refreshes.
pub const ORDER_CUTOFF_REFRESH_EVERY: usize = 8;

/// Caches the estimated first-shell cutoff across order samples and refreshes it periodically.
#[derive(Debug, Clone, Default)]
pub struct OrderCutoffCache {
    cutoff: Option<f32>,
    samples_taken: usize,
    cutoff_refreshes: usize,
}

impl OrderCutoffCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of times the neighbor cutoff was freshly estimated.
    pub fn cutoff_refreshes(&self) -> usize {
        self.cutoff_refreshes
    }

    /// Appends the primary order parameter at the snapshot's time, skipping oversized systems.
    pub fn record_sample(
        &mut self,
        history: &mut Vec<[f64; 2]>,
        snap: &ParticleSnapshot,
        max_heavy: usize,
    ) {
        if snap.len() > max_heavy {
            return;
        }
        if self
            .samples_taken
            .is_multiple_of(ORDER_CUTOFF_REFRESH_EVERY)
        {
            self.cutoff = None;
        }
        if self.cutoff.is_none() {
            self.cutoff_refreshes += 1;
        }
        let (primary, cutoff) = compute_primary_global_order_with_cutoff(snap, self.cutoff);
        self.cutoff = cutoff;
        self.samples_taken += 1;
        let primary = primary as f64;
        if primary.is_finite() && history.last().is_none_or(|p| snap.sim_time > p[0] + 1e-12) {
            history.push([snap.sim_time, primary]);
        }
    }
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

    let (cutoff, estimated_grid) = match cutoff {
        Some(c) if c > 0.0 && c.is_finite() => (c, None),
        _ => estimate_first_shell_cutoff(snapshot, &active_indices),
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return (0.0, None);
    }

    let min_neighbors = DEFAULT_MIN_NEIGHBORS.max(1);
    let grid = match estimated_grid {
        Some((grid, r_search)) if cutoff <= r_search && r_search <= cutoff * 2.5 => grid,
        _ => SpatialGrid::build(snapshot, Some(&active_indices), cutoff),
    };
    let cutoff_sq = (cutoff as f64) * (cutoff as f64);
    let denom = active_indices.len() as f64;

    let primary = if snapshot.is_3d {
        let (global_c6, global_s6) = active_indices
            .par_iter()
            .fold(
                || ([0.0f64; 7], [0.0f64; 7]),
                |(mut acc_c6, mut acc_s6), &i| {
                    if let Some((c6, s6)) =
                        local_steinhardt_q6(snapshot, &grid, i, cutoff_sq, min_neighbors)
                    {
                        for m in 0..7 {
                            acc_c6[m] += c6[m];
                            acc_s6[m] += s6[m];
                        }
                    }
                    (acc_c6, acc_s6)
                },
            )
            .reduce(
                || ([0.0f64; 7], [0.0f64; 7]),
                |(mut c_a, mut s_a), (c_b, s_b)| {
                    for m in 0..7 {
                        c_a[m] += c_b[m];
                        s_a[m] += s_b[m];
                    }
                    (c_a, s_a)
                },
            );

        let inv_denom2 = 1.0 / (denom * denom);
        steinhardt_norm(&STEINHARDT_WEIGHTS_L6, &global_c6, &global_s6, inv_denom2) as f32
    } else {
        let (sum_re6, sum_im6) = active_indices
            .par_iter()
            .fold(
                || (0.0f64, 0.0f64),
                |(acc_re6, acc_im6), &i| {
                    if let Some((re6, im6)) =
                        local_psi6(snapshot, &grid, i, cutoff_sq, min_neighbors)
                    {
                        (acc_re6 + re6, acc_im6 + im6)
                    } else {
                        (acc_re6, acc_im6)
                    }
                },
            )
            .reduce(|| (0.0f64, 0.0f64), |(ra, ia), (rb, ib)| (ra + rb, ia + ib));

        (sum_re6.hypot(sum_im6) / denom) as f32
    };
    (primary, Some(cutoff))
}

/// Computes order metrics with optional species filtering and explicit or automatic cutoff.
pub fn compute_order_metrics_with_options(
    snapshot: &ParticleSnapshot,
    options: &OrderOptions,
) -> OrderMetrics {
    let n = snapshot.len();
    let mut per_psi4 = vec![0.0f32; n];
    let mut per_psi6 = vec![0.0f32; n];
    let mut per_q4 = vec![0.0f32; n];
    let mut per_q6 = vec![0.0f32; n];

    let empty_metrics = |per_psi4, per_psi6, per_q4, per_q6| OrderMetrics {
        per_particle_psi4: per_psi4,
        per_particle_psi6: per_psi6,
        per_particle_q4: per_q4,
        per_particle_q6: per_q6,
        ..Default::default()
    };

    if n < 2 {
        return empty_metrics(per_psi4, per_psi6, per_q4, per_q6);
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
        return empty_metrics(per_psi4, per_psi6, per_q4, per_q6);
    }

    let (cutoff, estimated_grid) = match options.cutoff {
        Some(c) if c > 0.0 && c.is_finite() => (c, None),
        _ => estimate_first_shell_cutoff(snapshot, &active_indices),
    };

    if cutoff <= 0.0 || !cutoff.is_finite() {
        return empty_metrics(per_psi4, per_psi6, per_q4, per_q6);
    }

    let min_neighbors = options.min_neighbors.max(1);
    let grid = match estimated_grid {
        Some((grid, r_search)) if cutoff <= r_search && r_search <= cutoff * 2.5 => grid,
        _ => SpatialGrid::build(snapshot, Some(&active_indices), cutoff),
    };
    let cutoff_sq = (cutoff as f64) * (cutoff as f64);
    let denom = active_indices.len() as f64;

    if snapshot.is_3d {
        let local_vals: Vec<(usize, LocalSteinhardt)> = active_indices
            .par_iter()
            .map(|&i| {
                let local = local_steinhardt_q4_q6(snapshot, &grid, i, cutoff_sq, min_neighbors);
                (i, local)
            })
            .collect();

        let mut global_c4 = [0.0f64; 5];
        let mut global_s4 = [0.0f64; 5];
        let mut global_c6 = [0.0f64; 7];
        let mut global_s6 = [0.0f64; 7];
        let mut sum_q4_local = 0.0f64;
        let mut sum_q6_local = 0.0f64;
        let mut qualified_count = 0usize;
        let mut total_neighbors = 0usize;

        for (i, local) in local_vals {
            per_q4[i] = local.q4;
            per_q6[i] = local.q6;
            sum_q4_local += local.q4 as f64;
            sum_q6_local += local.q6 as f64;
            total_neighbors += local.nb;
            if local.qualified {
                qualified_count += 1;
                for m in 0..5 {
                    global_c4[m] += local.c4[m];
                    global_s4[m] += local.s4[m];
                }
                for m in 0..7 {
                    global_c6[m] += local.c6[m];
                    global_s6[m] += local.s6[m];
                }
            }
        }

        let inv_denom2 = 1.0 / (denom * denom);
        let q4_global =
            steinhardt_norm(&STEINHARDT_WEIGHTS_L4, &global_c4, &global_s4, inv_denom2) as f32;
        let q6_global =
            steinhardt_norm(&STEINHARDT_WEIGHTS_L6, &global_c6, &global_s6, inv_denom2) as f32;

        OrderMetrics {
            psi4_global: 0.0,
            psi6_global: 0.0,
            q4_global,
            q6_global,
            psi4_local_mean: 0.0,
            psi6_local_mean: 0.0,
            q4_local_mean: (sum_q4_local / denom) as f32,
            q6_local_mean: (sum_q6_local / denom) as f32,
            cutoff_used: cutoff,
            qualified_fraction: (qualified_count as f64 / denom) as f32,
            mean_neighbors: (total_neighbors as f64 / denom) as f32,
            per_particle_psi4: per_psi4,
            per_particle_psi6: per_psi6,
            per_particle_q4: per_q4,
            per_particle_q6: per_q6,
        }
    } else {
        let local_vals: Vec<(usize, LocalPsi)> = active_indices
            .par_iter()
            .map(|&i| {
                let local = local_psi4_psi6(snapshot, &grid, i, cutoff_sq, min_neighbors);
                (i, local)
            })
            .collect();

        let mut sum_re4 = 0.0f64;
        let mut sum_im4 = 0.0f64;
        let mut sum_re6 = 0.0f64;
        let mut sum_im6 = 0.0f64;
        let mut sum_p4_local = 0.0f64;
        let mut sum_p6_local = 0.0f64;
        let mut qualified_count = 0usize;
        let mut total_neighbors = 0usize;

        for (i, local) in local_vals {
            per_psi4[i] = local.psi4_mag;
            per_psi6[i] = local.psi6_mag;
            sum_p4_local += local.psi4_mag as f64;
            sum_p6_local += local.psi6_mag as f64;
            total_neighbors += local.nb;
            if local.qualified {
                qualified_count += 1;
                sum_re4 += local.re4;
                sum_im4 += local.im4;
                sum_re6 += local.re6;
                sum_im6 += local.im6;
            }
        }

        OrderMetrics {
            psi4_global: (sum_re4.hypot(sum_im4) / denom) as f32,
            psi6_global: (sum_re6.hypot(sum_im6) / denom) as f32,
            q4_global: 0.0,
            q6_global: 0.0,
            psi4_local_mean: (sum_p4_local / denom) as f32,
            psi6_local_mean: (sum_p6_local / denom) as f32,
            q4_local_mean: 0.0,
            q6_local_mean: 0.0,
            cutoff_used: cutoff,
            qualified_fraction: (qualified_count as f64 / denom) as f32,
            mean_neighbors: (total_neighbors as f64 / denom) as f32,
            per_particle_psi4: per_psi4,
            per_particle_psi6: per_psi6,
            per_particle_q4: per_q4,
            per_particle_q6: per_q6,
        }
    }
}

fn estimate_first_shell_cutoff(
    snapshot: &ParticleSnapshot,
    active: &[usize],
) -> (f32, Option<(SpatialGrid, f32)>) {
    let m = active.len();
    if m < 2 {
        return (0.0, None);
    }

    let (mut d_mins, built_grid): (Vec<f32>, Option<(SpatialGrid, f32)>) = if m <= 256 {
        let mins = active
            .iter()
            .filter_map(|&i| {
                let pos_i = snapshot.positions[i];
                let mut best = f64::INFINITY;
                for &j in active {
                    if j == i {
                        continue;
                    }
                    let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
                    let d2 = (d[0] as f64) * (d[0] as f64)
                        + (d[1] as f64) * (d[1] as f64)
                        + if snapshot.is_3d {
                            (d[2] as f64) * (d[2] as f64)
                        } else {
                            0.0
                        };
                    if d2 > 1e-12 && d2 < best {
                        best = d2;
                    }
                }
                best.is_finite().then(|| best.sqrt() as f32)
            })
            .collect();
        (mins, None)
    } else {
        let vol = effective_box_volume(snapshot, 1000.0);
        let dim = if snapshot.is_3d { 3.0 } else { 2.0 };
        let mean_spacing = (vol / m as f32).powf(1.0 / dim);
        let r_search = (mean_spacing * 2.5).max(1.0);
        let grid = SpatialGrid::build(snapshot, Some(active), r_search);

        let sample_cap = m.min(1024);
        let sampled: Vec<usize> = (0..sample_cap)
            .map(|k| active[(k * m) / sample_cap])
            .collect();
        let mins = sampled
            .par_iter()
            .filter_map(|&i| {
                let pos_i = snapshot.positions[i];
                let mut best = f64::INFINITY;
                grid.for_each_candidate(pos_i, |j| {
                    if j == i {
                        return;
                    }
                    let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
                    let d2 = (d[0] as f64) * (d[0] as f64)
                        + (d[1] as f64) * (d[1] as f64)
                        + if snapshot.is_3d {
                            (d[2] as f64) * (d[2] as f64)
                        } else {
                            0.0
                        };
                    if d2 > 1e-12 && d2 < best {
                        best = d2;
                    }
                });
                best.is_finite().then(|| best.sqrt() as f32)
            })
            .collect();
        (mins, Some((grid, r_search)))
    };

    if d_mins.is_empty() {
        return (0.0, None);
    }
    d_mins.sort_by(|a, b| a.total_cmp(b));
    let median = d_mins[d_mins.len() / 2];
    (1.30 * median, built_grid)
}

#[derive(Default)]
struct LocalPsi {
    re4: f64,
    im4: f64,
    re6: f64,
    im6: f64,
    psi4_mag: f32,
    psi6_mag: f32,
    nb: usize,
    qualified: bool,
}

fn local_psi4_psi6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> LocalPsi {
    let pos_i = snapshot.positions[i];
    let mut re4 = 0.0f64;
    let mut im4 = 0.0f64;
    let mut re6 = 0.0f64;
    let mut im6 = 0.0f64;
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let d2 = dx * dx + dy * dy;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        // Unit vector u = cos(theta) + i * sin(theta); compute u^4 and u^6 directly without trig.
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let u2x = ux * ux - uy * uy;
        let u2y = 2.0 * ux * uy;
        let u4x = u2x * u2x - u2y * u2y;
        let u4y = 2.0 * u2x * u2y;
        let u6x = u4x * u2x - u4y * u2y;
        let u6y = u4x * u2y + u4y * u2x;

        re4 += u4x;
        im4 += u4y;
        re6 += u6x;
        im6 += u6y;
        nb += 1;
    });

    if nb < min_neighbors {
        return LocalPsi {
            nb,
            ..Default::default()
        };
    }
    let inv_nb = 1.0 / nb as f64;
    let re4_n = re4 * inv_nb;
    let im4_n = im4 * inv_nb;
    let re6_n = re6 * inv_nb;
    let im6_n = im6 * inv_nb;
    LocalPsi {
        re4: re4_n,
        im4: im4_n,
        re6: re6_n,
        im6: im6_n,
        psi4_mag: re4_n.hypot(im4_n) as f32,
        psi6_mag: re6_n.hypot(im6_n) as f32,
        nb,
        qualified: true,
    }
}

/// Evaluates only the local 2D `psi_6` complex components `(re6, im6)` for a qualified particle.
fn local_psi6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> Option<(f64, f64)> {
    let pos_i = snapshot.positions[i];
    let mut re6 = 0.0f64;
    let mut im6 = 0.0f64;
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let d2 = dx * dx + dy * dy;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let u2x = ux * ux - uy * uy;
        let u2y = 2.0 * ux * uy;
        let u4x = u2x * u2x - u2y * u2y;
        let u4y = 2.0 * u2x * u2y;
        let u6x = u4x * u2x - u4y * u2y;
        let u6y = u4x * u2y + u4y * u2x;

        re6 += u6x;
        im6 += u6y;
        nb += 1;
    });

    if nb < min_neighbors {
        return None;
    }
    let inv_nb = 1.0 / nb as f64;
    Some((re6 * inv_nb, im6 * inv_nb))
}

#[derive(Default)]
struct LocalSteinhardt {
    c4: [f64; 5],
    s4: [f64; 5],
    c6: [f64; 7],
    s6: [f64; 7],
    q4: f32,
    q6: f32,
    nb: usize,
    qualified: bool,
}

/// Evaluates local 3D Steinhardt `q_4` and `q_6` via real spherical harmonics without pole singularities.
fn local_steinhardt_q4_q6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> LocalSteinhardt {
    let pos_i = snapshot.positions[i];
    let mut sum_c4 = [0.0f64; 5];
    let mut sum_s4 = [0.0f64; 5];
    let mut sum_c6 = [0.0f64; 7];
    let mut sum_s6 = [0.0f64; 7];
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let dz = d[2] as f64;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        let x = dx * inv_r;
        let y = dy * inv_r;
        let z = (dz * inv_r).clamp(-1.0, 1.0);

        // Powers (x + i*y)^m for m = 1..=6
        let r1 = x;
        let i1 = y;
        let r2 = r1 * x - i1 * y;
        let i2 = r1 * y + i1 * x;
        let r3 = r2 * x - i2 * y;
        let i3 = r2 * y + i2 * x;
        let r4 = r3 * x - i3 * y;
        let i4 = r3 * y + i3 * x;
        let r5 = r4 * x - i4 * y;
        let i5 = r4 * y + i4 * x;
        let r6 = r5 * x - i5 * y;
        let i6 = r5 * y + i5 * x;

        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z4 * z2;

        // Closed-form unnormalized Legendre derivatives P_4^m(z) / (1 - z^2)^(m/2)
        let p4_0 = 0.125 * (35.0 * z4 - 30.0 * z2 + 3.0);
        let p4_1 = 2.5 * z * (7.0 * z2 - 3.0);
        let p4_2 = 7.5 * (7.0 * z2 - 1.0);
        let p4_3 = 105.0 * z;
        let p4_4 = 105.0;

        sum_c4[0] += p4_0;
        sum_c4[1] += p4_1 * r1;
        sum_s4[1] += p4_1 * i1;
        sum_c4[2] += p4_2 * r2;
        sum_s4[2] += p4_2 * i2;
        sum_c4[3] += p4_3 * r3;
        sum_s4[3] += p4_3 * i3;
        sum_c4[4] += p4_4 * r4;
        sum_s4[4] += p4_4 * i4;

        // Closed-form unnormalized Legendre derivatives P_6^m(z) / (1 - z^2)^(m/2)
        let p6_0 = 0.0625 * (231.0 * z6 - 315.0 * z4 + 105.0 * z2 - 5.0);
        let p6_1 = 2.625 * z * (33.0 * z4 - 30.0 * z2 + 5.0);
        let p6_2 = 13.125 * (33.0 * z4 - 18.0 * z2 + 1.0);
        let p6_3 = 157.5 * z * (11.0 * z2 - 3.0);
        let p6_4 = 472.5 * (11.0 * z2 - 1.0);
        let p6_5 = 10_395.0 * z;
        let p6_6 = 10_395.0;

        sum_c6[0] += p6_0;
        sum_c6[1] += p6_1 * r1;
        sum_s6[1] += p6_1 * i1;
        sum_c6[2] += p6_2 * r2;
        sum_s6[2] += p6_2 * i2;
        sum_c6[3] += p6_3 * r3;
        sum_s6[3] += p6_3 * i3;
        sum_c6[4] += p6_4 * r4;
        sum_s6[4] += p6_4 * i4;
        sum_c6[5] += p6_5 * r5;
        sum_s6[5] += p6_5 * i5;
        sum_c6[6] += p6_6 * r6;
        sum_s6[6] += p6_6 * i6;

        nb += 1;
    });

    if nb < min_neighbors {
        return LocalSteinhardt {
            nb,
            ..Default::default()
        };
    }
    let inv_nb = 1.0 / nb as f64;
    for m in 0..5 {
        sum_c4[m] *= inv_nb;
        sum_s4[m] *= inv_nb;
    }
    for m in 0..7 {
        sum_c6[m] *= inv_nb;
        sum_s6[m] *= inv_nb;
    }
    let q4 = steinhardt_norm(&STEINHARDT_WEIGHTS_L4, &sum_c4, &sum_s4, 1.0) as f32;
    let q6 = steinhardt_norm(&STEINHARDT_WEIGHTS_L6, &sum_c6, &sum_s6, 1.0) as f32;
    LocalSteinhardt {
        c4: sum_c4,
        s4: sum_s4,
        c6: sum_c6,
        s6: sum_s6,
        q4,
        q6,
        nb,
        qualified: true,
    }
}

/// Evaluates only the local 3D Steinhardt `l = 6` spherical harmonic sums for a qualified particle.
fn local_steinhardt_q6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> Option<([f64; 7], [f64; 7])> {
    let pos_i = snapshot.positions[i];
    let mut sum_c6 = [0.0f64; 7];
    let mut sum_s6 = [0.0f64; 7];
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let dz = d[2] as f64;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        let x = dx * inv_r;
        let y = dy * inv_r;
        let z = (dz * inv_r).clamp(-1.0, 1.0);

        // Powers (x + i*y)^m for m = 1..=6
        let r1 = x;
        let i1 = y;
        let r2 = r1 * x - i1 * y;
        let i2 = r1 * y + i1 * x;
        let r3 = r2 * x - i2 * y;
        let i3 = r2 * y + i2 * x;
        let r4 = r3 * x - i3 * y;
        let i4 = r3 * y + i3 * x;
        let r5 = r4 * x - i4 * y;
        let i5 = r4 * y + i4 * x;
        let r6 = r5 * x - i5 * y;
        let i6 = r5 * y + i5 * x;

        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z4 * z2;

        // Closed-form unnormalized Legendre derivatives P_6^m(z) / (1 - z^2)^(m/2)
        let p6_0 = 0.0625 * (231.0 * z6 - 315.0 * z4 + 105.0 * z2 - 5.0);
        let p6_1 = 2.625 * z * (33.0 * z4 - 30.0 * z2 + 5.0);
        let p6_2 = 13.125 * (33.0 * z4 - 18.0 * z2 + 1.0);
        let p6_3 = 157.5 * z * (11.0 * z2 - 3.0);
        let p6_4 = 472.5 * (11.0 * z2 - 1.0);
        let p6_5 = 10_395.0 * z;
        let p6_6 = 10_395.0;

        sum_c6[0] += p6_0;
        sum_c6[1] += p6_1 * r1;
        sum_s6[1] += p6_1 * i1;
        sum_c6[2] += p6_2 * r2;
        sum_s6[2] += p6_2 * i2;
        sum_c6[3] += p6_3 * r3;
        sum_s6[3] += p6_3 * i3;
        sum_c6[4] += p6_4 * r4;
        sum_s6[4] += p6_4 * i4;
        sum_c6[5] += p6_5 * r5;
        sum_s6[5] += p6_5 * i5;
        sum_c6[6] += p6_6 * r6;
        sum_s6[6] += p6_6 * i6;

        nb += 1;
    });

    if nb < min_neighbors {
        return None;
    }
    let inv_nb = 1.0 / nb as f64;
    for m in 0..7 {
        sum_c6[m] *= inv_nb;
        sum_s6[m] *= inv_nb;
    }
    Some((sum_c6, sum_s6))
}

const STEINHARDT_WEIGHTS_L4: [f64; 5] =
    [1.0, 2.0 / 20.0, 2.0 / 360.0, 2.0 / 5_040.0, 2.0 / 40_320.0];

const STEINHARDT_WEIGHTS_L6: [f64; 7] = [
    1.0,
    2.0 / 42.0,
    2.0 / 1_680.0,
    2.0 / 60_480.0,
    2.0 / 1_814_400.0,
    2.0 / 39_916_800.0,
    2.0 / 479_001_600.0,
];

#[inline]
fn steinhardt_norm<const N: usize>(
    weights: &[f64; N],
    sum_c: &[f64; N],
    sum_s: &[f64; N],
    inv_nb2: f64,
) -> f64 {
    let mut acc = weights[0] * sum_c[0] * sum_c[0];
    for m in 1..N {
        acc += weights[m] * (sum_c[m] * sum_c[m] + sum_s[m] * sum_s[m]);
    }
    (acc * inv_nb2).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::BoundaryMode;

    fn reference_steinhardt_q4_q6(bond_vectors: &[[f64; 3]]) -> (f64, f64) {
        let mut sum_c4 = [0.0f64; 5];
        let mut sum_s4 = [0.0f64; 5];
        let mut sum_c6 = [0.0f64; 7];
        let mut sum_s6 = [0.0f64; 7];
        let mut nb = 0usize;

        for &[dx, dy, dz] in bond_vectors {
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= 1e-12 || !d2.is_finite() {
                continue;
            }
            let inv_r = 1.0 / d2.sqrt();
            let x = dx * inv_r;
            let y = dy * inv_r;
            let z = (dz * inv_r).clamp(-1.0, 1.0);

            let mut re_m = [0.0f64; 7];
            let mut im_m = [0.0f64; 7];
            re_m[0] = 1.0;
            for m in 1..=6 {
                re_m[m] = re_m[m - 1] * x - im_m[m - 1] * y;
                im_m[m] = re_m[m - 1] * y + im_m[m - 1] * x;
            }

            let mut p_mm = 1.0f64;
            for m in 0..=6 {
                if m > 0 {
                    p_mm *= (2 * m - 1) as f64;
                }
                let p_m = p_mm;
                let p_m1 = if m < 6 {
                    (2 * m + 1) as f64 * z * p_m
                } else {
                    0.0
                };

                let mut p_prev2 = p_m;
                let mut p_prev1 = p_m1;

                if m == 4 {
                    sum_c4[4] += p_m * re_m[4];
                    sum_s4[4] += p_m * im_m[4];
                } else if m == 3 {
                    sum_c4[3] += p_m1 * re_m[3];
                    sum_s4[3] += p_m1 * im_m[3];
                }

                if m == 6 {
                    sum_c6[6] += p_m * re_m[6];
                    sum_s6[6] += p_m * im_m[6];
                } else if m == 5 {
                    sum_c6[5] += p_m1 * re_m[5];
                    sum_s6[5] += p_m1 * im_m[5];
                }

                for l in (m + 2)..=6 {
                    let p_l = ((2 * l - 1) as f64 * z * p_prev1 - (l + m - 1) as f64 * p_prev2)
                        / (l - m) as f64;
                    if l == 4 {
                        sum_c4[m] += p_l * re_m[m];
                        sum_s4[m] += p_l * im_m[m];
                    } else if l == 6 {
                        sum_c6[m] += p_l * re_m[m];
                        sum_s6[m] += p_l * im_m[m];
                    }
                    p_prev2 = p_prev1;
                    p_prev1 = p_l;
                }
            }
            nb += 1;
        }

        if nb == 0 {
            return (0.0, 0.0);
        }
        let inv_nb2 = 1.0 / ((nb as f64) * (nb as f64));
        let norm_ref = |l: usize, sc: &[f64], ss: &[f64]| {
            let mut acc = sc[0] * sc[0];
            for m in 1..=l {
                let ratio = ((l - m + 1)..=(l + m)).map(|k| k as f64).product::<f64>();
                acc += (2.0 / ratio) * (sc[m] * sc[m] + ss[m] * ss[m]);
            }
            (acc * inv_nb2).max(0.0).sqrt()
        };
        (norm_ref(4, &sum_c4, &sum_s4), norm_ref(6, &sum_c6, &sum_s6))
    }

    fn make_snap(
        positions: Vec<[f32; 3]>,
        is_3d: bool,
        boundary: BoundaryMode,
        box_size: [f32; 3],
    ) -> ParticleSnapshot {
        let n = positions.len();
        ParticleSnapshot {
            unwrapped_positions: positions.clone(),
            positions,
            velocities: vec![[0.0; 3]; n],
            forces: vec![[0.0; 3]; n],
            potential_energies: vec![0.0; n],
            types: vec![0; n],
            orig_ids: (0..n as u32).collect(),
            local_counts: vec![0.0; n],
            cluster_ids: None,
            step: 0,
            sim_time: 0.0,
            box_size,
            is_3d,
            boundary,
            species_names: vec!["A".to_string()].into(),
            species_masses: vec![1.0].into(),
            species_radii: vec![0.5].into(),
        }
    }

    #[test]
    fn closed_form_steinhardt_matches_reference_legendre_recurrence() {
        let mut seed = 0x5EED_1234_ABCD_EF01u64;
        let mut next_f64 = || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let v = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((v >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };

        for trial in 0..64 {
            let n_bonds = 1 + (trial % 16);
            let center = [50.0f32, 50.0, 50.0];
            let mut positions = vec![center];
            let mut bonds = Vec::with_capacity(n_bonds);

            for b in 0..n_bonds {
                // Include near-pole and general 3D bond vectors
                let (dx, dy, dz) = if trial == 0 && b == 0 {
                    (0.0, 0.0, 1.5)
                } else if trial == 0 && b == 1 {
                    (1e-4, -1e-4, -1.5)
                } else {
                    (next_f64() * 2.0, next_f64() * 2.0, next_f64() * 2.0)
                };
                let p = [
                    center[0] + dx as f32,
                    center[1] + dy as f32,
                    center[2] + dz as f32,
                ];
                // Use the exact f32-rounded delta that snapshot.min_image_delta will see
                bonds.push([
                    (p[0] - center[0]) as f64,
                    (p[1] - center[1]) as f64,
                    (p[2] - center[2]) as f64,
                ]);
                positions.push(p);
            }

            let snap = make_snap(
                positions,
                true,
                BoundaryMode::SoftWall,
                [100.0, 100.0, 100.0],
            );
            let grid = SpatialGrid::build(&snap, None, 10.0);
            let local = local_steinhardt_q4_q6(&snap, &grid, 0, 100.0, 1);
            let (q4_fast, q6_fast) = (local.q4, local.q6);
            let (q4_ref, q6_ref) = reference_steinhardt_q4_q6(&bonds);

            assert!(
                (q4_fast as f64 - q4_ref).abs() < 1e-6,
                "trial {trial}: q4_fast={q4_fast}, q4_ref={q4_ref}"
            );
            assert!(
                (q6_fast as f64 - q6_ref).abs() < 1e-6,
                "trial {trial}: q6_fast={q6_fast}, q6_ref={q6_ref}"
            );
        }
    }

    #[test]
    fn estimate_cutoff_returns_grid_only_when_above_threshold_and_flags_clustered_rebuild() {
        // Small snapshot (m <= 256): returns None for grid
        let small_pos: Vec<[f32; 3]> = (0..100)
            .map(|i| [(i % 10) as f32 * 2.0, (i / 10) as f32 * 2.0, 0.0])
            .collect();
        let small_snap = make_snap(small_pos, false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
        let small_active: Vec<usize> = (0..100).collect();
        let (small_cutoff, small_grid) = estimate_first_shell_cutoff(&small_snap, &small_active);
        assert!(small_cutoff > 0.0);
        assert!(small_grid.is_none());

        // Uniform snapshot (m > 256): returns Some((grid, r_search)) within reusable range
        let large_pos: Vec<[f32; 3]> = (0..400)
            .map(|i| [(i % 20) as f32 * 2.0, (i / 20) as f32 * 2.0, 0.0])
            .collect();
        let large_snap = make_snap(
            large_pos.clone(),
            false,
            BoundaryMode::Periodic,
            [40.0, 40.0, 0.0],
        );
        let large_active: Vec<usize> = (0..400).collect();
        let (large_cutoff, large_grid) = estimate_first_shell_cutoff(&large_snap, &large_active);
        let (_, r_search) = large_grid.expect("expected estimation grid for m > 256");
        assert!(large_cutoff <= r_search && r_search <= large_cutoff * 2.5);

        // Clustered snapshot (m > 256) in a huge box: r_search > cutoff * 2.5 triggers rebuild
        let clustered_snap = make_snap(
            large_pos,
            false,
            BoundaryMode::SoftWall,
            [2000.0, 2000.0, 0.0],
        );
        let (cl_cutoff, cl_grid) = estimate_first_shell_cutoff(&clustered_snap, &large_active);
        let (_, cl_r_search) = cl_grid.expect("expected estimation grid for clustered m > 256");
        assert!(cl_r_search > cl_cutoff * 2.5);
    }

    #[test]
    fn compute_primary_global_order_matches_compute_order_metrics_2d_and_3d() {
        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_jitter = || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let v = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (((v >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0) as f32 * 0.15
        };

        // 2D small (N = 100 <= 256) and large (N = 400 > 256)
        for &(side, label) in &[(10usize, "2d_small"), (20usize, "2d_large")] {
            let spacing = 2.0f32;
            let box_len = side as f32 * spacing;
            let mut positions = Vec::with_capacity(side * side);
            for iy in 0..side {
                for ix in 0..side {
                    positions.push([
                        (ix as f32 * spacing + next_jitter()).rem_euclid(box_len),
                        (iy as f32 * spacing + next_jitter()).rem_euclid(box_len),
                        0.0,
                    ]);
                }
            }
            let snap = make_snap(
                positions,
                false,
                BoundaryMode::Periodic,
                [box_len, box_len, 0.0],
            );
            for cutoff in [None, Some(2.8)] {
                let full = compute_order_metrics(&snap, cutoff);
                let fast = compute_primary_global_order(&snap, cutoff);
                assert!(
                    (fast - full.psi6_global).abs() <= 1e-6,
                    "{label} cutoff={cutoff:?}: fast={fast}, full={}",
                    full.psi6_global
                );
            }
        }

        // 3D small (N = 125 <= 256) and large (N = 343 > 256)
        for &(side, label) in &[(5usize, "3d_small"), (7usize, "3d_large")] {
            let spacing = 2.0f32;
            let box_len = side as f32 * spacing;
            let mut positions = Vec::with_capacity(side * side * side);
            for iz in 0..side {
                for iy in 0..side {
                    for ix in 0..side {
                        positions.push([
                            (ix as f32 * spacing + next_jitter()).rem_euclid(box_len),
                            (iy as f32 * spacing + next_jitter()).rem_euclid(box_len),
                            (iz as f32 * spacing + next_jitter()).rem_euclid(box_len),
                        ]);
                    }
                }
            }
            let snap = make_snap(
                positions,
                true,
                BoundaryMode::Periodic,
                [box_len, box_len, box_len],
            );
            for cutoff in [None, Some(2.8)] {
                let full = compute_order_metrics(&snap, cutoff);
                let fast = compute_primary_global_order(&snap, cutoff);
                assert!(
                    (fast - full.q6_global).abs() <= 1e-6,
                    "{label} cutoff={cutoff:?}: fast={fast}, full={}",
                    full.q6_global
                );
            }
        }

        // Degenerate N < 2
        let empty = make_snap(vec![], true, BoundaryMode::Periodic, [10.0, 10.0, 10.0]);
        assert_eq!(compute_primary_global_order(&empty, None), 0.0);
        let single = make_snap(
            vec![[1.0, 2.0, 3.0]],
            false,
            BoundaryMode::Periodic,
            [10.0, 10.0, 0.0],
        );
        assert_eq!(compute_primary_global_order(&single, None), 0.0);
    }
}
