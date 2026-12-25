use hive_core::ParticleSnapshot;
use rayon::prelude::*;

use crate::spatial::{effective_box_volume, SpatialGrid};

use super::compute_primary_global_order_with_cutoff;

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

    /// The cutoff in use and the number of samples taken, which decides about the next refresh.
    pub fn state(&self) -> (Option<f32>, usize) {
        (self.cutoff, self.samples_taken)
    }

    /// A cache that continues where the one with this [`Self::state`] stopped.
    pub fn restored((cutoff, samples_taken): (Option<f32>, usize)) -> Self {
        Self {
            cutoff,
            samples_taken,
            cutoff_refreshes: 0,
        }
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

pub(super) fn resolve_cutoff_and_grid(
    snapshot: &ParticleSnapshot,
    active_indices: &[usize],
    explicit_cutoff: Option<f32>,
) -> Option<(f32, SpatialGrid)> {
    let (cutoff, estimated_grid) = match explicit_cutoff {
        Some(c) if c > 0.0 && c.is_finite() => (c, None),
        _ => estimate_first_shell_cutoff(snapshot, active_indices),
    };
    if cutoff <= 0.0 || !cutoff.is_finite() {
        return None;
    }
    let grid = match estimated_grid {
        Some((grid, r_search)) if cutoff <= r_search && r_search <= cutoff * 2.5 => grid,
        _ => SpatialGrid::build(snapshot, Some(active_indices), cutoff),
    };
    Some((cutoff, grid))
}

pub(super) fn estimate_first_shell_cutoff(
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
