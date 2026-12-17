use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet, VecDeque};

use hive_core::{ParticleSnapshot, SimulationConfig};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::spatial::{bounded_orig_id_len, is_finite_pos, SpatialGrid};

/// Default DBSCAN clustering cutoff radius derived from bond rules or grid spacing.
pub fn default_cluster_radius(cfg: &SimulationConfig) -> f32 {
    if let Some(br) = cfg.bond_rules.first() {
        return br.cutoff.max(1.0);
    }
    (cfg.simulation.min_grid_size * 0.4).clamp(2.0, 8.0)
}

/// Parameters controlling universal spatial-grid DBSCAN clustering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterOptions {
    /// Optional species ID filter; `None` clusters all species together without error.
    pub species_filter: Option<Vec<u32>>,
    pub radius: f32,
    pub min_points: usize,
}

impl Default for ClusterOptions {
    fn default() -> Self {
        Self {
            species_filter: None,
            radius: 3.0,
            min_points: 3,
        }
    }
}

/// Summary and per-particle assignments produced by DBSCAN clustering.
///
/// Cluster IDs in `assignments_by_orig_id` are `-1` for noise or unselected species, and `>= 0`
/// for clusters sorted descending by size (`0` = largest cluster).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterResult {
    pub assignments_by_orig_id: Vec<i32>,
    /// Sorted (original ID, label) rows for non-contiguous IDs. Dense GPU lookup
    /// slots cannot distinguish an absent ID from a real noise particle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_assignments: Option<Vec<(u32, i32)>>,
    pub sizes: Vec<usize>,
    pub num_clusters: usize,
    pub noise_count: usize,
    pub size_histogram: Vec<(usize, usize)>,
    pub mean_size: f32,
    pub largest_cluster: usize,
}

impl ClusterResult {
    /// Iterate over actual particles, including noise and species outside the DBSCAN filter.
    pub fn assignments(&self) -> impl ExactSizeIterator<Item = (u32, i32)> + '_ {
        let len = self
            .sparse_assignments
            .as_ref()
            .map_or(self.assignments_by_orig_id.len(), Vec::len);
        (0..len).map(|i| match &self.sparse_assignments {
            Some(rows) => rows[i],
            None => (i as u32, self.assignments_by_orig_id[i]),
        })
    }

    pub fn assignment_for_id(&self, id: u32) -> Option<i32> {
        if let Some(rows) = &self.sparse_assignments {
            let index = rows.binary_search_by_key(&id, |row| row.0).ok()?;
            Some(rows[index].1)
        } else {
            self.assignments_by_orig_id.get(id as usize).copied()
        }
    }
}

fn sparse_rows(snapshot: &ParticleSnapshot) -> Option<Vec<(u32, i32)>> {
    let n = snapshot.len();
    snapshot
        .orig_ids
        .iter()
        .any(|&id| id as usize >= n)
        .then(|| {
            (0..n)
                .map(|i| (snapshot.orig_ids.get(i).copied().unwrap_or(i as u32), -1))
                .collect()
        })
}

/// Runs MIC-aware, spatial-grid accelerated DBSCAN over `snapshot`.
pub fn dbscan_clusters(snapshot: &ParticleSnapshot, options: &ClusterOptions) -> ClusterResult {
    let n = snapshot.len();
    let assignments_by_orig_id = vec![-1i32; bounded_orig_id_len(snapshot)];

    if n == 0 || options.radius <= 0.0 || !options.radius.is_finite() {
        return finalize_cluster_result(snapshot, &[], &[], &[], assignments_by_orig_id);
    }

    let selected = select_sorted_indices(snapshot, options.species_filter.as_deref());
    let m = selected.len();
    if m == 0 {
        return finalize_cluster_result(snapshot, &[], &[], &[], assignments_by_orig_id);
    }

    let mut snap_to_sel = vec![usize::MAX; n];
    for (sel_idx, &snap_idx) in selected.iter().enumerate() {
        snap_to_sel[snap_idx] = sel_idx;
    }

    let min_pts = options.min_points.max(1);
    let radius_sq = (options.radius as f64) * (options.radius as f64);
    let cell_size = if m < 256 {
        options.radius
    } else {
        options.radius / 2.0
    };
    let grid = SpatialGrid::build(snapshot, Some(&selected), cell_size);
    let core_neighbors = build_neighbor_cache(
        snapshot,
        &grid,
        &snap_to_sel,
        &selected,
        options.radius,
        radius_sq,
        min_pts,
    );
    let neighbors_for = |sel_idx: usize| -> Cow<'_, [u32]> {
        match &core_neighbors[sel_idx] {
            Some(neighbors) => Cow::Borrowed(neighbors),
            None => Cow::Owned(
                collect_neighbors(
                    snapshot,
                    &grid,
                    &snap_to_sel,
                    selected[sel_idx],
                    options.radius,
                    radius_sq,
                    usize::MAX,
                )
                .unwrap_or_default(),
            ),
        }
    };

    let (labels, raw_sizes) = expand_clusters(snapshot, &selected, min_pts, &neighbors_for);
    finalize_cluster_result(
        snapshot,
        &selected,
        &labels,
        &raw_sizes,
        assignments_by_orig_id,
    )
}

fn select_sorted_indices(
    snapshot: &ParticleSnapshot,
    species_filter: Option<&[u32]>,
) -> Vec<usize> {
    let filter_set: Option<HashSet<u32>> = species_filter.map(|v| v.iter().copied().collect());
    let mut selected: Vec<usize> = (0..snapshot.len())
        .filter(|&i| {
            is_finite_pos(snapshot.positions[i], snapshot.is_3d)
                && filter_set
                    .as_ref()
                    .is_none_or(|set| snapshot.types.get(i).is_some_and(|t| set.contains(t)))
        })
        .collect();
    // Sort deterministically by orig_id so cluster formation order is invariant to GPU spatial sorting.
    selected.par_sort_by_key(|&i| snapshot.orig_ids.get(i).copied().unwrap_or(i as u32));
    selected
}

fn build_neighbor_cache(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    snap_to_sel: &[usize],
    selected: &[usize],
    radius: f32,
    radius_sq: f64,
    min_pts: usize,
) -> Vec<Option<Vec<u32>>> {
    // Bound cached edges independently of density and the caller's particle guard.
    // Dense neighborhoods use one temporary query during sequential expansion.
    let per_point_limit = cached_neighbor_limit(selected.len());
    (0..selected.len())
        .into_par_iter()
        .map(|sel_idx| {
            collect_neighbors(
                snapshot,
                grid,
                snap_to_sel,
                selected[sel_idx],
                radius,
                radius_sq,
                per_point_limit,
            )
            .map(|neighbors| {
                if neighbors.len() < min_pts {
                    Vec::new()
                } else {
                    neighbors
                }
            })
        })
        .collect()
}

fn expand_clusters<'a>(
    snapshot: &ParticleSnapshot,
    selected: &[usize],
    min_pts: usize,
    neighbors_for: &impl Fn(usize) -> Cow<'a, [u32]>,
) -> (Vec<i32>, Vec<(usize, u32)>) {
    const UNVISITED: i32 = -2;
    const NOISE: i32 = -1;
    let m = selected.len();
    let mut labels = vec![UNVISITED; m];
    let mut queued = vec![false; m];
    let mut queue = VecDeque::new();
    let mut raw_sizes: Vec<(usize, u32)> = Vec::new(); // (size, min_orig_id)

    for start in 0..m {
        if labels[start] != UNVISITED {
            continue;
        }
        let neighbors = neighbors_for(start);
        if neighbors.len() < min_pts {
            labels[start] = NOISE;
            continue;
        }

        let cid = raw_sizes.len() as i32;
        labels[start] = cid;
        let mut count = 1usize;
        let mut min_oid = snapshot
            .orig_ids
            .get(selected[start])
            .copied()
            .unwrap_or(selected[start] as u32);

        queue.clear();
        for &nb_u32 in neighbors.iter() {
            let nb = nb_u32 as usize;
            if nb != start && !queued[nb] && (labels[nb] == UNVISITED || labels[nb] == NOISE) {
                queued[nb] = true;
                queue.push_back(nb);
            }
        }

        while let Some(q) = queue.pop_front() {
            if labels[q] == NOISE {
                labels[q] = cid;
                count += 1;
                let oid = snapshot
                    .orig_ids
                    .get(selected[q])
                    .copied()
                    .unwrap_or(selected[q] as u32);
                min_oid = min_oid.min(oid);
                continue;
            }
            if labels[q] != UNVISITED {
                continue;
            }
            labels[q] = cid;
            count += 1;
            let oid = snapshot
                .orig_ids
                .get(selected[q])
                .copied()
                .unwrap_or(selected[q] as u32);
            min_oid = min_oid.min(oid);

            let neighbors = neighbors_for(q);
            if neighbors.len() < min_pts {
                continue;
            }
            for &nb_u32 in neighbors.iter() {
                let nb = nb_u32 as usize;
                if !queued[nb] && (labels[nb] == UNVISITED || labels[nb] == NOISE) {
                    queued[nb] = true;
                    queue.push_back(nb);
                }
            }
        }

        raw_sizes.push((count, min_oid));
    }

    (labels, raw_sizes)
}

fn finalize_cluster_result(
    snapshot: &ParticleSnapshot,
    selected: &[usize],
    labels: &[i32],
    raw_sizes: &[(usize, u32)],
    mut assignments_by_orig_id: Vec<i32>,
) -> ClusterResult {
    // Reorder cluster IDs descending by size (tie-break ascending by lowest orig_id).
    let mut order: Vec<usize> = (0..raw_sizes.len()).collect();
    order.sort_by(|&a, &b| {
        raw_sizes[b]
            .0
            .cmp(&raw_sizes[a].0)
            .then_with(|| raw_sizes[a].1.cmp(&raw_sizes[b].1))
    });
    let mut remap = vec![0i32; raw_sizes.len()];
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id as i32;
    }

    let sizes: Vec<usize> = order.iter().map(|&old_id| raw_sizes[old_id].0).collect();
    let mut sparse_assignments = sparse_rows(snapshot);
    let mut noise_count = 0usize;
    for (sel_idx, &snap_idx) in selected.iter().enumerate() {
        let oid = snapshot
            .orig_ids
            .get(snap_idx)
            .copied()
            .unwrap_or(snap_idx as u32) as usize;
        let lbl = labels[sel_idx];
        if lbl >= 0 {
            if let Some(rows) = &mut sparse_assignments {
                rows[snap_idx].1 = remap[lbl as usize];
            }
            if oid < assignments_by_orig_id.len() {
                assignments_by_orig_id[oid] = remap[lbl as usize];
            }
        } else {
            noise_count += 1;
        }
    }

    let num_clusters = sizes.len();
    let largest_cluster = sizes.first().copied().unwrap_or(0);
    let mean_size = if num_clusters > 0 {
        sizes.iter().sum::<usize>() as f32 / num_clusters as f32
    } else {
        0.0
    };

    let mut hist_map: BTreeMap<usize, usize> = BTreeMap::new();
    for &sz in &sizes {
        *hist_map.entry(sz).or_insert(0) += 1;
    }
    let size_histogram = hist_map.into_iter().collect();

    if let Some(rows) = &mut sparse_assignments {
        rows.sort_unstable_by_key(|row| row.0);
    }
    ClusterResult {
        sparse_assignments,
        assignments_by_orig_id,
        sizes,
        num_clusters,
        noise_count,
        size_histogram,
        mean_size,
        largest_cluster,
    }
}

fn cached_neighbor_limit(selected_count: usize) -> usize {
    const MAX_CACHED_EDGES: usize = 4 * 1024 * 1024;
    (MAX_CACHED_EDGES / selected_count.max(1)).min(256)
}

fn collect_neighbors(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    snap_to_sel: &[usize],
    center: usize,
    radius: f32,
    radius_sq: f64,
    limit: usize,
) -> Option<Vec<u32>> {
    let mut neighbors = Vec::new();
    let mut overflow = false;
    let pos_i = snapshot.positions[center];
    grid.for_each_candidate_within(pos_i, radius, |j| {
        if overflow {
            return;
        }
        let sel_j = snap_to_sel[j];
        if sel_j == usize::MAX {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let d2 = (d[0] as f64).powi(2)
            + (d[1] as f64).powi(2)
            + if snapshot.is_3d {
                (d[2] as f64).powi(2)
            } else {
                0.0
            };
        if j == center || (d2 <= radius_sq && d2.is_finite()) {
            if neighbors.len() == limit {
                overflow = true;
            } else {
                neighbors.push(sel_j as u32);
            }
        }
    });
    (!overflow).then_some(neighbors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_cache_has_density_independent_edge_budget() {
        for n in [1usize, 256, 20_000, 1_000_000, usize::MAX] {
            assert!(cached_neighbor_limit(n) <= 256);
            assert!(n.saturating_mul(cached_neighbor_limit(n)) <= 4 * 1024 * 1024);
        }
    }
}
