mod dense;
mod hash;

use glam::DVec3;
use hive_core::{BoundaryMode, ParticleSnapshot};

use self::dense::DenseGrid;
use self::hash::HashGrid;

const MAX_DENSE_CELLS: usize = 262_144;
/// Upper bound on dense `orig_id`-indexed output vectors when `orig_ids` are sparse.
pub(crate) const MAX_DENSE_ORIG_ID_LEN: usize = 1_048_576;

#[inline]
pub(crate) fn bounded_orig_id_len(snapshot: &ParticleSnapshot) -> usize {
    bounded_id_len(&snapshot.orig_ids, snapshot.len())
}

pub(crate) fn bounded_id_len(ids: &[u32], n: usize) -> usize {
    let max_oid = ids
        .iter()
        .copied()
        .max()
        .map_or(0, |m| (m as usize).saturating_add(1));
    let cap = n.max(MAX_DENSE_ORIG_ID_LEN);
    max_oid.max(n).min(cap)
}

/// Spatial-hash cell grid supporting 2D/3D Periodic (MIC) and non-periodic particle queries.
pub(crate) struct SpatialGrid {
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
    cell_size: f32,
    backend: GridBackend,
}

enum GridBackend {
    Dense(DenseGrid),
    Hash(HashGrid),
}

impl SpatialGrid {
    /// Builds a spatial grid over `snapshot` particles (or only `subset` indices if provided).
    pub fn build(snapshot: &ParticleSnapshot, subset: Option<&[usize]>, cell_size: f32) -> Self {
        let cell_size = cell_size.max(1e-3);
        let is_3d = snapshot.is_3d;
        let boundary = snapshot.boundary;
        let box_size = [
            snapshot.box_size[0].max(1e-3),
            snapshot.box_size[1].max(1e-3),
            if is_3d {
                snapshot.box_size[2].max(1e-3)
            } else {
                1.0
            },
        ];

        let count = subset.map_or(snapshot.len(), |s| s.len());
        if count == 0 {
            return Self {
                is_3d,
                boundary,
                box_size,
                cell_size,
                backend: GridBackend::Dense(DenseGrid::empty(box_size)),
            };
        }

        let backend = if boundary == BoundaryMode::Periodic {
            GridBackend::Dense(DenseGrid::build_periodic(
                snapshot, subset, box_size, cell_size, is_3d, count,
            ))
        } else {
            build_non_periodic_backend(snapshot, subset, cell_size, is_3d, count)
        };

        Self {
            is_3d,
            boundary,
            box_size,
            cell_size,
            backend,
        }
    }

    /// Visits every candidate neighbor snapshot index in the 3^d cell neighborhood of `pos`.
    pub fn for_each_candidate(&self, pos: [f32; 3], mut visitor: impl FnMut(usize)) {
        if !is_finite_pos(pos, self.is_3d) {
            return;
        }
        match &self.backend {
            GridBackend::Dense(dense) => {
                dense.for_each_candidate(
                    pos,
                    self.boundary,
                    self.box_size,
                    self.is_3d,
                    &mut visitor,
                );
            }
            GridBackend::Hash(hash) => {
                hash.for_each_candidate(pos, self.cell_size, self.is_3d, &mut visitor);
            }
        }
    }

    /// Visits candidate neighbor snapshot indices in cells whose minimum distance to `pos` is
    /// within `radius`, respecting Periodic MIC for periodic grids and AABB distance otherwise.
    pub fn for_each_candidate_within(
        &self,
        pos: [f32; 3],
        radius: f32,
        mut visitor: impl FnMut(usize),
    ) {
        if !is_finite_pos(pos, self.is_3d) || !radius.is_finite() || radius < 0.0 {
            return;
        }
        let radius_tol = (radius as f64) * (1.0 + 1e-6) + 1e-6;
        let radius_tol_sq = radius_tol * radius_tol;

        match &self.backend {
            GridBackend::Dense(dense) => {
                dense.for_each_candidate_within(
                    pos,
                    radius_tol,
                    self.boundary,
                    self.box_size,
                    self.is_3d,
                    &mut visitor,
                );
            }
            GridBackend::Hash(hash) => {
                hash.for_each_candidate_within(
                    pos,
                    radius_tol,
                    radius_tol_sq,
                    self.cell_size,
                    self.is_3d,
                    &mut visitor,
                );
            }
        }
    }
}

fn for_each_finite_index(
    snapshot: &ParticleSnapshot,
    subset: Option<&[usize]>,
    is_3d: bool,
    mut f: impl FnMut(usize, [f32; 3]),
) {
    if let Some(sub) = subset {
        for &idx in sub {
            if let Some(&pos) = snapshot.positions.get(idx) {
                if is_finite_pos(pos, is_3d) {
                    f(idx, pos);
                }
            }
        }
    } else {
        for (idx, &pos) in snapshot.positions.iter().enumerate() {
            if is_finite_pos(pos, is_3d) {
                f(idx, pos);
            }
        }
    }
}

fn build_non_periodic_backend(
    snapshot: &ParticleSnapshot,
    subset: Option<&[usize]>,
    cell_size: f32,
    is_3d: bool,
    count: usize,
) -> GridBackend {
    // Compute AABB of finite points so out-of-box coords still hash accurately.
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for_each_finite_index(snapshot, subset, is_3d, |_, pos| {
        min_p[0] = min_p[0].min(pos[0]);
        min_p[1] = min_p[1].min(pos[1]);
        max_p[0] = max_p[0].max(pos[0]);
        max_p[1] = max_p[1].max(pos[1]);
        if is_3d {
            min_p[2] = min_p[2].min(pos[2]);
            max_p[2] = max_p[2].max(pos[2]);
        }
    });

    if !min_p[0].is_finite() {
        return GridBackend::Dense(DenseGrid::empty([cell_size; 3]));
    }
    if !is_3d {
        min_p[2] = 0.0;
        max_p[2] = 0.0;
    }

    if let Some(dense) =
        DenseGrid::try_build_bounded(snapshot, subset, (min_p, max_p), cell_size, is_3d, count)
    {
        GridBackend::Dense(dense)
    } else {
        GridBackend::Hash(HashGrid::build(snapshot, subset, cell_size, is_3d, count))
    }
}

#[inline]
pub(crate) fn is_finite_pos(pos: [f32; 3], is_3d: bool) -> bool {
    pos[0].is_finite() && pos[1].is_finite() && (!is_3d || pos[2].is_finite())
}

#[inline]
pub(crate) fn effective_box_volume(snapshot: &ParticleSnapshot, fallback_vol: f32) -> f32 {
    let w = snapshot.box_size[0];
    let h = snapshot.box_size[1];
    let d = snapshot.box_size[2];
    if w > 0.0 && h > 0.0 && (!snapshot.is_3d || d > 0.0) {
        if snapshot.is_3d {
            w * h * d
        } else {
            w * h
        }
    } else {
        fallback_vol.max(1e-6)
    }
}

fn cap_dims(dims: &mut [usize; 3], is_3d: bool) {
    while dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]) > MAX_DENSE_CELLS {
        if dims[0] >= dims[1] && (!is_3d || dims[0] >= dims[2]) && dims[0] > 1 {
            dims[0] = (dims[0] / 2).max(1);
        } else if (!is_3d || dims[1] >= dims[2]) && dims[1] > 1 {
            dims[1] = (dims[1] / 2).max(1);
        } else if is_3d && dims[2] > 1 {
            dims[2] = (dims[2] / 2).max(1);
        } else {
            break;
        }
    }
}

fn prefix_sum_offsets(counts: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut acc = 0usize;
    offsets.push(0);
    for &c in counts {
        acc += c;
        offsets.push(acc);
    }
    offsets
}

#[inline]
fn periodic_axis_range(
    center: isize,
    radius_tol: f64,
    cell: f64,
    dim: usize,
) -> std::ops::Range<isize> {
    if dim <= 1 {
        return 0..(dim as isize);
    }
    let span_f = (radius_tol / cell).ceil();
    if !span_f.is_finite() || span_f >= (dim as f64) * 0.5 {
        return 0..(dim as isize);
    }
    let span = span_f as usize;
    if 2 * span + 1 >= dim {
        0..(dim as isize)
    } else {
        let s = span as isize;
        (center - s)..(center + s + 1)
    }
}

#[inline]
fn axis_aabb_dist(p: f64, lo: f64, hi: f64) -> f64 {
    if p < lo {
        lo - p
    } else if p > hi {
        p - hi
    } else {
        0.0
    }
}

/// Dense periodic cell list for `f64` orthorhombic trajectory frames (2D or 3D).
///
/// Each cell has side length `actual_cell[d] = cell[d] / dims[d] >= cutoff`, so visiting
/// the 3^d periodic neighborhood of a query point is guaranteed to include every particle
/// within `cutoff` under minimum-image periodic boundaries.
pub(crate) struct PeriodicGridF64 {
    is_3d: bool,
    cell: DVec3,
    dims: [usize; 3],
    actual_cell: [f64; 3],
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl PeriodicGridF64 {
    pub fn build(
        positions: &[DVec3],
        subset: &[usize],
        cell: DVec3,
        is_3d: bool,
        cutoff: f64,
    ) -> Self {
        let cell_size = (cutoff + 4.0 * f64::EPSILON * cell.max_element()).max(1e-9);
        let mut dims = [
            (cell.x / cell_size).floor().max(1.0) as usize,
            (cell.y / cell_size).floor().max(1.0) as usize,
            if is_3d {
                (cell.z / cell_size).floor().max(1.0) as usize
            } else {
                1
            },
        ];
        cap_dims(&mut dims, is_3d);
        let actual_cell = [
            cell.x / dims[0] as f64,
            cell.y / dims[1] as f64,
            if is_3d { cell.z / dims[2] as f64 } else { 1.0 },
        ];
        let total_cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
        let mut counts = vec![0usize; total_cells];
        let mut entries = Vec::with_capacity(subset.len());
        for &idx in subset {
            let pos = positions[idx];
            if pos.is_finite() {
                let flat = periodic_cell_f64(pos, cell, actual_cell, dims, is_3d);
                counts[flat] += 1;
                entries.push((idx, flat));
            }
        }
        let offsets = prefix_sum_offsets(&counts);
        let mut cursor = offsets[..total_cells].to_vec();
        let mut items = vec![0usize; offsets[total_cells]];
        for (idx, flat) in entries {
            items[cursor[flat]] = idx;
            cursor[flat] += 1;
        }
        Self {
            is_3d,
            cell,
            dims,
            actual_cell,
            offsets,
            items,
        }
    }

    pub fn for_each_candidate(&self, pos: DVec3, visitor: impl FnMut(usize)) {
        self.visit(pos, None, visitor);
    }

    /// Visit each periodic cell at most once, including searches spanning a box face.
    /// Distances are checked against the original coordinates by the caller.
    pub fn for_each_candidate_within(&self, pos: DVec3, radius: f64, visitor: impl FnMut(usize)) {
        self.visit(pos, Some(radius), visitor);
    }

    fn visit(&self, pos: DVec3, radius: Option<f64>, mut visitor: impl FnMut(usize)) {
        if !pos.is_finite() {
            return;
        }
        let range = |axis: usize| {
            let dim = self.dims[axis];
            let width = self.actual_cell[axis];
            let center = ((pos[axis].rem_euclid(self.cell[axis]) / width).floor() as isize)
                .clamp(0, dim as isize - 1);
            periodic_axis_range(center, radius.unwrap_or(width), width, dim)
        };
        let x = range(0);
        let y = range(1);
        let z = if self.is_3d { range(2) } else { 0..1 };
        for i in x {
            let nx = i.rem_euclid(self.dims[0] as isize) as usize;
            for j in y.clone() {
                let ny = j.rem_euclid(self.dims[1] as isize) as usize;
                for k in z.clone() {
                    let nz = k.rem_euclid(self.dims[2] as isize) as usize;
                    let flat = (nz * self.dims[1] + ny) * self.dims[0] + nx;
                    for &idx in &self.items[self.offsets[flat]..self.offsets[flat + 1]] {
                        visitor(idx);
                    }
                }
            }
        }
    }
}

#[inline]
fn periodic_cell_f64(
    pos: DVec3,
    cell: DVec3,
    actual_cell: [f64; 3],
    dims: [usize; 3],
    is_3d: bool,
) -> usize {
    let ix = ((pos.x.rem_euclid(cell.x) / actual_cell[0]).floor() as usize).min(dims[0] - 1);
    let iy = ((pos.y.rem_euclid(cell.y) / actual_cell[1]).floor() as usize).min(dims[1] - 1);
    let iz = if is_3d {
        ((pos.z.rem_euclid(cell.z) / actual_cell[2]).floor() as usize).min(dims[2] - 1)
    } else {
        0
    };
    (iz * dims[1] + iy) * dims[0] + ix
}

#[cfg(test)]
mod tests;
