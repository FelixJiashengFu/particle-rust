use hive_core::{BoundaryMode, ParticleSnapshot};

use super::{
    axis_aabb_dist, cap_dims, for_each_finite_index, periodic_axis_range, prefix_sum_offsets,
    MAX_DENSE_CELLS,
};

pub(super) struct DenseGrid {
    origin: [f32; 3],
    pub(super) dims: [usize; 3],
    actual_cell: [f32; 3],
    offsets: Vec<usize>,
    items: Vec<usize>,
}

impl DenseGrid {
    pub(super) fn empty(actual_cell: [f32; 3]) -> Self {
        Self {
            origin: [0.0; 3],
            dims: [1, 1, 1],
            actual_cell,
            offsets: vec![0, 0],
            items: Vec::new(),
        }
    }

    pub(super) fn build_periodic(
        snapshot: &ParticleSnapshot,
        subset: Option<&[usize]>,
        box_size: [f32; 3],
        cell_size: f32,
        is_3d: bool,
        count: usize,
    ) -> Self {
        let mut dims = [
            (box_size[0] / cell_size).floor().max(1.0) as usize,
            (box_size[1] / cell_size).floor().max(1.0) as usize,
            if is_3d {
                (box_size[2] / cell_size).floor().max(1.0) as usize
            } else {
                1
            },
        ];
        cap_dims(&mut dims, is_3d);
        let actual_cell = [
            box_size[0] / dims[0] as f32,
            box_size[1] / dims[1] as f32,
            if is_3d {
                box_size[2] / dims[2] as f32
            } else {
                1.0
            },
        ];
        let total_cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
        let mut counts = vec![0usize; total_cells];
        let mut cell_entries = Vec::with_capacity(count);
        for_each_finite_index(snapshot, subset, is_3d, |idx, pos| {
            let c = periodic_cell(pos, box_size, actual_cell, dims, is_3d);
            counts[c] += 1;
            cell_entries.push((idx, c));
        });
        let (offsets, items) = scatter_cells(&counts, cell_entries);
        Self {
            origin: [0.0; 3],
            dims,
            actual_cell,
            offsets,
            items,
        }
    }

    pub(super) fn try_build_bounded(
        snapshot: &ParticleSnapshot,
        subset: Option<&[usize]>,
        bounds: ([f32; 3], [f32; 3]),
        cell_size: f32,
        is_3d: bool,
        count: usize,
    ) -> Option<Self> {
        let (min_p, max_p) = bounds;
        let nx = (((max_p[0] - min_p[0]) / cell_size).floor().max(0.0) as u64).saturating_add(1);
        let ny = (((max_p[1] - min_p[1]) / cell_size).floor().max(0.0) as u64).saturating_add(1);
        let nz = if is_3d {
            (((max_p[2] - min_p[2]) / cell_size).floor().max(0.0) as u64).saturating_add(1)
        } else {
            1
        };
        if nx.saturating_mul(ny).saturating_mul(nz) > MAX_DENSE_CELLS as u64 {
            return None;
        }
        let dims = [nx as usize, ny as usize, nz as usize];
        let actual_cell = [cell_size; 3];
        let total_cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
        let mut counts = vec![0usize; total_cells];
        let mut cell_entries = Vec::with_capacity(count);
        for_each_finite_index(snapshot, subset, is_3d, |idx, pos| {
            let c = bounded_cell(pos, min_p, actual_cell, dims, is_3d);
            counts[c] += 1;
            cell_entries.push((idx, c));
        });
        let (offsets, items) = scatter_cells(&counts, cell_entries);
        Some(Self {
            origin: min_p,
            dims,
            actual_cell,
            offsets,
            items,
        })
    }

    pub(super) fn for_each_candidate(
        &self,
        pos: [f32; 3],
        boundary: BoundaryMode,
        box_size: [f32; 3],
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        if boundary == BoundaryMode::Periodic {
            self.for_each_candidate_periodic(pos, box_size, is_3d, visitor);
        } else {
            self.for_each_candidate_bounded(pos, is_3d, visitor);
        }
    }

    fn for_each_candidate_periodic(
        &self,
        pos: [f32; 3],
        box_size: [f32; 3],
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let cx = ((pos[0].rem_euclid(box_size[0]) / self.actual_cell[0]).floor() as isize)
            .clamp(0, self.dims[0] as isize - 1);
        let cy = ((pos[1].rem_euclid(box_size[1]) / self.actual_cell[1]).floor() as isize)
            .clamp(0, self.dims[1] as isize - 1);
        let cz = if is_3d {
            ((pos[2].rem_euclid(box_size[2]) / self.actual_cell[2]).floor() as isize)
                .clamp(0, self.dims[2] as isize - 1)
        } else {
            0
        };

        let rx = periodic_offsets(self.dims[0]);
        let ry = periodic_offsets(self.dims[1]);
        let rz = if is_3d {
            periodic_offsets(self.dims[2])
        } else {
            &[0][..]
        };

        for &dx in rx {
            let nx = (cx + dx).rem_euclid(self.dims[0] as isize) as usize;
            for &dy in ry {
                let ny = (cy + dy).rem_euclid(self.dims[1] as isize) as usize;
                for &dz in rz {
                    let nz = (cz + dz).rem_euclid(self.dims[2] as isize) as usize;
                    let flat = (nz * self.dims[1] + ny) * self.dims[0] + nx;
                    for &idx in &self.items[self.offsets[flat]..self.offsets[flat + 1]] {
                        visitor(idx);
                    }
                }
            }
        }
    }

    fn for_each_candidate_bounded(
        &self,
        pos: [f32; 3],
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let cx = ((pos[0] - self.origin[0]) / self.actual_cell[0]).floor() as isize;
        let cy = ((pos[1] - self.origin[1]) / self.actual_cell[1]).floor() as isize;
        let cz = if is_3d {
            ((pos[2] - self.origin[2]) / self.actual_cell[2]).floor() as isize
        } else {
            0
        };
        let x0 = cx.saturating_sub(1).max(0) as usize;
        let x1 = cx.saturating_add(1).min(self.dims[0] as isize - 1);
        let y0 = cy.saturating_sub(1).max(0) as usize;
        let y1 = cy.saturating_add(1).min(self.dims[1] as isize - 1);
        let (z0, z1) = if is_3d {
            (
                cz.saturating_sub(1).max(0) as usize,
                cz.saturating_add(1).min(self.dims[2] as isize - 1),
            )
        } else {
            (0, 0)
        };
        if x1 < 0 || y1 < 0 || z1 < 0 {
            return;
        }
        let (x1, y1, z1) = (x1 as usize, y1 as usize, z1 as usize);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        for nz in z0..=z1 {
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    let flat = (nz * self.dims[1] + ny) * self.dims[0] + nx;
                    for &idx in &self.items[self.offsets[flat]..self.offsets[flat + 1]] {
                        visitor(idx);
                    }
                }
            }
        }
    }

    pub(super) fn for_each_candidate_within(
        &self,
        pos: [f32; 3],
        radius_tol: f64,
        boundary: BoundaryMode,
        box_size: [f32; 3],
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let radius_tol_sq = radius_tol * radius_tol;
        if boundary == BoundaryMode::Periodic {
            self.for_each_candidate_within_periodic(
                pos,
                radius_tol,
                radius_tol_sq,
                box_size,
                is_3d,
                visitor,
            );
        } else {
            self.for_each_candidate_within_bounded(pos, radius_tol, radius_tol_sq, is_3d, visitor);
        }
    }

    fn for_each_candidate_within_periodic(
        &self,
        pos: [f32; 3],
        radius_tol: f64,
        radius_tol_sq: f64,
        box_size: [f32; 3],
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let px = pos[0].rem_euclid(box_size[0]) as f64;
        let py = pos[1].rem_euclid(box_size[1]) as f64;
        let pz = if is_3d {
            pos[2].rem_euclid(box_size[2]) as f64
        } else {
            0.0
        };
        let (lx, ly, lz) = (box_size[0] as f64, box_size[1] as f64, box_size[2] as f64);
        let (cell_x, cell_y, cell_z) = (
            self.actual_cell[0] as f64,
            self.actual_cell[1] as f64,
            self.actual_cell[2] as f64,
        );

        let cx = ((px / cell_x).floor() as isize).clamp(0, self.dims[0] as isize - 1);
        let cy = ((py / cell_y).floor() as isize).clamp(0, self.dims[1] as isize - 1);
        let cz = if is_3d {
            ((pz / cell_z).floor() as isize).clamp(0, self.dims[2] as isize - 1)
        } else {
            0
        };

        let x_range = periodic_axis_range(cx, radius_tol, cell_x, self.dims[0]);
        let y_range = periodic_axis_range(cy, radius_tol, cell_y, self.dims[1]);
        let z_range = if is_3d {
            periodic_axis_range(cz, radius_tol, cell_z, self.dims[2])
        } else {
            0..1
        };

        for kz in z_range {
            let nz = kz.rem_euclid(self.dims[2] as isize) as usize;
            let dz_sq = if is_3d {
                let dz = periodic_cell_axis_dist(pz, nz, self.dims[2], cell_z, lz);
                dz * dz
            } else {
                0.0
            };
            if dz_sq > radius_tol_sq {
                continue;
            }
            let z_base = nz * self.dims[1];
            for ky in y_range.clone() {
                let ny = ky.rem_euclid(self.dims[1] as isize) as usize;
                let dy = periodic_cell_axis_dist(py, ny, self.dims[1], cell_y, ly);
                let dyz_sq = dz_sq + dy * dy;
                if dyz_sq > radius_tol_sq {
                    continue;
                }
                let yz_base = (z_base + ny) * self.dims[0];
                for kx in x_range.clone() {
                    let nx = kx.rem_euclid(self.dims[0] as isize) as usize;
                    let dx = periodic_cell_axis_dist(px, nx, self.dims[0], cell_x, lx);
                    if dyz_sq + dx * dx > radius_tol_sq {
                        continue;
                    }
                    let flat = yz_base + nx;
                    for &idx in &self.items[self.offsets[flat]..self.offsets[flat + 1]] {
                        visitor(idx);
                    }
                }
            }
        }
    }

    fn for_each_candidate_within_bounded(
        &self,
        pos: [f32; 3],
        radius_tol: f64,
        radius_tol_sq: f64,
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let px = pos[0] as f64;
        let py = pos[1] as f64;
        let pz = if is_3d { pos[2] as f64 } else { 0.0 };
        let (ox, oy, oz) = (
            self.origin[0] as f64,
            self.origin[1] as f64,
            self.origin[2] as f64,
        );
        let (cell_x, cell_y, cell_z) = (
            self.actual_cell[0] as f64,
            self.actual_cell[1] as f64,
            self.actual_cell[2] as f64,
        );

        let Some((x0, x1)) = bounded_axis_range(px, radius_tol, ox, cell_x, self.dims[0]) else {
            return;
        };
        let Some((y0, y1)) = bounded_axis_range(py, radius_tol, oy, cell_y, self.dims[1]) else {
            return;
        };
        let (z0, z1) = if is_3d {
            let Some(zr) = bounded_axis_range(pz, radius_tol, oz, cell_z, self.dims[2]) else {
                return;
            };
            zr
        } else {
            (0, 0)
        };

        for nz in z0..=z1 {
            let dz_sq = if is_3d {
                let lo = oz + nz as f64 * cell_z;
                let dz = axis_aabb_dist(pz, lo, lo + cell_z);
                dz * dz
            } else {
                0.0
            };
            if dz_sq > radius_tol_sq {
                continue;
            }
            let z_base = nz * self.dims[1];
            for ny in y0..=y1 {
                let lo = oy + ny as f64 * cell_y;
                let dy = axis_aabb_dist(py, lo, lo + cell_y);
                let dyz_sq = dz_sq + dy * dy;
                if dyz_sq > radius_tol_sq {
                    continue;
                }
                let yz_base = (z_base + ny) * self.dims[0];
                for nx in x0..=x1 {
                    let lo = ox + nx as f64 * cell_x;
                    let dx = axis_aabb_dist(px, lo, lo + cell_x);
                    if dyz_sq + dx * dx > radius_tol_sq {
                        continue;
                    }
                    let flat = yz_base + nx;
                    for &idx in &self.items[self.offsets[flat]..self.offsets[flat + 1]] {
                        visitor(idx);
                    }
                }
            }
        }
    }
}

fn scatter_cells(counts: &[usize], cell_entries: Vec<(usize, usize)>) -> (Vec<usize>, Vec<usize>) {
    let total_cells = counts.len();
    let offsets = prefix_sum_offsets(counts);
    let total_items = offsets[total_cells];
    let mut cursor = offsets[..total_cells].to_vec();
    let mut items = vec![0usize; total_items];
    for (idx, c) in cell_entries {
        items[cursor[c]] = idx;
        cursor[c] += 1;
    }
    (offsets, items)
}

fn periodic_offsets(n: usize) -> &'static [isize] {
    match n {
        0 | 1 => &[0],
        2 => &[0, 1],
        _ => &[-1, 0, 1],
    }
}

#[inline]
fn periodic_cell(
    pos: [f32; 3],
    box_size: [f32; 3],
    actual_cell: [f32; 3],
    dims: [usize; 3],
    is_3d: bool,
) -> usize {
    let ix = ((pos[0].rem_euclid(box_size[0]) / actual_cell[0]).floor() as usize).min(dims[0] - 1);
    let iy = ((pos[1].rem_euclid(box_size[1]) / actual_cell[1]).floor() as usize).min(dims[1] - 1);
    let iz = if is_3d {
        ((pos[2].rem_euclid(box_size[2]) / actual_cell[2]).floor() as usize).min(dims[2] - 1)
    } else {
        0
    };
    (iz * dims[1] + iy) * dims[0] + ix
}

#[inline]
fn bounded_cell(
    pos: [f32; 3],
    origin: [f32; 3],
    actual_cell: [f32; 3],
    dims: [usize; 3],
    is_3d: bool,
) -> usize {
    let ix = (((pos[0] - origin[0]) / actual_cell[0]).floor().max(0.0) as usize).min(dims[0] - 1);
    let iy = (((pos[1] - origin[1]) / actual_cell[1]).floor().max(0.0) as usize).min(dims[1] - 1);
    let iz = if is_3d {
        (((pos[2] - origin[2]) / actual_cell[2]).floor().max(0.0) as usize).min(dims[2] - 1)
    } else {
        0
    };
    (iz * dims[1] + iy) * dims[0] + ix
}

#[inline]
fn periodic_cell_axis_dist(p: f64, idx: usize, dim: usize, cell: f64, box_len: f64) -> f64 {
    let lo = idx as f64 * cell;
    let hi = if idx + 1 == dim {
        box_len
    } else {
        (idx + 1) as f64 * cell
    };
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    let mut delta = p - mid;
    delta -= (delta / box_len).round() * box_len;
    (delta.abs() - half).max(0.0)
}

#[inline]
fn bounded_axis_range(
    p: f64,
    radius_tol: f64,
    origin: f64,
    cell: f64,
    dim: usize,
) -> Option<(usize, usize)> {
    if dim == 0 {
        return None;
    }
    let i0 = ((p - radius_tol - origin) / cell).floor();
    let i1 = ((p + radius_tol - origin) / cell).floor();
    if i1 < 0.0 || i0 >= dim as f64 {
        return None;
    }
    let lo = (i0.max(0.0) as usize).min(dim - 1);
    let hi = (i1.min((dim - 1) as f64).max(0.0)) as usize;
    if lo > hi {
        None
    } else {
        Some((lo, hi))
    }
}
