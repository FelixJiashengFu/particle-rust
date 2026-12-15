use std::collections::HashMap;

use glam::DVec3;
use hive_core::{BoundaryMode, ParticleSnapshot};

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
    Dense {
        origin: [f32; 3],
        dims: [usize; 3],
        actual_cell: [f32; 3],
        offsets: Vec<usize>,
        items: Vec<usize>,
    },
    Hash {
        buckets: HashMap<(i32, i32, i32), Vec<usize>>,
    },
}

impl SpatialGrid {
    /// Builds a spatial grid over `snapshot` particles (or only `subset` indices if provided).
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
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
                backend: GridBackend::Dense {
                    origin: [0.0; 3],
                    dims: [1, 1, 1],
                    actual_cell: box_size,
                    offsets: vec![0, 0],
                    items: Vec::new(),
                },
            };
        }

        let iter_indices = |f: &mut dyn FnMut(usize, [f32; 3])| {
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
        };

        if boundary == BoundaryMode::Periodic {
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
            iter_indices(&mut |idx, pos| {
                let c = periodic_cell(pos, box_size, actual_cell, dims, is_3d);
                counts[c] += 1;
                cell_entries.push((idx, c));
            });

            let offsets = prefix_sum_offsets(&counts);
            let total_items = offsets[total_cells];
            let mut cursor = offsets[..total_cells].to_vec();
            let mut items = vec![0usize; total_items];
            for (idx, c) in cell_entries {
                items[cursor[c]] = idx;
                cursor[c] += 1;
            }

            return Self {
                is_3d,
                boundary,
                box_size,
                cell_size,
                backend: GridBackend::Dense {
                    origin: [0.0; 3],
                    dims,
                    actual_cell,
                    offsets,
                    items,
                },
            };
        }

        // Non-periodic: compute AABB of finite points so out-of-box coords still hash accurately.
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        iter_indices(&mut |_, pos| {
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
            return Self {
                is_3d,
                boundary,
                box_size,
                cell_size,
                backend: GridBackend::Dense {
                    origin: [0.0; 3],
                    dims: [1, 1, 1],
                    actual_cell: [cell_size; 3],
                    offsets: vec![0, 0],
                    items: Vec::new(),
                },
            };
        }

        if !is_3d {
            min_p[2] = 0.0;
            max_p[2] = 0.0;
        }

        let nx = (((max_p[0] - min_p[0]) / cell_size).floor().max(0.0) as u64).saturating_add(1);
        let ny = (((max_p[1] - min_p[1]) / cell_size).floor().max(0.0) as u64).saturating_add(1);
        let nz = if is_3d {
            (((max_p[2] - min_p[2]) / cell_size).floor().max(0.0) as u64).saturating_add(1)
        } else {
            1
        };

        if nx.saturating_mul(ny).saturating_mul(nz) <= MAX_DENSE_CELLS as u64 {
            let dims = [nx as usize, ny as usize, nz as usize];
            let actual_cell = [cell_size; 3];
            let total_cells = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
            let mut counts = vec![0usize; total_cells];
            let mut cell_entries = Vec::with_capacity(count);
            iter_indices(&mut |idx, pos| {
                let c = bounded_cell(pos, min_p, actual_cell, dims, is_3d);
                counts[c] += 1;
                cell_entries.push((idx, c));
            });

            let offsets = prefix_sum_offsets(&counts);
            let total_items = offsets[total_cells];
            let mut cursor = offsets[..total_cells].to_vec();
            let mut items = vec![0usize; total_items];
            for (idx, c) in cell_entries {
                items[cursor[c]] = idx;
                cursor[c] += 1;
            }

            Self {
                is_3d,
                boundary,
                box_size,
                cell_size,
                backend: GridBackend::Dense {
                    origin: min_p,
                    dims,
                    actual_cell,
                    offsets,
                    items,
                },
            }
        } else {
            let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(count);
            iter_indices(&mut |idx, pos| {
                let key = hash_cell_key(pos, cell_size, is_3d);
                buckets.entry(key).or_default().push(idx);
            });
            Self {
                is_3d,
                boundary,
                box_size,
                cell_size,
                backend: GridBackend::Hash { buckets },
            }
        }
    }

    /// Visits every candidate neighbor snapshot index in the 3^d cell neighborhood of `pos`.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
    pub fn for_each_candidate(&self, pos: [f32; 3], mut visitor: impl FnMut(usize)) {
        if !is_finite_pos(pos, self.is_3d) {
            return;
        }
        match &self.backend {
            GridBackend::Dense {
                origin,
                dims,
                actual_cell,
                offsets,
                items,
            } => {
                if self.boundary == BoundaryMode::Periodic {
                    let cx =
                        (pos[0].rem_euclid(self.box_size[0]) / actual_cell[0]).floor() as isize;
                    let cy =
                        (pos[1].rem_euclid(self.box_size[1]) / actual_cell[1]).floor() as isize;
                    let cz = if self.is_3d {
                        (pos[2].rem_euclid(self.box_size[2]) / actual_cell[2]).floor() as isize
                    } else {
                        0
                    };
                    let cx = cx.clamp(0, dims[0] as isize - 1);
                    let cy = cy.clamp(0, dims[1] as isize - 1);
                    let cz = cz.clamp(0, dims[2] as isize - 1);

                    let rx = periodic_offsets(dims[0]);
                    let ry = periodic_offsets(dims[1]);
                    let rz = if self.is_3d {
                        periodic_offsets(dims[2])
                    } else {
                        &[0][..]
                    };

                    for &dx in rx {
                        let nx = (cx + dx).rem_euclid(dims[0] as isize) as usize;
                        for &dy in ry {
                            let ny = (cy + dy).rem_euclid(dims[1] as isize) as usize;
                            for &dz in rz {
                                let nz = (cz + dz).rem_euclid(dims[2] as isize) as usize;
                                let flat = (nz * dims[1] + ny) * dims[0] + nx;
                                for &idx in &items[offsets[flat]..offsets[flat + 1]] {
                                    visitor(idx);
                                }
                            }
                        }
                    }
                } else {
                    let cx = ((pos[0] - origin[0]) / actual_cell[0]).floor() as isize;
                    let cy = ((pos[1] - origin[1]) / actual_cell[1]).floor() as isize;
                    let cz = if self.is_3d {
                        ((pos[2] - origin[2]) / actual_cell[2]).floor() as isize
                    } else {
                        0
                    };
                    let x0 = cx.saturating_sub(1).max(0) as usize;
                    let x1 = cx.saturating_add(1).min(dims[0] as isize - 1);
                    let y0 = cy.saturating_sub(1).max(0) as usize;
                    let y1 = cy.saturating_add(1).min(dims[1] as isize - 1);
                    let (z0, z1) = if self.is_3d {
                        (
                            cz.saturating_sub(1).max(0) as usize,
                            cz.saturating_add(1).min(dims[2] as isize - 1),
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
                                let flat = (nz * dims[1] + ny) * dims[0] + nx;
                                for &idx in &items[offsets[flat]..offsets[flat + 1]] {
                                    visitor(idx);
                                }
                            }
                        }
                    }
                }
            }
            GridBackend::Hash { buckets } => {
                let (cx, cy, cz) = hash_cell_key(pos, self.cell_size, self.is_3d);
                let z_range = if self.is_3d { -1..=1 } else { 0..=0 };
                for dx in -1..=1 {
                    let Some(nx) = cx.checked_add(dx) else {
                        continue;
                    };
                    for dy in -1..=1 {
                        let Some(ny) = cy.checked_add(dy) else {
                            continue;
                        };
                        for dz in z_range.clone() {
                            let Some(nz) = cz.checked_add(dz) else {
                                continue;
                            };
                            if let Some(list) = buckets.get(&(nx, ny, nz)) {
                                for &idx in list {
                                    visitor(idx);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Visits candidate neighbor snapshot indices in cells whose minimum distance to `pos` is
    /// within `radius`, respecting Periodic MIC for periodic grids and AABB distance otherwise.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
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
            GridBackend::Dense {
                origin,
                dims,
                actual_cell,
                offsets,
                items,
            } => {
                if self.boundary == BoundaryMode::Periodic {
                    let px = pos[0].rem_euclid(self.box_size[0]) as f64;
                    let py = pos[1].rem_euclid(self.box_size[1]) as f64;
                    let pz = if self.is_3d {
                        pos[2].rem_euclid(self.box_size[2]) as f64
                    } else {
                        0.0
                    };

                    let lx = self.box_size[0] as f64;
                    let ly = self.box_size[1] as f64;
                    let lz = self.box_size[2] as f64;

                    let cell_x = actual_cell[0] as f64;
                    let cell_y = actual_cell[1] as f64;
                    let cell_z = actual_cell[2] as f64;

                    let cx = ((px / cell_x).floor() as isize).clamp(0, dims[0] as isize - 1);
                    let cy = ((py / cell_y).floor() as isize).clamp(0, dims[1] as isize - 1);
                    let cz = if self.is_3d {
                        ((pz / cell_z).floor() as isize).clamp(0, dims[2] as isize - 1)
                    } else {
                        0
                    };

                    let x_range = periodic_axis_range(cx, radius_tol, cell_x, dims[0]);
                    let y_range = periodic_axis_range(cy, radius_tol, cell_y, dims[1]);
                    let z_range = if self.is_3d {
                        periodic_axis_range(cz, radius_tol, cell_z, dims[2])
                    } else {
                        0..1
                    };

                    for kz in z_range {
                        let nz = kz.rem_euclid(dims[2] as isize) as usize;
                        let dz_sq = if self.is_3d {
                            let dz = periodic_cell_axis_dist(pz, nz, dims[2], cell_z, lz);
                            dz * dz
                        } else {
                            0.0
                        };
                        if dz_sq > radius_tol_sq {
                            continue;
                        }
                        let z_base = nz * dims[1];
                        for ky in y_range.clone() {
                            let ny = ky.rem_euclid(dims[1] as isize) as usize;
                            let dy = periodic_cell_axis_dist(py, ny, dims[1], cell_y, ly);
                            let dyz_sq = dz_sq + dy * dy;
                            if dyz_sq > radius_tol_sq {
                                continue;
                            }
                            let yz_base = (z_base + ny) * dims[0];
                            for kx in x_range.clone() {
                                let nx = kx.rem_euclid(dims[0] as isize) as usize;
                                let dx = periodic_cell_axis_dist(px, nx, dims[0], cell_x, lx);
                                if dyz_sq + dx * dx > radius_tol_sq {
                                    continue;
                                }
                                let flat = yz_base + nx;
                                for &idx in &items[offsets[flat]..offsets[flat + 1]] {
                                    visitor(idx);
                                }
                            }
                        }
                    }
                } else {
                    let px = pos[0] as f64;
                    let py = pos[1] as f64;
                    let pz = if self.is_3d { pos[2] as f64 } else { 0.0 };

                    let ox = origin[0] as f64;
                    let oy = origin[1] as f64;
                    let oz = origin[2] as f64;

                    let cell_x = actual_cell[0] as f64;
                    let cell_y = actual_cell[1] as f64;
                    let cell_z = actual_cell[2] as f64;

                    let Some((x0, x1)) = bounded_axis_range(px, radius_tol, ox, cell_x, dims[0])
                    else {
                        return;
                    };
                    let Some((y0, y1)) = bounded_axis_range(py, radius_tol, oy, cell_y, dims[1])
                    else {
                        return;
                    };
                    let (z0, z1) = if self.is_3d {
                        let Some(zr) = bounded_axis_range(pz, radius_tol, oz, cell_z, dims[2])
                        else {
                            return;
                        };
                        zr
                    } else {
                        (0, 0)
                    };

                    for nz in z0..=z1 {
                        let dz_sq = if self.is_3d {
                            let lo = oz + nz as f64 * cell_z;
                            let dz = axis_aabb_dist(pz, lo, lo + cell_z);
                            dz * dz
                        } else {
                            0.0
                        };
                        if dz_sq > radius_tol_sq {
                            continue;
                        }
                        let z_base = nz * dims[1];
                        for ny in y0..=y1 {
                            let lo = oy + ny as f64 * cell_y;
                            let dy = axis_aabb_dist(py, lo, lo + cell_y);
                            let dyz_sq = dz_sq + dy * dy;
                            if dyz_sq > radius_tol_sq {
                                continue;
                            }
                            let yz_base = (z_base + ny) * dims[0];
                            for nx in x0..=x1 {
                                let lo = ox + nx as f64 * cell_x;
                                let dx = axis_aabb_dist(px, lo, lo + cell_x);
                                if dyz_sq + dx * dx > radius_tol_sq {
                                    continue;
                                }
                                let flat = yz_base + nx;
                                for &idx in &items[offsets[flat]..offsets[flat + 1]] {
                                    visitor(idx);
                                }
                            }
                        }
                    }
                }
            }
            GridBackend::Hash { buckets } => {
                if buckets.is_empty() {
                    return;
                }
                let px = pos[0] as f64;
                let py = pos[1] as f64;
                let pz = if self.is_3d { pos[2] as f64 } else { 0.0 };
                let cell = self.cell_size as f64;

                let x0_f = ((px - radius_tol) / cell).floor();
                let x1_f = ((px + radius_tol) / cell).floor();
                let y0_f = ((py - radius_tol) / cell).floor();
                let y1_f = ((py + radius_tol) / cell).floor();
                let (z0_f, z1_f) = if self.is_3d {
                    (
                        ((pz - radius_tol) / cell).floor(),
                        ((pz + radius_tol) / cell).floor(),
                    )
                } else {
                    (0.0, 0.0)
                };

                let bounds_fit_i32 = x0_f >= i32::MIN as f64
                    && x1_f <= i32::MAX as f64
                    && y0_f >= i32::MIN as f64
                    && y1_f <= i32::MAX as f64
                    && z0_f >= i32::MIN as f64
                    && z1_f <= i32::MAX as f64;

                let probe_grid = if bounds_fit_i32 {
                    let nx = (x1_f as i64 - x0_f as i64 + 1).max(0) as u128;
                    let ny = (y1_f as i64 - y0_f as i64 + 1).max(0) as u128;
                    let nz = (z1_f as i64 - z0_f as i64 + 1).max(0) as u128;
                    nx.saturating_mul(ny).saturating_mul(nz) <= buckets.len() as u128
                } else {
                    false
                };

                if probe_grid {
                    let (x0, x1) = (x0_f as i32, x1_f as i32);
                    let (y0, y1) = (y0_f as i32, y1_f as i32);
                    let (z0, z1) = (z0_f as i32, z1_f as i32);
                    for bz in z0..=z1 {
                        let dz_sq = if self.is_3d {
                            let lo = bz as f64 * cell;
                            let dz = axis_aabb_dist(pz, lo, lo + cell);
                            dz * dz
                        } else {
                            0.0
                        };
                        if dz_sq > radius_tol_sq {
                            continue;
                        }
                        for by in y0..=y1 {
                            let lo = by as f64 * cell;
                            let dy = axis_aabb_dist(py, lo, lo + cell);
                            let dyz_sq = dz_sq + dy * dy;
                            if dyz_sq > radius_tol_sq {
                                continue;
                            }
                            for bx in x0..=x1 {
                                let lo = bx as f64 * cell;
                                let dx = axis_aabb_dist(px, lo, lo + cell);
                                if dyz_sq + dx * dx > radius_tol_sq {
                                    continue;
                                }
                                if let Some(list) = buckets.get(&(bx, by, bz)) {
                                    for &idx in list {
                                        visitor(idx);
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (&(bx, by, bz), list) in buckets {
                        let dx = hash_bucket_axis_dist(px, bx, cell);
                        let dy = hash_bucket_axis_dist(py, by, cell);
                        let dz = if self.is_3d {
                            hash_bucket_axis_dist(pz, bz, cell)
                        } else {
                            0.0
                        };
                        if dx * dx + dy * dy + dz * dz <= radius_tol_sq {
                            for &idx in list {
                                visitor(idx);
                            }
                        }
                    }
                }
            }
        }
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
fn hash_cell_key(pos: [f32; 3], cell_size: f32, is_3d: bool) -> (i32, i32, i32) {
    let cx = (pos[0] / cell_size).floor() as i32;
    let cy = (pos[1] / cell_size).floor() as i32;
    let cz = if is_3d {
        (pos[2] / cell_size).floor() as i32
    } else {
        0
    };
    (cx, cy, cz)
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

#[inline]
fn hash_bucket_axis_dist(p: f64, b: i32, cell: f64) -> f64 {
    let lo = if b == i32::MIN {
        f64::NEG_INFINITY
    } else {
        b as f64 * cell
    };
    let hi = if b == i32::MAX {
        f64::INFINITY
    } else {
        (b as f64 + 1.0) * cell
    };
    axis_aabb_dist(p, lo, hi)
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
mod tests {
    use std::collections::HashSet;

    use super::*;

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
            species_names: vec!["A".into()].into(),
            species_masses: vec![1.0].into(),
            species_radii: vec![0.5].into(),
        }
    }

    fn snapshot_with_positions(
        positions: Vec<[f32; 3]>,
        is_3d: bool,
        boundary: BoundaryMode,
        box_size: [f32; 3],
    ) -> ParticleSnapshot {
        ParticleSnapshot {
            positions,
            velocities: Vec::new(),
            forces: Vec::new(),
            potential_energies: Vec::new(),
            unwrapped_positions: Vec::new(),
            types: Vec::new(),
            orig_ids: Vec::new(),
            local_counts: Vec::new(),
            cluster_ids: None,
            step: 0,
            sim_time: 0.0,
            box_size,
            is_3d,
            boundary,
            species_names: Vec::new().into(),
            species_masses: Vec::new().into(),
            species_radii: Vec::new().into(),
        }
    }

    fn make_periodic_3d_snapshot(box_size: [f32; 3], pos: [f32; 3]) -> ParticleSnapshot {
        ParticleSnapshot {
            positions: vec![pos],
            velocities: vec![[0.0, 0.0, 0.0]],
            forces: vec![[0.0, 0.0, 0.0]],
            potential_energies: vec![0.0],
            unwrapped_positions: vec![pos],
            types: vec![0],
            orig_ids: vec![0],
            local_counts: vec![0.0],
            cluster_ids: None,
            step: 0,
            sim_time: 0.0,
            box_size,
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["A".to_string()].into(),
            species_masses: vec![1.0].into(),
            species_radii: vec![1.0].into(),
        }
    }

    fn lcg_positions(n: usize, is_3d: bool, lo: [f32; 3], hi: [f32; 3]) -> Vec<[f32; 3]> {
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut next_f = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 40) as f32) / ((1u32 << 24) as f32)
        };
        (0..n)
            .map(|_| {
                [
                    lo[0] + (hi[0] - lo[0]) * next_f(),
                    lo[1] + (hi[1] - lo[1]) * next_f(),
                    if is_3d {
                        lo[2] + (hi[2] - lo[2]) * next_f()
                    } else {
                        0.0
                    },
                ]
            })
            .collect()
    }

    #[test]
    fn periodic_extreme_box_caps_dims_without_overflow() {
        for is_3d in [false, true] {
            let snap = snapshot_with_positions(
                vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
                is_3d,
                BoundaryMode::Periodic,
                [1e38, 1e38, 1e38],
            );
            let grid = SpatialGrid::build(&snap, None, 1.0);
            match &grid.backend {
                GridBackend::Dense { dims, .. } => {
                    assert!(dims[0] >= 1 && dims[1] >= 1 && dims[2] >= 1);
                    assert!(dims[0] * dims[1] * dims[2] <= MAX_DENSE_CELLS);
                }
                GridBackend::Hash { .. } => panic!("periodic grid should use dense backend"),
            }
            let mut visited = Vec::new();
            grid.for_each_candidate([0.0, 0.0, 0.0], |idx| visited.push(idx));
            assert!(visited.contains(&0));
        }
    }

    #[test]
    fn non_periodic_saturated_span_falls_back_to_hash() {
        let snap = snapshot_with_positions(
            vec![[-1e38, -1e38, -1e38], [1e38, 1e38, 1e38]],
            true,
            BoundaryMode::SoftWall,
            [100.0, 100.0, 100.0],
        );
        let grid = SpatialGrid::build(&snap, None, 1.0);
        assert!(matches!(grid.backend, GridBackend::Hash { .. }));

        let mut found_min = Vec::new();
        grid.for_each_candidate([-1e38, -1e38, -1e38], |idx| found_min.push(idx));
        assert!(found_min.contains(&0));

        let mut found_max = Vec::new();
        grid.for_each_candidate([1e38, 1e38, 1e38], |idx| found_max.push(idx));
        assert!(found_max.contains(&1));
    }

    #[test]
    fn dense_non_periodic_query_handles_extreme_out_of_bounds_positions() {
        let snap = snapshot_with_positions(
            vec![[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]],
            true,
            BoundaryMode::SoftWall,
            [10.0, 10.0, 10.0],
        );
        let grid = SpatialGrid::build(&snap, None, 1.0);
        assert!(matches!(grid.backend, GridBackend::Dense { .. }));

        let mut visited = Vec::new();
        grid.for_each_candidate([-1e38, -1e38, -1e38], |idx| visited.push(idx));
        grid.for_each_candidate([1e38, 1e38, 1e38], |idx| visited.push(idx));
        assert!(visited.is_empty());
    }

    #[test]
    fn cap_dims_handles_u64_overflow_and_extreme_dimensions() {
        let mut exact_u64_wrap = [4_194_304usize, 4_194_304, 1_048_576];
        cap_dims(&mut exact_u64_wrap, true);
        let prod =
            exact_u64_wrap[0] as u128 * exact_u64_wrap[1] as u128 * exact_u64_wrap[2] as u128;
        assert!(prod >= 1 && prod <= MAX_DENSE_CELLS as u128);

        let mut extreme = [usize::MAX, usize::MAX, usize::MAX];
        cap_dims(&mut extreme, true);
        let prod_ext = extreme[0] as u128 * extreme[1] as u128 * extreme[2] as u128;
        assert!(prod_ext >= 1 && prod_ext <= MAX_DENSE_CELLS as u128);
    }

    #[test]
    fn periodic_spatial_grid_handles_extreme_3d_boxes() {
        for &(box_size, pos) in &[
            (
                [4_194_304.0f32, 4_194_304.0, 1_048_576.0],
                [10.0, 20.0, 30.0],
            ),
            ([1e20f32, 1e20, 1e20], [1e10, 2e10, 3e10]),
        ] {
            let snap = make_periodic_3d_snapshot(box_size, pos);
            let grid = SpatialGrid::build(&snap, None, 1.0);
            match &grid.backend {
                GridBackend::Dense { dims, .. } => {
                    let prod = dims[0] as u128 * dims[1] as u128 * dims[2] as u128;
                    assert!(
                        prod >= 1 && prod <= MAX_DENSE_CELLS as u128,
                        "dense grid dims {dims:?} exceeded MAX_DENSE_CELLS for box {box_size:?}"
                    );
                }
                GridBackend::Hash { .. } => {
                    panic!("periodic spatial grid should use Dense backend");
                }
            }
            let mut found = Vec::new();
            grid.for_each_candidate(pos, |idx| found.push(idx));
            assert!(
                found.contains(&0),
                "expected particle 0 in candidate neighborhood for box {box_size:?}"
            );
        }
    }

    #[test]
    fn for_each_candidate_within_prunes_distant_cells_and_never_duplicates_periodic() {
        // 3D Periodic grid with default 0.45 * box_min cutoff subdivided by 4
        let box_size = [40.0, 40.0, 40.0];
        let r_max = 0.45 * 40.0;
        let positions = lcg_positions(1000, true, [0.0; 3], box_size);
        let snap = make_snap(positions.clone(), true, BoundaryMode::Periodic, box_size);
        let grid = SpatialGrid::build(&snap, None, r_max / 4.0);

        let mut total_visited = 0usize;
        for (i, &pos) in positions.iter().enumerate().take(64) {
            let mut seen = HashSet::new();
            grid.for_each_candidate_within(pos, r_max, |j| {
                assert!(
                    seen.insert(j),
                    "duplicate candidate {j} visited for center {i}"
                );
            });
            total_visited += seen.len();

            // Verify 100% recall of all true neighbors within r_max
            let r_sq = (r_max as f64) * (r_max as f64);
            for (j, &pos_j) in positions.iter().enumerate() {
                let d = snap.min_image_delta(pos_j, pos);
                let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
                if d2 < r_sq {
                    assert!(
                        seen.contains(&j),
                        "missed neighbor {j} for center {i} at d={}",
                        d2.sqrt()
                    );
                }
            }
        }

        // With r_max = 0.45 * L in 3D, a sphere occupies ~38.2% of the cube; cell pruning should
        // visit substantially fewer than all 1000 particles per center.
        let avg_visited = total_visited as f64 / 64.0;
        assert!(
            avg_visited < 800.0,
            "expected cell pruning to visit < 800 candidates on average, got {avg_visited:.1}"
        );
    }

    #[test]
    fn for_each_candidate_within_handles_small_dims_and_capped_dims() {
        // Small dims (2x2x2) where 2*span+1 >= dims
        let box_size = [10.0, 10.0, 10.0];
        let positions = lcg_positions(80, true, [0.0; 3], box_size);
        let snap = make_snap(positions.clone(), true, BoundaryMode::Periodic, box_size);
        let grid_small = SpatialGrid::build(&snap, None, 4.5);
        let mut seen = HashSet::new();
        grid_small.for_each_candidate_within(positions[0], 4.5, |j| {
            assert!(seen.insert(j), "duplicate candidate in small periodic grid");
        });
        assert!(seen.contains(&0));

        // Capped dims: tiny cell_size triggers cap_dims, so actual_cell > cell_size
        let grid_capped = SpatialGrid::build(&snap, None, 0.05);
        let mut seen_capped = HashSet::new();
        let radius = 2.0;
        grid_capped.for_each_candidate_within(positions[0], radius, |j| {
            assert!(seen_capped.insert(j), "duplicate candidate in capped grid");
        });
        for (j, &pos_j) in positions.iter().enumerate() {
            let d = snap.min_image_delta(pos_j, positions[0]);
            let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
            if d2 < (radius as f64).powi(2) {
                assert!(
                    seen_capped.contains(&j),
                    "missed neighbor {j} in capped dims grid"
                );
            }
        }
    }

    #[test]
    fn for_each_candidate_within_non_periodic_dense_and_hash() {
        // Dense non-periodic (SoftWall)
        let positions = lcg_positions(300, true, [-5.0; 3], [25.0; 3]);
        let snap = make_snap(
            positions.clone(),
            true,
            BoundaryMode::SoftWall,
            [20.0, 20.0, 20.0],
        );
        let radius = 6.0f32;
        let dense_grid = SpatialGrid::build(&snap, None, radius / 4.0);
        let mut seen_dense = HashSet::new();
        dense_grid.for_each_candidate_within(positions[0], radius, |j| {
            assert!(seen_dense.insert(j));
        });
        assert!(seen_dense.len() < positions.len());
        for (j, &pos_j) in positions.iter().enumerate() {
            let d = snap.min_image_delta(pos_j, positions[0]);
            let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
            if d2 < (radius as f64).powi(2) {
                assert!(seen_dense.contains(&j));
            }
        }

        // Hash non-periodic: spread points far apart so nx*ny*nz > MAX_DENSE_CELLS
        let mut hash_positions = lcg_positions(100, true, [0.0; 3], [20.0; 3]);
        hash_positions.push([10_000.0, 10_000.0, 10_000.0]);
        let hash_snap = make_snap(
            hash_positions.clone(),
            true,
            BoundaryMode::SoftWall,
            [20.0, 20.0, 20.0],
        );
        let hash_grid = SpatialGrid::build(&hash_snap, None, 1.5);
        assert!(matches!(hash_grid.backend, GridBackend::Hash { .. }));
        let mut seen_hash = HashSet::new();
        hash_grid.for_each_candidate_within(hash_positions[0], radius, |j| {
            assert!(seen_hash.insert(j));
        });
        assert!(
            !seen_hash.contains(&100),
            "distant outlier in hash grid should be pruned"
        );
        for (j, &pos_j) in hash_positions.iter().enumerate() {
            let d = hash_snap.min_image_delta(pos_j, hash_positions[0]);
            let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
            if d2 < (radius as f64).powi(2) {
                assert!(seen_hash.contains(&j));
            }
        }
    }

    #[test]
    fn build_periodic_dvec3_2d_and_3d_exact_boundary_and_unwrapped() {
        let min_image = |dr: DVec3, cell: DVec3| dr - cell * (dr / cell).map(f64::round_ties_even);

        // 3D periodic cell with exact cutoff straddling faces and large unwrapped offsets
        let cell_3d = DVec3::new(10.0, 12.0, 14.0);
        let cutoff = 2.5;
        let positions_3d = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(10.0 - cutoff, 0.0, 0.0), // exact cutoff across x=0
            DVec3::new(-cutoff, 12.0, 14.0),     // negative/boundary exact cutoff
            DVec3::new(1e7 * 10.0 + 1.0, -1e7 * 12.0 + 1.0, 14.0 - 1.0), // large unwrapped
            DVec3::new(5.0, 6.0, 7.0),           // far center
        ];
        let grid_3d = PeriodicGridF64::build(
            &positions_3d,
            &(0..positions_3d.len()).collect::<Vec<_>>(),
            cell_3d,
            true,
            cutoff,
        );
        for (i, &pi) in positions_3d.iter().enumerate() {
            let mut seen = HashSet::new();
            grid_3d.for_each_candidate(pi, |j| {
                assert!(seen.insert(j));
            });
            for (j, &pj) in positions_3d.iter().enumerate() {
                let r2 = min_image(pj - pi, cell_3d).length_squared();
                if r2 <= cutoff * cutoff {
                    assert!(seen.contains(&j), "3D missed neighbor {j} for {i}");
                }
            }
        }

        // 2D periodic cell with subset
        let cell_2d = DVec3::new(10.0, 10.0, 1.0);
        let positions_2d = vec![
            DVec3::new(0.2, 0.2, 0.0),
            DVec3::new(9.8, 9.8, 0.0), // straddles (0, 0) corner, dist = sqrt(0.32)
            DVec3::new(2.7, 0.2, 0.0), // exact cutoff = 2.5 along x
            DVec3::new(5.0, 5.0, 0.0), // far
        ];
        let subset = [1usize, 2, 3];
        let grid_2d = PeriodicGridF64::build(&positions_2d, &subset, cell_2d, false, cutoff);
        let mut seen = HashSet::new();
        grid_2d.for_each_candidate(positions_2d[0], |j| {
            assert!(seen.insert(j));
        });
        assert!(!seen.contains(&0), "excluded index should not appear");
        assert!(seen.contains(&1), "corner-straddling 2D neighbor missing");
        assert!(seen.contains(&2), "exact-cutoff 2D neighbor missing");
    }
}
