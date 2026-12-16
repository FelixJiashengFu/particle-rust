use std::collections::HashMap;

use hive_core::ParticleSnapshot;

use super::{axis_aabb_dist, for_each_finite_index};

pub(super) struct HashGrid {
    buckets: HashMap<(i32, i32, i32), Vec<usize>>,
}

impl HashGrid {
    pub(super) fn build(
        snapshot: &ParticleSnapshot,
        subset: Option<&[usize]>,
        cell_size: f32,
        is_3d: bool,
        count: usize,
    ) -> Self {
        let mut buckets: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::with_capacity(count);
        for_each_finite_index(snapshot, subset, is_3d, |idx, pos| {
            let key = hash_cell_key(pos, cell_size, is_3d);
            buckets.entry(key).or_default().push(idx);
        });
        Self { buckets }
    }

    pub(super) fn for_each_candidate(
        &self,
        pos: [f32; 3],
        cell_size: f32,
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let (cx, cy, cz) = hash_cell_key(pos, cell_size, is_3d);
        let z_range = if is_3d { -1..=1 } else { 0..=0 };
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
                    if let Some(list) = self.buckets.get(&(nx, ny, nz)) {
                        for &idx in list {
                            visitor(idx);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn for_each_candidate_within(
        &self,
        pos: [f32; 3],
        radius_tol: f64,
        radius_tol_sq: f64,
        cell_size: f32,
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        if self.buckets.is_empty() {
            return;
        }
        let px = pos[0] as f64;
        let py = pos[1] as f64;
        let pz = if is_3d { pos[2] as f64 } else { 0.0 };
        let cell = cell_size as f64;

        let x0_f = ((px - radius_tol) / cell).floor();
        let x1_f = ((px + radius_tol) / cell).floor();
        let y0_f = ((py - radius_tol) / cell).floor();
        let y1_f = ((py + radius_tol) / cell).floor();
        let (z0_f, z1_f) = if is_3d {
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
            nx.saturating_mul(ny).saturating_mul(nz) <= self.buckets.len() as u128
        } else {
            false
        };

        if probe_grid {
            let bounds = [
                (x0_f as i32, x1_f as i32),
                (y0_f as i32, y1_f as i32),
                (z0_f as i32, z1_f as i32),
            ];
            self.probe_within([px, py, pz], bounds, cell, radius_tol_sq, is_3d, visitor);
        } else {
            self.scan_buckets_within([px, py, pz], cell, radius_tol_sq, is_3d, visitor);
        }
    }

    fn probe_within(
        &self,
        p: [f64; 3],
        bounds: [(i32, i32); 3],
        cell: f64,
        radius_tol_sq: f64,
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        let [(x0, x1), (y0, y1), (z0, z1)] = bounds;
        for bz in z0..=z1 {
            let dz_sq = if is_3d {
                let lo = bz as f64 * cell;
                let dz = axis_aabb_dist(p[2], lo, lo + cell);
                dz * dz
            } else {
                0.0
            };
            if dz_sq > radius_tol_sq {
                continue;
            }
            for by in y0..=y1 {
                let lo = by as f64 * cell;
                let dy = axis_aabb_dist(p[1], lo, lo + cell);
                let dyz_sq = dz_sq + dy * dy;
                if dyz_sq > radius_tol_sq {
                    continue;
                }
                for bx in x0..=x1 {
                    let lo = bx as f64 * cell;
                    let dx = axis_aabb_dist(p[0], lo, lo + cell);
                    if dyz_sq + dx * dx > radius_tol_sq {
                        continue;
                    }
                    if let Some(list) = self.buckets.get(&(bx, by, bz)) {
                        for &idx in list {
                            visitor(idx);
                        }
                    }
                }
            }
        }
    }

    fn scan_buckets_within(
        &self,
        p: [f64; 3],
        cell: f64,
        radius_tol_sq: f64,
        is_3d: bool,
        visitor: &mut impl FnMut(usize),
    ) {
        for (&(bx, by, bz), list) in &self.buckets {
            let dx = hash_bucket_axis_dist(p[0], bx, cell);
            let dy = hash_bucket_axis_dist(p[1], by, cell);
            let dz = if is_3d {
                hash_bucket_axis_dist(p[2], bz, cell)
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
