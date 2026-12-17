use std::ops::ControlFlow;

use glam::Vec3;
use rayon::prelude::*;

use crate::config::{BoundaryMode, SimulationConfig, MAX_GRID_CELLS};
use crate::gpu_types::{AuxParticleGpu, ParticleGpu};

/// Minimum particle count to enable parallel spatial grid hashing, counting, and scatter.
/// Below this threshold, serial counting sort avoids thread synchronization overhead.
const PARALLEL_GRID_THRESHOLD: usize = 2048;

/// Upper bound on histogram chunks so `chunk_offsets` stays bounded even at `MAX_GRID_CELLS` (262,144).
pub(super) const MAX_HISTOGRAM_CHUNKS: usize = 32;

#[inline]
fn wrap_coord(x: f32, size: f32) -> f32 {
    let s = size.max(1e-3);
    let w = x - (x / s).floor() * s;
    w.clamp(0.0, (s - 1e-6).max(0.0))
}

#[inline]
pub(super) fn pos_to_cell_coords(
    pos: [f32; 4],
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> [i32; 3] {
    let px = if is_pbc {
        wrap_coord(pos[0], box_size[0])
    } else {
        pos[0]
    };
    let py = if is_pbc {
        wrap_coord(pos[1], box_size[1])
    } else {
        pos[1]
    };
    let pz = if is_3d {
        if is_pbc {
            wrap_coord(pos[2], box_size[2])
        } else {
            pos[2]
        }
    } else {
        0.0
    };

    let cx = ((px / cell_size[0]).floor() as i32).clamp(0, cells[0] as i32 - 1);
    let cy = ((py / cell_size[1]).floor() as i32).clamp(0, cells[1] as i32 - 1);
    let cz = if is_3d {
        ((pz / cell_size[2]).floor() as i32).clamp(0, cells[2] as i32 - 1)
    } else {
        0
    };
    [cx, cy, cz]
}

#[inline]
pub(crate) fn pos_to_cell_id(
    pos: [f32; 4],
    box_size: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> usize {
    let [cx, cy, cz] = pos_to_cell_coords(pos, box_size, cell_size, cells, is_3d, is_pbc);
    (cx as usize)
        + (cy as usize) * (cells[0] as usize)
        + (cz as usize) * (cells[0] as usize) * (cells[1] as usize)
}

#[inline]
pub(super) fn min_image_vec(
    a: Vec3,
    b: Vec3,
    box_arr: [f32; 3],
    inv_box: [f32; 3],
    is_3d: bool,
    is_pbc: bool,
) -> Vec3 {
    let mut d = a - b;
    if !is_3d {
        d.z = 0.0;
    }
    if is_pbc {
        d.x -= (d.x * inv_box[0]).round() * box_arr[0];
        d.y -= (d.y * inv_box[1]).round() * box_arr[1];
        if is_3d {
            d.z -= (d.z * inv_box[2]).round() * box_arr[2];
        }
    }
    d
}

/// Precomputes the 1 to 3 valid strided neighbor cell offsets along a single axis
/// without integer division, preserving exact `-1, 0, +1` (or `0`, `0, +1` for small PBC) order.
#[inline]
fn axis_neighbor_cells(coord: i32, nc: i32, stride: usize, is_pbc: bool) -> ([usize; 3], usize) {
    if is_pbc {
        if nc == 1 {
            ([0, 0, 0], 1)
        } else if nc == 2 {
            let n0 = coord as usize * stride;
            let n1 = (if coord + 1 == nc { 0 } else { coord + 1 }) as usize * stride;
            ([n0, n1, 0], 2)
        } else {
            let nm = (if coord == 0 { nc - 1 } else { coord - 1 }) as usize * stride;
            let n0 = coord as usize * stride;
            let np = (if coord + 1 == nc { 0 } else { coord + 1 }) as usize * stride;
            ([nm, n0, np], 3)
        }
    } else {
        let mut out = [0usize; 3];
        let mut len = 0usize;
        if coord > 0 {
            out[len] = (coord - 1) as usize * stride;
            len += 1;
        }
        out[len] = coord as usize * stride;
        len += 1;
        if coord + 1 < nc {
            out[len] = (coord + 1) as usize * stride;
            len += 1;
        }
        (out, len)
    }
}

/// Wrapper for a raw mutable pointer into a pre-allocated slice that is written at
/// strictly disjoint indices across Rayon worker threads.
#[derive(Copy, Clone)]
struct SendPtr<T> {
    ptr: *mut T,
    #[cfg(debug_assertions)]
    len: usize,
}

// SAFETY: Callers guarantee each thread writes only to strictly disjoint indices within `0..len`.
unsafe impl<T: Send> Send for SendPtr<T> {}
// SAFETY: Callers guarantee each thread writes only to strictly disjoint indices within `0..len`.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline]
    fn from_mut_slice(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            #[cfg(debug_assertions)]
            len: slice.len(),
        }
    }

    /// # Safety
    /// Caller must ensure `idx < len` and no other thread concurrently reads or writes `idx`.
    #[inline]
    unsafe fn write(&self, idx: usize, val: T) {
        #[cfg(debug_assertions)]
        debug_assert!(
            idx < self.len,
            "SendPtr::write out of bounds: {idx} >= {}",
            self.len
        );
        // SAFETY: Disjointness and bounds are guaranteed by caller.
        unsafe {
            self.ptr.add(idx).write(val);
        }
    }
}

/// Persistent spatial grid workspace partitioning sorted particle buffers by grid cell.
pub(super) struct SpatialGrid {
    box_size: [f32; 3],
    inv_box: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    cell_starts: Vec<u32>,
    cell_ends: Vec<u32>,
    /// Cached 3D cell coordinates `(cx, cy, cz)` for each sorted particle index.
    sorted_cell_coords: Vec<[i32; 3]>,
    /// Compact per-particle cell key (`u32`, safe since `total_cells <= MAX_GRID_CELLS`).
    keys: Vec<u32>,
    /// Per-cell counts / write cursors reused on the serial path.
    counts: Vec<u32>,
    /// Flattened per-chunk histograms / disjoint write offsets (`actual_chunks * total_cells`).
    chunk_offsets: Vec<u32>,
    /// Reusable double buffer for sorted `ParticleGpu` records.
    scratch_particles: Vec<ParticleGpu>,
    /// Reusable double buffer for sorted `AuxParticleGpu` records.
    scratch_aux: Vec<AuxParticleGpu>,
}

#[derive(Copy, Clone)]
pub(super) enum VisitOrder {
    Reactions,
    Full,
    Half(usize),
}

impl SpatialGrid {
    #[cfg(test)]
    pub(super) fn cells(&self) -> [u32; 3] {
        self.cells
    }

    #[inline]
    pub(super) fn inv_box(&self) -> [f32; 3] {
        self.inv_box
    }

    pub(super) fn new() -> Self {
        Self {
            box_size: [1.0; 3],
            inv_box: [1.0; 3],
            cell_size: [1.0; 3],
            cells: [1, 1, 1],
            cell_starts: Vec::new(),
            cell_ends: Vec::new(),
            sorted_cell_coords: Vec::new(),
            keys: Vec::new(),
            counts: Vec::new(),
            chunk_offsets: Vec::new(),
            scratch_particles: Vec::new(),
            scratch_aux: Vec::new(),
        }
    }

    pub(super) fn rebuild(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
    ) {
        self.rebuild_with_threshold(particles, aux, cfg, PARALLEL_GRID_THRESHOLD);
    }

    fn rebuild_with_threshold(
        &mut self,
        particles: &mut Vec<ParticleGpu>,
        aux: &mut Vec<AuxParticleGpu>,
        cfg: &SimulationConfig,
        parallel_threshold: usize,
    ) {
        let (cell_size, cells) = cfg.effective_grid();
        let max_cells = MAX_GRID_CELLS as usize;
        let total_cells = (cells[0] as usize)
            .checked_mul(cells[1] as usize)
            .and_then(|xy| xy.checked_mul(cells[2] as usize))
            .unwrap_or(max_cells)
            .clamp(1, max_cells);
        let n = particles.len();
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let box_size = [box_arr[0], box_arr[1], if is_3d { box_arr[2] } else { 1.0 }];

        self.box_size = box_size;
        self.inv_box = [1.0 / box_size[0], 1.0 / box_size[1], 1.0 / box_size[2]];
        self.cell_size = cell_size;
        self.cells = cells;

        if self.cell_starts.len() != total_cells {
            self.cell_starts.resize(total_cells, 0);
            self.cell_ends.resize(total_cells, 0);
            self.counts.resize(total_cells, 0);
        }
        if self.sorted_cell_coords.len() != n {
            self.sorted_cell_coords.resize(n, [0; 3]);
        }
        if self.keys.len() != n {
            self.keys.resize(n, 0);
        }
        if self.scratch_particles.len() != n {
            self.scratch_particles.resize(n, ParticleGpu::default());
        }
        if self.scratch_aux.len() != n {
            self.scratch_aux.resize(n, AuxParticleGpu::default());
        }

        if n == 0 {
            self.cell_starts.fill(0);
            self.cell_ends.fill(0);
            return;
        }

        let num_threads = rayon::current_num_threads();
        if n < parallel_threshold || num_threads <= 1 {
            self.rebuild_serial(particles, aux, total_cells, is_3d, is_pbc);
        } else {
            self.rebuild_parallel(particles, aux, total_cells, num_threads, is_3d, is_pbc);
        }

        self.populate_sorted_cell_coords(total_cells);

        std::mem::swap(particles, &mut self.scratch_particles);
        std::mem::swap(aux, &mut self.scratch_aux);
    }

    fn populate_sorted_cell_coords(&mut self, total_cells: usize) {
        let nx = self.cells[0] as i32;
        let ny = self.cells[1] as i32;
        let mut cx = 0i32;
        let mut cy = 0i32;
        let mut cz = 0i32;
        for c in 0..total_cells {
            let start = self.cell_starts[c] as usize;
            let end = self.cell_ends[c] as usize;
            if start < end {
                self.sorted_cell_coords[start..end].fill([cx, cy, cz]);
            }
            cx += 1;
            if cx == nx {
                cx = 0;
                cy += 1;
                if cy == ny {
                    cy = 0;
                    cz += 1;
                }
            }
        }
    }

    fn rebuild_serial(
        &mut self,
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        total_cells: usize,
        is_3d: bool,
        is_pbc: bool,
    ) {
        let box_size = self.box_size;
        let cell_size = self.cell_size;
        let cells = self.cells;

        self.counts.fill(0);
        for (p, key) in particles.iter().zip(self.keys.iter_mut()) {
            let cid = pos_to_cell_id(p.pos_radius, box_size, cell_size, cells, is_3d, is_pbc);
            *key = cid as u32;
            self.counts[cid] += 1;
        }

        let mut offset = 0u32;
        for c in 0..total_cells {
            self.cell_starts[c] = offset;
            offset += self.counts[c];
            self.cell_ends[c] = offset;
            // Reuse `self.counts` in place as write cursors.
            self.counts[c] = self.cell_starts[c];
        }

        for i in 0..particles.len() {
            let c = self.keys[i] as usize;
            let dst = self.counts[c] as usize;
            self.counts[c] += 1;
            self.scratch_particles[dst] = particles[i];
            self.scratch_aux[dst] = aux[i];
        }
    }

    fn rebuild_parallel(
        &mut self,
        particles: &[ParticleGpu],
        aux: &[AuxParticleGpu],
        total_cells: usize,
        num_threads: usize,
        is_3d: bool,
        is_pbc: bool,
    ) {
        let n = particles.len();
        let box_size = self.box_size;
        let cell_size = self.cell_size;
        let cells = self.cells;

        // Parallel deterministic counting sort across Rayon chunks.
        let num_chunks = num_threads.clamp(2, MAX_HISTOGRAM_CHUNKS).min(n);
        let chunk_size = n.div_ceil(num_chunks);
        let actual_chunks = n.div_ceil(chunk_size);
        let hist_len = actual_chunks * total_cells;
        if self.chunk_offsets.len() != hist_len {
            self.chunk_offsets.resize(hist_len, 0);
        }

        // Phase A: Hash particles to cell keys and build per-chunk histograms in parallel.
        particles
            .par_chunks(chunk_size)
            .zip(self.keys.par_chunks_mut(chunk_size))
            .zip(self.chunk_offsets.par_chunks_mut(total_cells))
            .for_each(|((p_chunk, key_chunk), hist)| {
                hist.fill(0);
                for (p, key) in p_chunk.iter().zip(key_chunk.iter_mut()) {
                    let cid =
                        pos_to_cell_id(p.pos_radius, box_size, cell_size, cells, is_3d, is_pbc);
                    *key = cid as u32;
                    hist[cid] += 1;
                }
            });

        // Phase B: Prefix sum across cells and chunks in chunk-index order,
        // preserving the exact deterministic particle order of serial counting sort.
        let mut offset = 0u32;
        for c in 0..total_cells {
            self.cell_starts[c] = offset;
            for chunk in 0..actual_chunks {
                let idx = chunk * total_cells + c;
                let cnt = self.chunk_offsets[idx];
                self.chunk_offsets[idx] = offset;
                offset += cnt;
            }
            self.cell_ends[c] = offset;
        }

        // Phase C: Scatter particles and aux records into disjoint destination slots in parallel.
        let dst_particles = SendPtr::from_mut_slice(&mut self.scratch_particles);
        let dst_aux = SendPtr::from_mut_slice(&mut self.scratch_aux);
        particles
            .par_chunks(chunk_size)
            .zip(aux.par_chunks(chunk_size))
            .zip(self.keys.par_chunks(chunk_size))
            .zip(self.chunk_offsets.par_chunks_mut(total_cells))
            .for_each(|(((p_chunk, a_chunk), key_chunk), offsets)| {
                for ((p, a), &key) in p_chunk.iter().zip(a_chunk.iter()).zip(key_chunk.iter()) {
                    let c = key as usize;
                    let dst = offsets[c] as usize;
                    offsets[c] += 1;
                    // SAFETY: Phase B assigns each (chunk, cell) a strictly disjoint range
                    // in `0..n` whose length equals the exact count of `key == c` in this chunk.
                    unsafe {
                        dst_particles.write(dst, *p);
                        dst_aux.write(dst, *a);
                    }
                }
            });
    }

    /// Visits every particle index `j` in the `3^d` spatial neighborhood of sorted
    /// particle `particle_idx`, stopping early if `visit` returns `ControlFlow::Break(())`.
    #[inline]
    pub(super) fn for_each_neighbor<F>(
        &self,
        particle_idx: usize,
        is_3d: bool,
        is_pbc: bool,
        order: VisitOrder,
        mut visit: F,
    ) where
        F: FnMut(usize) -> ControlFlow<()>,
    {
        let c = self.sorted_cell_coords[particle_idx];
        let nx = self.cells[0] as usize;
        let ny = self.cells[1] as usize;
        let stride_y = nx;
        let stride_z = nx * ny;
        let (xs, x_len) = axis_neighbor_cells(c[0], self.cells[0] as i32, 1, is_pbc);
        let (ys, y_len) = axis_neighbor_cells(c[1], self.cells[1] as i32, stride_y, is_pbc);
        let (zs, z_len) = if is_3d {
            axis_neighbor_cells(c[2], self.cells[2] as i32, stride_z, is_pbc)
        } else {
            ([0; 3], 1)
        };

        // Reactions consume RNG in z/y/x order. Keep x/y/z order for the
        // force and coordination sums to preserve their rounding behavior.
        let (outer, inner) = if matches!(order, VisitOrder::Reactions) {
            (&zs[..z_len], &xs[..x_len])
        } else {
            (&xs[..x_len], &zs[..z_len])
        };
        let center = (c[0] as usize) + (c[1] as usize) * stride_y + (c[2] as usize) * stride_z;
        for &a in outer {
            for &cy in &ys[..y_len] {
                let ab = a + cy;
                for &b in inner {
                    let nc = ab + b;
                    let start = match order {
                        VisitOrder::Half(_) if nc < center => continue,
                        VisitOrder::Half(i) if nc == center => i + 1,
                        _ => self.cell_starts[nc] as usize,
                    };
                    let end = self.cell_ends[nc] as usize;
                    for j in start..end {
                        if visit(j).is_break() {
                            return;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
