#![forbid(unsafe_code)]

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering};

use glam::{Vec3, Vec4};
use rayon::prelude::*;

use crate::config::{BoundaryMode, MAX_SPECIES_COUNT};
use crate::gpu_types::{
    sw_triplet_index, AuxParticleGpu, PairInteractionGpu, ParticleGpu, SpeciesGpu, SwTripletGpu,
    PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE,
};
use crate::potentials::{
    eval_individual_forces, eval_pairwise_entry_cached, eval_pairwise_r2_fast,
    eval_soft_wall_forces, stillinger_weber_three_body_precomputed, tersoff_b_ij, tersoff_cutoff,
    CachedPairInvariants, SwPrecomputedPair,
};

use super::spatial_grid::{min_image_vec, SpatialGrid, VisitOrder, MAX_HISTOGRAM_CHUNKS};
use super::{clamp_vec3_finite, CpuSimulation};

#[derive(Copy, Clone)]
struct SwNeighbor {
    idx: usize,
    type_id: usize,
    u: Vec3,
    pre: SwPrecomputedPair,
}

/// Number of particles claimed per worker from the shared dynamic tile cursor.
const FORCE_TILE_SIZE: usize = 64;

/// Persistent per-worker force workspace reused across steps to avoid per-step heap
/// allocations during half-shell pairwise scatter and single-pass Stillinger-Weber apex scatter.
pub(super) struct ForceChunkScratch {
    force_pot: Vec<Vec4>,
    neighbors: Vec<SwNeighbor>,
    dirty: bool,
}

impl ForceChunkScratch {
    fn new(n: usize) -> Self {
        Self {
            force_pot: vec![Vec4::ZERO; n],
            neighbors: Vec::with_capacity(32),
            dirty: false,
        }
    }

    fn ensure_len(&mut self, n: usize) {
        if self.force_pot.len() != n {
            self.force_pot.resize(n, Vec4::ZERO);
        }
    }
}

/// CPU-only cached pair invariants and per-species Tersoff flags synchronized with `pair_table`.
pub(super) struct CpuPairCache {
    entries: Vec<CachedPairInvariants>,
    has_tersoff: Vec<bool>,
}

impl CpuPairCache {
    pub(super) fn from_pair_table(pair_table: &[PairInteractionGpu], n_species: usize) -> Self {
        let entries: Vec<CachedPairInvariants> = pair_table
            .iter()
            .map(CachedPairInvariants::from_entry)
            .collect();
        let mut has_tersoff = vec![false; n_species];
        for (type_i, has_flag) in has_tersoff.iter_mut().enumerate() {
            let row_start = type_i * n_species;
            let row_end = (row_start + n_species).min(entries.len());
            if row_start < row_end {
                *has_flag = entries[row_start..row_end]
                    .iter()
                    .any(|c| (c.flags & PAIR_TERSOFF_SIMPLE) != 0);
            }
        }
        Self {
            entries,
            has_tersoff,
        }
    }
}

#[inline]
fn precompute_tersoff_b_row(
    pair_cache: &CpuPairCache,
    pair_table: &[PairInteractionGpu],
    type_i: usize,
    n_species: usize,
    lc_i: f32,
) -> Option<[f32; MAX_SPECIES_COUNT]> {
    if !pair_cache.has_tersoff.get(type_i).copied().unwrap_or(false) {
        return None;
    }
    let mut row = [1.0f32; MAX_SPECIES_COUNT];
    let row_start = type_i * n_species;
    let limit = n_species.min(MAX_SPECIES_COUNT);
    for (type_j, slot) in row.iter_mut().enumerate().take(limit) {
        let pair_idx = row_start + type_j;
        if let Some(entry) = pair_table.get(pair_idx) {
            if (entry.meta[0] & PAIR_TERSOFF_SIMPLE) != 0 {
                *slot = tersoff_b_ij(lc_i, entry.tersoff_b[0], entry.tersoff_b[1]);
            }
        }
    }
    Some(row)
}

#[derive(Copy, Clone)]
struct ForceEvalParams {
    is_3d: bool,
    is_pbc: bool,
    is_soft_wall: bool,
    box_arr: [f32; 3],
    inv_box: [f32; 3],
    max_force: f32,
    wall_sigma: f32,
    wall_epsilon: f32,
    n_species: usize,
}

impl ForceEvalParams {
    #[inline]
    fn finalize_force(self, pos_i: Vec3, mut net_force: Vec3, mut pe_i: f32) -> (Vec3, f32) {
        if self.is_soft_wall {
            let (wall_pe, wall_force) = eval_soft_wall_forces(
                pos_i,
                self.box_arr,
                self.is_3d,
                self.wall_sigma,
                self.wall_epsilon,
                self.max_force,
            );
            net_force += wall_force;
            pe_i += wall_pe;
        }

        if !self.is_3d {
            net_force.z = 0.0;
        }
        net_force = clamp_vec3_finite(net_force, self.max_force);
        let pe_safe = if pe_i.is_finite() { pe_i } else { 0.0 };
        (net_force, pe_safe)
    }
}

#[derive(Copy, Clone)]
struct ForceBuffers<'a> {
    particles: &'a [ParticleGpu],
    aux: &'a [AuxParticleGpu],
    species_gpu: &'a [SpeciesGpu],
    pair_table: &'a [PairInteractionGpu],
    grid: &'a SpatialGrid,
    pair_cache: &'a CpuPairCache,
    sw_triplets: &'a [SwTripletGpu],
}

struct PairAccum<'a> {
    net_force: Vec3,
    pe: f32,
    virial: f32,
    scratch: Option<&'a mut ForceChunkScratch>,
    row: Option<[f32; MAX_SPECIES_COUNT]>,
}

impl PairAccum<'_> {
    #[inline(always)]
    fn add<const HALF: bool>(&mut self, j: usize, force: Vec3, v: f32, virial_term: f32) {
        self.net_force += force;
        self.pe += 0.5 * v;
        if HALF {
            let out = self.scratch.as_deref_mut().expect("half-shell workspace");
            out.force_pot[j] += (-force).extend(0.5 * v);
            self.virial += virial_term;
        } else {
            self.virial += 0.5 * virial_term;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_pair_interaction<const HALF: bool, const SW: bool>(
    j: usize,
    type_j: usize,
    idx: usize,
    dr: Vec3,
    r2: f32,
    evaluate: bool,
    collect: bool,
    bufs: ForceBuffers<'_>,
    max_force: f32,
    acc: &mut PairAccum<'_>,
) {
    let cache = &bufs.pair_cache.entries[idx];
    let entry = &bufs.pair_table[idx];
    if cache.r2_only && !collect {
        if let Some((v, f_over_r)) = eval_pairwise_r2_fast(entry, cache, r2, max_force) {
            if f_over_r != 0.0 || v != 0.0 {
                acc.add::<HALF>(j, dr * f_over_r, v, r2 * f_over_r);
            }
            return;
        }
    }
    let r = r2.sqrt();
    if evaluate {
        let b = acc.row.as_ref().map_or(0.0, |row| row[type_j]);
        let (v, f) = eval_pairwise_entry_cached(entry, cache, r, b, max_force);
        if f != 0.0 || v != 0.0 {
            let inv_r = 1.0 / r;
            acc.add::<HALF>(j, (dr * inv_r) * f, v, r * f);
        }
    }
    if collect {
        let out = acc.scratch.as_deref_mut().expect("angular workspace");
        record_sw_neighbor(&mut out.neighbors, j, type_j, dr, r, entry);
    }
}

/// Symmetric interactions evaluate each pair once, scattering its opposite
/// force into the chunk workspace. Directional Tersoff pairs use a full shell.
/// Angular forces need both arms around each apex even in the symmetric case.
#[inline]
fn eval_particle_forces<const HALF: bool, const SW: bool>(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    scratch: Option<&mut ForceChunkScratch>,
) -> (Vec3, Vec3, f32, f32) {
    let p_i = &bufs.particles[i];
    let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
    let vel_i = Vec3::new(
        p_i.vel_inv_mass[0],
        p_i.vel_inv_mass[1],
        p_i.vel_inv_mass[2],
    );
    let type_i = p_i.meta[0] as usize;
    let lc_i = bufs.aux[i].unwrapped_local[3];

    let mut acc = PairAccum {
        net_force: Vec3::ZERO,
        pe: 0.0f32,
        virial: 0.0f32,
        scratch,
        row: precompute_tersoff_b_row(
            bufs.pair_cache,
            bufs.pair_table,
            type_i,
            params.n_species,
            lc_i,
        ),
    };

    if let Some(sp) = bufs.species_gpu.get(type_i) {
        let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, params.is_3d);
        acc.pe += pe_ind;
        acc.net_force += f_ind;
    }

    let order = if HALF && !SW {
        VisitOrder::Half(i)
    } else {
        VisitOrder::Full
    };
    bufs.grid
        .for_each_neighbor(i, params.is_3d, params.is_pbc, order, |j| {
            if i == j {
                return ControlFlow::Continue(());
            }
            let p_j = &bufs.particles[j];
            let type_j = p_j.meta[0] as usize;
            if type_i >= params.n_species || type_j >= params.n_species {
                return ControlFlow::Continue(());
            }
            let idx = type_i * params.n_species + type_j;
            let cache = &bufs.pair_cache.entries[idx];
            let evaluate = !HALF || j > i;
            let collect = SW && cache.flags & PAIR_STILLINGER_WEBER != 0;
            if cache.flags == 0 || (!evaluate && !collect) {
                return ControlFlow::Continue(());
            }
            let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
            let dr = min_image_vec(
                pos_i,
                pos_j,
                params.box_arr,
                params.inv_box,
                params.is_3d,
                params.is_pbc,
            );
            let r2 = dr.length_squared();
            if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                return ControlFlow::Continue(());
            }
            eval_pair_interaction::<HALF, SW>(
                j,
                type_j,
                idx,
                dr,
                r2,
                evaluate,
                collect,
                bufs,
                params.max_force,
                &mut acc,
            );
            ControlFlow::Continue(())
        });
    if SW {
        accumulate_sw_triplets(
            acc.scratch.expect("angular workspace"),
            bufs,
            type_i,
            params.n_species,
            &mut acc.net_force,
            &mut acc.pe,
            &mut acc.virial,
        );
    }
    (pos_i, acc.net_force, acc.pe, acc.virial)
}
#[inline]
fn record_sw_neighbor(
    neighbors: &mut Vec<SwNeighbor>,
    j: usize,
    type_id: usize,
    dr: Vec3,
    r: f32,
    entry: &PairInteractionGpu,
) {
    if (entry.meta[0] & PAIR_STILLINGER_WEBER) == 0 {
        return;
    }
    let u = -dr;
    if let Some(pre) =
        SwPrecomputedPair::new(u, r, entry.sw_two[1], entry.sw_two[2], entry.sw_angle[0])
    {
        neighbors.push(SwNeighbor {
            idx: j,
            u,
            pre,
            type_id,
        });
    }
}

#[inline]
fn accumulate_sw_triplets(
    scratch: &mut ForceChunkScratch,
    bufs: ForceBuffers<'_>,
    type_i: usize,
    n_species: usize,
    net_force_i: &mut Vec3,
    pe_i: &mut f32,
    virial_i: &mut f32,
) {
    let n_nb = scratch.neighbors.len();
    for a in 0..n_nb {
        let na = scratch.neighbors[a];
        for b in (a + 1)..n_nb {
            let nb = scratch.neighbors[b];
            let Some(&triplet) = bufs
                .sw_triplets
                .get(sw_triplet_index(type_i, na.type_id, nb.type_id, n_species))
            else {
                continue;
            };
            if triplet.params[3] <= 0.0 {
                continue;
            }
            let (v3, f_center, f_arm_a, f_arm_b) = stillinger_weber_three_body_precomputed(
                &na.pre,
                &nb.pre,
                triplet.params[0],
                triplet.params[1],
                triplet.params[2],
            );
            let pe_share = v3 / 3.0;
            *net_force_i += f_center;
            *pe_i += pe_share;
            scratch.force_pot[na.idx] += f_arm_a.extend(pe_share);
            scratch.force_pot[nb.idx] += f_arm_b.extend(pe_share);
            *virial_i += na.u.dot(f_arm_a) + nb.u.dot(f_arm_b);
        }
    }
}

impl CpuSimulation {
    pub(super) fn compute_local_counts(&mut self) {
        let cfg = &self.effective_config;
        if !cfg.requires_local_count() {
            return;
        }
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let cutoff_r = cfg.simulation.cutoff_r;
        let cutoff_d = cfg.simulation.cutoff_d;
        let d = cutoff_d.max(1e-5);
        let lower = cutoff_r - d;
        let upper = cutoff_r + d;
        let lower_sq = if lower > 0.0 {
            (lower * lower).next_down()
        } else {
            0.0
        };
        let upper_sq = if upper > 0.0 {
            (upper * upper).next_up()
        } else {
            0.0
        };
        let particles = &self.particles;
        let grid = &self.grid;
        let inv_box = grid.inv_box();

        self.aux.par_iter_mut().enumerate().for_each(|(i, a)| {
            let pos_i = Vec3::new(
                particles[i].pos_radius[0],
                particles[i].pos_radius[1],
                particles[i].pos_radius[2],
            );
            let mut lc = 0.0f32;
            grid.for_each_neighbor(i, is_3d, is_pbc, VisitOrder::Full, |j| {
                if j == i {
                    return ControlFlow::Continue(());
                }
                let p_j = &particles[j];
                let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
                let dr = min_image_vec(pos_i, pos_j, box_arr, inv_box, is_3d, is_pbc);
                let r2 = dr.length_squared();
                if r2 >= 1e-10 && r2 <= upper_sq {
                    lc += if lower > 0.0 && r2 <= lower_sq {
                        1.0
                    } else {
                        tersoff_cutoff(r2.sqrt(), cutoff_r, cutoff_d).0
                    };
                }
                ControlFlow::Continue(())
            });
            a.unwrapped_local[3] = lc;
        });
    }

    pub(super) fn compute_all_forces(&mut self) -> f32 {
        if self.particles.is_empty() {
            return 0.0;
        }

        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let params = ForceEvalParams {
            is_3d,
            is_pbc: cfg.simulation.boundary == BoundaryMode::Periodic,
            is_soft_wall: cfg.simulation.boundary == BoundaryMode::SoftWall,
            box_arr: cfg.simulation.size.as_array(is_3d),
            inv_box: self.grid.inv_box(),
            max_force: cfg.simulation.max_force.max(1e-3),
            wall_sigma: cfg.simulation.wall_sigma,
            wall_epsilon: cfg.simulation.wall_epsilon,
            n_species: self.species_gpu.len(),
        };

        match (cfg.requires_local_count(), cfg.has_stillinger_weber()) {
            (true, false) => self.compute_pairwise_only_forces(params),
            (false, false) => self.compute_scattered_forces::<true, false>(params),
            (false, true) => self.compute_scattered_forces::<true, true>(params),
            (true, true) => self.compute_scattered_forces::<false, true>(params),
        }
    }

    fn compute_pairwise_only_forces(&mut self, params: ForceEvalParams) -> f32 {
        let n = self.particles.len();
        if self.force_scratch.len() != n {
            self.force_scratch.resize(n, [0.0; 4]);
        }

        let bufs = ForceBuffers {
            particles: &self.particles,
            aux: &self.aux,
            species_gpu: &self.species_gpu,
            pair_table: &self.pair_table,
            pair_cache: &self.pair_cache,
            sw_triplets: &self.sw_triplets,
            grid: &self.grid,
        };

        let total_virial: f64 = self
            .force_scratch
            .par_iter_mut()
            .enumerate()
            .map(|(i, force_out)| {
                let (pos_i, net_force, pe_i, virial_i) =
                    eval_particle_forces::<false, false>(i, bufs, params, None);
                let (net_force, pe_i) = params.finalize_force(pos_i, net_force, pe_i);
                *force_out = [net_force.x, net_force.y, net_force.z, pe_i];
                if virial_i.is_finite() {
                    virial_i as f64
                } else {
                    0.0
                }
            })
            .sum();

        self.particles
            .par_iter_mut()
            .zip(self.force_scratch.par_iter())
            .for_each(|(p, &force_pot)| {
                p.force_pot = force_pot;
            });

        total_virial as f32
    }

    fn compute_scattered_forces<const HALF: bool, const SW: bool>(
        &mut self,
        params: ForceEvalParams,
    ) -> f32 {
        // Single-pass 3-body Stillinger-Weber / half-shell pairwise scatter with persistent
        // packed Vec4 per-worker workspaces, dynamic tile stealing, and fused zeroing reduction.
        let n = self.particles.len();
        let worker_count = rayon::current_num_threads()
            .clamp(1, MAX_HISTOGRAM_CHUNKS)
            .min(n.div_ceil(FORCE_TILE_SIZE));

        while self.chunk_scratch.len() < worker_count {
            self.chunk_scratch.push(ForceChunkScratch::new(n));
        }
        for scratch in &mut self.chunk_scratch[..worker_count] {
            scratch.ensure_len(n);
        }

        let bufs = ForceBuffers {
            particles: &self.particles,
            aux: &self.aux,
            species_gpu: &self.species_gpu,
            pair_table: &self.pair_table,
            pair_cache: &self.pair_cache,
            sw_triplets: &self.sw_triplets,
            grid: &self.grid,
        };

        let next_tile = AtomicUsize::new(0);
        let total_virial: f64 = self.chunk_scratch[..worker_count]
            .par_iter_mut()
            .map(|scratch| {
                if scratch.dirty {
                    scratch.force_pot.fill(Vec4::ZERO);
                }
                scratch.dirty = true;
                let mut chunk_virial = 0.0f64;

                loop {
                    let start_i = next_tile.fetch_add(FORCE_TILE_SIZE, Ordering::Relaxed);
                    if start_i >= n {
                        break;
                    }
                    let end_i = (start_i + FORCE_TILE_SIZE).min(n);

                    for i in start_i..end_i {
                        scratch.neighbors.clear();
                        let (_, net_force_i, pe_i, virial_i) =
                            eval_particle_forces::<HALF, SW>(i, bufs, params, Some(scratch));

                        scratch.force_pot[i] += net_force_i.extend(pe_i);
                        if virial_i.is_finite() {
                            chunk_virial += virial_i as f64;
                        }
                    }
                }

                chunk_virial
            })
            .sum();

        let mut scratch_slices: [&mut [Vec4]; MAX_HISTOGRAM_CHUNKS] =
            std::array::from_fn(|_| &mut [][..]);
        for (slot, scratch) in scratch_slices
            .iter_mut()
            .zip(self.chunk_scratch[..worker_count].iter_mut())
        {
            *slot = &mut scratch.force_pot[..n];
        }
        let min_block = if worker_count <= 1 {
            n
        } else {
            (n / (worker_count * 4)).clamp(64, 512)
        };
        reduce_and_zero_blocks(
            &mut self.particles,
            &mut scratch_slices[..worker_count],
            params,
            min_block,
        );
        for scratch in &mut self.chunk_scratch[..worker_count] {
            scratch.dirty = false;
        }

        if total_virial.is_finite() {
            total_virial as f32
        } else {
            0.0
        }
    }
}

/// Recursively splits `particles` and each worker's `force_pot` slice into aligned mutable blocks
/// without heap allocations, summing worker contributions and zeroing each read slot in place.
fn reduce_and_zero_blocks(
    particles: &mut [ParticleGpu],
    scratches: &mut [&mut [Vec4]],
    params: ForceEvalParams,
    min_block: usize,
) {
    let len = particles.len();
    if len <= min_block {
        if let [buf] = scratches {
            for (p, slot) in particles.iter_mut().zip(buf.iter_mut()) {
                let acc = *slot;
                *slot = Vec4::ZERO;
                let pos_i = Vec3::new(p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]);
                let (f, pe) = params.finalize_force(pos_i, acc.truncate(), acc.w);
                p.force_pot = [f.x, f.y, f.z, pe];
            }
            return;
        }

        for (i, p) in particles.iter_mut().enumerate() {
            let mut acc = Vec4::ZERO;
            for buf in scratches.iter_mut() {
                acc += buf[i];
                buf[i] = Vec4::ZERO;
            }
            let pos_i = Vec3::new(p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]);
            let (f, pe) = params.finalize_force(pos_i, acc.truncate(), acc.w);
            p.force_pot = [f.x, f.y, f.z, pe];
        }
        return;
    }

    let mid = len / 2;
    let (p_left, p_right) = particles.split_at_mut(mid);
    let mut left_bufs: [&mut [Vec4]; MAX_HISTOGRAM_CHUNKS] = std::array::from_fn(|_| &mut [][..]);
    let mut right_bufs: [&mut [Vec4]; MAX_HISTOGRAM_CHUNKS] = std::array::from_fn(|_| &mut [][..]);
    let count = scratches.len();
    for (idx, slice) in scratches.iter_mut().enumerate() {
        let full = std::mem::take(slice);
        let (l, r) = full.split_at_mut(mid);
        left_bufs[idx] = l;
        right_bufs[idx] = r;
    }

    rayon::join(
        || reduce_and_zero_blocks(p_left, &mut left_bufs[..count], params, min_block),
        || reduce_and_zero_blocks(p_right, &mut right_bufs[..count], params, min_block),
    );
}
#[cfg(test)]
mod tests;
