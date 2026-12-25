#![forbid(unsafe_code)]

use std::ops::ControlFlow;

use glam::Vec3;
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

mod angular;
mod pair;
mod scatter;
mod stress;
use angular::{accumulate_sw_triplets, record_sw_neighbor, SwNeighbor};
use pair::{eval_pair_interaction, PairAccum, PairSample};
pub(super) use scatter::ForceChunkScratch;

use super::ordered_sum::fill_and_sum;
use super::spatial_grid::{min_image_vec, SpatialGrid, VisitOrder};
use super::{clamp_vec3_finite, CpuSimulation};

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
            let (bx, ib) = (params.box_arr, params.inv_box);
            let dr = min_image_vec(pos_i, pos_j, bx, ib, params.is_3d, params.is_pbc);
            let r2 = dr.length_squared();
            if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                return ControlFlow::Continue(());
            }
            eval_pair_interaction::<HALF, SW>(
                PairSample {
                    j,
                    type_j,
                    idx,
                    dr,
                    r2,
                },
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

        let total_virial = fill_and_sum(&mut self.force_scratch, &|i, force_out: &mut [f32; 4]| {
            let (pos_i, net_force, pe_i, virial_i) =
                eval_particle_forces::<false, false>(i, bufs, params, None);
            let (net_force, pe_i) = params.finalize_force(pos_i, net_force, pe_i);
            *force_out = [net_force.x, net_force.y, net_force.z, pe_i];
            if virial_i.is_finite() {
                f64::from(virial_i)
            } else {
                0.0
            }
        });

        self.particles
            .par_iter_mut()
            .zip(self.force_scratch.par_iter())
            .for_each(|(p, &force_pot)| {
                p.force_pot = force_pot;
            });

        total_virial as f32
    }
}

#[cfg(test)]
mod tests;
