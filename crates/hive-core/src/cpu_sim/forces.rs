#![forbid(unsafe_code)]

use std::ops::ControlFlow;

use glam::Vec3;
use rayon::prelude::*;

use crate::config::BoundaryMode;
use crate::gpu_types::{
    AuxParticleGpu, PairInteractionGpu, ParticleGpu, SpeciesGpu, PAIR_STILLINGER_WEBER,
};
use crate::potentials::{
    eval_individual_forces, eval_pairwise_entry, eval_soft_wall_forces,
    stillinger_weber_three_body_precomputed, tersoff_cutoff, SwPrecomputedPair,
};

use super::spatial_grid::{min_image_vec, SpatialGrid, MAX_HISTOGRAM_CHUNKS};
use super::{clamp_vec3_finite, CpuSimulation};

#[derive(Copy, Clone)]
struct SwNeighbor {
    idx: usize,
    u: Vec3,
    pre: SwPrecomputedPair,
    epsilon: f32,
    lambda: f32,
    cos_theta0: f32,
}

/// Persistent per-chunk Stillinger-Weber workspace reused across steps to avoid
/// per-step heap allocations during single-pass apex scatter.
pub(super) struct SwChunkScratch {
    forces: Vec<Vec3>,
    pe: Vec<f32>,
    neighbors: Vec<SwNeighbor>,
}

impl SwChunkScratch {
    fn new(n: usize) -> Self {
        Self {
            forces: vec![Vec3::ZERO; n],
            pe: vec![0.0; n],
            neighbors: Vec::with_capacity(32),
        }
    }

    fn ensure_len(&mut self, n: usize) {
        if self.forces.len() != n {
            self.forces.resize(n, Vec3::ZERO);
            self.pe.resize(n, 0.0);
        }
    }
}

#[derive(Copy, Clone)]
struct ForceEvalParams {
    is_3d: bool,
    is_pbc: bool,
    is_soft_wall: bool,
    box_arr: [f32; 3],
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
}

/// Shared per-particle force kernel evaluating individual forces and pairwise interactions
/// over the `3^d` spatial neighborhood, invoking `on_pair` for each active neighbor entry.
/// When `on_pair` is a no-op closure, monomorphization eliminates it with zero runtime overhead.
#[inline]
fn eval_particle_forces<F>(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    mut on_pair: F,
) -> (Vec3, Vec3, f32, f32)
where
    F: FnMut(usize, Vec3, f32, &PairInteractionGpu),
{
    let p_i = &bufs.particles[i];
    let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
    let vel_i = Vec3::new(
        p_i.vel_inv_mass[0],
        p_i.vel_inv_mass[1],
        p_i.vel_inv_mass[2],
    );
    let type_i = p_i.meta[0] as usize;
    let lc_i = bufs.aux[i].unwrapped_local[3];

    let mut net_force = Vec3::ZERO;
    let mut pe_i = 0.0f32;
    let mut virial_i = 0.0f32;

    if let Some(sp) = bufs.species_gpu.get(type_i) {
        let (pe_ind, f_ind) = eval_individual_forces(sp, pos_i, vel_i, params.is_3d);
        pe_i += pe_ind;
        net_force += f_ind;
    }

    bufs.grid
        .for_each_neighbor(p_i.pos_radius, params.is_3d, params.is_pbc, |j| {
            if j == i {
                return ControlFlow::Continue(());
            }
            let p_j = &bufs.particles[j];
            let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
            let dr = min_image_vec(pos_i, pos_j, params.box_arr, params.is_3d, params.is_pbc);
            let r2 = dr.length_squared();
            if r2 < 1e-10 {
                return ControlFlow::Continue(());
            }
            let r = r2.sqrt();
            let type_j = p_j.meta[0] as usize;
            let pair_idx = type_i * params.n_species + type_j;
            if let Some(entry) = bufs.pair_table.get(pair_idx) {
                let (v_pair, f_scalar) = eval_pairwise_entry(entry, r, lc_i, params.max_force);
                if f_scalar != 0.0 || v_pair != 0.0 {
                    net_force += (dr / r) * f_scalar;
                    pe_i += 0.5 * v_pair;
                    virial_i += 0.5 * r * f_scalar;
                }
                on_pair(j, dr, r, entry);
            }
            ControlFlow::Continue(())
        });

    (pos_i, net_force, pe_i, virial_i)
}

#[inline]
fn record_sw_neighbor(
    neighbors: &mut Vec<SwNeighbor>,
    j: usize,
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
            epsilon: entry.sw_two[0],
            lambda: entry.sw_three[3],
            cos_theta0: entry.sw_angle[1],
        });
    }
}

#[inline]
fn accumulate_sw_triplets(
    scratch: &mut SwChunkScratch,
    net_force_i: &mut Vec3,
    pe_i: &mut f32,
    virial_i: &mut f32,
) {
    let n_nb = scratch.neighbors.len();
    for a in 0..n_nb {
        let na = scratch.neighbors[a];
        for b in (a + 1)..n_nb {
            let nb = scratch.neighbors[b];
            let (v3, f_center, f_arm_a, f_arm_b) = stillinger_weber_three_body_precomputed(
                &na.pre,
                &nb.pre,
                na.epsilon,
                na.lambda,
                na.cos_theta0,
            );
            let pe_share = v3 / 3.0;
            *net_force_i += f_center;
            *pe_i += pe_share;
            scratch.forces[na.idx] += f_arm_a;
            scratch.pe[na.idx] += pe_share;
            scratch.forces[nb.idx] += f_arm_b;
            scratch.pe[nb.idx] += pe_share;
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
        let particles = &self.particles;
        let grid = &self.grid;

        self.aux.par_iter_mut().enumerate().for_each(|(i, a)| {
            let pos_i = Vec3::new(
                particles[i].pos_radius[0],
                particles[i].pos_radius[1],
                particles[i].pos_radius[2],
            );
            let mut lc = 0.0f32;
            grid.for_each_neighbor(particles[i].pos_radius, is_3d, is_pbc, |j| {
                if j == i {
                    return ControlFlow::Continue(());
                }
                let p_j = &particles[j];
                let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
                let dr = min_image_vec(pos_i, pos_j, box_arr, is_3d, is_pbc);
                let r2 = dr.length_squared();
                if r2 >= 1e-10 {
                    lc += tersoff_cutoff(r2.sqrt(), cutoff_r, cutoff_d).0;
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
            max_force: cfg.simulation.max_force.max(1e-3),
            wall_sigma: cfg.simulation.wall_sigma,
            wall_epsilon: cfg.simulation.wall_epsilon,
            n_species: self.species_gpu.len(),
        };

        if !cfg.has_stillinger_weber() {
            self.compute_pairwise_only_forces(params)
        } else {
            self.compute_sw_forces(params)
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
            grid: &self.grid,
        };

        let total_virial: f64 = self
            .force_scratch
            .par_iter_mut()
            .enumerate()
            .map(|(i, force_out)| {
                let (pos_i, net_force, pe_i, virial_i) =
                    eval_particle_forces(i, bufs, params, |_, _, _, _| {});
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

    fn compute_sw_forces(&mut self, params: ForceEvalParams) -> f32 {
        // Single-pass 3-body Stillinger-Weber with persistent per-chunk workspaces (zero steady-state allocs).
        let n = self.particles.len();
        let num_chunks = rayon::current_num_threads()
            .clamp(1, MAX_HISTOGRAM_CHUNKS)
            .min(n);
        let chunk_size = n.div_ceil(num_chunks);
        let actual_chunks = n.div_ceil(chunk_size);

        while self.sw_scratch.len() < actual_chunks {
            self.sw_scratch.push(SwChunkScratch::new(n));
        }
        for scratch in &mut self.sw_scratch[..actual_chunks] {
            scratch.ensure_len(n);
        }

        let bufs = ForceBuffers {
            particles: &self.particles,
            aux: &self.aux,
            species_gpu: &self.species_gpu,
            pair_table: &self.pair_table,
            grid: &self.grid,
        };

        let total_virial: f64 = self.sw_scratch[..actual_chunks]
            .par_iter_mut()
            .enumerate()
            .map(|(chunk_idx, scratch)| {
                scratch.forces.fill(Vec3::ZERO);
                scratch.pe.fill(0.0);
                let mut chunk_virial = 0.0f64;

                let start_i = chunk_idx * chunk_size;
                let end_i = (start_i + chunk_size).min(n);

                for i in start_i..end_i {
                    scratch.neighbors.clear();
                    let (_, mut net_force_i, mut pe_i, mut virial_i) =
                        eval_particle_forces(i, bufs, params, |j, dr, r, entry| {
                            record_sw_neighbor(&mut scratch.neighbors, j, dr, r, entry);
                        });

                    // Single-pass 3-body Stillinger-Weber: evaluate each physical triplet once at apex i
                    accumulate_sw_triplets(scratch, &mut net_force_i, &mut pe_i, &mut virial_i);

                    scratch.forces[i] += net_force_i;
                    scratch.pe[i] += pe_i;
                    if virial_i.is_finite() {
                        chunk_virial += virial_i as f64;
                    }
                }

                chunk_virial
            })
            .sum();

        let sw_scratch = &self.sw_scratch[..actual_chunks];
        self.particles
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, p)| {
                let mut net_force = Vec3::ZERO;
                let mut pe_i = 0.0f32;
                for scratch in sw_scratch {
                    net_force += scratch.forces[i];
                    pe_i += scratch.pe[i];
                }
                let pos_i = Vec3::new(p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]);
                let (f, pe) = params.finalize_force(pos_i, net_force, pe_i);
                p.force_pot = [f.x, f.y, f.z, pe];
            });

        if total_virial.is_finite() {
            total_virial as f32
        } else {
            0.0
        }
    }
}
