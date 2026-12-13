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

/// Persistent per-chunk force workspace reused across steps to avoid per-step heap
/// allocations during half-shell pairwise scatter and single-pass Stillinger-Weber apex scatter.
pub(super) struct ForceChunkScratch {
    forces: Vec<Vec3>,
    pe: Vec<f32>,
    neighbors: Vec<SwNeighbor>,
}

impl ForceChunkScratch {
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

#[inline]
fn particle_state_and_individual(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
) -> (Vec3, usize, Vec3, f32) {
    let p_i = &bufs.particles[i];
    let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
    let vel_i = Vec3::new(
        p_i.vel_inv_mass[0],
        p_i.vel_inv_mass[1],
        p_i.vel_inv_mass[2],
    );
    let type_i = p_i.meta[0] as usize;
    let (pe_ind, f_ind) = bufs
        .species_gpu
        .get(type_i)
        .map_or((0.0, Vec3::ZERO), |sp| {
            eval_individual_forces(sp, pos_i, vel_i, params.is_3d)
        });
    (pos_i, type_i, f_ind, pe_ind)
}

/// Shared per-particle full-shell force kernel evaluating individual forces and pairwise
/// interactions over the `3^d` spatial neighborhood, invoking `on_pair` for each active neighbor.
/// When `on_pair` is a no-op closure, monomorphization eliminates it with zero runtime overhead.
#[inline]
fn eval_full_shell_particle_forces<F>(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    mut on_pair: F,
) -> (Vec3, Vec3, f32, f32)
where
    F: FnMut(usize, Vec3, f32, &PairInteractionGpu),
{
    let (pos_i, type_i, mut net_force, mut pe_i) = particle_state_and_individual(i, bufs, params);
    let lc_i = bufs.aux[i].unwrapped_local[3];
    let mut virial_i = 0.0f32;

    bufs.grid.for_each_neighbor(
        bufs.particles[i].pos_radius,
        params.is_3d,
        params.is_pbc,
        |j| {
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
        },
    );

    (pos_i, net_force, pe_i, virial_i)
}

#[derive(Copy, Clone, Default)]
struct ParticleAccum {
    force: Vec3,
    pe: f32,
    virial: f32,
}

#[inline]
fn scatter_symmetric_pair(
    j: usize,
    dr: Vec3,
    r: f32,
    entry: &PairInteractionGpu,
    max_force: f32,
    acc: &mut ParticleAccum,
    scratch: &mut ForceChunkScratch,
) {
    let (v_pair, f_scalar) = eval_pairwise_entry(entry, r, 0.0, max_force);
    if f_scalar != 0.0 || v_pair != 0.0 {
        let f_vec = (dr / r) * f_scalar;
        let half_v = 0.5 * v_pair;
        acc.force += f_vec;
        acc.pe += half_v;
        scratch.forces[j] -= f_vec;
        scratch.pe[j] += half_v;
        acc.virial += r * f_scalar;
    }
}

#[inline]
fn eval_half_shell_pairwise_particle(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    scratch: &mut ForceChunkScratch,
) -> f32 {
    let (pos_i, type_i, f_ind, pe_ind) = particle_state_and_individual(i, bufs, params);
    let mut acc = ParticleAccum {
        force: f_ind,
        pe: pe_ind,
        virial: 0.0,
    };

    bufs.grid.for_each_half_shell_neighbor(
        bufs.particles[i].pos_radius,
        i,
        params.is_3d,
        params.is_pbc,
        |j| {
            let p_j = &bufs.particles[j];
            let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
            let dr = min_image_vec(pos_i, pos_j, params.box_arr, params.is_3d, params.is_pbc);
            let r2 = dr.length_squared();
            if r2 < 1e-10 {
                return;
            }
            let r = r2.sqrt();
            let type_j = p_j.meta[0] as usize;
            let pair_idx = type_i * params.n_species + type_j;
            if let Some(entry) = bufs.pair_table.get(pair_idx) {
                scatter_symmetric_pair(j, dr, r, entry, params.max_force, &mut acc, scratch);
            }
        },
    );

    scratch.forces[i] += acc.force;
    scratch.pe[i] += acc.pe;
    acc.virial
}

#[inline]
fn eval_sw_particle(
    i: usize,
    bufs: ForceBuffers<'_>,
    params: ForceEvalParams,
    symmetric_pairwise: bool,
    scratch: &mut ForceChunkScratch,
) -> f32 {
    scratch.neighbors.clear();
    let mut acc = if !symmetric_pairwise {
        let (_, force, pe, virial) =
            eval_full_shell_particle_forces(i, bufs, params, |j, dr, r, entry| {
                record_sw_neighbor(&mut scratch.neighbors, j, dr, r, entry);
            });
        ParticleAccum { force, pe, virial }
    } else {
        let (pos_i, type_i, f_ind, pe_ind) = particle_state_and_individual(i, bufs, params);
        let mut acc = ParticleAccum {
            force: f_ind,
            pe: pe_ind,
            virial: 0.0,
        };
        bufs.grid.for_each_neighbor(
            bufs.particles[i].pos_radius,
            params.is_3d,
            params.is_pbc,
            |j| {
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
                let type_j = p_j.meta[0] as usize;
                let pair_idx = type_i * params.n_species + type_j;
                if let Some(entry) = bufs.pair_table.get(pair_idx) {
                    let is_sw_pair = (entry.meta[0] & PAIR_STILLINGER_WEBER) != 0;
                    if j > i {
                        let r = r2.sqrt();
                        scatter_symmetric_pair(
                            j,
                            dr,
                            r,
                            entry,
                            params.max_force,
                            &mut acc,
                            scratch,
                        );
                        if is_sw_pair {
                            record_sw_neighbor(&mut scratch.neighbors, j, dr, r, entry);
                        }
                    } else if is_sw_pair {
                        let sig = entry.sw_two[1].max(1e-4);
                        let r_cut = entry.sw_two[2] * sig;
                        if r_cut > 0.0 && r2 < r_cut * r_cut {
                            record_sw_neighbor(&mut scratch.neighbors, j, dr, r2.sqrt(), entry);
                        }
                    }
                }
                ControlFlow::Continue(())
            },
        );
        acc
    };

    // Single-pass 3-body Stillinger-Weber: evaluate each physical triplet once at apex i
    accumulate_sw_triplets(scratch, &mut acc.force, &mut acc.pe, &mut acc.virial);

    scratch.forces[i] += acc.force;
    scratch.pe[i] += acc.pe;
    acc.virial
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
    scratch: &mut ForceChunkScratch,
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
        let has_sw = cfg.has_stillinger_weber();
        let symmetric_pairwise = !cfg.requires_local_count();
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

        // Asymmetric pairwise path (e.g. tersoff_simple where force depends on per-particle local_count):
        // keep full-shell 3^d traversal so each particle evaluates using its own local_count.
        if !has_sw && !symmetric_pairwise {
            self.compute_asymmetric_pairwise_forces(params)
        } else if !has_sw {
            self.compute_chunked_forces(params, |i, bufs, scratch| {
                eval_half_shell_pairwise_particle(i, bufs, params, scratch)
            })
        } else {
            self.compute_chunked_forces(params, |i, bufs, scratch| {
                eval_sw_particle(i, bufs, params, symmetric_pairwise, scratch)
            })
        }
    }

    fn compute_asymmetric_pairwise_forces(&mut self, params: ForceEvalParams) -> f32 {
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
                    eval_full_shell_particle_forces(i, bufs, params, |_, _, _, _| {});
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

    /// Persistent per-chunk scatter-reduce workspaces (zero steady-state allocs).
    /// Used by both the half-shell symmetric pairwise branch and the Stillinger-Weber branch.
    fn compute_chunked_forces<F>(&mut self, params: ForceEvalParams, eval_particle: F) -> f32
    where
        F: Fn(usize, ForceBuffers<'_>, &mut ForceChunkScratch) -> f32 + Sync,
    {
        let n = self.particles.len();
        let num_chunks = rayon::current_num_threads()
            .clamp(1, MAX_HISTOGRAM_CHUNKS)
            .min(n);
        let chunk_size = n.div_ceil(num_chunks);
        let actual_chunks = n.div_ceil(chunk_size);

        while self.chunk_scratch.len() < actual_chunks {
            self.chunk_scratch.push(ForceChunkScratch::new(n));
        }
        for scratch in &mut self.chunk_scratch[..actual_chunks] {
            scratch.ensure_len(n);
        }

        let bufs = ForceBuffers {
            particles: &self.particles,
            aux: &self.aux,
            species_gpu: &self.species_gpu,
            pair_table: &self.pair_table,
            grid: &self.grid,
        };

        let total_virial: f64 = self.chunk_scratch[..actual_chunks]
            .par_iter_mut()
            .enumerate()
            .map(|(chunk_idx, scratch)| {
                scratch.forces.fill(Vec3::ZERO);
                scratch.pe.fill(0.0);
                let mut chunk_virial = 0.0f64;

                let start_i = chunk_idx * chunk_size;
                let end_i = (start_i + chunk_size).min(n);

                for i in start_i..end_i {
                    let virial_i = eval_particle(i, bufs, scratch);
                    if virial_i.is_finite() {
                        chunk_virial += virial_i as f64;
                    }
                }

                chunk_virial
            })
            .sum();

        let chunk_scratch = &self.chunk_scratch[..actual_chunks];
        self.particles
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, p)| {
                let mut net_force = Vec3::ZERO;
                let mut pe_i = 0.0f32;
                for scratch in chunk_scratch {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::yaml_compat::parse_yaml_config;

    /// Reference full-shell force, potential energy, and virial evaluator over the `3^d`
    /// neighborhood (matching the pre-half-shell `compute_all_forces` semantics).
    fn reference_full_shell_forces(sim: &CpuSimulation) -> (Vec<[f32; 4]>, f32) {
        let cfg = &sim.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let has_sw = cfg.has_stillinger_weber();
        let params = ForceEvalParams {
            is_3d,
            is_pbc: cfg.simulation.boundary == BoundaryMode::Periodic,
            is_soft_wall: cfg.simulation.boundary == BoundaryMode::SoftWall,
            box_arr: cfg.simulation.size.as_array(is_3d),
            max_force: cfg.simulation.max_force.max(1e-3),
            wall_sigma: cfg.simulation.wall_sigma,
            wall_epsilon: cfg.simulation.wall_epsilon,
            n_species: sim.species_gpu.len(),
        };
        let bufs = ForceBuffers {
            particles: &sim.particles,
            aux: &sim.aux,
            species_gpu: &sim.species_gpu,
            pair_table: &sim.pair_table,
            grid: &sim.grid,
        };
        let n = sim.particles.len();
        let mut scratch = ForceChunkScratch::new(n);
        let mut total_virial = 0.0f64;

        for i in 0..n {
            scratch.neighbors.clear();
            let (_, mut net_force_i, mut pe_i, mut virial_i) =
                eval_full_shell_particle_forces(i, bufs, params, |j, dr, r, entry| {
                    if has_sw {
                        record_sw_neighbor(&mut scratch.neighbors, j, dr, r, entry);
                    }
                });
            if has_sw {
                accumulate_sw_triplets(&mut scratch, &mut net_force_i, &mut pe_i, &mut virial_i);
            }
            scratch.forces[i] += net_force_i;
            scratch.pe[i] += pe_i;
            if virial_i.is_finite() {
                total_virial += virial_i as f64;
            }
        }

        let mut out = Vec::with_capacity(n);
        for (i, p_i) in sim.particles.iter().enumerate() {
            let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
            let (f, pe) = params.finalize_force(pos_i, scratch.forces[i], scratch.pe[i]);
            out.push([f.x, f.y, f.z, pe]);
        }

        let virial = if total_virial.is_finite() {
            total_virial as f32
        } else {
            0.0
        };
        (out, virial)
    }

    fn assert_matches_reference_full_shell(label: &str, sim: &CpuSimulation, tol: f32) {
        let (ref_force_pot, ref_virial) = reference_full_shell_forces(sim);
        assert_eq!(sim.particles.len(), ref_force_pot.len());

        for (i, (p, expected)) in sim.particles.iter().zip(ref_force_pot.iter()).enumerate() {
            let f_actual = Vec3::new(p.force_pot[0], p.force_pot[1], p.force_pot[2]);
            let f_exp = Vec3::new(expected[0], expected[1], expected[2]);
            let force_scale = f_actual.length().max(f_exp.length()).max(1.0);
            let f_rel = (f_actual - f_exp).length() / force_scale;
            assert!(
                f_rel <= tol,
                "{label}: particle {i} force mismatch: actual={f_actual:?} expected={f_exp:?} rel={f_rel}"
            );

            let pe_scale = p.force_pot[3].abs().max(expected[3].abs()).max(1.0);
            let pe_rel = (p.force_pot[3] - expected[3]).abs() / pe_scale;
            assert!(
                pe_rel <= tol,
                "{label}: particle {i} pe mismatch: actual={} expected={} rel={pe_rel}",
                p.force_pot[3],
                expected[3]
            );
        }

        let vir_scale = sim.last_virial.abs().max(ref_virial.abs()).max(1.0);
        let vir_rel = (sim.last_virial - ref_virial).abs() / vir_scale;
        assert!(
            vir_rel <= tol,
            "{label}: virial mismatch: actual={} expected={} rel={vir_rel}",
            sim.last_virial,
            ref_virial
        );
    }

    #[test]
    fn half_shell_matches_full_shell_across_all_symmetric_potentials_and_sw() {
        let potential_blocks: &[(&str, &str)] = &[
            (
                "lennard_jones",
                "  lennardJones:\n    A-A: { sigma: 2.0, epsilon: 1.0 }\n    A-B: { sigma: 2.2, epsilon: 1.4 }\n    B-B: { sigma: 2.4, epsilon: 0.8 }",
            ),
            (
                "lennard_jones_shifted_force",
                "  lennardJones:\n    A-A: { sigma: 2.0, epsilon: 1.0, shiftedForceCutoff: 5.0 }\n    A-B: { sigma: 2.2, epsilon: 1.4, shiftedForceCutoff: 5.5 }\n    B-B: { sigma: 2.4, epsilon: 0.8, shiftedForceCutoff: 6.0 }",
            ),
            (
                "morse",
                "  morse:\n    A-A: { De: 2.5, a: 1.1, re: 3.0 }\n    A-B: { De: 4.0, a: 1.0, re: 3.2 }\n    B-B: { De: 1.8, a: 1.2, re: 3.4 }",
            ),
            (
                "yukawa",
                "  yukawa:\n    A-A: { strength: 8.0, kappa: 0.4, cutoff: 7.0 }\n    A-B: { strength: -10.0, kappa: 0.35, cutoff: 7.0 }\n    B-B: { strength: 6.0, kappa: 0.45, cutoff: 7.0 }",
            ),
            (
                "wca",
                "  wca:\n    A-A: { sigma: 2.2, epsilon: 1.5 }\n    A-B: { sigma: 2.4, epsilon: 1.2 }\n    B-B: { sigma: 2.6, epsilon: 1.0 }",
            ),
            (
                "buckingham",
                "  buckingham:\n    A-A: { A: 120.0, B: 2.2, C: 15.0, r_min: 0.6 }\n    A-B: { A: 140.0, B: 2.4, C: 18.0, r_min: 0.65 }\n    B-B: { A: 100.0, B: 2.0, C: 12.0, r_min: 0.55 }",
            ),
            (
                "harmonic",
                "  harmonic:\n    A-A: { k: 10.0, r0: 2.5, cutoff: 5.0 }\n    A-B: { k: 14.0, r0: 2.8, cutoff: 5.5 }\n    B-B: { k: 8.0, r0: 3.0, cutoff: 5.0 }",
            ),
            (
                "mie",
                "  mie:\n    A-A: { sigma: 2.0, epsilon: 1.2, n: 10.0, m: 5.0 }\n    A-B: { sigma: 2.2, epsilon: 1.5, n: 12.0, m: 6.0 }\n    B-B: { sigma: 2.4, epsilon: 0.9, n: 8.0, m: 4.0 }",
            ),
            (
                "gaussian",
                "  gaussian:\n    A-A: { A: 4.5, sigma: 1.5, r0: 0.0 }\n    A-B: { A: -3.5, sigma: 1.2, r0: 2.5 }\n    B-B: { A: 3.0, sigma: 1.8, r0: 1.0 }",
            ),
            (
                "stillinger_weber",
                "  stillinger_weber:\n    A-A: { epsilon: 2.168, sigma: 2.0951, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 21.0, gamma: 1.20, cosTheta0: -0.33333334 }\n    A-B: { epsilon: 1.8, sigma: 2.1, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 18.0, gamma: 1.20, cosTheta0: -0.33333334 }\n    B-B: { epsilon: 2.0, sigma: 2.0, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 20.0, gamma: 1.20, cosTheta0: -0.33333334 }",
            ),
        ];

        for &(name, interaction_block) in potential_blocks {
            for is_3d in [false, true] {
                let yaml = format!(
                    r#"
simulation:
  count: 48
  minGridSize: 6.0
  dT: 0.002
  conversionRate: 0
  maxVelocity: 10.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 24, height: 24, depth: 24 }}
particles:
  A: {{ color: "ff4444", radius: 1.0, distribution: 1 }}
  B: {{ color: "4499ff", radius: 1.1, distribution: 1 }}
interactions:
{interaction_block}
"#
                );
                let cfg = parse_yaml_config(&yaml)
                    .unwrap_or_else(|e| panic!("failed parsing {name}: {e}"));
                let mut sim = CpuSimulation::new(&cfg, 31415);
                sim.step(2);
                assert_matches_reference_full_shell(
                    &format!("{name}_{}", if is_3d { "3d" } else { "2d" }),
                    &sim,
                    1e-5,
                );
            }
        }
    }

    #[test]
    fn half_shell_matches_full_shell_on_small_grids_and_all_boundaries() {
        for is_3d in [false, true] {
            for boundary in ["periodic", "reflect", "softWall"] {
                for cell_count in 1u32..=3 {
                    let min_grid = 8.0f32;
                    let box_len = min_grid * cell_count as f32;
                    let yaml = format!(
                        r#"
simulation:
  count: 36
  minGridSize: {min_grid}
  dT: 0.002
  conversionRate: 0
  maxVelocity: 10.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: {boundary}
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: {box_len}, height: {box_len}, depth: {box_len} }}
particles:
  A: {{ color: "ff4444", radius: 1.0, distribution: 1 }}
  B: {{ color: "4499ff", radius: 1.0, distribution: 1 }}
interactions:
  morse:
    A-A: {{ De: 2.0, a: 1.1, re: 3.0 }}
    A-B: {{ De: 3.0, a: 1.0, re: 3.2 }}
    B-B: {{ De: 1.5, a: 1.2, re: 2.8 }}
"#
                    );
                    let cfg = parse_yaml_config(&yaml).unwrap();
                    let mut sim = CpuSimulation::new(&cfg, 2026);
                    assert_eq!(sim.grid.cells()[0], cell_count);
                    assert_eq!(sim.grid.cells()[1], cell_count);
                    if is_3d {
                        assert_eq!(sim.grid.cells()[2], cell_count);
                    }
                    sim.step(2);
                    let label = format!(
                        "small_grid_{}_{boundary}_cells{cell_count}",
                        if is_3d { "3d" } else { "2d" }
                    );
                    assert_matches_reference_full_shell(&label, &sim, 1e-5);
                }
            }
        }
    }

    #[test]
    fn tersoff_simple_keeps_full_shell_path_bit_identical() {
        let preset_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../presets/05_tersoff_covalent.yml");
        let yaml = std::fs::read_to_string(&preset_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", preset_path.display()));
        let cfg = parse_yaml_config(&yaml).expect("valid tersoff preset");
        assert!(cfg.requires_local_count());
        assert!(!cfg.has_stillinger_weber());

        let mut sim = CpuSimulation::new(&cfg, 42);
        sim.step(5);

        assert!(
            sim.chunk_scratch.is_empty(),
            "tersoff_simple should use the asymmetric full-shell path, not chunk_scratch"
        );

        let (ref_force_pot, ref_virial) = reference_full_shell_forces(&sim);
        assert_eq!(sim.particles.len(), ref_force_pot.len());
        for (i, (p, expected)) in sim.particles.iter().zip(ref_force_pot.iter()).enumerate() {
            for d in 0..4 {
                assert_eq!(
                    p.force_pot[d].to_bits(),
                    expected[d].to_bits(),
                    "tersoff_simple particle {i} force_pot[{d}] differed from full-shell reference"
                );
            }
        }
        assert!(
            (sim.last_virial - ref_virial).abs() <= 1e-6 * ref_virial.abs().max(1.0),
            "tersoff_simple virial mismatch: actual={} expected={}",
            sim.last_virial,
            ref_virial
        );
    }
}
