#![forbid(unsafe_code)]

use std::ops::ControlFlow;

use glam::Vec3;

use crate::config::BoundaryMode;
use crate::gpu_types::{ParticleGpu, SpeciesGpu};
use crate::potentials::{derive_rng_seed, rand_f32, step_rng_key};

use super::spatial_grid::{min_image_vec, VisitOrder};
use super::CpuSimulation;

#[inline]
fn set_particle_species(
    particles: &mut [ParticleGpu],
    species_gpu: &[SpeciesGpu],
    idx: usize,
    new_type: u32,
) {
    if let Some(sp) = species_gpu.get(new_type as usize) {
        particles[idx].meta[0] = new_type;
        particles[idx].pos_radius[3] = sp.phys[0];
        particles[idx].vel_inv_mass[3] = sp.phys[2];
    }
}

impl CpuSimulation {
    pub(super) fn apply_reactions(&mut self) -> bool {
        let n = self.particles.len();
        // Reactions run at the end of step `step_idx` (matching GPU `uniforms.modes.z`).
        let step = self.step.saturating_sub(1);
        let step_idx = step as u32;
        let rng_key = step_rng_key(derive_rng_seed(self.seed), step);
        let mut claimed = vec![false; n];

        let pair_changed = self.apply_pair_reactions(&mut claimed, step_idx, rng_key);
        let conv_changed = self.apply_spontaneous_conversions(&claimed, step_idx, rng_key);
        pair_changed || conv_changed
    }

    fn apply_pair_reactions(&mut self, claimed: &mut [bool], step_idx: u32, rng_key: u32) -> bool {
        if self.reactions_gpu.is_empty() {
            return false;
        }
        let cfg = &self.effective_config;
        let is_3d = cfg.simulation.three_dimensions;
        let is_pbc = cfg.simulation.boundary == BoundaryMode::Periodic;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let grid = &self.grid;
        let inv_box = grid.inv_box();
        let species_gpu = &self.species_gpu;
        let reactions_gpu = &self.reactions_gpu;
        let particles = &mut self.particles;
        let n = particles.len();
        let mut species_changed = false;

        for i in 0..n {
            if claimed[i] {
                continue;
            }
            let p_i = particles[i];
            let pos_i = Vec3::new(p_i.pos_radius[0], p_i.pos_radius[1], p_i.pos_radius[2]);
            let vel_i = Vec3::new(
                p_i.vel_inv_mass[0],
                p_i.vel_inv_mass[1],
                p_i.vel_inv_mass[2],
            );
            let ti = p_i.meta[0];
            let mut salt = 1u32;

            grid.for_each_neighbor(i, is_3d, is_pbc, VisitOrder::Reactions, |j| {
                if j <= i || claimed[j] {
                    return ControlFlow::Continue(());
                }
                let p_j = particles[j];
                let tj = p_j.meta[0];
                let pos_j = Vec3::new(p_j.pos_radius[0], p_j.pos_radius[1], p_j.pos_radius[2]);
                let dr = min_image_vec(pos_i, pos_j, box_arr, inv_box, is_3d, is_pbc);
                let d2 = dr.length_squared();

                for rxn in reactions_gpu {
                    let forward = rxn.types[0] == ti && rxn.types[1] == tj;
                    let swapped = rxn.types[1] == ti && rxn.types[0] == tj;
                    if (!forward && !swapped) || d2 > rxn.params[0] * rxn.params[0] {
                        continue;
                    }
                    if rxn.params[2] > 0.0 {
                        let vel_j = Vec3::new(
                            p_j.vel_inv_mass[0],
                            p_j.vel_inv_mass[1],
                            p_j.vel_inv_mass[2],
                        );
                        let inv_reduced_mass = p_i.vel_inv_mass[3] + p_j.vel_inv_mass[3];
                        let ke_rel = 0.5 * (vel_i - vel_j).length_squared() / inv_reduced_mass;
                        if ke_rel < rxn.params[2] {
                            continue;
                        }
                    }
                    salt = salt.wrapping_add(1);
                    let u = rand_f32(
                        p_i.meta[1]
                            ^ p_j.meta[1].wrapping_mul(1_664_525)
                            ^ step_idx.wrapping_mul(747_796_405)
                            ^ rng_key
                            ^ salt,
                    );
                    if rxn.params[1] > 0.0 && u <= rxn.params[1] {
                        let (new_ti, new_tj) = if forward {
                            (rxn.types[2], rxn.types[3])
                        } else {
                            (rxn.types[3], rxn.types[2])
                        };
                        species_changed |= new_ti != ti || new_tj != tj;
                        claimed[i] = true;
                        claimed[j] = true;
                        set_particle_species(particles, species_gpu, i, new_ti);
                        set_particle_species(particles, species_gpu, j, new_tj);
                        return ControlFlow::Break(());
                    }
                }
                ControlFlow::Continue(())
            });
        }

        species_changed
    }

    fn apply_spontaneous_conversions(
        &mut self,
        claimed: &[bool],
        step_idx: u32,
        rng_key: u32,
    ) -> bool {
        let species_gpu = &self.species_gpu;
        let particles = &mut self.particles;
        let mut species_changed = false;

        for (i, &is_claimed) in claimed.iter().enumerate() {
            if is_claimed {
                continue;
            }
            let ti = particles[i].meta[0] as usize;
            if let Some(sp) = species_gpu.get(ti) {
                let target = sp.convert_meta[0];
                let chance = sp.convert_params[0];
                if target >= 0 && chance > 0.0 {
                    let u = rand_f32(
                        particles[i].meta[1]
                            ^ step_idx.wrapping_mul(2_654_435_761)
                            ^ rng_key
                            ^ 0x6c07_8965,
                    );
                    if u <= chance {
                        species_changed |= target as usize != ti;
                        set_particle_species(particles, species_gpu, i, target as u32);
                    }
                }
            }
        }

        species_changed
    }
}
