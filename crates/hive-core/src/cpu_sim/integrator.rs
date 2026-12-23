#![forbid(unsafe_code)]

use glam::Vec3;
use rayon::prelude::*;

use crate::config::{BoundaryMode, IntegratorMode, ThermostatMode};
use crate::potentials::{derive_rng_seed, rand_normal3, step_rng_key, SOFT_WALL_CLAMP_EPS};

use super::{clamp_vec3_finite, sanitize_vec3, CpuSimulation};

#[derive(Copy, Clone)]
struct StepParams {
    dt: f32,
    is_3d: bool,
    boundary: BoundaryMode,
    integrator: IntegratorMode,
    thermostat: ThermostatMode,
    box_arr: [f32; 3],
    target_v2: f32,
    target_strength: f32,
    dof_per_particle: f32,
    target_kt: f32,
    c1: f32,
    step_idx: u32,
    rng_key: u32,
    max_vel: f32,
    min_grid_size: f32,
}

#[inline]
fn reflect_axis(position: f32, velocity: f32, size: f32) -> (f32, f32) {
    let size = size.max(1e-3);
    let (position, velocity) = if !(position <= 0.0 || position >= size) {
        (position, velocity)
    } else if position.is_infinite() {
        (0.0, -velocity.abs())
    } else {
        let mut phase = position.abs();
        // Only multiple-crossing steps need a remainder. This comparison also
        // keeps 2*size finite for an overshoot in a very large box.
        if phase - size >= size {
            phase %= 2.0 * size;
        }
        if phase >= size {
            (size - (phase - size), -velocity.abs())
        } else {
            (phase, velocity.abs())
        }
    };
    (position.clamp(1e-5, size - 1e-5), velocity)
}

#[inline]
fn apply_boundary(
    pos: &mut Vec3,
    vel: &mut Vec3,
    unwrapped: &mut Vec3,
    boundary: BoundaryMode,
    box_arr: [f32; 3],
    is_3d: bool,
) {
    match boundary {
        BoundaryMode::Periodic => {
            pos.x = pos.x.rem_euclid(box_arr[0]);
            pos.y = pos.y.rem_euclid(box_arr[1]);
            if is_3d {
                pos.z = pos.z.rem_euclid(box_arr[2]);
            }
        }
        BoundaryMode::SoftWall => {
            let eps = SOFT_WALL_CLAMP_EPS;
            pos.x = pos.x.clamp(eps, (box_arr[0] - eps).max(eps));
            pos.y = pos.y.clamp(eps, (box_arr[1] - eps).max(eps));
            if is_3d {
                pos.z = pos.z.clamp(eps, (box_arr[2] - eps).max(eps));
            }
            *unwrapped = *pos;
        }
        BoundaryMode::Reflect => {
            for axis in 0..if is_3d { 3 } else { 2 } {
                (pos[axis], vel[axis]) = reflect_axis(pos[axis], vel[axis], box_arr[axis]);
            }
            *unwrapped = *pos;
        }
    }
}

impl CpuSimulation {
    fn build_step_params(&self) -> StepParams {
        let cfg = &self.effective_config;
        let dt = cfg.simulation.dt;
        let is_3d = cfg.simulation.three_dimensions;
        let (target_v2, target_strength) = self.effective_target_thermostat();
        let dof_per_particle = if is_3d { 3.0 } else { 2.0 };
        let target_kt = (target_v2 / dof_per_particle).max(0.0);
        let gamma = cfg.simulation.langevin_gamma.max(0.0);
        StepParams {
            dt,
            is_3d,
            boundary: cfg.simulation.boundary,
            integrator: cfg.simulation.integrator,
            thermostat: cfg.simulation.thermostat,
            box_arr: cfg.simulation.size.as_array(is_3d),
            target_v2,
            target_strength,
            dof_per_particle,
            target_kt,
            c1: (-(gamma * dt).clamp(0.0, 40.0)).exp(),
            step_idx: self.step as u32,
            rng_key: step_rng_key(derive_rng_seed(self.seed), self.step),
            max_vel: cfg.simulation.max_velocity.max(1e-3),
            min_grid_size: cfg.simulation.min_grid_size,
        }
    }

    pub(super) fn single_step(&mut self) {
        let params = self.build_step_params();

        // Stage 1: Half-step / position integration & boundary enforcement
        self.integrate_positions_and_boundaries(params);

        // Rebuild spatial hash grid after particle positions moved
        self.grid
            .rebuild(&mut self.particles, &mut self.aux, &self.effective_config);
        self.compute_local_counts();
        self.last_virial = self.compute_all_forces();

        // Stage 2: Second velocity half-step, thermostat, and velocity clamp
        self.complete_velocity_half_step(params);
        if params.integrator == IntegratorMode::VelocityVerlet {
            self.apply_thermostat(params);
        }
        let max_v = self.effective_config.simulation.max_velocity.max(1e-4);
        self.clamp_velocities(max_v);

        self.step = self.step.saturating_add(1);
        self.sim_time += params.dt as f64;

        // Spontaneous conversions and proximity pair reactions
        if self
            .effective_config
            .should_run_reactions_at_step(self.step)
            && self.apply_reactions()
        {
            // The next half-kick and snapshot must use forces for the new species.
            self.last_virial = self.compute_all_forces();
        }
    }

    fn integrate_positions_and_boundaries(&mut self, p: StepParams) {
        self.particles
            .par_iter_mut()
            .zip(self.aux.par_iter_mut())
            .for_each(|(part, aux)| {
                let mut pos = Vec3::new(part.pos_radius[0], part.pos_radius[1], part.pos_radius[2]);
                let mut vel = sanitize_vec3(Vec3::new(
                    part.vel_inv_mass[0],
                    part.vel_inv_mass[1],
                    part.vel_inv_mass[2],
                ));
                let inv_mass = part.vel_inv_mass[3];
                let force = sanitize_vec3(Vec3::new(
                    part.force_pot[0],
                    part.force_pot[1],
                    part.force_pot[2],
                ));
                let acc = force * inv_mass;
                let old_pos = pos;

                match p.integrator {
                    IntegratorMode::VelocityVerlet => {
                        vel += acc * (0.5 * p.dt);
                        pos += vel * p.dt;
                    }
                    IntegratorMode::Langevin => {
                        // BAOAB: B (half) -> A (half) -> O -> A (half)
                        vel += acc * (0.5 * p.dt);
                        vel = clamp_vec3_finite(vel, p.max_vel);
                        pos += vel * (0.5 * p.dt);
                        let sigma_v = ((1.0 - p.c1 * p.c1) * p.target_kt * inv_mass)
                            .max(0.0)
                            .sqrt();
                        let noise = rand_normal3(
                            part.meta[1] ^ p.step_idx.wrapping_mul(747_796_405) ^ p.rng_key,
                            p.is_3d,
                        );
                        vel = vel * p.c1 + noise * sigma_v;
                        vel = clamp_vec3_finite(vel, p.max_vel);
                        if !p.is_3d {
                            vel.z = 0.0;
                        }
                        pos += vel * (0.5 * p.dt);
                    }
                    IntegratorMode::Minimize => {
                        let max_disp = (p.max_vel * p.dt).min(p.min_grid_size * 0.25);
                        let disp = clamp_vec3_finite(acc * p.dt, max_disp);
                        pos += disp;
                        vel = Vec3::ZERO;
                    }
                }

                if !p.is_3d {
                    pos.z = 0.0;
                    vel.z = 0.0;
                }

                // Update continuous unwrapped position before applying periodic wrapping
                let mut unwrapped = Vec3::new(
                    aux.unwrapped_local[0],
                    aux.unwrapped_local[1],
                    aux.unwrapped_local[2],
                ) + (pos - old_pos);

                apply_boundary(
                    &mut pos,
                    &mut vel,
                    &mut unwrapped,
                    p.boundary,
                    p.box_arr,
                    p.is_3d,
                );

                part.pos_radius[0] = pos.x;
                part.pos_radius[1] = pos.y;
                part.pos_radius[2] = pos.z;
                part.vel_inv_mass[0] = vel.x;
                part.vel_inv_mass[1] = vel.y;
                part.vel_inv_mass[2] = vel.z;
                aux.unwrapped_local[0] = unwrapped.x;
                aux.unwrapped_local[1] = unwrapped.y;
                aux.unwrapped_local[2] = unwrapped.z;
            });
    }

    fn complete_velocity_half_step(&mut self, params: StepParams) {
        self.particles.par_iter_mut().for_each(|p| {
            let mut vel = sanitize_vec3(Vec3::new(
                p.vel_inv_mass[0],
                p.vel_inv_mass[1],
                p.vel_inv_mass[2],
            ));
            let inv_mass = p.vel_inv_mass[3];
            let force = sanitize_vec3(Vec3::new(p.force_pot[0], p.force_pot[1], p.force_pot[2]));
            match params.integrator {
                IntegratorMode::VelocityVerlet | IntegratorMode::Langevin => {
                    vel += force * (inv_mass * 0.5 * params.dt);
                }
                IntegratorMode::Minimize => {
                    vel = Vec3::ZERO;
                }
            }
            if !params.is_3d {
                vel.z = 0.0;
            }
            p.vel_inv_mass[0] = vel.x;
            p.vel_inv_mass[1] = vel.y;
            p.vel_inv_mass[2] = vel.z;
        });
    }

    fn apply_thermostat(&mut self, params: StepParams) {
        match params.thermostat {
            ThermostatMode::None => {}
            ThermostatMode::Berendsen => self.apply_berendsen_thermostat(params),
            ThermostatMode::Langevin => self.apply_langevin_thermostat(params),
            ThermostatMode::NoseHoover => self.apply_nose_hoover_thermostat(params),
        }
    }

    fn apply_berendsen_thermostat(&mut self, params: StepParams) {
        if params.target_strength <= 0.0 {
            return;
        }
        let (sum_v2, finite_count) = self
            .particles
            .par_iter()
            .map(|p| {
                let vx = p.vel_inv_mass[0] as f64;
                let vy = p.vel_inv_mass[1] as f64;
                let vz = p.vel_inv_mass[2] as f64;
                let v2 = vx * vx + vy * vy + vz * vz;
                if v2.is_finite() {
                    (v2, 1u64)
                } else {
                    (0.0, 0u64)
                }
            })
            .reduce(|| (0.0, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
        if !(sum_v2.is_finite() && finite_count > 0) {
            return;
        }
        let avg_v2 = (sum_v2 / (finite_count as f64)) as f32;
        if !avg_v2.is_finite() {
            return;
        }
        let factor = (1.0
            + (params.dt * params.target_strength) * (params.target_v2 / avg_v2.max(0.1) - 1.0))
            .max(0.01)
            .sqrt();
        if factor.is_finite() {
            let is_3d = params.is_3d;
            self.particles.par_iter_mut().for_each(|p| {
                p.vel_inv_mass[0] *= factor;
                p.vel_inv_mass[1] *= factor;
                if is_3d {
                    p.vel_inv_mass[2] *= factor;
                }
            });
        }
    }

    fn apply_langevin_thermostat(&mut self, params: StepParams) {
        self.particles.par_iter_mut().for_each(|p| {
            let inv_mass = p.vel_inv_mass[3];
            let sigma_v = ((1.0 - params.c1 * params.c1) * params.target_kt * inv_mass)
                .max(0.0)
                .sqrt();
            let noise = rand_normal3(
                p.meta[1]
                    ^ params.step_idx.wrapping_mul(747_796_405)
                    ^ params.rng_key
                    ^ 0x517c_c1b7,
                params.is_3d,
            );
            let mut vel = Vec3::new(p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]);
            vel = vel * params.c1 + noise * sigma_v;
            if !params.is_3d {
                vel.z = 0.0;
            }
            p.vel_inv_mass[0] = vel.x;
            p.vel_inv_mass[1] = vel.y;
            p.vel_inv_mass[2] = vel.z;
        });
    }

    fn apply_nose_hoover_thermostat(&mut self, params: StepParams) {
        let (sum_ke, finite_count) = self
            .particles
            .par_iter()
            .map(|p| {
                let vx = p.vel_inv_mass[0] as f64;
                let vy = p.vel_inv_mass[1] as f64;
                let vz = p.vel_inv_mass[2] as f64;
                let v2 = vx * vx + vy * vy + vz * vz;
                let inv_m = f64::from(p.vel_inv_mass[3]);
                let ke = 0.5 * v2 / inv_m;
                if ke.is_finite() {
                    (ke, 1u64)
                } else {
                    (0.0, 0u64)
                }
            })
            .reduce(|| (0.0, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));

        if sum_ke.is_finite() && finite_count > 0 {
            let dof = params.dof_per_particle * (finite_count as f32).max(1.0);
            let q = (dof * params.target_kt.max(0.05)) * 10.0;
            let dxi = (2.0 * (sum_ke as f32) - dof * params.target_kt) / q.max(1.0);
            if dxi.is_finite() {
                let prev_xi = if self.nose_hoover_xi.is_finite() {
                    self.nose_hoover_xi
                } else {
                    0.0
                };
                let next_xi = (prev_xi + params.dt * dxi).clamp(-10.0, 10.0);
                if next_xi.is_finite() {
                    self.nose_hoover_xi = next_xi;
                }
            }
        }

        let scale = if self.nose_hoover_xi.is_finite() {
            (-self.nose_hoover_xi * params.dt).clamp(-0.5, 0.5).exp()
        } else {
            self.nose_hoover_xi = 0.0;
            1.0
        };

        if scale.is_finite() {
            let is_3d = params.is_3d;
            self.particles.par_iter_mut().for_each(|p| {
                p.vel_inv_mass[0] *= scale;
                p.vel_inv_mass[1] *= scale;
                if is_3d {
                    p.vel_inv_mass[2] *= scale;
                }
            });
        }
    }

    fn clamp_velocities(&mut self, max_v: f32) {
        self.particles.par_iter_mut().for_each(|p| {
            let v = Vec3::new(p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]);
            let vc = clamp_vec3_finite(v, max_v);
            p.vel_inv_mass[0] = vc.x;
            p.vel_inv_mass[1] = vc.y;
            p.vel_inv_mass[2] = vc.z;
        });
    }
}
