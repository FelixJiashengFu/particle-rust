//! Individual external fields and SoftWall boundary force evaluators.

use glam::Vec3;

use crate::gpu_types::{
    SpeciesGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX,
};

use super::wca;

/// Evaluates all 5 individual/external forces acting on a particle.
/// Returns `(potential_energy_contrib, force_vec)`.
pub fn eval_individual_forces(
    species: &SpeciesGpu,
    pos: Vec3,
    vel: Vec3,
    is_3d: bool,
) -> (f32, Vec3) {
    let flags = species.convert_meta[1] as u32;
    if flags == 0 {
        return (0.0, Vec3::ZERO);
    }
    let mass = species.phys[1];
    let charge = species.phys[3];
    let mut pe = 0.0f32;
    let mut f = Vec3::ZERO;

    if flags & INDIV_GRAVITY != 0 {
        let g = Vec3::new(
            species.gravity_vec[0],
            species.gravity_vec[1],
            species.gravity_vec[2],
        );
        let fg = g * mass;
        f += fg;
        pe -= fg.dot(pos);
    }
    if flags & INDIV_ELECTRIC != 0 {
        let e = Vec3::new(
            species.electric_vec[0],
            species.electric_vec[1],
            species.electric_vec[2],
        );
        let q = if charge.abs() > 1e-6 { charge } else { 1.0 };
        let fe = e * q;
        f += fe;
        pe -= fe.dot(pos);
    }
    if flags & INDIV_MAGNETIC != 0 {
        let b = Vec3::new(
            species.magnetic_vec[0],
            species.magnetic_vec[1],
            species.magnetic_vec[2],
        );
        let q = if charge.abs() > 1e-6 { charge } else { 1.0 };
        // Magnetic Lorentz force does zero work (no PE change)
        f += vel.cross(b) * q;
    }
    if flags & INDIV_VORTEX != 0 {
        let center = Vec3::new(
            species.vortex_params[0],
            species.vortex_params[1],
            species.vortex_params[2],
        );
        let strength = species.vortex_params[3];
        let inward = species.gravity_vec[3];
        let d = pos - center;
        // Swirl around Z axis in XY plane
        let r_xy = Vec3::new(d.x, d.y, 0.0);
        let dist2 = r_xy.length_squared().max(1.0);
        let tang = Vec3::new(-d.y, d.x, 0.0) / dist2.sqrt();
        f += tang * strength - r_xy * (inward / dist2.sqrt());
    }
    if flags & INDIV_HARMONIC_TRAP != 0 {
        let center = Vec3::new(
            species.trap_params[0],
            species.trap_params[1],
            species.trap_params[2],
        );
        let k = species.trap_params[3];
        let mut d = pos - center;
        if !is_3d {
            d.z = 0.0;
        }
        f -= d * k;
        pe += 0.5 * k * d.length_squared();
    }
    if !is_3d {
        f.z = 0.0;
    }
    (pe, f)
}

/// Evaluates SoftWall WCA boundary forces and potential energy mirroring `forces_and_step.wgsl`.
///
/// Each wall distance is floored with `dist.max(-0.09) + 0.1` and each wall's scalar force
/// is clamped to `[-max_force, max_force]` before accumulation.
/// Returns `(potential_energy, force_vec)`.
#[inline]
pub fn eval_soft_wall_forces(
    pos: Vec3,
    box_size: [f32; 3],
    is_3d: bool,
    wall_sigma: f32,
    wall_epsilon: f32,
    max_force: f32,
) -> (f32, Vec3) {
    let bx = box_size[0].max(1e-3);
    let by = box_size[1].max(1e-3);
    let bz = box_size[2].max(1e-3);
    let max_f = max_force.max(1e-3);

    let mut force = Vec3::ZERO;
    let mut pe = 0.0f32;

    let (vx0, fx0) = wca(pos.x.max(-0.09) + 0.1, wall_sigma, wall_epsilon);
    force.x += fx0.clamp(-max_f, max_f);
    pe += vx0;

    let (vx1, fx1) = wca((bx - pos.x).max(-0.09) + 0.1, wall_sigma, wall_epsilon);
    force.x -= fx1.clamp(-max_f, max_f);
    pe += vx1;

    let (vy0, fy0) = wca(pos.y.max(-0.09) + 0.1, wall_sigma, wall_epsilon);
    force.y += fy0.clamp(-max_f, max_f);
    pe += vy0;

    let (vy1, fy1) = wca((by - pos.y).max(-0.09) + 0.1, wall_sigma, wall_epsilon);
    force.y -= fy1.clamp(-max_f, max_f);
    pe += vy1;

    if is_3d {
        let (vz0, fz0) = wca(pos.z.max(-0.09) + 0.1, wall_sigma, wall_epsilon);
        force.z += fz0.clamp(-max_f, max_f);
        pe += vz0;

        let (vz1, fz1) = wca((bz - pos.z).max(-0.09) + 0.1, wall_sigma, wall_epsilon);
        force.z -= fz1.clamp(-max_f, max_f);
        pe += vz1;
    }

    (pe, force)
}
