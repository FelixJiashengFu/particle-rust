//! Deterministic PCG RNG helpers shared between CPU and GPU backends.

use glam::Vec3;

/// Derives the 32-bit simulation RNG seed shared between CPU and GPU backends.
#[inline]
pub fn derive_rng_seed(seed: u64) -> u32 {
    (seed as u32) ^ ((seed >> 32) as u32) ^ 0x9e37_79b9
}

/// 32-bit PCG hash matching `pcg_hash` in `common_physics.wgsl`.
#[inline]
pub fn pcg_hash(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Uniform `f32` in `[0, 1)` matching `rand_f32` in `common_physics.wgsl`.
#[inline]
pub fn rand_f32(seed: u32) -> f32 {
    (pcg_hash(seed) as f32) / 4_294_967_296.0
}

/// Pair of standard normal `f32` variates via Box-Muller matching `rand_normal2` in `common_physics.wgsl`.
#[inline]
pub fn rand_normal2(s0: u32, s1: u32) -> [f32; 2] {
    let u1 = rand_f32(s0).clamp(1e-6, 0.999_999);
    let u2 = rand_f32(s1);
    let r = (-2.0 * u1.ln()).sqrt();
    let ang = std::f32::consts::TAU * u2;
    [r * ang.cos(), r * ang.sin()]
}

/// 2D/3D standard normal vector derived from `base_seed` matching GPU Langevin noise generation.
#[inline]
pub fn rand_normal3(base_seed: u32, is_3d: bool) -> Vec3 {
    let mix0 = pcg_hash(base_seed);
    let mix1 = pcg_hash(mix0 ^ 0x9e37_79b9);
    let mix2 = pcg_hash(mix1 ^ 0x85eb_ca6b);
    let mix3 = pcg_hash(mix2 ^ 0xc2b2_ae35);
    let g01 = rand_normal2(mix0, mix1);
    let g23 = rand_normal2(mix2, mix3);
    Vec3::new(g01[0], g01[1], if is_3d { g23[0] } else { 0.0 })
}
