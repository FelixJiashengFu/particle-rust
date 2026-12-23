mod dispatch;
mod external;
mod pair_cache;
mod pairwise;
mod rng;
mod three_body;

pub use dispatch::{eval_pairwise_entry, eval_pairwise_entry_cached};
pub use external::{eval_individual_forces, eval_soft_wall_forces};
pub use pair_cache::{eval_pairwise_r2_fast, CachedPairInvariants, PairCutoff, TWO_POW_1_6};
pub use pairwise::{
    buckingham, gaussian, harmonic, lennard_jones, mie, mie_validated_norm, mie_with_norm, morse,
    shifted_force_lj, shifted_force_lj_with_cut, stillinger_weber_two_body, tersoff_b_ij,
    tersoff_cutoff, tersoff_simple, tersoff_simple_with_b_ij, wca, yukawa, yukawa_v_shift,
    yukawa_with_shift, StillingerWeberTwoBodyParams, TersoffSimpleParams,
};
pub use rng::{derive_rng_seed, pcg_hash, rand_f32, rand_normal2, rand_normal3, step_rng_key};
pub use three_body::{
    stillinger_weber_three_body, stillinger_weber_three_body_precomputed,
    StillingerWeberThreeBodyParams, SwPrecomputedPair,
};

/// Shared numeric guard constants mirrored in `crates/hive-gpu/src/shaders/common_physics.wgsl`.
pub const R_SAFE_MIN: f32 = 1e-4;
pub const SIGMA_RATIO_MAX: f32 = 20.0;
pub const MIE_RATIO_MIN: f32 = 1e-6;
pub const EXP_CLAMP_MIN: f32 = -60.0;
pub const EXP_CLAMP_MAX: f32 = 60.0;
pub const EXP_REPULSIVE_MAX: f32 = 30.0;
pub const TERSOFF_BZ_MIN: f32 = 1e-12;
pub const SW_S_MIN: f32 = 1e-4;
pub const SW_DENOM_EPS: f32 = -1e-3;
pub const SOFT_WALL_CLAMP_EPS: f32 = 1e-4;
pub const BUCKINGHAM_R6_MIN: f32 = 1e-18;

#[cfg(test)]
#[path = "../potentials_tests.rs"]
mod tests;
