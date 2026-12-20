//! Pairwise potential bitflag dispatch for cached and convenience entry evaluators.

use crate::gpu_types::{
    PairInteractionGpu, PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES,
    PAIR_MIE, PAIR_MORSE, PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};

use super::{
    buckingham, gaussian, harmonic, lennard_jones, mie_with_norm, morse, shifted_force_lj_with_cut,
    stillinger_weber_two_body, tersoff_b_ij, tersoff_simple_with_b_ij, wca, yukawa_with_shift,
    CachedPairInvariants, StillingerWeberTwoBodyParams, TersoffSimpleParams,
};

#[inline(always)]
fn accumulate_clamped(
    total_v: &mut f32,
    total_f: &mut f32,
    vf: (f32, f32),
    max_force_per_pair: f32,
) {
    *total_v += vf.0;
    *total_f += vf.1.clamp(-max_force_per_pair, max_force_per_pair);
}

#[inline(always)]
fn eval_primary_pairwise_cached(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    tersoff_b_ij: f32,
    max_force_per_pair: f32,
    total_v: &mut f32,
    total_f: &mut f32,
) {
    let flags = cache.flags;
    if flags & PAIR_LENNARD_JONES != 0 {
        let rc = entry.harm_gauss[2];
        let vf = if rc > 0.0 {
            shifted_force_lj_with_cut(
                r,
                entry.lj_wca[0],
                entry.lj_wca[1],
                rc,
                cache.lj_vc,
                cache.lj_fc,
            )
        } else {
            lennard_jones(r, entry.lj_wca[0], entry.lj_wca[1])
        };
        accumulate_clamped(total_v, total_f, vf, max_force_per_pair);
    }
    if flags & PAIR_MORSE != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            morse(r, entry.morse[0], entry.morse[1], entry.morse[2]),
            max_force_per_pair,
        );
    }
    if flags & PAIR_TERSOFF_SIMPLE != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            tersoff_simple_with_b_ij(r, tersoff_b_ij, TersoffSimpleParams::from_pair_entry(entry)),
            max_force_per_pair,
        );
    }
    if flags & PAIR_YUKAWA != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            yukawa_with_shift(
                r,
                entry.yukawa_harm[0],
                entry.yukawa_harm[1],
                entry.yukawa_harm[2],
                cache.yukawa_v_shift,
            ),
            max_force_per_pair,
        );
    }
    if flags & PAIR_WCA != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            wca(r, entry.lj_wca[2], entry.lj_wca[3]),
            max_force_per_pair,
        );
    }
}

#[inline(always)]
fn eval_secondary_pairwise_cached(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    max_force_per_pair: f32,
    total_v: &mut f32,
    total_f: &mut f32,
) {
    let flags = cache.flags;
    if flags & PAIR_BUCKINGHAM != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            buckingham(
                r,
                entry.buckingham[0],
                entry.buckingham[1],
                entry.buckingham[2],
                entry.buckingham[3],
            ),
            max_force_per_pair,
        );
    }
    if flags & PAIR_HARMONIC != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            harmonic(
                r,
                entry.yukawa_harm[3],
                entry.harm_gauss[0],
                entry.harm_gauss[1],
            ),
            max_force_per_pair,
        );
    }
    if flags & PAIR_MIE != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            mie_with_norm(
                r,
                entry.mie_gauss[0],
                entry.mie_gauss[1],
                cache.mie_n,
                cache.mie_m,
                cache.mie_c,
            ),
            max_force_per_pair,
        );
    }
    if flags & PAIR_GAUSSIAN != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            gaussian(r, entry.gaussian[0], entry.gaussian[1], entry.gaussian[2]),
            max_force_per_pair,
        );
    }
    if flags & PAIR_STILLINGER_WEBER != 0 {
        accumulate_clamped(
            total_v,
            total_f,
            stillinger_weber_two_body(r, StillingerWeberTwoBodyParams::from_pair_entry(entry)),
            max_force_per_pair,
        );
    }
}

/// Evaluates all active pairwise potentials using precomputed [`CachedPairInvariants`] and
/// hoisted Tersoff bond-order factor `b_ij`.
#[inline]
pub fn eval_pairwise_entry_cached(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r: f32,
    tersoff_b_ij: f32,
    max_force_per_pair: f32,
) -> (f32, f32) {
    if cache.flags == 0 {
        return (0.0, 0.0);
    }
    let mut total_v = 0.0f32;
    let mut total_f = 0.0f32;
    eval_primary_pairwise_cached(
        entry,
        cache,
        r,
        tersoff_b_ij,
        max_force_per_pair,
        &mut total_v,
        &mut total_f,
    );
    eval_secondary_pairwise_cached(
        entry,
        cache,
        r,
        max_force_per_pair,
        &mut total_v,
        &mut total_f,
    );
    (total_v, total_f)
}

/// Evaluates all active pairwise potentials (including SW 2-body) for a pair entry at distance `r`.
/// Returns `(potential_energy, scalar_force)` where positive `scalar_force` is repulsive along `pos_i - pos_j`.
#[inline]
pub fn eval_pairwise_entry(
    entry: &PairInteractionGpu,
    r: f32,
    local_count: f32,
    max_force_per_pair: f32,
) -> (f32, f32) {
    if entry.meta[0] == 0 {
        return (0.0, 0.0);
    }
    let cache = CachedPairInvariants::from_entry(entry);
    let b_ij = if cache.flags & PAIR_TERSOFF_SIMPLE != 0 {
        tersoff_b_ij(local_count, entry.tersoff_b[0], entry.tersoff_b[1])
    } else {
        0.0
    };
    eval_pairwise_entry_cached(entry, &cache, r, b_ij, max_force_per_pair)
}
