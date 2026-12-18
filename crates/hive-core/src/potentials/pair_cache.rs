//! CPU-side pair-invariant cache and the `r^2`-only Lennard-Jones/WCA fast path.

use super::*;

/// CPU-only precomputed pair-invariant constants derived from a [`PairInteractionGpu`] entry.
///
/// Keeps [`PairInteractionGpu`] at its 240-byte WGSL ABI while allowing CPU force loops to
/// skip empty/out-of-range pairs before `sqrt()` and avoid repeating transcendental setup.
#[derive(Copy, Clone, Debug)]
pub struct CachedPairInvariants {
    pub flags: u32,
    pub r2_only: bool,
    pub max_r_cut_sq: f32,
    pub lj_sigma_sq: f32,
    pub wca_sigma_sq: f32,
    pub wca_r_cut_sq: f32,
    pub lj_vc: f32,
    pub lj_fc: f32,
    pub yukawa_v_shift: f32,
    pub mie_n: f32,
    pub mie_m: f32,
    pub mie_c: f32,
}

impl CachedPairInvariants {
    /// Precomputes CPU pair invariants and a conservative squared cutoff from `entry`.
    pub fn from_entry(entry: &PairInteractionGpu) -> Self {
        const TWO_POW_1_6: f32 = 1.122_462_1;
        let flags = entry.meta[0];
        let mut max_r_cut = 0.0f32;
        let lj_sigma_sq = entry.lj_wca[0] * entry.lj_wca[0];
        let wca_sigma_sq = entry.lj_wca[2] * entry.lj_wca[2];
        let mut wca_r_cut_sq = 0.0f32;

        let mut lj_vc = 0.0f32;
        let mut lj_fc = 0.0f32;
        if flags & PAIR_LENNARD_JONES != 0 {
            let rc = entry.harm_gauss[2];
            if rc > 0.0 {
                max_r_cut = max_r_cut.max(rc);
                let (vc, fc) = lennard_jones(rc, entry.lj_wca[0], entry.lj_wca[1]);
                lj_vc = vc;
                lj_fc = fc;
            } else {
                max_r_cut = f32::INFINITY;
            }
        }
        if flags & (PAIR_MORSE | PAIR_BUCKINGHAM | PAIR_MIE | PAIR_GAUSSIAN) != 0 {
            max_r_cut = f32::INFINITY;
        }
        if flags & PAIR_TERSOFF_SIMPLE != 0 {
            let d = entry.tersoff_b[3].max(1e-5);
            let upper = entry.tersoff_b[2] + d;
            max_r_cut = max_r_cut.max(upper.max(0.0));
        }
        let yukawa_v_shift = if flags & PAIR_YUKAWA != 0 {
            let cutoff = entry.yukawa_harm[2];
            if cutoff > 0.0 {
                max_r_cut = max_r_cut.max(cutoff);
                yukawa_v_shift(entry.yukawa_harm[0], entry.yukawa_harm[1], cutoff)
            } else {
                max_r_cut = f32::INFINITY;
                0.0
            }
        } else {
            0.0
        };
        if flags & PAIR_WCA != 0 {
            let r_cut = TWO_POW_1_6 * entry.lj_wca[2];
            if r_cut > 0.0 {
                wca_r_cut_sq = r_cut * r_cut;
                max_r_cut = max_r_cut.max(r_cut);
            }
        }
        if flags & PAIR_HARMONIC != 0 {
            let cutoff = entry.harm_gauss[1];
            if cutoff > 0.0 {
                max_r_cut = max_r_cut.max(cutoff);
            } else {
                max_r_cut = f32::INFINITY;
            }
        }
        let (mie_n, mie_m, mie_c) = if flags & PAIR_MIE != 0 {
            mie_validated_norm(entry.mie_gauss[2], entry.mie_gauss[3])
        } else {
            (12.0, 6.0, 4.0)
        };
        if flags & PAIR_STILLINGER_WEBER != 0 {
            let sig = entry.sw_two[1].max(R_SAFE_MIN);
            let r_cut = entry.sw_two[2] * sig;
            max_r_cut = max_r_cut.max(r_cut.max(0.0));
        }

        let max_r_cut_sq = if flags == 0 {
            0.0
        } else if max_r_cut.is_finite() {
            if max_r_cut > 0.0 {
                (max_r_cut * max_r_cut).next_up()
            } else {
                0.0
            }
        } else {
            f32::INFINITY
        };

        let r2_only = flags != 0
            && (flags & !(PAIR_LENNARD_JONES | PAIR_WCA)) == 0
            && entry.harm_gauss[2] <= 0.0;

        Self {
            flags,
            r2_only,
            max_r_cut_sq,
            lj_sigma_sq,
            wca_sigma_sq,
            wca_r_cut_sq,
            lj_vc,
            lj_fc,
            yukawa_v_shift,
            mie_n,
            mie_m,
            mie_c,
        }
    }
}

#[inline(always)]
fn lj_r2_unclamped(inv_r2: f32, sigma_sq: f32, epsilon: f32) -> (f32, f32) {
    const SIGMA_RATIO_SQ_MAX: f32 = SIGMA_RATIO_MAX * SIGMA_RATIO_MAX;
    let sr2 = (sigma_sq * inv_r2).min(SIGMA_RATIO_SQ_MAX);
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    let v = 4.0 * epsilon * (sr12 - sr6);
    let f_over_r = 24.0 * epsilon * (2.0 * sr12 - sr6) * inv_r2;
    (v, f_over_r)
}

/// Fast `r^2`-only pairwise evaluator for unshifted Lennard-Jones and WCA entries.
///
/// Returns `Some((potential_energy, f_over_r))` without calling `sqrt()` when
/// `r2 >= R_SAFE_MIN^2` and no component exceeds `max_force_per_pair`.
/// Returns `None` when the caller should fall back to the `r = r2.sqrt()` path.
#[inline]
pub fn eval_pairwise_r2_fast(
    entry: &PairInteractionGpu,
    cache: &CachedPairInvariants,
    r2: f32,
    max_force_per_pair: f32,
) -> Option<(f32, f32)> {
    const R_SAFE_MIN_SQ: f32 = R_SAFE_MIN * R_SAFE_MIN;
    if r2 < R_SAFE_MIN_SQ {
        return None;
    }
    let inv_r2 = 1.0 / r2;
    let max_force_sq = max_force_per_pair * max_force_per_pair;
    let mut total_v = 0.0f32;
    let mut total_f_over_r = 0.0f32;

    if cache.flags & PAIR_LENNARD_JONES != 0 {
        let (v, f_over_r) = lj_r2_unclamped(inv_r2, cache.lj_sigma_sq, entry.lj_wca[1]);
        let f_sq = f_over_r * f_over_r * r2;
        if f_sq > max_force_sq || !f_sq.is_finite() {
            return None;
        }
        total_v += v;
        total_f_over_r += f_over_r;
    }
    if cache.flags & PAIR_WCA != 0 && r2 < cache.wca_r_cut_sq {
        let (v_lj, f_over_r) = lj_r2_unclamped(inv_r2, cache.wca_sigma_sq, entry.lj_wca[3]);
        let f_sq = f_over_r * f_over_r * r2;
        if f_sq > max_force_sq || !f_sq.is_finite() {
            return None;
        }
        total_v += v_lj + entry.lj_wca[3];
        total_f_over_r += f_over_r;
    }
    Some((total_v, total_f_over_r))
}
