//! Pairwise interatomic potential kernels and invariant precomputation helpers.

use crate::gpu_types::PairInteractionGpu;

use super::{
    BUCKINGHAM_R6_MIN, EXP_CLAMP_MAX, EXP_CLAMP_MIN, EXP_REPULSIVE_MAX, MIE_RATIO_MIN, R_SAFE_MIN,
    SIGMA_RATIO_MAX, SW_DENOM_EPS, SW_S_MIN, TERSOFF_BZ_MIN, TWO_POW_1_6,
};

/// Smooth Tersoff cutoff `f_c(r)` and derivative `df_c/dr`.
#[inline]
pub fn tersoff_cutoff(r: f32, cutoff_r: f32, cutoff_d: f32) -> (f32, f32) {
    let d = cutoff_d.max(1e-5);
    let lower = cutoff_r - d;
    let upper = cutoff_r + d;
    if r <= lower {
        (1.0, 0.0)
    } else if r >= upper {
        (0.0, 0.0)
    } else {
        let arg = std::f32::consts::FRAC_PI_2 * (r - cutoff_r) / d;
        let fc = 0.5 - 0.5 * arg.sin();
        let dfc = -(std::f32::consts::FRAC_PI_4 / d) * arg.cos();
        (fc, dfc)
    }
}

/// 1. Lennard-Jones 12-6 potential: `(V(r), F(r) = -dV/dr)`.
#[inline]
pub fn lennard_jones(r: f32, sigma: f32, epsilon: f32) -> (f32, f32) {
    let inv_r = 1.0 / r.max(R_SAFE_MIN);
    let sr = (sigma * inv_r).min(SIGMA_RATIO_MAX);
    let sr2 = sr * sr;
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    let v = 4.0 * epsilon * (sr12 - sr6);
    let f = 24.0 * epsilon * (2.0 * sr12 - sr6) * inv_r;
    (v, f)
}

/// Truncated, force-shifted LJ. At rc both V and -dV/dr vanish.
/// Same convention as https://docs.lammps.org/pair_lj_smooth_linear.html
#[inline]
pub fn shifted_force_lj(r: f32, sigma: f32, epsilon: f32, rc: f32) -> (f32, f32) {
    if r >= rc {
        return (0.0, 0.0);
    }
    let (vc, fc) = lennard_jones(rc, sigma, epsilon);
    shifted_force_lj_with_cut(r, sigma, epsilon, rc, vc, fc)
}

/// Truncated, force-shifted LJ using precomputed `(vc, fc) = lennard_jones(rc, sigma, epsilon)`.
#[inline]
pub fn shifted_force_lj_with_cut(
    r: f32,
    sigma: f32,
    epsilon: f32,
    rc: f32,
    vc: f32,
    fc: f32,
) -> (f32, f32) {
    if r >= rc {
        return (0.0, 0.0);
    }
    let (v, f) = lennard_jones(r, sigma, epsilon);
    (v - vc + (r - rc) * fc, f - fc)
}

/// 2. Morse potential: `V(r) = De * ((1 - exp(-a*(r - re)))^2 - 1)`, `F(r) = -dV/dr`.
#[inline]
pub fn morse(r: f32, de: f32, a: f32, re: f32) -> (f32, f32) {
    let exp_arg = (-a * (r - re)).clamp(EXP_CLAMP_MIN, EXP_REPULSIVE_MAX);
    let e = exp_arg.exp();
    let one_minus_e = 1.0 - e;
    let v = de * (one_minus_e * one_minus_e - 1.0);
    let f = -2.0 * a * de * e * one_minus_e;
    (v, f)
}

/// Precomputes the Tersoff bond-order factor `b_ij(local_count, beta, n)`.
#[inline]
pub fn tersoff_b_ij(local_count: f32, beta: f32, n: f32) -> f32 {
    let z = local_count.max(0.0);
    let n_safe = n.max(1e-3);
    let bz = beta.max(0.0) * z;
    let bz_n = if bz > TERSOFF_BZ_MIN {
        (n_safe * bz.ln()).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp()
    } else {
        0.0
    };
    (1.0 + bz_n).powf(-1.0 / (2.0 * n_safe))
}

/// Parameters for [`tersoff_simple`] and [`tersoff_simple_with_b_ij`].
#[derive(Copy, Clone, Debug)]
pub struct TersoffSimpleParams {
    pub big_a: f32,
    pub big_b: f32,
    pub lambda1: f32,
    pub lambda2: f32,
    pub beta: f32,
    pub n: f32,
    pub cutoff_r: f32,
    pub cutoff_d: f32,
}

impl TersoffSimpleParams {
    #[inline]
    pub fn from_pair_entry(entry: &PairInteractionGpu) -> Self {
        Self {
            big_a: entry.tersoff_a[0],
            big_b: entry.tersoff_a[1],
            lambda1: entry.tersoff_a[2],
            lambda2: entry.tersoff_a[3],
            beta: entry.tersoff_b[0],
            n: entry.tersoff_b[1],
            cutoff_r: entry.tersoff_b[2],
            cutoff_d: entry.tersoff_b[3],
        }
    }
}

/// Simplified Tersoff bond-order pair potential using a precomputed bond-order factor `b_ij`.
#[inline]
pub fn tersoff_simple_with_b_ij(r: f32, b_ij: f32, params: TersoffSimpleParams) -> (f32, f32) {
    let (fc, dfc) = tersoff_cutoff(r, params.cutoff_r, params.cutoff_d);
    if fc <= 0.0 && dfc == 0.0 {
        return (0.0, 0.0);
    }
    let vr = params.big_a
        * (-params.lambda1 * r)
            .clamp(EXP_CLAMP_MIN, EXP_REPULSIVE_MAX)
            .exp();
    let dvr = -params.lambda1 * vr;
    let va = -b_ij
        * params.big_b
        * (-params.lambda2 * r)
            .clamp(EXP_CLAMP_MIN, EXP_REPULSIVE_MAX)
            .exp();
    let dva = -params.lambda2 * va;

    let inner = vr + va;
    let dinner = dvr + dva;
    let v = fc * inner;
    let f = -(dfc * inner + fc * dinner);
    (v, f)
}

/// 3. Simplified Tersoff bond-order pair potential at fixed coordination `local_count`.
///
/// `V(r, z) = f_c(r) * (A exp(-lambda1 * r) - b_ij(z) * B exp(-lambda2 * r))`
/// `F(r, z) = -dV/dr|_z`.
#[inline]
pub fn tersoff_simple(r: f32, local_count: f32, params: TersoffSimpleParams) -> (f32, f32) {
    let b_ij = tersoff_b_ij(local_count, params.beta, params.n);
    tersoff_simple_with_b_ij(r, b_ij, params)
}

/// Precomputes the Yukawa cutoff potential shift `V(cutoff)` (or `0.0` if `cutoff <= 0.0`).
#[inline]
pub fn yukawa_v_shift(strength: f32, kappa: f32, cutoff: f32) -> f32 {
    if cutoff > 0.0 {
        strength * (-kappa.max(0.0) * cutoff).clamp(-60.0, 0.0).exp() / cutoff
    } else {
        0.0
    }
}

/// Screened Coulomb / Yukawa potential using a precomputed `v_shift = yukawa_v_shift(strength, kappa, cutoff)`.
#[inline]
pub fn yukawa_with_shift(
    r: f32,
    strength: f32,
    kappa: f32,
    cutoff: f32,
    v_shift: f32,
) -> (f32, f32) {
    if cutoff > 0.0 && r >= cutoff {
        return (0.0, 0.0);
    }
    let r_safe = r.max(1e-4);
    let k = kappa.max(0.0);
    let e = (-k * r_safe).clamp(-60.0, 0.0).exp();
    let vr = strength * e / r_safe;
    let f = vr * (1.0 / r_safe + k);
    (vr - v_shift, f)
}

/// 4. Screened Coulomb / Yukawa potential: `V(r) = strength * exp(-kappa * r) / r` (shifted if `cutoff > 0`).
#[inline]
pub fn yukawa(r: f32, strength: f32, kappa: f32, cutoff: f32) -> (f32, f32) {
    if cutoff > 0.0 && r >= cutoff {
        return (0.0, 0.0);
    }
    let v_shift = yukawa_v_shift(strength, kappa, cutoff);
    yukawa_with_shift(r, strength, kappa, cutoff, v_shift)
}

/// 5. Weeks-Chandler-Andersen purely repulsive potential (`r_cut = 2^(1/6) * sigma`).
#[inline]
pub fn wca(r: f32, sigma: f32, epsilon: f32) -> (f32, f32) {
    let r_cut = TWO_POW_1_6 * sigma;
    if r >= r_cut {
        return (0.0, 0.0);
    }
    let (v_lj, f_lj) = lennard_jones(r, sigma, epsilon);
    (v_lj + epsilon, f_lj)
}

/// 6. Buckingham exp-6 potential: `V(r) = A * exp(-B * r) - C / r^6`.
#[inline]
pub fn buckingham(r: f32, a: f32, b: f32, c: f32, r_min: f32) -> (f32, f32) {
    let r_safe = r.max(1e-4);
    if r_min > 0.0 && r_safe < r_min {
        let e_min = (-b * r_min).clamp(-60.0, 30.0).exp();
        let inv6_min = 1.0 / r_min.powi(6).max(BUCKINGHAM_R6_MIN);
        let v_min = a * e_min - c * inv6_min;
        let f_min = a * b * e_min - 6.0 * c * inv6_min / r_min;
        let f_wall = f_min.max(10.0) + 500.0 * (r_min - r_safe);
        let v_wall = v_min + f_min.max(10.0) * (r_min - r_safe) + 250.0 * (r_min - r_safe).powi(2);
        return (v_wall, f_wall);
    }
    let e = (-b * r_safe).clamp(-60.0, 30.0).exp();
    let inv6 = 1.0 / r_safe.powi(6).max(BUCKINGHAM_R6_MIN);
    let v = a * e - c * inv6;
    let f = a * b * e - 6.0 * c * inv6 / r_safe;
    (v, f)
}

/// 7. Harmonic spring potential: `V(r) = 0.5 * k * (r - r0)^2` inside `cutoff`.
#[inline]
pub fn harmonic(r: f32, k: f32, r0: f32, cutoff: f32) -> (f32, f32) {
    if cutoff > 0.0 && r >= cutoff {
        return (0.0, 0.0);
    }
    let dr = r - r0;
    let v = 0.5 * k * dr * dr;
    let f = -k * dr;
    (v, f)
}

/// Precomputes validated Mie exponents `(n, m)` and normalization constant `C`.
#[inline]
pub fn mie_validated_norm(n: f32, m: f32) -> (f32, f32, f32) {
    let (n, m) = if (n - m).abs() < 1e-3 || n <= 0.0 || m <= 0.0 {
        (12.0, 6.0)
    } else {
        (n, m)
    };
    let c = (n / (n - m))
        * ((m / (n - m)) * (n / m).ln())
            .clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX)
            .exp();
    (n, m, c)
}

/// Generalized Mie (n, m) potential using precomputed validated `(n, m, c)` from [`mie_validated_norm`].
#[inline]
pub fn mie_with_norm(r: f32, sigma: f32, epsilon: f32, n: f32, m: f32, c: f32) -> (f32, f32) {
    let r_safe = r.max(R_SAFE_MIN);
    let sr = (sigma / r_safe).clamp(MIE_RATIO_MIN, SIGMA_RATIO_MAX);
    let log_sr = sr.ln();
    let sr_n = (n * log_sr).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp();
    let sr_m = (m * log_sr).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp();
    let v = c * epsilon * (sr_n - sr_m);
    let f = c * epsilon * (n * sr_n - m * sr_m) / r_safe;
    (v, f)
}

/// 8. Generalized Mie (n, m) potential: `V(r) = C * eps * ((sigma/r)^n - (sigma/r)^m)`.
#[inline]
pub fn mie(r: f32, sigma: f32, epsilon: f32, n: f32, m: f32) -> (f32, f32) {
    let (n, m, c) = mie_validated_norm(n, m);
    mie_with_norm(r, sigma, epsilon, n, m, c)
}

/// 9. Gaussian potential: `V(r) = A * exp(-(r - r0)^2 / (2 * sigma^2))`.
#[inline]
pub fn gaussian(r: f32, a: f32, sigma: f32, r0: f32) -> (f32, f32) {
    let s2 = (sigma * sigma).max(1e-8);
    let d = r - r0;
    let e = (-0.5 * d * d / s2).clamp(EXP_CLAMP_MIN, 0.0).exp();
    let v = a * e;
    let f = a * (d / s2) * e;
    (v, f)
}

/// Parameters for [`stillinger_weber_two_body`].
#[derive(Copy, Clone, Debug)]
pub struct StillingerWeberTwoBodyParams {
    pub epsilon: f32,
    pub sigma: f32,
    pub a_cut: f32,
    pub big_a: f32,
    pub big_b: f32,
    pub p: f32,
    pub q: f32,
}

impl StillingerWeberTwoBodyParams {
    #[inline]
    pub fn from_pair_entry(entry: &PairInteractionGpu) -> Self {
        Self {
            epsilon: entry.sw_two[0],
            sigma: entry.sw_two[1],
            a_cut: entry.sw_two[2],
            big_a: entry.sw_two[3],
            big_b: entry.sw_three[0],
            p: entry.sw_three[1],
            q: entry.sw_three[2],
        }
    }
}

/// 10a. Stillinger-Weber 2-body term: `(V2(r), F2(r) = -dV2/dr)`.
#[inline]
pub fn stillinger_weber_two_body(r: f32, params: StillingerWeberTwoBodyParams) -> (f32, f32) {
    let sig = params.sigma.max(R_SAFE_MIN);
    let r_cut = params.a_cut * sig;
    if r >= r_cut {
        return (0.0, 0.0);
    }
    let denom = r - r_cut;
    if denom >= SW_DENOM_EPS {
        return (0.0, 0.0);
    }
    let r_safe = r.max(R_SAFE_MIN);
    let s = (r_safe / sig).max(SW_S_MIN);
    let StillingerWeberTwoBodyParams { p, q, big_b, .. } = params;
    let (sp, sq) = if p == 4.0 && q == 0.0 {
        let inv_s = 1.0 / s;
        let inv_s2 = inv_s * inv_s;
        (inv_s2 * inv_s2, 1.0)
    } else {
        let log_s = s.ln();
        (
            (-p * log_s).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp(),
            (-q * log_s).clamp(EXP_CLAMP_MIN, EXP_CLAMP_MAX).exp(),
        )
    };
    let g = big_b * sp - sq;
    let dg = (-p * big_b * (sp / s) + q * (sq / s)) / sig;
    let exp_term = (sig / denom).clamp(EXP_CLAMP_MIN, 0.0).exp();
    let dexp = exp_term * (-sig / (denom * denom));

    let pref = params.epsilon * params.big_a;
    let v = pref * g * exp_term;
    let f = -pref * (dg * exp_term + g * dexp);
    (v, f)
}
