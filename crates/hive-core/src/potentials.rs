use glam::Vec3;

use crate::gpu_types::{
    PairInteractionGpu, SpeciesGpu, INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP,
    INDIV_MAGNETIC, INDIV_VORTEX, PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC,
    PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE, PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA,
    PAIR_YUKAWA,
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

/// Simplified Tersoff bond-order pair potential using a precomputed bond-order factor `b_ij`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn tersoff_simple_with_b_ij(
    r: f32,
    b_ij: f32,
    big_a: f32,
    big_b: f32,
    lambda1: f32,
    lambda2: f32,
    cutoff_r: f32,
    cutoff_d: f32,
) -> (f32, f32) {
    let (fc, dfc) = tersoff_cutoff(r, cutoff_r, cutoff_d);
    if fc <= 0.0 && dfc == 0.0 {
        return (0.0, 0.0);
    }
    let vr = big_a * (-lambda1 * r).clamp(EXP_CLAMP_MIN, EXP_REPULSIVE_MAX).exp();
    let dvr = -lambda1 * vr;
    let va = -b_ij * big_b * (-lambda2 * r).clamp(EXP_CLAMP_MIN, EXP_REPULSIVE_MAX).exp();
    let dva = -lambda2 * va;

    let inner = vr + va;
    let dinner = dvr + dva;
    let v = fc * inner;
    let f = -(dfc * inner + fc * dinner);
    (v, f)
}
/// Parameters for [`tersoff_simple`].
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

/// 3. Simplified Tersoff bond-order pair potential at fixed coordination `local_count`.
///
/// `V(r, z) = f_c(r) * (A exp(-lambda1 * r) - b_ij(z) * B exp(-lambda2 * r))`
/// `F(r, z) = -dV/dr|_z`.
#[inline]
pub fn tersoff_simple(r: f32, local_count: f32, params: TersoffSimpleParams) -> (f32, f32) {
    let (fc, dfc) = tersoff_cutoff(r, params.cutoff_r, params.cutoff_d);
    if fc <= 0.0 && dfc == 0.0 {
        return (0.0, 0.0);
    }
    let b_ij = tersoff_b_ij(local_count, params.beta, params.n);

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
    // 2^(1/6) = 1.122462048309373
    const TWO_POW_1_6: f32 = 1.122_462_1;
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

/// Parameters for [`stillinger_weber_three_body`].
#[derive(Copy, Clone, Debug)]
pub struct StillingerWeberThreeBodyParams {
    pub epsilon: f32,
    pub sigma: f32,
    pub a_cut: f32,
    pub lambda: f32,
    pub gamma: f32,
    pub cos_theta0: f32,
}

/// 10b. Stillinger-Weber 3-body angular term for apex `i` with neighbors `j` (`u = x_j - x_i`)
/// and `k` (`v = x_k - x_i`).
/// Returns `(V3, force_on_i, force_on_j, force_on_k)`.
#[inline]
pub fn stillinger_weber_three_body(
    u: Vec3,
    v: Vec3,
    params: StillingerWeberThreeBodyParams,
) -> (f32, Vec3, Vec3, Vec3) {
    let sig = params.sigma.max(1e-4);
    let r_cut = params.a_cut * sig;
    let r_ij = u.length();
    let r_ik = v.length();
    if r_ij < 1e-5 || r_ik < 1e-5 || r_ij >= r_cut || r_ik >= r_cut {
        return (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }
    let denom_ij = r_ij - r_cut;
    let denom_ik = r_ik - r_cut;
    if denom_ij >= -1e-3 || denom_ik >= -1e-3 {
        return (0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO);
    }

    let u_hat = u / r_ij;
    let v_hat = v / r_ik;
    let cos_t = u_hat.dot(v_hat).clamp(-1.0, 1.0);
    let dc = cos_t - params.cos_theta0;

    let e_ij = (params.gamma * sig / denom_ij).clamp(-60.0, 0.0).exp();
    let e_ik = (params.gamma * sig / denom_ik).clamp(-60.0, 0.0).exp();
    let pref = params.epsilon * params.lambda * e_ij * e_ik;
    let energy = pref * dc * dc;

    let alpha_ij = -params.gamma * sig / (denom_ij * denom_ij);
    let alpha_ik = -params.gamma * sig / (denom_ik * denom_ik);

    let grad_j = u_hat * (energy * alpha_ij) + (v_hat - u_hat * cos_t) * (2.0 * pref * dc / r_ij);
    let grad_k = v_hat * (energy * alpha_ik) + (u_hat - v_hat * cos_t) * (2.0 * pref * dc / r_ik);

    let f_j = -grad_j;
    let f_k = -grad_k;
    let f_i = -(f_j + f_k);
    (energy, f_i, f_j, f_k)
}

/// Pair-invariant terms precomputed once per valid Stillinger-Weber neighbor pair `(i, j)`
/// where `u = x_j - x_i` and `r = |u|`.
#[derive(Copy, Clone, Debug)]
pub struct SwPrecomputedPair {
    pub inv_r: f32,
    pub u_hat: Vec3,
    pub exp_term: f32,
    pub alpha: f32,
}

impl SwPrecomputedPair {
    /// Precomputes pair-invariant Stillinger-Weber 3-body terms using an already-computed distance `r`.
    /// Returns `None` if `r < 1e-5`, `r >= r_cut`, or `r - r_cut >= -1e-3`.
    #[inline]
    pub fn new(u: Vec3, r: f32, sigma: f32, a_cut: f32, gamma: f32) -> Option<Self> {
        let sig = sigma.max(1e-4);
        let r_cut = a_cut * sig;
        if r < 1e-5 || r >= r_cut {
            return None;
        }
        let denom = r - r_cut;
        if denom >= -1e-3 {
            return None;
        }
        let inv_r = 1.0 / r;
        let u_hat = u / r;
        let exp_term = (gamma * sig / denom).clamp(-60.0, 0.0).exp();
        let alpha = -gamma * sig / (denom * denom);
        Some(Self {
            inv_r,
            u_hat,
            exp_term,
            alpha,
        })
    }
}

/// Evaluates the Stillinger-Weber 3-body angular term for apex `i` with two precomputed
/// neighbor pairs `pair_a` (`j`) and `pair_b` (`k`).
/// Returns `(V3, force_on_i, force_on_j, force_on_k)`.
#[inline]
pub fn stillinger_weber_three_body_precomputed(
    pair_a: &SwPrecomputedPair,
    pair_b: &SwPrecomputedPair,
    epsilon: f32,
    lambda: f32,
    cos_theta0: f32,
) -> (f32, Vec3, Vec3, Vec3) {
    let cos_t = pair_a.u_hat.dot(pair_b.u_hat).clamp(-1.0, 1.0);
    let dc = cos_t - cos_theta0;

    let pref = epsilon * lambda * pair_a.exp_term * pair_b.exp_term;
    let energy = pref * dc * dc;
    let two_pref_dc = 2.0 * pref * dc;

    let grad_a = pair_a.u_hat * (energy * pair_a.alpha)
        + (pair_b.u_hat - pair_a.u_hat * cos_t) * (two_pref_dc * pair_a.inv_r);
    let grad_b = pair_b.u_hat * (energy * pair_b.alpha)
        + (pair_a.u_hat - pair_b.u_hat * cos_t) * (two_pref_dc * pair_b.inv_r);

    let f_a = -grad_a;
    let f_b = -grad_b;
    let f_center = -(f_a + f_b);
    (energy, f_center, f_a, f_b)
}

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
            tersoff_simple_with_b_ij(
                r,
                tersoff_b_ij,
                entry.tersoff_a[0],
                entry.tersoff_a[1],
                entry.tersoff_a[2],
                entry.tersoff_a[3],
                entry.tersoff_b[2],
                entry.tersoff_b[3],
            ),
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
    let flags = entry.meta[0];
    if flags == 0 {
        return (0.0, 0.0);
    }
    let mut total_v = 0.0f32;
    let mut total_f = 0.0f32;
    let mut add = |(v, f): (f32, f32)| {
        total_v += v;
        total_f += f.clamp(-max_force_per_pair, max_force_per_pair);
    };

    if flags & PAIR_LENNARD_JONES != 0 {
        let rc = entry.harm_gauss[2];
        add(if rc > 0.0 {
            shifted_force_lj(r, entry.lj_wca[0], entry.lj_wca[1], rc)
        } else {
            lennard_jones(r, entry.lj_wca[0], entry.lj_wca[1])
        });
    }
    if flags & PAIR_MORSE != 0 {
        add(morse(r, entry.morse[0], entry.morse[1], entry.morse[2]));
    }
    if flags & PAIR_TERSOFF_SIMPLE != 0 {
        add(tersoff_simple(
            r,
            local_count,
            TersoffSimpleParams::from_pair_entry(entry),
        ));
    }
    if flags & PAIR_YUKAWA != 0 {
        add(yukawa(
            r,
            entry.yukawa_harm[0],
            entry.yukawa_harm[1],
            entry.yukawa_harm[2],
        ));
    }
    if flags & PAIR_WCA != 0 {
        add(wca(r, entry.lj_wca[2], entry.lj_wca[3]));
    }
    if flags & PAIR_BUCKINGHAM != 0 {
        add(buckingham(
            r,
            entry.buckingham[0],
            entry.buckingham[1],
            entry.buckingham[2],
            entry.buckingham[3],
        ));
    }
    if flags & PAIR_HARMONIC != 0 {
        add(harmonic(
            r,
            entry.yukawa_harm[3],
            entry.harm_gauss[0],
            entry.harm_gauss[1],
        ));
    }
    if flags & PAIR_MIE != 0 {
        add(mie(
            r,
            entry.mie_gauss[0],
            entry.mie_gauss[1],
            entry.mie_gauss[2],
            entry.mie_gauss[3],
        ));
    }
    if flags & PAIR_GAUSSIAN != 0 {
        add(gaussian(
            r,
            entry.gaussian[0],
            entry.gaussian[1],
            entry.gaussian[2],
        ));
    }
    if flags & PAIR_STILLINGER_WEBER != 0 {
        add(stillinger_weber_two_body(
            r,
            StillingerWeberTwoBodyParams::from_pair_entry(entry),
        ));
    }

    (total_v, total_f)
}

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

#[cfg(test)]
#[path = "potentials_tests.rs"]
mod tests;
