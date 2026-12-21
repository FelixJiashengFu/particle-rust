//! Stillinger-Weber 3-body angular potential evaluators and precomputed pair terms.

use glam::Vec3;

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
