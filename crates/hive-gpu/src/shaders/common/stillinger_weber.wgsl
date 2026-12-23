// Precomputed Stillinger-Weber bonds and the three-body term around one apex.
// The including shader declares `sw_triplets`.
// #include "common_physics.wgsl"

const SW_MAX_BONDS: u32 = 32u;

struct SwBondGpu {
    u_hat_inv_r: vec4<f32>, // [u_hat.x, u_hat.y, u_hat.z, inv_r]
    exp_term: f32,
    alpha: f32,
    neighbor_idx: u32,
    type_j: u32,
};

struct SwThreeResult {
    energy: f32,
    f_apex: vec3<f32>,
    f_arm_u: vec3<f32>,
    f_arm_v: vec3<f32>,
};

fn sw_triplet_index(apex: u32, arm_a: u32, arm_b: u32, num_species: u32) -> u32 {
    let lo = min(arm_a, arm_b);
    let hi = max(arm_a, arm_b);
    let pair_stride = (num_species * (num_species + 1u)) / 2u;
    return apex * pair_stride + (hi * (hi + 1u)) / 2u + lo;
}

// Evaluates the Stillinger-Weber 3-body angular term for an apex with two precomputed
// neighbor bonds `bond_a` and `bond_b`. Matches `hive_core::potentials::stillinger_weber_three_body_precomputed`.
fn eval_sw_three_body_precomputed(
    bond_a: SwBondGpu,
    bond_b: SwBondGpu,
    eps: f32,
    lambda: f32,
    cos_theta0: f32,
) -> SwThreeResult {
    let u_hat = bond_a.u_hat_inv_r.xyz;
    let v_hat = bond_b.u_hat_inv_r.xyz;
    let cos_t = clamp(dot(u_hat, v_hat), -1.0, 1.0);
    let dc = cos_t - cos_theta0;

    let pref = eps * lambda * bond_a.exp_term * bond_b.exp_term;
    let energy = pref * dc * dc;
    let two_pref_dc = 2.0 * pref * dc;

    let grad_a = u_hat * (energy * bond_a.alpha)
        + (v_hat - u_hat * cos_t) * (two_pref_dc * bond_a.u_hat_inv_r.w);
    let grad_b = v_hat * (energy * bond_b.alpha)
        + (u_hat - v_hat * cos_t) * (two_pref_dc * bond_b.u_hat_inv_r.w);

    let f_arm_u = -grad_a;
    let f_arm_v = -grad_b;
    let f_apex = -(f_arm_u + f_arm_v);
    return SwThreeResult(energy, f_apex, f_arm_u, f_arm_v);
}

fn eval_sw_triplet_precomputed(
    apex_type: u32,
    bond_a: SwBondGpu,
    bond_b: SwBondGpu,
    num_species: u32,
) -> SwThreeResult {
    if (apex_type >= num_species || bond_a.type_j >= num_species || bond_b.type_j >= num_species) {
        return SwThreeResult(0.0, vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let triplet = sw_triplets[sw_triplet_index(apex_type, bond_a.type_j, bond_b.type_j, num_species)];
    if (triplet.params.w <= 0.0) {
        return SwThreeResult(
            0.0,
            vec3<f32>(0.0, 0.0, 0.0),
            vec3<f32>(0.0, 0.0, 0.0),
            vec3<f32>(0.0, 0.0, 0.0),
        );
    }
    return eval_sw_three_body_precomputed(
        bond_a,
        bond_b,
        triplet.params.x,
        triplet.params.y,
        triplet.params.z,
    );
}
