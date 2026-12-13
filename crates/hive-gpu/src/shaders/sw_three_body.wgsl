// Precomputed Stillinger-Weber neighbor list builder and 3-body force evaluator.
//
// Pass 1 (`sw_build_neighbors`): scans 3^d spatial-hash cells once per particle `i`, checks the
// SW cutoff before loading full pair records, and writes up to 32 precomputed 32-byte `SwBondGpu`
// entries plus the total valid neighbor count `sw_counts[i]`.
//
// Pass 2 (`sw_eval_three_body`): evaluates apex triplets (`a < b`) from `sw_bonds[i]` and arm
// triplets by iterating `sw_bonds[j]` for each neighbor `j` of `i`, falling back to a spatial-grid
// scan only for particles whose `sw_counts > 32u`. Writes 3-body `(force.xyz, pe)` into
// `particles_out[id].force_pot` (`particles_a`, scratch after spatial-hash scatter) and 3-body
// virial into `virial_out[id]`.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"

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

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_in: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(4) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(5) var<storage, read_write> sw_bonds: array<SwBondGpu>;
@group(0) @binding(6) var<storage, read_write> sw_counts: array<u32>;
@group(0) @binding(7) var<storage, read_write> particles_out: array<ParticleGpu>;
@group(0) @binding(8) var<storage, read_write> virial_out: array<f32>;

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

// Precomputes pair-invariant SW terms for a bond `u_vec = pos_neighbor - pos_center` when valid.
// Matches `hive_core::potentials::SwPrecomputedPair::new`.
fn make_sw_bond(
    u_vec: vec3<f32>,
    r: f32,
    sig: f32,
    r_cut: f32,
    gamma: f32,
    neighbor_idx: u32,
    type_j: u32,
) -> SwBondGpu {
    let denom = r - r_cut;
    let inv_r = 1.0 / r;
    let u_hat = u_vec / r;
    let exp_term = exp(clamp(gamma * sig / denom, EXP_CLAMP_MIN, 0.0));
    let alpha = -gamma * sig / (denom * denom);
    return SwBondGpu(
        vec4<f32>(u_hat, inv_r),
        exp_term,
        alpha,
        neighbor_idx,
        type_j,
    );
}

@compute @workgroup_size(64, 1, 1)
fn sw_build_neighbors(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let num_species = max(uniforms.counts.y, 1u);
    let grid_cells = vec3<u32>(
        max(uniforms.grid_cells.x, 1u),
        max(uniforms.grid_cells.y, 1u),
        max(uniforms.grid_cells.z, 1u),
    );

    let pi = particles_in[id];
    let pos_i = pi.pos_radius.xyz;
    let type_i = pi.p_meta.x;
    if (type_i >= num_species) {
        sw_counts[id] = 0u;
        return;
    }

    let cell_i = grid_cell_coord(pos_i, grid_cells, uniforms.box_size.xyz, boundary, is_3d);
    let nr = grid_neighbor_range(grid_cells, boundary, is_3d);

    let base_i = id * SW_MAX_BONDS;
    var sw_count = 0u;

    for (var dz = nr.min_off.z; dz <= nr.max_off.z; dz += 1) {
        let ncz = select(0, grid_resolve_axis(cell_i.z + dz, grid_cells.z, boundary), is_3d);
        if (ncz < 0) { continue; }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell_i.y + dy, grid_cells.y, boundary);
            if (ncy < 0) { continue; }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell_i.x + dx, grid_cells.x, boundary);
                if (ncx < 0) { continue; }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), grid_cells);
                let start = cell_offsets[cid];
                let end = start + cell_counts[cid];
                for (var j = start; j < end; j += 1u) {
                    if (j == id) {
                        continue;
                    }
                    let pj_pos = particles_in[j].pos_radius.xyz;
                    let u_vec = min_image_delta(pj_pos, pos_i, uniforms.box_size.xyz, boundary, is_3d);
                    let d2 = dot(u_vec, u_vec);
                    if (d2 < 1e-10) {
                        continue;
                    }
                    let type_j = particles_in[j].p_meta.x;
                    if (type_i >= num_species || type_j >= num_species) {
                        continue;
                    }
                    let pair_idx = type_i * num_species + type_j;
                    let pair_flags = pair_table[pair_idx].p_meta.x;
                    if ((pair_flags & PAIR_STILLINGER_WEBER) == 0u) {
                        continue;
                    }
                    let sw_two = pair_table[pair_idx].sw_two;
                    let sig = max(sw_two.y, R_SAFE_MIN);
                    let r_cut = sw_two.z * sig;
                    if (d2 >= r_cut * r_cut) {
                        continue;
                    }
                    let r = sqrt(d2);
                    if (r < 1e-5 || r >= r_cut) {
                        continue;
                    }
                    let denom = r - r_cut;
                    if (denom >= SW_DENOM_EPS) {
                        continue;
                    }
                    if (sw_count < SW_MAX_BONDS) {
                        let gamma = pair_table[pair_idx].sw_angle.x;
                        sw_bonds[base_i + sw_count] = make_sw_bond(
                            u_vec,
                            r,
                            sig,
                            r_cut,
                            gamma,
                            j,
                            type_j,
                        );
                    }
                    sw_count += 1u;
                }
            }
        }
    }

    sw_counts[id] = sw_count;
}

// Overflow fallback for accumulating arm force on `id` around an overflowing neighbor `j`
// (`sw_counts[j] > 32u`). Scans `j`'s 3^d cells without truncation while reusing precomputed `bond_ji`.
fn accum_sw_arm_overflow(
    id: u32,
    j: u32,
    pos_j: vec3<f32>,
    type_j: u32,
    bond_ji: SwBondGpu,
    eps_ji: f32,
    lambda_ji: f32,
    cos0_ji: f32,
    is_3d: bool,
    boundary: u32,
    num_species: u32,
    grid_cells: vec3<u32>,
    nr: NeighborRange,
) -> vec4<f32> {
    if (type_j >= num_species) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let cell_j = grid_cell_coord(pos_j, grid_cells, uniforms.box_size.xyz, boundary, is_3d);

    var acc_force = vec3<f32>(0.0, 0.0, 0.0);
    var acc_pe = 0.0;

    for (var dz = nr.min_off.z; dz <= nr.max_off.z; dz += 1) {
        let ncz = select(0, grid_resolve_axis(cell_j.z + dz, grid_cells.z, boundary), is_3d);
        if (ncz < 0) { continue; }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell_j.y + dy, grid_cells.y, boundary);
            if (ncy < 0) { continue; }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell_j.x + dx, grid_cells.x, boundary);
                if (ncx < 0) { continue; }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), grid_cells);
                let start = cell_offsets[cid];
                let end = start + cell_counts[cid];
                for (var m = start; m < end; m += 1u) {
                    if (m == id || m == j) {
                        continue;
                    }
                    let pm_pos = particles_in[m].pos_radius.xyz;
                    let v_vec = min_image_delta(pm_pos, pos_j, uniforms.box_size.xyz, boundary, is_3d);
                    let vm_d2 = dot(v_vec, v_vec);
                    if (vm_d2 < 1e-10) {
                        continue;
                    }
                    let type_m = particles_in[m].p_meta.x;
                    if (type_j >= num_species || type_m >= num_species) {
                        continue;
                    }
                    let pair_jm = type_j * num_species + type_m;
                    if ((pair_table[pair_jm].p_meta.x & PAIR_STILLINGER_WEBER) == 0u) {
                        continue;
                    }
                    let sw_two_jm = pair_table[pair_jm].sw_two;
                    let sig_jm = max(sw_two_jm.y, R_SAFE_MIN);
                    let r_cut_jm = sw_two_jm.z * sig_jm;
                    if (vm_d2 >= r_cut_jm * r_cut_jm) {
                        continue;
                    }
                    let r_jm = sqrt(vm_d2);
                    if (r_jm < 1e-5 || r_jm >= r_cut_jm) {
                        continue;
                    }
                    let denom_jm = r_jm - r_cut_jm;
                    if (denom_jm >= SW_DENOM_EPS) {
                        continue;
                    }
                    let gamma_jm = pair_table[pair_jm].sw_angle.x;
                    let bond_jm = make_sw_bond(v_vec, r_jm, sig_jm, r_cut_jm, gamma_jm, m, type_m);
                    let sw_arm = eval_sw_three_body_precomputed(bond_ji, bond_jm, eps_ji, lambda_ji, cos0_ji);
                    acc_force += sw_arm.f_arm_u;
                    acc_pe += sw_arm.energy / 3.0;
                }
            }
        }
    }

    return vec4<f32>(acc_force, acc_pe);
}

@compute @workgroup_size(64, 1, 1)
fn sw_eval_three_body(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    let count_i = sw_counts[id];
    if (count_i == 0u) {
        particles_out[id].force_pot = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        virial_out[id] = 0.0;
        return;
    }

    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let num_species = max(uniforms.counts.y, 1u);
    let grid_cells = vec3<u32>(
        max(uniforms.grid_cells.x, 1u),
        max(uniforms.grid_cells.y, 1u),
        max(uniforms.grid_cells.z, 1u),
    );
    let nr = grid_neighbor_range(grid_cells, boundary, is_3d);

    let pi = particles_in[id];
    let pos_i = pi.pos_radius.xyz;
    let type_i = pi.p_meta.x;
    if (type_i >= num_species) {
        particles_out[id].force_pot = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        virial_out[id] = 0.0;
        return;
    }

    var total_force = vec3<f32>(0.0, 0.0, 0.0);
    var total_pe = 0.0;
    var total_virial = 0.0;

    if (count_i <= SW_MAX_BONDS) {
        let base_i = id * SW_MAX_BONDS;

        // 1) id as apex over unordered pairs (a < b)
        for (var a = 0u; a < count_i; a += 1u) {
            let bond_a = sw_bonds[base_i + a];
            if (type_i >= num_species || bond_a.type_j >= num_species) {
                continue;
            }
            let pair_a = type_i * num_species + bond_a.type_j;
            let eps_a = pair_table[pair_a].sw_two.x;
            let lambda_a = pair_table[pair_a].sw_three.w;
            let cos0_a = pair_table[pair_a].sw_angle.y;
            for (var b = a + 1u; b < count_i; b += 1u) {
                let bond_b = sw_bonds[base_i + b];
                let sw_res = eval_sw_three_body_precomputed(bond_a, bond_b, eps_a, lambda_a, cos0_a);
                total_force += sw_res.f_apex;
                total_pe += sw_res.energy / 3.0;
                total_virial += dot(bond_a.u_hat_inv_r.xyz, sw_res.f_arm_u) / bond_a.u_hat_inv_r.w
                    + dot(bond_b.u_hat_inv_r.xyz, sw_res.f_arm_v) / bond_b.u_hat_inv_r.w;
            }
        }

        // 2) id as arm around each SW neighbor j
        for (var a = 0u; a < count_i; a += 1u) {
            let bond_ij = sw_bonds[base_i + a];
            let j = bond_ij.neighbor_idx;
            let type_j = bond_ij.type_j;
            if (type_j >= num_species || type_i >= num_species) {
                continue;
            }
            let pair_ji = type_j * num_species + type_i;
            let eps_ji = pair_table[pair_ji].sw_two.x;
            let lambda_ji = pair_table[pair_ji].sw_three.w;
            let cos0_ji = pair_table[pair_ji].sw_angle.y;
            let bond_ji = SwBondGpu(
                vec4<f32>(-bond_ij.u_hat_inv_r.xyz, bond_ij.u_hat_inv_r.w),
                bond_ij.exp_term,
                bond_ij.alpha,
                id,
                type_i,
            );

            let count_j = sw_counts[j];
            if (count_j <= SW_MAX_BONDS) {
                let base_j = j * SW_MAX_BONDS;
                for (var m_slot = 0u; m_slot < count_j; m_slot += 1u) {
                    let bond_jm = sw_bonds[base_j + m_slot];
                    if (bond_jm.neighbor_idx == id) {
                        continue;
                    }
                    let sw_arm = eval_sw_three_body_precomputed(bond_ji, bond_jm, eps_ji, lambda_ji, cos0_ji);
                    total_force += sw_arm.f_arm_u;
                    total_pe += sw_arm.energy / 3.0;
                }
            } else {
                let pos_j = particles_in[j].pos_radius.xyz;
                let arm = accum_sw_arm_overflow(
                    id,
                    j,
                    pos_j,
                    type_j,
                    bond_ji,
                    eps_ji,
                    lambda_ji,
                    cos0_ji,
                    is_3d,
                    boundary,
                    num_species,
                    grid_cells,
                    nr,
                );
                total_force += arm.xyz;
                total_pe += arm.w;
            }
        }
    } else {
        // Dense overflow fallback for particle `id` (`count_i > 32u`): scan spatial grid without truncation.
        let cell_i = grid_cell_coord(pos_i, grid_cells, uniforms.box_size.xyz, boundary, is_3d);

        for (var dz1 = nr.min_off.z; dz1 <= nr.max_off.z; dz1 += 1) {
            let ncz1 = select(0, grid_resolve_axis(cell_i.z + dz1, grid_cells.z, boundary), is_3d);
            if (ncz1 < 0) { continue; }
            for (var dy1 = nr.min_off.y; dy1 <= nr.max_off.y; dy1 += 1) {
                let ncy1 = grid_resolve_axis(cell_i.y + dy1, grid_cells.y, boundary);
                if (ncy1 < 0) { continue; }
                for (var dx1 = nr.min_off.x; dx1 <= nr.max_off.x; dx1 += 1) {
                    let ncx1 = grid_resolve_axis(cell_i.x + dx1, grid_cells.x, boundary);
                    if (ncx1 < 0) { continue; }
                    let cid1 = grid_cell_id(vec3<i32>(ncx1, ncy1, ncz1), grid_cells);
                    let start1 = cell_offsets[cid1];
                    let end1 = start1 + cell_counts[cid1];
                    for (var j = start1; j < end1; j += 1u) {
                        if (j == id) {
                            continue;
                        }
                        let pj_pos = particles_in[j].pos_radius.xyz;
                        let u_j = min_image_delta(pj_pos, pos_i, uniforms.box_size.xyz, boundary, is_3d);
                        let d2_j = dot(u_j, u_j);
                        if (d2_j < 1e-10) {
                            continue;
                        }
                        let type_j = particles_in[j].p_meta.x;
                        if (type_i >= num_species || type_j >= num_species) {
                            continue;
                        }
                        let pair_ij = type_i * num_species + type_j;
                        if ((pair_table[pair_ij].p_meta.x & PAIR_STILLINGER_WEBER) == 0u) {
                            continue;
                        }
                        let sw_two_j = pair_table[pair_ij].sw_two;
                        let sig_j = max(sw_two_j.y, R_SAFE_MIN);
                        let r_cut_j = sw_two_j.z * sig_j;
                        if (d2_j >= r_cut_j * r_cut_j) {
                            continue;
                        }
                        let r_j = sqrt(d2_j);
                        if (r_j < 1e-5 || r_j >= r_cut_j) {
                            continue;
                        }
                        let denom_j = r_j - r_cut_j;
                        if (denom_j >= SW_DENOM_EPS) {
                            continue;
                        }
                        let sw_angle_j = pair_table[pair_ij].sw_angle;
                        let eps_j = sw_two_j.x;
                        let lambda_j = pair_table[pair_ij].sw_three.w;
                        let cos0_j = sw_angle_j.y;
                        let bond_ij = make_sw_bond(u_j, r_j, sig_j, r_cut_j, sw_angle_j.x, j, type_j);

                        // 1) id as apex with unordered pairs (j < k)
                        for (var dz2 = nr.min_off.z; dz2 <= nr.max_off.z; dz2 += 1) {
                            let ncz2 = select(0, grid_resolve_axis(cell_i.z + dz2, grid_cells.z, boundary), is_3d);
                            if (ncz2 < 0) { continue; }
                            for (var dy2 = nr.min_off.y; dy2 <= nr.max_off.y; dy2 += 1) {
                                let ncy2 = grid_resolve_axis(cell_i.y + dy2, grid_cells.y, boundary);
                                if (ncy2 < 0) { continue; }
                                for (var dx2 = nr.min_off.x; dx2 <= nr.max_off.x; dx2 += 1) {
                                    let ncx2 = grid_resolve_axis(cell_i.x + dx2, grid_cells.x, boundary);
                                    if (ncx2 < 0) { continue; }
                                    let cid2 = grid_cell_id(vec3<i32>(ncx2, ncy2, ncz2), grid_cells);
                                    let start2 = cell_offsets[cid2];
                                    let end2 = start2 + cell_counts[cid2];
                                    for (var k = start2; k < end2; k += 1u) {
                                        if (k <= j || k == id) {
                                            continue;
                                        }
                                        let pk_pos = particles_in[k].pos_radius.xyz;
                                        let u_k = min_image_delta(pk_pos, pos_i, uniforms.box_size.xyz, boundary, is_3d);
                                        let d2_k = dot(u_k, u_k);
                                        if (d2_k < 1e-10) {
                                            continue;
                                        }
                                        let type_k = particles_in[k].p_meta.x;
                                        if (type_i >= num_species || type_k >= num_species) {
                                            continue;
                                        }
                                        let pair_ik = type_i * num_species + type_k;
                                        if ((pair_table[pair_ik].p_meta.x & PAIR_STILLINGER_WEBER) == 0u) {
                                            continue;
                                        }
                                        let sw_two_k = pair_table[pair_ik].sw_two;
                                        let sig_k = max(sw_two_k.y, R_SAFE_MIN);
                                        let r_cut_k = sw_two_k.z * sig_k;
                                        if (d2_k >= r_cut_k * r_cut_k) {
                                            continue;
                                        }
                                        let r_k = sqrt(d2_k);
                                        if (r_k < 1e-5 || r_k >= r_cut_k) {
                                            continue;
                                        }
                                        let denom_k = r_k - r_cut_k;
                                        if (denom_k >= SW_DENOM_EPS) {
                                            continue;
                                        }
                                        let gamma_k = pair_table[pair_ik].sw_angle.x;
                                        let bond_ik = make_sw_bond(u_k, r_k, sig_k, r_cut_k, gamma_k, k, type_k);
                                        let sw_res = eval_sw_three_body_precomputed(bond_ij, bond_ik, eps_j, lambda_j, cos0_j);
                                        total_force += sw_res.f_apex;
                                        total_pe += sw_res.energy / 3.0;
                                        total_virial += dot(u_j, sw_res.f_arm_u) + dot(u_k, sw_res.f_arm_v);
                                    }
                                }
                            }
                        }

                        // 2) id as arm around SW neighbor j
                        let pair_ji = type_j * num_species + type_i;
                        let eps_ji = pair_table[pair_ji].sw_two.x;
                        let lambda_ji = pair_table[pair_ji].sw_three.w;
                        let cos0_ji = pair_table[pair_ji].sw_angle.y;
                        let bond_ji = SwBondGpu(
                            vec4<f32>(-bond_ij.u_hat_inv_r.xyz, bond_ij.u_hat_inv_r.w),
                            bond_ij.exp_term,
                            bond_ij.alpha,
                            id,
                            type_i,
                        );
                        let count_j = sw_counts[j];
                        if (count_j <= SW_MAX_BONDS) {
                            let base_j = j * SW_MAX_BONDS;
                            for (var m_slot = 0u; m_slot < count_j; m_slot += 1u) {
                                let bond_jm = sw_bonds[base_j + m_slot];
                                if (bond_jm.neighbor_idx == id) {
                                    continue;
                                }
                                let sw_arm = eval_sw_three_body_precomputed(bond_ji, bond_jm, eps_ji, lambda_ji, cos0_ji);
                                total_force += sw_arm.f_arm_u;
                                total_pe += sw_arm.energy / 3.0;
                            }
                        } else {
                            let arm = accum_sw_arm_overflow(
                                id,
                                j,
                                pj_pos,
                                type_j,
                                bond_ji,
                                eps_ji,
                                lambda_ji,
                                cos0_ji,
                                is_3d,
                                boundary,
                                num_species,
                                grid_cells,
                                nr,
                            );
                            total_force += arm.xyz;
                            total_pe += arm.w;
                        }
                    }
                }
            }
        }
    }

    particles_out[id].force_pot = vec4<f32>(total_force, total_pe);
    virial_out[id] = total_virial;
}
