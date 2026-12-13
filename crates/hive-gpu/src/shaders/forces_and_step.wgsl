// Evaluates all 9 pairwise potentials, true 3-body Stillinger-Weber, 5 external forces,
// SoftWall WCA boundaries, and interactive mouse brush; integrates velocities and clamps force/velocity.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_in: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> aux_in: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read_write> particles_out: array<ParticleGpu>;
@group(0) @binding(4) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(6) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(7) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(8) var<storage, read_write> virial_out: array<f32>;

fn min_image(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    var dr = a - b;
    if (!is_3d) {
        dr.z = 0.0;
    }
    if (boundary == 0u) {
        let bx = max(uniforms.box_size.x, 1e-3);
        let by = max(uniforms.box_size.y, 1e-3);
        dr.x -= round(dr.x / bx) * bx;
        dr.y -= round(dr.y / by) * by;
        if (is_3d) {
            let bz = max(uniforms.box_size.z, 1e-3);
            dr.z -= round(dr.z / bz) * bz;
        }
    }
    return dr;
}

fn tersoff_cutoff(r: f32, cutoff_r: f32, cutoff_d: f32) -> vec2<f32> {
    let d = max(cutoff_d, 1e-5);
    let lower = cutoff_r - d;
    let upper = cutoff_r + d;
    if (r <= lower) {
        return vec2<f32>(1.0, 0.0);
    } else if (r >= upper) {
        return vec2<f32>(0.0, 0.0);
    } else {
        let arg = 1.57079632679 * (r - cutoff_r) / d;
        let fc = 0.5 - 0.5 * sin(arg);
        let dfc = -(0.78539816339 / d) * cos(arg);
        return vec2<f32>(fc, dfc);
    }
}

fn eval_lj(r: f32, sigma: f32, epsilon: f32) -> vec2<f32> {
    let r_safe = max(r, R_SAFE_MIN);
    let sr = min(sigma / r_safe, SIGMA_RATIO_MAX);
    let sr2 = sr * sr;
    let sr6 = sr2 * sr2 * sr2;
    let sr12 = sr6 * sr6;
    let v = 4.0 * epsilon * (sr12 - sr6);
    let f = 24.0 * epsilon * (2.0 * sr12 - sr6) / r_safe;
    return vec2<f32>(v, f);
}

fn eval_wca(r: f32, sigma: f32, epsilon: f32) -> vec2<f32> {
    let r_cut = 1.1224621 * sigma;
    if (r >= r_cut) {
        return vec2<f32>(0.0, 0.0);
    }
    let lj = eval_lj(r, sigma, epsilon);
    return vec2<f32>(lj.x + epsilon, lj.y);
}

fn eval_morse(r: f32, de: f32, a: f32, re: f32) -> vec2<f32> {
    let e = exp(clamp(-a * (r - re), EXP_CLAMP_MIN, EXP_REPULSIVE_MAX));
    let ome = 1.0 - e;
    let v = de * (ome * ome - 1.0);
    let f = -2.0 * a * de * e * ome;
    return vec2<f32>(v, f);
}

fn eval_tersoff(r: f32, local_count: f32, ta: vec4<f32>, tb: vec4<f32>) -> vec2<f32> {
    let fc_pair = tersoff_cutoff(r, tb.z, tb.w);
    let fc = fc_pair.x;
    let dfc = fc_pair.y;
    if (fc <= 0.0 && dfc == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let z = max(local_count, 0.0);
    let n_safe = max(tb.y, 1e-3);
    let bz = max(tb.x, 0.0) * z;
    var bz_n = 0.0;
    if (bz > TERSOFF_BZ_MIN) {
        bz_n = exp(clamp(n_safe * log(bz), EXP_CLAMP_MIN, EXP_CLAMP_MAX));
    }
    let b_ij = pow(1.0 + bz_n, -1.0 / (2.0 * n_safe));

    let vr = ta.x * exp(clamp(-ta.z * r, EXP_CLAMP_MIN, EXP_REPULSIVE_MAX));
    let dvr = -ta.z * vr;
    let va = -b_ij * ta.y * exp(clamp(-ta.w * r, EXP_CLAMP_MIN, EXP_REPULSIVE_MAX));
    let dva = -ta.w * va;

    let inner = vr + va;
    let dinner = dvr + dva;
    let v = fc * inner;
    let f = -(dfc * inner + fc * dinner);
    return vec2<f32>(v, f);
}

fn eval_yukawa(r: f32, strength: f32, kappa: f32, cutoff: f32, v_shift: f32) -> vec2<f32> {
    if (cutoff > 0.0 && r >= cutoff) {
        return vec2<f32>(0.0, 0.0);
    }
    let r_safe = max(r, 1e-4);
    let kap = max(kappa, 0.0);
    let e = exp(clamp(-kap * r_safe, -60.0, 0.0));
    let vr = strength * e / r_safe;
    let f = vr * (1.0 / r_safe + kap);
    return vec2<f32>(vr - v_shift, f);
}

fn eval_buckingham(r: f32, a: f32, b: f32, c: f32, r_min: f32) -> vec2<f32> {
    let r_safe = max(r, 1e-4);
    if (r_min > 0.0 && r_safe < r_min) {
        let e_min = exp(clamp(-b * r_min, -60.0, 30.0));
        let rm2 = r_min * r_min;
        let inv6_min = 1.0 / max(rm2 * rm2 * rm2, 1e-18);
        let v_min = a * e_min - c * inv6_min;
        let f_min = a * b * e_min - 6.0 * c * inv6_min / r_min;
        let f_base = max(f_min, 10.0);
        let dr_m = r_min - r_safe;
        let f_wall = f_base + 500.0 * dr_m;
        let v_wall = v_min + f_base * dr_m + 250.0 * dr_m * dr_m;
        return vec2<f32>(v_wall, f_wall);
    }
    let e = exp(clamp(-b * r_safe, -60.0, 30.0));
    let r2 = r_safe * r_safe;
    let inv6 = 1.0 / max(r2 * r2 * r2, 1e-18);
    let v = a * e - c * inv6;
    let f = a * b * e - 6.0 * c * inv6 / r_safe;
    return vec2<f32>(v, f);
}

fn eval_harmonic(r: f32, k: f32, r0: f32, cutoff: f32) -> vec2<f32> {
    if (cutoff > 0.0 && r >= cutoff) {
        return vec2<f32>(0.0, 0.0);
    }
    let dr = r - r0;
    return vec2<f32>(0.5 * k * dr * dr, -k * dr);
}

fn eval_mie(r: f32, sigma: f32, epsilon: f32, n: f32, m: f32, c: f32) -> vec2<f32> {
    let r_safe = max(r, R_SAFE_MIN);
    let sr = clamp(sigma / r_safe, MIE_RATIO_MIN, SIGMA_RATIO_MAX);
    let log_sr = log(sr);
    let sr_n = exp(clamp(n * log_sr, EXP_CLAMP_MIN, EXP_CLAMP_MAX));
    let sr_m = exp(clamp(m * log_sr, EXP_CLAMP_MIN, EXP_CLAMP_MAX));
    let v = c * epsilon * (sr_n - sr_m);
    let f = c * epsilon * (n * sr_n - m * sr_m) / r_safe;
    return vec2<f32>(v, f);
}

fn eval_gaussian(r: f32, a: f32, sigma: f32, r0: f32) -> vec2<f32> {
    let s2 = max(sigma * sigma, 1e-8);
    let d = r - r0;
    let e = exp(clamp(-0.5 * d * d / s2, EXP_CLAMP_MIN, 0.0));
    return vec2<f32>(a * e, a * (d / s2) * e);
}

fn eval_sw_two_body(r: f32, sw_two: vec4<f32>, sw_three: vec4<f32>) -> vec2<f32> {
    let eps = sw_two.x;
    let sig = max(sw_two.y, R_SAFE_MIN);
    let a_cut = sw_two.z;
    let big_a = sw_two.w;
    let big_b = sw_three.x;
    let p = sw_three.y;
    let q = sw_three.z;

    let r_cut = a_cut * sig;
    if (r >= r_cut) {
        return vec2<f32>(0.0, 0.0);
    }
    let denom = r - r_cut;
    if (denom >= SW_DENOM_EPS) {
        return vec2<f32>(0.0, 0.0);
    }
    let r_safe = max(r, R_SAFE_MIN);
    let s = max(r_safe / sig, SW_S_MIN);
    let log_s = log(s);
    let sp = exp(clamp(-p * log_s, EXP_CLAMP_MIN, EXP_CLAMP_MAX));
    let sq = exp(clamp(-q * log_s, EXP_CLAMP_MIN, EXP_CLAMP_MAX));
    let g = big_b * sp - sq;
    let dg = (-p * big_b * (sp / s) + q * (sq / s)) / sig;
    let exp_term = exp(clamp(sig / denom, EXP_CLAMP_MIN, 0.0));
    let dexp = exp_term * (-sig / (denom * denom));
    let pref = eps * big_a;
    let v = pref * g * exp_term;
    let f = -pref * (dg * exp_term + g * dexp);
    return vec2<f32>(v, f);
}

fn eval_pairwise(pair_idx: u32, flags: u32, r: f32, local_count: f32, max_f_pair: f32) -> vec2<f32> {
    if (flags == 0u) {
        return vec2<f32>(0.0, 0.0);
    }
    var total_v = 0.0;
    var total_f = 0.0;

    if ((flags & PAIR_LENNARD_JONES) != 0u) {
        let rc = pair_table[pair_idx].harm_gauss.z;
        if (rc <= 0.0 || r < rc) {
            let lj_params = pair_table[pair_idx].lj_wca.xy;
            var vf = eval_lj(r, lj_params.x, lj_params.y);
            if (rc > 0.0) {
                let edge = eval_lj(rc, lj_params.x, lj_params.y);
                vf = vec2<f32>(vf.x - edge.x + (r - rc) * edge.y, vf.y - edge.y);
            }
            total_v += vf.x;
            total_f += clamp(vf.y, -max_f_pair, max_f_pair);
        }
    }
    if ((flags & PAIR_MORSE) != 0u) {
        let morse_params = pair_table[pair_idx].morse.xyz;
        let vf = eval_morse(r, morse_params.x, morse_params.y, morse_params.z);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_TERSOFF_SIMPLE) != 0u) {
        let vf = eval_tersoff(r, local_count, pair_table[pair_idx].tersoff_a, pair_table[pair_idx].tersoff_b);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_YUKAWA) != 0u) {
        let yukawa_params = pair_table[pair_idx].yukawa_harm.xyz;
        let v_shift = pair_table[pair_idx].harm_gauss.w;
        let vf = eval_yukawa(r, yukawa_params.x, yukawa_params.y, yukawa_params.z, v_shift);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_WCA) != 0u) {
        let wca_params = pair_table[pair_idx].lj_wca.zw;
        let vf = eval_wca(r, wca_params.x, wca_params.y);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_BUCKINGHAM) != 0u) {
        let buck = pair_table[pair_idx].buckingham;
        let vf = eval_buckingham(r, buck.x, buck.y, buck.z, buck.w);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_HARMONIC) != 0u) {
        let harm_k = pair_table[pair_idx].yukawa_harm.w;
        let harm_params = pair_table[pair_idx].harm_gauss.xy;
        let vf = eval_harmonic(r, harm_k, harm_params.x, harm_params.y);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_MIE) != 0u) {
        let mie_params = pair_table[pair_idx].mie_gauss;
        let mie_c = pair_table[pair_idx].gaussian.w;
        let vf = eval_mie(r, mie_params.x, mie_params.y, mie_params.z, mie_params.w, mie_c);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_GAUSSIAN) != 0u) {
        let gauss_params = pair_table[pair_idx].gaussian.xyz;
        let vf = eval_gaussian(r, gauss_params.x, gauss_params.y, gauss_params.z);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }
    if ((flags & PAIR_STILLINGER_WEBER) != 0u) {
        let vf = eval_sw_two_body(r, pair_table[pair_idx].sw_two, pair_table[pair_idx].sw_three);
        total_v += vf.x;
        total_f += clamp(vf.y, -max_f_pair, max_f_pair);
    }

    return vec2<f32>(total_v, total_f);
}

struct ForceEvalResult {
    force: vec3<f32>,
    pe: f32,
    virial: f32,
};

fn compute_particle_forces(id: u32, p_i: ParticleGpu, local_i: f32) -> ForceEvalResult {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let num_species = max(uniforms.counts.y, 1u);
    let nx = max(uniforms.grid_cells.x, 1u);
    let ny = max(uniforms.grid_cells.y, 1u);
    let nz = max(uniforms.grid_cells.z, 1u);
    let max_f = max(uniforms.step_params.z, 100.0);
    let sw_enabled = uniforms.flags.y != 0u;

    let pos_i = p_i.pos_radius.xyz;
    let vel_i = p_i.vel_inv_mass.xyz;
    let type_i = p_i.p_meta.x;

    let cell_i = grid_cell_coord(pos_i, vec3<u32>(nx, ny, nz), uniforms.box_size.xyz, boundary, is_3d);
    let cx = cell_i.x;
    let cy = cell_i.y;
    let cz = cell_i.z;

    let dx_min = select(-1, 0, boundary == 0u && nx < 3u);
    let dx_max = select(1, i32(nx) - 1, boundary == 0u && nx < 3u);
    let dy_min = select(-1, 0, boundary == 0u && ny < 3u);
    let dy_max = select(1, i32(ny) - 1, boundary == 0u && ny < 3u);
    let dz_min = select(0, select(-1, 0, boundary == 0u && nz < 3u), is_3d);
    let dz_max = select(0, select(1, i32(nz) - 1, boundary == 0u && nz < 3u), is_3d);

    var total_force = vec3<f32>(0.0, 0.0, 0.0);
    var total_pe = 0.0;
    var total_virial = 0.0;

    // Seed with precomputed 3-body Stillinger-Weber force/PE/virial from `sw_eval_three_body`.
    if (sw_enabled) {
        let sw_fp = particles_out[id].force_pot;
        total_force = sw_fp.xyz;
        total_pe = sw_fp.w;
        total_virial = particles_out[id].pos_radius.x;
    }

    for (var dz = dz_min; dz <= dz_max; dz += 1) {
        var ncz = cz + dz;
        if (is_3d) {
            if (boundary == 0u) { ncz = wrap_i32(ncz, i32(nz)); }
            else if (ncz < 0 || ncz >= i32(nz)) { continue; }
        } else {
            ncz = 0;
        }
        for (var dy = dy_min; dy <= dy_max; dy += 1) {
            var ncy = cy + dy;
            if (boundary == 0u) { ncy = wrap_i32(ncy, i32(ny)); }
            else if (ncy < 0 || ncy >= i32(ny)) { continue; }
            for (var dx = dx_min; dx <= dx_max; dx += 1) {
                var ncx = cx + dx;
                if (boundary == 0u) { ncx = wrap_i32(ncx, i32(nx)); }
                else if (ncx < 0 || ncx >= i32(nx)) { continue; }
                let cid = (u32(ncz) * ny + u32(ncy)) * nx + u32(ncx);
                let start = cell_offsets[cid];
                let end = start + cell_counts[cid];
                for (var j = start; j < end; j += 1u) {
                    if (j == id) {
                        continue;
                    }
                    let pj_pos = particles_in[j].pos_radius.xyz;
                    let dr = min_image(pos_i, pj_pos);
                    let dist_sq = dot(dr, dr);
                    if (dist_sq < 1e-10) {
                        continue;
                    }
                    let type_j = particles_in[j].p_meta.x;
                    if (type_i >= num_species || type_j >= num_species) {
                        continue;
                    }
                    let pair_idx = type_i * num_species + type_j;
                    let flags = pair_table[pair_idx].p_meta.x;
                    if (flags == 0u) {
                        continue;
                    }
                    let max_cutoff_sq = pair_table[pair_idx].morse.w;
                    if (max_cutoff_sq > 0.0 && dist_sq >= max_cutoff_sq) {
                        continue;
                    }
                    let r = sqrt(dist_sq);
                    let vf = eval_pairwise(pair_idx, flags, r, local_i, max_f);
                    let dir = dr / r;
                    total_force += dir * vf.y;
                    total_pe += 0.5 * vf.x;
                    total_virial += 0.5 * r * vf.y;
                }
            }
        }
    }

    // 5 individual / external forces from SpeciesGpu
    if (type_i < num_species) {
        let sp = species[type_i];
        let indiv_flags = u32(sp.convert_meta.y);
        if (indiv_flags != 0u) {
            let mass = sp.phys.y;
            let charge = sp.phys.w;
            let q_eff = select(1.0, charge, abs(charge) > 1e-6);

            if ((indiv_flags & INDIV_GRAVITY) != 0u) {
                let fg = sp.gravity_vec.xyz * mass;
                total_force += fg;
                total_pe -= dot(fg, pos_i);
            }
            if ((indiv_flags & INDIV_ELECTRIC) != 0u) {
                let fe = sp.electric_vec.xyz * q_eff;
                total_force += fe;
                total_pe -= dot(fe, pos_i);
            }
            if ((indiv_flags & INDIV_MAGNETIC) != 0u) {
                total_force += cross(vel_i, sp.magnetic_vec.xyz) * q_eff;
            }
            if ((indiv_flags & INDIV_VORTEX) != 0u) {
                let d_v = pos_i - sp.vortex_params.xyz;
                let r_xy = vec3<f32>(d_v.x, d_v.y, 0.0);
                let dist = sqrt(max(dot(r_xy, r_xy), 1.0));
                let tang = vec3<f32>(-d_v.y, d_v.x, 0.0) / dist;
                total_force += tang * sp.vortex_params.w - r_xy * (sp.gravity_vec.w / dist);
            }
            if ((indiv_flags & INDIV_HARMONIC_TRAP) != 0u) {
                var d_t = pos_i - sp.trap_params.xyz;
                if (!is_3d) {
                    d_t.z = 0.0;
                }
                let k = sp.trap_params.w;
                total_force -= d_t * k;
                total_pe += 0.5 * k * dot(d_t, d_t);
            }
        }
    }

    // SoftWall WCA boundaries
    if (boundary == 1u) {
        let w_sig = uniforms.wall_cutoff.x;
        let w_eps = uniforms.wall_cutoff.y;
        let bx = max(uniforms.box_size.x, 1e-3);
        let by = max(uniforms.box_size.y, 1e-3);
        let bz = max(uniforms.box_size.z, 1e-3);

        let w0 = eval_wca(max(pos_i.x, -0.09) + 0.1, w_sig, w_eps);
        total_force.x += clamp(w0.y, -max_f, max_f);
        total_pe += w0.x;

        let w1 = eval_wca(max(bx - pos_i.x, -0.09) + 0.1, w_sig, w_eps);
        total_force.x -= clamp(w1.y, -max_f, max_f);
        total_pe += w1.x;

        let w2 = eval_wca(max(pos_i.y, -0.09) + 0.1, w_sig, w_eps);
        total_force.y += clamp(w2.y, -max_f, max_f);
        total_pe += w2.x;

        let w3 = eval_wca(max(by - pos_i.y, -0.09) + 0.1, w_sig, w_eps);
        total_force.y -= clamp(w3.y, -max_f, max_f);
        total_pe += w3.x;

        if (is_3d) {
            let w4 = eval_wca(max(pos_i.z, -0.09) + 0.1, w_sig, w_eps);
            total_force.z += clamp(w4.y, -max_f, max_f);
            total_pe += w4.x;

            let w5 = eval_wca(max(bz - pos_i.z, -0.09) + 0.1, w_sig, w_eps);
            total_force.z -= clamp(w5.y, -max_f, max_f);
            total_pe += w5.x;
        }
    }

    if (!is_3d) {
        total_force.z = 0.0;
    }

    return ForceEvalResult(total_force, total_pe, total_virial);
}

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn clamp_vec3_finite(v: vec3<f32>, max_len: f32) -> vec3<f32> {
    if (!is_finite_vec3(v)) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let max_comp = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if (max_comp == 0.0) {
        return v;
    }
    let scaled = v / max_comp;
    let s_len = length(scaled);
    let len = s_len * max_comp;
    if (!is_finite_f32(len)) {
        if (s_len > 0.0 && is_finite_f32(s_len)) {
            return (scaled / s_len) * max_len;
        }
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    if (len > max_len) {
        return (scaled / s_len) * max_len;
    }
    return v;
}

@compute @workgroup_size(64, 1, 1)
fn compute_forces_only(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    var p = particles_in[id];
    let type_i = p.p_meta.x;
    if (type_i < uniforms.counts.y) {
        let sp = species[type_i];
        if (sp.convert_meta.z != 0) {
            p.pos_radius.w = sp.phys.x;
        }
        if (sp.convert_meta.w != 0) {
            p.vel_inv_mass.w = sp.phys.z;
        }
    }
    let local_i = aux_in[id].unwrapped_local.w;
    let res = compute_particle_forces(id, p, local_i);

    let f_max = max(uniforms.step_params.z, 1e-3);
    let force = clamp_vec3_finite(res.force, f_max);
    let pe_safe = select(0.0, res.pe, is_finite_f32(res.pe));
    let vir_safe = select(0.0, res.virial, is_finite_f32(res.virial));

    p.force_pot = vec4<f32>(force, pe_safe);
    particles_out[id] = p;
    virial_out[id] = vir_safe;
}

@compute @workgroup_size(64, 1, 1)
fn compute_forces_and_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    var p = particles_in[id];
    let local_i = aux_in[id].unwrapped_local.w;
    let res = compute_particle_forces(id, p, local_i);

    let is_3d = uniforms.counts.z != 0u;
    let integrator = uniforms.modes.x;
    let dt = uniforms.step_params.x;
    let v_max = max(uniforms.step_params.y, 1e-3);
    let f_max = max(uniforms.step_params.z, 1e-3);
    let inv_mass = p.vel_inv_mass.w;
    let mass = 1.0 / max(inv_mass, 1e-6);

    var force = res.force;
    var vel = p.vel_inv_mass.xyz;

    // Interactive mouse brush
    let brush_mode = uniforms.flags.x;
    let brush_r = uniforms.brush_pos.w;
    let brush_str = uniforms.brush_dir.w;
    if (brush_mode != 0u && brush_r > 1e-4) {
        var d_b = min_image(p.pos_radius.xyz, uniforms.brush_pos.xyz);
        if (!is_3d) {
            d_b.z = 0.0;
        }
        let d2 = dot(d_b, d_b);
        if (d2 < brush_r * brush_r) {
            let dist = sqrt(max(d2, 1e-6));
            let falloff = 1.0 - dist / brush_r;
            if (brush_mode == 1u) {
                // Attract
                force -= (d_b / dist) * (brush_str * falloff * mass);
            } else if (brush_mode == 2u) {
                // Repel
                force += (d_b / dist) * (brush_str * falloff * mass);
            } else if (brush_mode == 3u) {
                // Vortex
                var axis = uniforms.brush_dir.xyz;
                if (!is_3d || dot(axis, axis) < 1e-6) {
                    axis = vec3<f32>(0.0, 0.0, 1.0);
                } else {
                    axis = normalize(axis);
                }
                let tang = cross(axis, d_b / dist);
                force += tang * (brush_str * falloff * mass);
            } else if (brush_mode == 4u) {
                // Heat: thermal kick
                let mix0 = pcg_hash(p.p_meta.y ^ (uniforms.modes.z * 747796405u) ^ uniforms.modes.w ^ 0x41c64e6du);
                let mix1 = pcg_hash(mix0 ^ 0x9e3779b9u);
                let mix2 = pcg_hash(mix1 ^ 0x85ebca6bu);
                let mix3 = pcg_hash(mix2 ^ 0xc2b2ae35u);
                let g01 = rand_normal2(mix0, mix1);
                let g23 = rand_normal2(mix2, mix3);
                let kick = vec3<f32>(g01.x, g01.y, select(0.0, g23.x, is_3d));
                vel += kick * (brush_str * falloff * sqrt(max(dt, 1e-5)) * 0.4);
            } else if (brush_mode == 5u) {
                // Freeze
                let damp = max(1.0 - clamp(brush_str * falloff * dt * 2.0, 0.0, 0.95), 0.0);
                vel *= damp;
            }
        }
    }

    if (!is_3d) {
        force.z = 0.0;
    }
    force = clamp_vec3_finite(force, f_max);

    if (integrator == 2u) {
        vel = vec3<f32>(0.0, 0.0, 0.0);
    } else {
        if (!is_finite_vec3(vel)) {
            vel = vec3<f32>(0.0, 0.0, 0.0);
        }
        vel += 0.5 * dt * force * inv_mass;
    }

    if (!is_3d) {
        vel.z = 0.0;
    }
    vel = clamp_vec3_finite(vel, v_max);

    let pe_safe = select(0.0, res.pe, is_finite_f32(res.pe));
    let vir_safe = select(0.0, res.virial, is_finite_f32(res.virial));

    p.vel_inv_mass = vec4<f32>(vel, inv_mass);
    p.force_pot = vec4<f32>(force, pe_safe);
    particles_out[id] = p;
    virial_out[id] = vir_safe;
}
