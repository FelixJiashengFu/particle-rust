// Evaluates all 9 pairwise potentials, true 3-body Stillinger-Weber, 5 external forces,
// SoftWall WCA boundaries, and interactive mouse brush; integrates velocities and clamps force/velocity.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/numeric.wgsl"
// #include "common/pair_potentials.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_in: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> aux_in: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read_write> particles_out: array<ParticleGpu>;
@group(0) @binding(4) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(6) var<storage, read> species: array<SpeciesGpu>;
@group(0) @binding(7) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(8) var<storage, read_write> virial_out: array<f32>;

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
    let max_f = max(uniforms.step_params.z, 1e-3);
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
                    let dr = min_image_delta(pos_i, pj_pos, uniforms.box_size.xyz, boundary, is_3d);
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
        var d_b = min_image_delta(
            p.pos_radius.xyz,
            uniforms.brush_pos.xyz,
            uniforms.box_size.xyz,
            uniforms.counts.w,
            is_3d,
        );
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
