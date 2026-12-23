// Pressure tensor of the current configuration, before division by the volume:
// the sum of m v⊗v over particles and of r⊗f over pairs and three-body arms.
//
// Runs after a step, while `particles` is still in grid order. Every workgroup leaves one partial
// sum, and `stress_reduce` adds them into the slot of the step in `series`.

// #include "common/sim_types.wgsl"
// #include "common/generated_constants.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/pair_potentials.wgsl"
// #include "common/stillinger_weber.wgsl"

// Diagonal [xx, yy, zz] and off-diagonal [xy, xz, yz] parts of a symmetric tensor.
// `diagonal.w` counts particles whose bond list was too short to hold all neighbors.
struct SymmetricTensor {
    diagonal: vec4<f32>,
    shear: vec4<f32>,
};

const STRESS_GROUP: u32 = 64u;
const STRESS_SLOTS: u32 = 64u;

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(5) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(6) var<storage, read_write> partials: array<SymmetricTensor>;
@group(0) @binding(7) var<storage, read_write> series: array<SymmetricTensor>;
@group(0) @binding(8) var<storage, read> sw_bonds: array<SwBondGpu>;
@group(0) @binding(9) var<storage, read> sw_counts: array<u32>;
@group(0) @binding(10) var<storage, read> sw_triplets: array<SwTripletGpu>;

var<workgroup> group_sum: array<SymmetricTensor, STRESS_GROUP>;

fn plus(a: SymmetricTensor, b: SymmetricTensor) -> SymmetricTensor {
    return SymmetricTensor(a.diagonal + b.diagonal, a.shear + b.shear);
}

// The symmetric part of `weight · a⊗b`.
fn outer(a: vec3<f32>, b: vec3<f32>, weight: f32) -> SymmetricTensor {
    return SymmetricTensor(
        vec4<f32>(a * b * weight, 0.0),
        vec4<f32>((a.xxy * b.yzz + a.yzz * b.xxy) * (0.5 * weight), 0.0),
    );
}

// Leaves the sum over the workgroup in `group_sum[0]`.
fn add_up_group(lid: u32) {
    workgroupBarrier();
    for (var half = STRESS_GROUP / 2u; half > 0u; half = half >> 1u) {
        if (lid < half) {
            group_sum[lid] = plus(group_sum[lid], group_sum[lid + half]);
        }
        workgroupBarrier();
    }
}

fn particle_stress(id: u32) -> SymmetricTensor {
    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let num_species = max(uniforms.counts.y, 1u);
    let grid_cells = max(uniforms.grid_cells.xyz, vec3<u32>(1u));
    let max_force = max(uniforms.step_params.z, 1e-3);

    let p = particles[id];
    let pos = p.pos_radius.xyz;
    let vel = p.vel_inv_mass.xyz;
    let type_i = p.p_meta.x;
    var total = outer(vel, vel, 1.0 / p.vel_inv_mass.w);
    if (type_i >= num_species) {
        return total;
    }

    let local = aux[id].unwrapped_local.w;
    let cell = grid_cell_coord(pos, grid_cells, uniforms.box_size.xyz, boundary, is_3d);
    let nr = grid_neighbor_range(grid_cells, boundary, is_3d);
    for (var dz = nr.min_off.z; dz <= nr.max_off.z; dz += 1) {
        let ncz = select(0, grid_resolve_axis(cell.z + dz, grid_cells.z, boundary), is_3d);
        if (ncz < 0) { continue; }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell.y + dy, grid_cells.y, boundary);
            if (ncy < 0) { continue; }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell.x + dx, grid_cells.x, boundary);
                if (ncx < 0) { continue; }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), grid_cells);
                let end = cell_offsets[cid] + cell_counts[cid];
                for (var j = cell_offsets[cid]; j < end; j += 1u) {
                    if (j == id) { continue; }
                    let dr = min_image_delta(pos, particles[j].pos_radius.xyz, uniforms.box_size.xyz, boundary, is_3d);
                    let r2 = dot(dr, dr);
                    let type_j = particles[j].p_meta.x;
                    if (r2 < 1e-10 || type_j >= num_species) { continue; }
                    let pair_idx = type_i * num_species + type_j;
                    let flags = pair_table[pair_idx].p_meta.x;
                    let cutoff_sq = pair_table[pair_idx].morse.w;
                    if (flags == 0u || (cutoff_sq > 0.0 && r2 >= cutoff_sq)) { continue; }
                    let r = sqrt(r2);
                    let force = eval_pairwise(pair_idx, flags, r, local, max_force).y;
                    // Each pair is met from both sides.
                    total = plus(total, outer(dr, dr, 0.5 * force / r));
                }
            }
        }
    }
    return total;
}

@compute @workgroup_size(64, 1, 1)
fn stress_pairs(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    if (gid.x < uniforms.counts.x) {
        group_sum[lid] = particle_stress(gid.x);
    } else {
        group_sum[lid] = SymmetricTensor(vec4<f32>(0.0), vec4<f32>(0.0));
    }
    add_up_group(lid);
    if (lid == 0u) {
        partials[group.x] = group_sum[0];
    }
}

// Three-body arms around the apex `id`, from the bond list of the last force evaluation.
fn apex_stress(id: u32) -> SymmetricTensor {
    var total = SymmetricTensor(vec4<f32>(0.0), vec4<f32>(0.0));
    let count = sw_counts[id];
    if (count > SW_MAX_BONDS) {
        total.diagonal.w = 1.0;
        return total;
    }
    let num_species = max(uniforms.counts.y, 1u);
    let apex_type = particles[id].p_meta.x;
    let base = id * SW_MAX_BONDS;
    for (var a = 0u; a < count; a += 1u) {
        let bond_a = sw_bonds[base + a];
        for (var b = a + 1u; b < count; b += 1u) {
            let bond_b = sw_bonds[base + b];
            let res = eval_sw_triplet_precomputed(apex_type, bond_a, bond_b, num_species);
            total = plus(total, outer(bond_a.u_hat_inv_r.xyz, res.f_arm_u, 1.0 / bond_a.u_hat_inv_r.w));
            total = plus(total, outer(bond_b.u_hat_inv_r.xyz, res.f_arm_v, 1.0 / bond_b.u_hat_inv_r.w));
        }
    }
    return total;
}

@compute @workgroup_size(64, 1, 1)
fn stress_three_body(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    if (gid.x < uniforms.counts.x) {
        group_sum[lid] = apex_stress(gid.x);
    } else {
        group_sum[lid] = SymmetricTensor(vec4<f32>(0.0), vec4<f32>(0.0));
    }
    add_up_group(lid);
    if (lid == 0u) {
        let pair_groups = (uniforms.counts.x + STRESS_GROUP - 1u) / STRESS_GROUP;
        partials[pair_groups + group.x] = group_sum[0];
    }
}

@compute @workgroup_size(64, 1, 1)
fn stress_reduce(@builtin(local_invocation_index) lid: u32) {
    let pair_groups = (uniforms.counts.x + STRESS_GROUP - 1u) / STRESS_GROUP;
    let groups = select(pair_groups, 2u * pair_groups, uniforms.flags.y != 0u);
    var total = SymmetricTensor(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var i = lid; i < groups; i += STRESS_GROUP) {
        total = plus(total, partials[i]);
    }
    group_sum[lid] = total;
    add_up_group(lid);
    if (lid == 0u) {
        series[uniforms.modes.z % STRESS_SLOTS] = group_sum[0];
    }
}
