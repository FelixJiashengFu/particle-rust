// Dynamic GPU bond extraction over 3^d spatial-hash cells with atomic indirect draw args.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/render_types.wgsl"
// #include "common/grid_neighbors.wgsl"

struct DrawIndirectArgsAtomic {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<uniform> visual: VisualUniformsGpu;
@group(0) @binding(2) var<storage, read> particles: array<ParticleGpu>;
@group(0) @binding(3) var<storage, read> pair_table: array<PairInteractionGpu>;
@group(0) @binding(4) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> cell_counts: array<u32>;
@group(0) @binding(6) var<storage, read_write> bond_instances: array<BondInstanceGpu>;
@group(0) @binding(7) var<storage, read_write> bond_indirect: DrawIndirectArgsAtomic;

fn species_visible(tid: u32) -> bool {
    if (tid >= 64u) {
        return true;
    }
    if (tid < 32u) {
        return ((visual.filter_meta.x >> tid) & 1u) != 0u;
    }
    return ((visual.filter_meta.y >> (tid - 32u)) & 1u) != 0u;
}

fn in_slab(pos: vec3<f32>) -> bool {
    let mask = (visual.filter_meta.z >> 4u) & 7u;
    if ((mask & 1u) != 0u && (pos.x < visual.slab_min.x || pos.x > visual.slab_max.x)) {
        return false;
    }
    if ((mask & 2u) != 0u && (pos.y < visual.slab_min.y || pos.y > visual.slab_max.y)) {
        return false;
    }
    if ((mask & 4u) != 0u && (pos.z < visual.slab_min.z || pos.z > visual.slab_max.z)) {
        return false;
    }
    return true;
}

fn particle_culled(p: ParticleGpu) -> bool {
    if (p.pos_radius.w <= 0.0 && visual.modes.w == 0u) {
        return true;
    }
    if (!species_visible(p.p_meta.x) || !in_slab(p.pos_radius.xyz)) {
        return true;
    }
    let flags = visual.filter_meta.z;
    let cid = p.p_meta.z;
    if (((flags >> 2u) & 1u) != 0u && cid == 0xFFFFFFFFu) {
        return true;
    }
    if (((flags >> 3u) & 1u) != 0u && cid != visual.filter_meta.w) {
        return true;
    }
    // Scalar Hide mode for particle-resident metrics (Speed=1, Force=2, PotentialEnergy=3).
    if ((flags & 3u) == 1u) {
        let mode = visual.modes.x;
        if (mode == 1u || mode == 2u || mode == 3u) {
            var val = p.force_pot.w;
            if (mode == 1u) {
                val = length(p.vel_inv_mass.xyz);
            } else if (mode == 2u) {
                val = length(p.force_pot.xyz);
            }
            if (val < visual.filter_bounds.x || val > visual.filter_bounds.y) {
                return true;
            }
        }
    }
    return false;
}

@compute @workgroup_size(1, 1, 1)
fn reset_bond_indirect() {
    bond_indirect.vertex_count = 72u; // 12-sided cylinder (12 * 6 vertices)
    atomicStore(&bond_indirect.instance_count, 0u);
    bond_indirect.first_vertex = 0u;
    bond_indirect.first_instance = 0u;
}

@compute @workgroup_size(64, 1, 1)
fn extract_bonds(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    if (visual.modes.z == 0u) {
        return;
    }

    let pi = particles[id];
    if (particle_culled(pi)) {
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
    let max_bonds = visual.select_meta.z;
    let rad_scale = max(visual.range_params.w, 0.1);

    let pos_i = pi.pos_radius.xyz;
    let type_i = pi.p_meta.x;
    if (type_i >= num_species) {
        return;
    }
    let cell = grid_cell_coord(pos_i, grid_cells, uniforms.box_size.xyz, boundary, is_3d);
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
                let start = cell_offsets[cid];
                let end = start + cell_counts[cid];
                for (var j = start; j < end; j += 1u) {
                    if (j <= id) {
                        continue;
                    }
                    let pj = particles[j];
                    if (particle_culled(pj)) {
                        continue;
                    }
                    let type_j = pj.p_meta.x;
                    if (type_i >= num_species || type_j >= num_species) {
                        continue;
                    }
                    let pair_idx = type_i * num_species + type_j;
                    if (pair_table[pair_idx].p_meta.z == 0u) {
                        continue;
                    }
                    let cutoff = pair_table[pair_idx].bond_params.x;
                    if (cutoff <= 0.0) {
                        continue;
                    }
                    // Use raw world delta so bonds spanning periodic wrap edges are omitted cleanly
                    var d = pj.pos_radius.xyz - pos_i;
                    if (!is_3d) {
                        d.z = 0.0;
                    }
                    let d2 = dot(d, d);
                    if (d2 < 1e-10 || d2 > cutoff * cutoff) {
                        continue;
                    }
                    let slot = atomicAdd(&bond_indirect.instance_count, 1u);
                    if (slot < max_bonds) {
                        var b_pos_a = pos_i;
                        var b_pos_b = pj.pos_radius.xyz;
                        if (!is_3d) {
                            b_pos_a.z = 0.0;
                            b_pos_b.z = 0.0;
                        }
                        let bond_radius = pair_table[pair_idx].bond_params.y;
                        let bond_style = pair_table[pair_idx].p_meta.y;
                        let bond_color = pair_table[pair_idx].bond_color;
                        bond_instances[slot] = BondInstanceGpu(
                            vec4<f32>(b_pos_a, bond_radius * rad_scale),
                            vec4<f32>(b_pos_b, bitcast<f32>(bond_style)),
                            bond_color
                        );
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(1, 1, 1)
fn clamp_bond_indirect() {
    let max_bonds = visual.select_meta.z;
    let cnt = atomicLoad(&bond_indirect.instance_count);
    if (cnt > max_bonds) {
        atomicStore(&bond_indirect.instance_count, max_bonds);
    }
}
