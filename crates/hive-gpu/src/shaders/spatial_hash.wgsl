// Spatial hash grid binning and scatter-sort into contiguous cell-ordered double buffers.

// #include "common/sim_types.wgsl"
// #include "common/grid_neighbors.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles_src: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> aux_src: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read_write> cell_counts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> cell_cursor: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> particles_dst: array<ParticleGpu>;
@group(0) @binding(7) var<storage, read_write> aux_dst: array<AuxParticleGpu>;
// The particles of every cell as [orig_id, index in particles_src], in no particular order.
@group(0) @binding(8) var<storage, read_write> cell_items: array<vec2<u32>>;

fn cell_index_for_pos(pos: vec3<f32>) -> u32 {
    let cells = max(uniforms.grid_cells.xyz, vec3<u32>(1u));
    let coord = grid_cell_coord(pos, cells, uniforms.box_size.xyz, uniforms.counts.w, uniforms.counts.z != 0u);
    return grid_cell_id(coord, cells);
}

@compute @workgroup_size(64, 1, 1)
fn zero_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= uniforms.grid_cells.w) {
        return;
    }
    atomicStore(&cell_counts[cid], 0u);
    atomicStore(&cell_cursor[cid], 0u);
}

@compute @workgroup_size(64, 1, 1)
fn count_cells(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let pos = particles_src[id].pos_radius.xyz;
    let cid = cell_index_for_pos(pos);
    atomicAdd(&cell_counts[cid], 1u);
}

@compute @workgroup_size(64, 1, 1)
fn list_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let cid = cell_index_for_pos(particles_src[id].pos_radius.xyz);
    let slot = cell_offsets[cid] + atomicAdd(&cell_cursor[cid], 1u);
    if (slot < uniforms.counts.x) {
        cell_items[slot] = vec2<u32>(particles_src[id].p_meta.y, id);
    }
}

// Places the particles of a cell in the order of their orig_id. The sums over neighbors then add
// their terms in the same order in every run, and the same seed gives the same bits.
@compute @workgroup_size(64, 1, 1)
fn scatter_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let p = particles_src[id];
    let orig_id = p.p_meta.y;
    let cid = cell_index_for_pos(p.pos_radius.xyz);
    let start = cell_offsets[cid];
    let end = min(start + atomicLoad(&cell_counts[cid]), uniforms.counts.x);
    var dst_idx = start;
    for (var slot = start; slot < end; slot += 1u) {
        let item = cell_items[slot];
        // Imported frames can repeat an orig_id.
        if (item.x < orig_id || (item.x == orig_id && item.y < id)) {
            dst_idx += 1u;
        }
    }
    if (dst_idx < uniforms.counts.x) {
        particles_dst[dst_idx] = p;
        aux_dst[dst_idx] = aux_src[id];
    }
}
