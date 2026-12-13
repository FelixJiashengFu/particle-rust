// Smooth coordination number (local_count) computed over 3^d neighbor cells (MIC-aware).
// Dispatched when Tersoff, Stillinger-Weber, or Neighbors coloring is active.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/grid_neighbors.wgsl"
// #include "common/tersoff.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> cell_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> cell_counts: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn compute_local_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let grid_cells = vec3<u32>(
        max(uniforms.grid_cells.x, 1u),
        max(uniforms.grid_cells.y, 1u),
        max(uniforms.grid_cells.z, 1u),
    );

    let cutoff_r = uniforms.wall_cutoff.z;
    let cutoff_d = uniforms.wall_cutoff.w;

    let pos_i = particles[id].pos_radius.xyz;
    let cell = grid_cell_coord(pos_i, grid_cells, uniforms.box_size.xyz, boundary, is_3d);
    let nr = grid_neighbor_range(grid_cells, boundary, is_3d);

    var count_acc = 0.0;

    for (var dz = nr.min_off.z; dz <= nr.max_off.z; dz += 1) {
        let ncz = select(0, grid_resolve_axis(cell.z + dz, grid_cells.z, boundary), is_3d);
        if (ncz < 0) {
            continue;
        }
        for (var dy = nr.min_off.y; dy <= nr.max_off.y; dy += 1) {
            let ncy = grid_resolve_axis(cell.y + dy, grid_cells.y, boundary);
            if (ncy < 0) {
                continue;
            }
            for (var dx = nr.min_off.x; dx <= nr.max_off.x; dx += 1) {
                let ncx = grid_resolve_axis(cell.x + dx, grid_cells.x, boundary);
                if (ncx < 0) {
                    continue;
                }
                let cid = grid_cell_id(vec3<i32>(ncx, ncy, ncz), grid_cells);
                let start = cell_offsets[cid];
                let cnt = cell_counts[cid];
                let end = start + cnt;
                for (var j = start; j < end; j += 1u) {
                    if (j == id) {
                        continue;
                    }
                    let dr = min_image_delta(pos_i, particles[j].pos_radius.xyz, uniforms.box_size.xyz, boundary, is_3d);
                    let d2 = dot(dr, dr);
                    if (d2 < 1e-10) {
                        continue;
                    }
                    let r = sqrt(d2);
                    count_acc += tersoff_fc(r, cutoff_r, cutoff_d);
                }
            }
        }
    }

    aux[id].unwrapped_local.w = count_acc;
}
