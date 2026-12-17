// GPU ring-buffer trail history updater: appends each active particle's current position
// directly from `particles_a`, indexed by `orig_id` (`p_meta.y`).

// #include "common/sim_types.wgsl"
// #include "common/render_types.wgsl"

@group(0) @binding(0) var<uniform> trail: TrailUniformsGpu;
@group(0) @binding(1) var<storage, read> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> trail_meta: array<TrailMetaGpu>;
@group(0) @binding(3) var<storage, read_write> trail_positions: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> visual: VisualUniformsGpu;
@group(0) @binding(5) var<storage, read> particle_colors: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> trail_style: array<vec4<f32>>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n = min(trail.counts.x, arrayLength(&particles));
    if (idx >= n) {
        return;
    }

    let p = particles[idx];
    let oid = p.p_meta.y;
    let max_particles = min(trail.counts.y, arrayLength(&trail_meta));
    if (oid >= max_particles) {
        return;
    }

    let base_idx = oid * TRAIL_RING_SLOTS;
    if (base_idx + TRAIL_RING_SLOTS > arrayLength(&trail_positions)) {
        return;
    }

    var t_meta = trail_meta[oid];
    let pos = p.pos_radius.xyz;

    // Suppress duplicate consecutive positions (matches CPU `q.back().copied() != Some(pos)`).
    if (t_meta.count > 0u) {
        let last_slot = (t_meta.head + (TRAIL_RING_SLOTS - 1u)) % TRAIL_RING_SLOTS;
        let last_pos = trail_positions[base_idx + last_slot].xyz;
        if (all(last_pos == pos)) {
            return;
        }
    }

    let write_slot = t_meta.head % TRAIL_RING_SLOTS;
    trail_positions[base_idx + write_slot] = vec4<f32>(pos, 1.0);
    t_meta.head = (write_slot + 1u) % TRAIL_RING_SLOTS;
    t_meta.count = min(t_meta.count + 1u, TRAIL_RING_SLOTS);
    trail_meta[oid] = t_meta;
}

@compute @workgroup_size(64)
fn sync_styles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n = min(trail.counts.x, min(arrayLength(&particles), arrayLength(&particle_colors)));
    if (idx >= n) {
        return;
    }

    let p = particles[idx];
    let oid = p.p_meta.y;
    let max_particles = min(trail.counts.y, arrayLength(&trail_style));
    if (oid >= max_particles) {
        return;
    }

    let col = particle_colors[idx];
    if ((p.pos_radius.w <= 0.0 && visual.modes.w == 0u) || col.a <= 0.0) {
        trail_style[oid] = vec4<f32>(0.0);
        return;
    }
    trail_style[oid] = col;
}
