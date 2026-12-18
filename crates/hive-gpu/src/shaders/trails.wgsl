// Instanced line-list shader for particle trails stored in the GPU ring buffer.

// #include "common/render_types.wgsl"

@group(0) @binding(0) var<uniform> camera: CameraUniformsGpu;
@group(0) @binding(1) var<uniform> trail: TrailUniformsGpu;
@group(0) @binding(2) var<storage, read> trail_meta: array<TrailMetaGpu>;
@group(0) @binding(3) var<storage, read> trail_positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> trail_style: array<vec4<f32>>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var out: VsOut;
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0);

    let max_particles = min(trail.counts.y, min(arrayLength(&trail_meta), arrayLength(&trail_style)));
    if (iid >= max_particles) {
        return out;
    }

    let style = trail_style[iid];
    if (style.a <= 0.0) {
        return out;
    }

    let t_meta = trail_meta[iid];
    let effective_len = min(t_meta.count, trail.counts.z);
    if (effective_len < 2u) {
        return out;
    }

    let seg_idx = vid >> 1u;
    let endpoint = vid & 1u;
    let seg_count = effective_len - 1u;
    if (seg_idx >= seg_count) {
        return out;
    }

    let base_idx = iid * TRAIL_RING_SLOTS;
    if (base_idx + TRAIL_RING_SLOTS > arrayLength(&trail_positions)) {
        return out;
    }

    let oldest = (t_meta.head + TRAIL_RING_SLOTS - effective_len) % TRAIL_RING_SLOTS;
    let slot_a = (oldest + seg_idx) % TRAIL_RING_SLOTS;
    let slot_b = (oldest + seg_idx + 1u) % TRAIL_RING_SLOTS;

    let pos_a = trail_positions[base_idx + slot_a].xyz;
    let pos_b = trail_positions[base_idx + slot_b].xyz;

    if (trail.counts.w != 0u) {
        let d = pos_b - pos_a;
        if (dot(d, d) > trail.params.x) {
            return out;
        }
    }

    let pos = select(pos_a, pos_b, endpoint == 1u);
    let t = f32(seg_idx + endpoint) / f32(seg_count);
    out.clip_pos = camera.view_proj * vec4<f32>(pos, 1.0);
    out.color = vec4<f32>(style.rgb, 0.55 * style.a * t);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return in.color;
}
