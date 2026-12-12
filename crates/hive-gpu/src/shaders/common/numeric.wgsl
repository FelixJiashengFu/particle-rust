// Shared IEEE-754 finite checks, sanitization, and overflow-safe vector clamping helpers.

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn is_finite_vec3(v: vec3<f32>) -> bool {
    return is_finite_f32(v.x) && is_finite_f32(v.y) && is_finite_f32(v.z);
}

fn sanitize_f32(x: f32) -> f32 {
    return select(0.0, x, is_finite_f32(x));
}

fn sanitize_vec4(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        sanitize_f32(v.x),
        sanitize_f32(v.y),
        sanitize_f32(v.z),
        sanitize_f32(v.w),
    );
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
