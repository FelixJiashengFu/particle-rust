// First half of integration step: Velocity Verlet half-kick + drift,
// Langevin BAOAB (B-A-O-A), or steepest-descent Minimize.
// Updates AuxParticleGpu.unwrapped_local.xyz for exact MSD across periodic boundaries.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read_write> aux: array<AuxParticleGpu>;
@group(0) @binding(3) var<storage, read> cluster_by_orig: array<i32>;

@compute @workgroup_size(64, 1, 1)
fn apply_clusters(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let oid = particles[id].p_meta.y;
    if (oid < arrayLength(&cluster_by_orig)) {
        let cid = cluster_by_orig[oid];
        particles[id].p_meta.z = select(u32(cid), 0xFFFFFFFFu, cid < 0);
    } else {
        particles[id].p_meta.z = 0xFFFFFFFFu;
    }
}

fn wrap_periodic(x: f32, size: f32) -> f32 {
    let s = max(size, 1e-3);
    var w = x - floor(x / s) * s;
    if (w >= s) {
        w -= s;
    }
    return clamp(w, 0.0, s - 1e-6);
}

fn reflect_axis(position: f32, velocity: f32, size: f32) -> vec2<f32> {
    let s = max(size, 1e-3);
    var p = position;
    var v = velocity;
    if (p <= 0.0 || p >= s) {
        var phase = abs(p);
        if (!is_finite_f32(phase)) {
            return vec2<f32>(1e-5, -abs(v));
        }
        // A remainder is needed only for an overshoot of at least two widths.
        if (phase - s >= s) {
            phase %= 2.0 * s;
        }
        if (phase >= s) {
            p = s - (phase - s);
            v = -abs(v);
        } else {
            p = phase;
            v = abs(v);
        }
    }
    return vec2<f32>(clamp(p, 1e-5, s - 1e-5), v);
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

fn clamp_vel(vel: vec3<f32>, v_max: f32) -> vec3<f32> {
    return clamp_vec3_finite(vel, max(v_max, 1e-3));
}

@compute @workgroup_size(64, 1, 1)
fn verlet_half(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    var p = particles[id];
    var a_data = aux[id];

    let is_3d = uniforms.counts.z != 0u;
    let boundary = uniforms.counts.w;
    let integrator = uniforms.modes.x; // 0=Verlet, 1=Langevin, 2=Minimize
    let step_idx = uniforms.modes.z;
    let rng_seed = uniforms.modes.w;

    let dt = uniforms.step_params.x;
    let v_max = uniforms.step_params.y;
    let gamma = max(uniforms.step_params.w, 0.0);
    let target_v2 = max(uniforms.thermo_params.x, 0.0);

    var pos = p.pos_radius.xyz;
    let old_pos = pos;
    var vel = p.vel_inv_mass.xyz;
    let inv_mass = p.vel_inv_mass.w;
    var force = p.force_pot.xyz;

    if (!is_finite_vec3(vel)) {
        vel = vec3<f32>(0.0, 0.0, 0.0);
    }
    if (!is_finite_vec3(force)) {
        force = vec3<f32>(0.0, 0.0, 0.0);
    }

    if (!is_3d) {
        pos.z = 0.0;
        vel.z = 0.0;
        force.z = 0.0;
    }

    if (integrator == 2u) {
        // Minimize: steepest descent step proportional to force
        let step_vec = force * inv_mass * dt;
        let max_disp = min(max(v_max, 1e-3) * dt, uniforms.thermo_params.z);
        let disp = clamp_vec3_finite(step_vec, max_disp);
        pos += disp;
        vel = vec3<f32>(0.0, 0.0, 0.0);
    } else if (integrator == 1u) {
        // Langevin BAOAB: B (half-kick), A (half-drift), O (OU noise), A (half-drift)
        vel += 0.5 * dt * force * inv_mass;
        vel = clamp_vel(vel, v_max);
        pos += 0.5 * dt * vel;

        let dim = select(2.0, 3.0, is_3d);
        let kT = max(target_v2 / dim, 0.0);
        let c1 = exp(-clamp(gamma * dt, 0.0, 40.0));
        let sigma_v = sqrt(max((1.0 - c1 * c1) * kT * inv_mass, 0.0));

        let orig_id = p.p_meta.y;
        let mix0 = pcg_hash(orig_id ^ (step_idx * 747796405u) ^ rng_seed);
        let mix1 = pcg_hash(mix0 ^ 0x9e3779b9u);
        let mix2 = pcg_hash(mix1 ^ 0x85ebca6bu);
        let mix3 = pcg_hash(mix2 ^ 0xc2b2ae35u);
        let g01 = rand_normal2(mix0, mix1);
        let g23 = rand_normal2(mix2, mix3);
        let noise = vec3<f32>(g01.x, g01.y, select(0.0, g23.x, is_3d));

        vel = c1 * vel + sigma_v * noise;
        vel = clamp_vel(vel, v_max);
        pos += 0.5 * dt * vel;
    } else {
        // Velocity Verlet: half-kick + full drift
        vel += 0.5 * dt * force * inv_mass;
        pos += dt * vel;
    }

    if (!is_3d) {
        pos.z = 0.0;
        vel.z = 0.0;
    }

    // Track unwrapped coordinates for exact MSD before wrapping/reflecting
    let raw_disp = pos - old_pos;
    var unwrapped = a_data.unwrapped_local.xyz + raw_disp;

    // Apply boundary conditions
    let bx = max(uniforms.box_size.x, 1e-3);
    let by = max(uniforms.box_size.y, 1e-3);
    let bz = max(uniforms.box_size.z, 1e-3);

    if (boundary == 0u) {
        pos.x = wrap_periodic(pos.x, bx);
        pos.y = wrap_periodic(pos.y, by);
        if (is_3d) {
            pos.z = wrap_periodic(pos.z, bz);
        }
    } else if (boundary == 2u) {
        let rx = reflect_axis(pos.x, vel.x, bx);
        pos.x = rx.x;
        vel.x = rx.y;
        let ry = reflect_axis(pos.y, vel.y, by);
        pos.y = ry.x;
        vel.y = ry.y;
        if (is_3d) {
            let rz = reflect_axis(pos.z, vel.z, bz);
            pos.z = rz.x;
            vel.z = rz.y;
        }
        unwrapped = pos;
    } else {
        // SoftWall: keep particles strictly inside the grid bounds if velocity carried them slightly out
        pos.x = clamp(pos.x, SOFT_WALL_CLAMP_EPS, max(bx - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS));
        pos.y = clamp(pos.y, SOFT_WALL_CLAMP_EPS, max(by - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS));
        if (is_3d) {
            pos.z = clamp(pos.z, SOFT_WALL_CLAMP_EPS, max(bz - SOFT_WALL_CLAMP_EPS, SOFT_WALL_CLAMP_EPS));
        }
        unwrapped = pos;
    }

    if (!is_3d) {
        unwrapped.z = 0.0;
    }

    p.pos_radius = vec4<f32>(pos, p.pos_radius.w);
    p.vel_inv_mass = vec4<f32>(vel, inv_mass);
    a_data.unwrapped_local = vec4<f32>(unwrapped, a_data.unwrapped_local.w);
    particles[id] = p;
    aux[id] = a_data;
}
