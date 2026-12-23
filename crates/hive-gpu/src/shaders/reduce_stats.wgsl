// Workgroup tree reduction for [sum_v2, sum_ke, sum_pe, sum_virial] + GPU thermostat scaling.

// #include "common/sim_types.wgsl"
// #include "common_physics.wgsl"
// #include "common/numeric.wgsl"

@group(0) @binding(0) var<uniform> uniforms: SimUniformsGpu;
@group(0) @binding(1) var<storage, read_write> particles: array<ParticleGpu>;
@group(0) @binding(2) var<storage, read> virial_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial_stats: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> stats_out: vec4<f32>;
@group(0) @binding(5) var<storage, read_write> thermo_state: ThermoStateGpu;

var<workgroup> sdata: array<vec4<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn reduce_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
    @builtin(workgroup_id) wg_vec: vec3<u32>,
) {
    let lid = lid_vec.x;
    let id = gid.x;
    var val = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    if (id < uniforms.counts.x) {
        let p = particles[id];
        let v = p.vel_inv_mass.xyz;
        let v2 = sanitize_f32(dot(v, v));
        let ke = sanitize_f32(0.5 * v2 / p.vel_inv_mass.w);
        let pe = sanitize_f32(p.force_pot.w);
        let vir = sanitize_f32(virial_in[id]);
        val = vec4<f32>(v2, ke, pe, vir);
    }

    sdata[lid] = val;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            sdata[lid] = sanitize_vec4(sdata[lid] + sdata[lid + s]);
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        partial_stats[wg_vec.x] = sanitize_vec4(sdata[0]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn reduce_partials(@builtin(local_invocation_id) lid_vec: vec3<u32>) {
    let lid = lid_vec.x;
    let n = uniforms.counts.x;
    let num_partials = select(1u, (n + 255u) / 256u, n > 0u);

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if (n > 0u) {
        for (var i = lid; i < num_partials; i += 256u) {
            acc = sanitize_vec4(acc + sanitize_vec4(partial_stats[i]));
        }
    }

    sdata[lid] = acc;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            sdata[lid] = sanitize_vec4(sdata[lid] + sdata[lid + s]);
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        stats_out = sanitize_vec4(sdata[0]);
    }
}

@compute @workgroup_size(1, 1, 1)
fn thermostat_compute_scale() {
    let n = max(uniforms.counts.x, 1u);
    let is_3d = uniforms.counts.z != 0u;
    let integrator = uniforms.modes.x;
    let thermostat = uniforms.modes.y;
    let dt = uniforms.step_params.x;
    let target_v2 = max(uniforms.thermo_params.x, 0.0);
    let strength = max(uniforms.thermo_params.y, 0.0);

    var scale = 1.0;
    if (integrator == 0u) {
        if (thermostat == 1u && strength > 0.0) {
            // Berendsen
            if (is_finite_f32(stats_out.x)) {
                let avg_v2 = stats_out.x / f32(n);
                let ratio = target_v2 / max(avg_v2, 0.1);
                let candidate = sqrt(max(1.0 + dt * strength * (ratio - 1.0), 0.01));
                if (is_finite_f32(candidate)) {
                    scale = candidate;
                }
            }
        } else if (thermostat == 3u) {
            // Nose-Hoover
            if (is_finite_f32(stats_out.y)) {
                let d = select(2.0, 3.0, is_3d);
                let kT = max(target_v2 / d, 0.0);
                let dof = d * f32(n);
                let q = max(dof * max(kT, 0.05) * 10.0, 1.0);
                let dxi = (2.0 * stats_out.y - dof * kT) / q;
                let prev_xi = sanitize_f32(thermo_state.state.x);
                if (is_finite_f32(dxi)) {
                    let xi = clamp(prev_xi + dt * dxi, -10.0, 10.0);
                    let candidate = exp(clamp(-xi * dt, -0.5, 0.5));
                    if (is_finite_f32(xi) && is_finite_f32(candidate)) {
                        scale = candidate;
                        thermo_state.state.x = xi;
                    }
                }
            }
        }
    }
    thermo_state.state.y = select(1.0, scale, is_finite_f32(scale));
}

@compute @workgroup_size(64, 1, 1)
fn thermostat_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }

    let is_3d = uniforms.counts.z != 0u;
    let integrator = uniforms.modes.x;
    let thermostat = uniforms.modes.y;
    let v_max = max(uniforms.step_params.y, 1e-3);
    let dt = uniforms.step_params.x;
    let gamma = max(uniforms.step_params.w, 0.0);
    let target_v2 = max(uniforms.thermo_params.x, 0.0);

    var p = particles[id];
    var vel = p.vel_inv_mass.xyz;
    if (!is_finite_vec3(vel)) {
        vel = vec3<f32>(0.0, 0.0, 0.0);
    }

    if (integrator == 0u && (thermostat == 1u || thermostat == 3u)) {
        let scale = select(1.0, thermo_state.state.y, is_finite_f32(thermo_state.state.y));
        vel *= scale;
    } else if (integrator == 0u && thermostat == 2u) {
        // Langevin thermostat under Velocity Verlet
        let dim = select(2.0, 3.0, is_3d);
        let kT = max(target_v2 / dim, 0.0);
        let c1 = exp(-clamp(gamma * dt, 0.0, 40.0));
        let sigma_v = sqrt(max((1.0 - c1 * c1) * kT * p.vel_inv_mass.w, 0.0));
        let orig_id = p.p_meta.y;
        let step_idx = uniforms.modes.z;
        let rng_key = uniforms.modes.w;
        let mix0 = pcg_hash(orig_id ^ (step_idx * 747796405u) ^ rng_key ^ 0x517cc1b7u);
        let mix1 = pcg_hash(mix0 ^ 0x9e3779b9u);
        let mix2 = pcg_hash(mix1 ^ 0x85ebca6bu);
        let mix3 = pcg_hash(mix2 ^ 0xc2b2ae35u);
        let g01 = rand_normal2(mix0, mix1);
        let g23 = rand_normal2(mix2, mix3);
        let noise = vec3<f32>(g01.x, g01.y, select(0.0, g23.x, is_3d));
        vel = c1 * vel + sigma_v * noise;
    }

    if (!is_3d) {
        vel.z = 0.0;
    }
    vel = clamp_vec3_finite(vel, v_max);
    p.vel_inv_mass = vec4<f32>(vel, p.vel_inv_mass.w);
    particles[id] = p;
}

// Moves the particles of a volume move into the new box: positions take the length factor in
// `thermo_params.w`, velocities its inverse. `box_size` already holds the new box.
@compute @workgroup_size(64, 1, 1)
fn barostat_rescale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= uniforms.counts.x) {
        return;
    }
    let factor = uniforms.thermo_params.w;
    let axes = select(vec3<bool>(true, true, false), vec3<bool>(true), uniforms.counts.z != 0u);
    let p = particles[id];
    let scaled = p.pos_radius.xyz * factor;
    // Rounding can land exactly on the upper edge, which is the same point as zero.
    let inside = select(vec3<f32>(0.0), scaled, scaled < uniforms.box_size.xyz);
    particles[id].pos_radius = vec4<f32>(select(p.pos_radius.xyz, inside, axes), p.pos_radius.w);
    particles[id].vel_inv_mass = vec4<f32>(
        select(p.vel_inv_mass.xyz, p.vel_inv_mass.xyz / factor, axes),
        p.vel_inv_mass.w,
    );
}
