// Shared simulation GPU struct layouts matching `hive-core::gpu_types` and `hive-gpu::types`.

struct SimUniformsGpu {
    grid_cells: vec4<u32>,
    counts: vec4<u32>,
    modes: vec4<u32>,
    flags: vec4<u32>,
    box_size: vec4<f32>,
    step_params: vec4<f32>,
    thermo_params: vec4<f32>,
    wall_cutoff: vec4<f32>,
    brush_pos: vec4<f32>,
    brush_dir: vec4<f32>,
};

struct ParticleGpu {
    pos_radius: vec4<f32>,
    vel_inv_mass: vec4<f32>,
    force_pot: vec4<f32>,
    p_meta: vec4<u32>,
};

struct AuxParticleGpu {
    unwrapped_local: vec4<f32>,
};

struct SpeciesGpu {
    color: vec4<f32>,
    phys: vec4<f32>,
    convert_meta: vec4<i32>,
    convert_params: vec4<f32>,
    gravity_vec: vec4<f32>,
    electric_vec: vec4<f32>,
    magnetic_vec: vec4<f32>,
    vortex_params: vec4<f32>,
    trap_params: vec4<f32>,
};

struct PairInteractionGpu {
    p_meta: vec4<u32>,
    lj_wca: vec4<f32>,
    morse: vec4<f32>,
    tersoff_a: vec4<f32>,
    tersoff_b: vec4<f32>,
    yukawa_harm: vec4<f32>,
    harm_gauss: vec4<f32>,
    mie_gauss: vec4<f32>,
    buckingham: vec4<f32>,
    gaussian: vec4<f32>,
    sw_two: vec4<f32>,
    sw_three: vec4<f32>,
    sw_angle: vec4<f32>,
    bond_params: vec4<f32>,
    bond_color: vec4<f32>,
};

struct SwTripletGpu {
    params: vec4<f32>, // [epsilon, lambda, cos_theta0, active]
};

struct ThermoStateGpu {
    state: vec4<f32>,  // [nose_hoover_xi, scale, last_target_v2, 0.0]
    bounds: vec4<f32>, // [metric_min, metric_max, 0.0, 0.0]
};
