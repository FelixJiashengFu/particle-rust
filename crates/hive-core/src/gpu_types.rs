use bytemuck::{Pod, Zeroable};

pub use crate::gpu_flags::{
    INDIV_ELECTRIC, INDIV_GRAVITY, INDIV_HARMONIC_TRAP, INDIV_MAGNETIC, INDIV_VORTEX,
    PAIR_BUCKINGHAM, PAIR_GAUSSIAN, PAIR_HARMONIC, PAIR_LENNARD_JONES, PAIR_MIE, PAIR_MORSE,
    PAIR_STILLINGER_WEBER, PAIR_TERSOFF_SIMPLE, PAIR_WCA, PAIR_YUKAWA,
};

/// 64-byte primary particle state shared between CPU and WGSL compute/render shaders.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ParticleGpu {
    /// `[x, y, z, radius]`
    pub pos_radius: [f32; 4],
    /// `[vx, vy, vz, inv_mass]`
    pub vel_inv_mass: [f32; 4],
    /// `[fx, fy, fz, potential_energy]`
    pub force_pot: [f32; 4],
    /// `[type_id, orig_id, cluster_id (u32::MAX = unassigned), flags]`
    pub meta: [u32; 4],
}

impl ParticleGpu {
    pub fn type_id(&self) -> u32 {
        self.meta[0]
    }

    pub fn orig_id(&self) -> u32 {
        self.meta[1]
    }

    pub fn cluster_id(&self) -> Option<u32> {
        let c = self.meta[2];
        if c == u32::MAX {
            None
        } else {
            Some(c)
        }
    }
}

/// 16-byte auxiliary per-particle state: unwrapped position for MSD and local coordination count.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct AuxParticleGpu {
    /// `[unwrapped_x, unwrapped_y, unwrapped_z, local_count]`
    pub unwrapped_local: [f32; 4],
}

/// 144-byte per-species properties and individual force parameters (all 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SpeciesGpu {
    pub color: [f32; 4],
    /// `[radius, mass, inv_mass, charge]`
    pub phys: [f32; 4],
    /// `[convert_to_type (-1 = none), indiv_flags, refresh_cached_radius, refresh_cached_mass]`
    pub convert_meta: [i32; 4],
    /// `[convert_chance, 0.0, 0.0, 0.0]`
    pub convert_params: [f32; 4],
    /// `[gx, gy, gz, vortex_inward_pull]`
    pub gravity_vec: [f32; 4],
    /// `[ex, ey, ez, 0.0]`
    pub electric_vec: [f32; 4],
    /// `[bx, by, bz, 0.0]`
    pub magnetic_vec: [f32; 4],
    /// `[cx, cy, cz, vortex_strength]`
    pub vortex_params: [f32; 4],
    /// `[tx, ty, tz, trap_k]`
    pub trap_params: [f32; 4],
}

/// 240-byte pairwise + Stillinger-Weber + bond visualization entry for `(type_a * N + type_b)`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PairInteractionGpu {
    /// `[flags, bond_style (0=Solid,1=Dashed,2=Glow), has_bond (0/1), 0]`
    pub meta: [u32; 4],
    /// `[lj_sigma, lj_epsilon, wca_sigma, wca_epsilon]`
    pub lj_wca: [f32; 4],
    /// `[morse_de, morse_a, morse_re, max_cutoff_sq (0 = unbounded)]`
    pub morse: [f32; 4],
    /// `[tersoff_A, tersoff_B, tersoff_lambda1, tersoff_lambda2]`
    pub tersoff_a: [f32; 4],
    /// `[tersoff_beta, tersoff_n, tersoff_cutoff_r, tersoff_cutoff_d]`
    pub tersoff_b: [f32; 4],
    /// `[yukawa_strength, yukawa_kappa, yukawa_cutoff, harmonic_k]`
    pub yukawa_harm: [f32; 4],
    /// `[harmonic_r0, harmonic_cutoff, lj_shifted_force_cutoff (0 = legacy), yukawa_v_shift]`
    pub harm_gauss: [f32; 4],
    /// `[mie_sigma, mie_epsilon, mie_n, mie_m]`
    pub mie_gauss: [f32; 4],
    /// `[buck_a, buck_b, buck_c, buck_r_min]`
    pub buckingham: [f32; 4],
    /// `[gauss_a, gauss_sigma, gauss_r0, mie_c]`
    pub gaussian: [f32; 4],
    /// `[sw_epsilon, sw_sigma, sw_a_cut, sw_big_a]`
    pub sw_two: [f32; 4],
    /// `[sw_big_b, sw_p, sw_q, sw_lambda]`
    pub sw_three: [f32; 4],
    /// `[sw_gamma, sw_cos_theta0, 0.0, 0.0]`
    pub sw_angle: [f32; 4],
    /// `[bond_cutoff, bond_radius, 0.0, 0.0]`
    pub bond_params: [f32; 4],
    /// `[r, g, b, a]`
    pub bond_color: [f32; 4],
}

/// 16-byte Stillinger-Weber 3-body angular triplet entry indexed symmetrically by
/// `(apex, min(arm_a, arm_b), max(arm_a, arm_b))`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SwTripletGpu {
    /// `[epsilon, lambda, cos_theta0, active (0.0 = inactive, 1.0 = active)]`
    pub params: [f32; 4],
}

/// Returns the number of symmetric Stillinger-Weber triplet entries for `num_species` species:
/// `num_species * num_species * (num_species + 1) / 2`.
#[inline]
pub fn sw_triplet_count(num_species: usize) -> usize {
    num_species
        .saturating_mul(num_species)
        .saturating_mul(num_species.saturating_add(1))
        / 2
}

/// Returns the symmetric triplet table index for `(apex, arm_a, arm_b)` with `num_species` species.
#[inline]
pub fn sw_triplet_index(apex: usize, arm_a: usize, arm_b: usize, num_species: usize) -> usize {
    let lo = arm_a.min(arm_b);
    let hi = arm_a.max(arm_b);
    let pair_stride = num_species * (num_species + 1) / 2;
    apex * pair_stride + (hi * (hi + 1)) / 2 + lo
}

/// 160-byte simulation uniform struct (every member is a 16-byte `[u32; 4]` or `[f32; 4]`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SimUniformsGpu {
    /// `[nx, ny, nz, total_cells]`
    pub grid_cells: [u32; 4],
    /// `[particle_count, species_count, is_3d (0/1), boundary_mode (0=Periodic,1=SoftWall,2=Reflect)]`
    pub counts: [u32; 4],
    /// `[integrator_mode (0=Verlet,1=Langevin,2=Minimize), thermostat_mode (0=None,1=Berendsen,2=Langevin,3=NoseHoover), step_index, step_rng_key]`
    pub modes: [u32; 4],
    /// `[brush_mode (0=Off,1=Attract,2=Repel,3=Vortex,4=Heat,5=Freeze), sw_enabled (0/1), local_count_needed (0/1), reaction_count]`
    pub flags: [u32; 4],
    /// `[width, height, depth (0 in 2D), min_cell_size]` (shaders derive per-axis cell widths as `box_size.xyz / grid_cells.xyz`)
    pub box_size: [f32; 4],
    /// `[dt, max_velocity, max_force, langevin_gamma]`
    pub step_params: [f32; 4],
    /// `[target_v2, target_strength, minimize_grid_displacement_cap, barostat_length_factor]`
    pub thermo_params: [f32; 4],
    /// `[wall_sigma, wall_epsilon, cutoff_r, cutoff_d]`
    pub wall_cutoff: [f32; 4],
    /// `[brush_x, brush_y, brush_z, brush_radius]`
    pub brush_pos: [f32; 4],
    /// `[brush_dx, brush_dy, brush_dz, brush_strength]`
    pub brush_dir: [f32; 4],
}

/// 16-byte GPU reduction output: `[sum_v2, sum_ke, sum_pe, sum_virial]`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuStatsOut {
    pub sum_v2: f32,
    pub sum_ke: f32,
    pub sum_pe: f32,
    pub sum_virial: f32,
}

/// 32-byte proximity pair reaction rule.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ReactionRuleGpu {
    /// `[reactant_a, reactant_b, product_a, product_b]`
    pub types: [u32; 4],
    /// `[cutoff, probability, energy_barrier, 0.0]`
    pub params: [f32; 4],
}
