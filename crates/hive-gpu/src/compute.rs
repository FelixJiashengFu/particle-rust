use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use hive_core::{
    sw_triplet_count, AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu,
    ReactionRuleGpu, SimUniformsGpu, SpeciesGpu, SwTripletGpu, MAX_GRID_CELLS, MAX_PARTICLE_COUNT,
    MAX_SPECIES_COUNT,
};
use wgpu::util::DeviceExt;

use crate::limits::GpuLimitsValidator;
use crate::prefix_sum::{PrefixSumDispatch, PrefixSumPipeline};
use crate::readback::{PickParamsGpu, PickedParticleGpu};
use crate::types::{
    BondInstanceGpu, DrawIndirectArgsGpu, SwBondGpu, ThermoStateGpu, VisualUniformsGpu,
    MAX_GPU_BONDS, SW_MAX_BONDS_PER_PARTICLE,
};

pub const BATCH_UNIFORM_SLOTS: usize = 64;
/// Upper bound on dense `orig_id`-indexed overlay GPU buffers (`cluster_upload`, `order_params`).
/// Matches `hive_analytics::spatial::MAX_DENSE_ORIG_ID_LEN`.
pub const MAX_DENSE_ORIG_ID_LEN: usize = 1_048_576;

/// Shared WGSL header (numeric guard constants and 32-bit PCG / Box-Muller RNG helpers),
/// `// #include`d by the physics shaders at build time; kept in parity with `hive_core::potentials`.
pub const COMMON_PHYSICS_WGSL: &str = include_str!("shaders/common_physics.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PadSimUniform(pub SimUniformsGpu, pub [u32; 24]);

fn bgl_uniform(binding: u32, dynamic: bool, min_size: Option<u64>) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: min_size.and_then(NonZeroU64::new),
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

pub struct ComputePipelines {
    pub prefix_sum: PrefixSumPipeline,
    pub zero_cells: wgpu::ComputePipeline,
    pub count_cells: wgpu::ComputePipeline,
    pub scatter_particles: wgpu::ComputePipeline,
    pub verlet_half: wgpu::ComputePipeline,
    pub apply_clusters: wgpu::ComputePipeline,
    pub local_count: wgpu::ComputePipeline,
    pub sw_build_neighbors: wgpu::ComputePipeline,
    pub sw_eval_three_body: wgpu::ComputePipeline,
    pub compute_forces_only: wgpu::ComputePipeline,
    pub compute_forces_and_step: wgpu::ComputePipeline,
    pub reduce_particles: wgpu::ComputePipeline,
    pub reduce_partials: wgpu::ComputePipeline,
    pub thermostat_compute_scale: wgpu::ComputePipeline,
    pub thermostat_apply: wgpu::ComputePipeline,
    pub zero_claims: wgpu::ComputePipeline,
    pub apply_pair_reactions: wgpu::ComputePipeline,
    pub apply_convert_to: wgpu::ComputePipeline,
    pub reduce_metric_minmax: wgpu::ComputePipeline,
    pub finalize_metric_minmax: wgpu::ComputePipeline,
    pub write_colors: wgpu::ComputePipeline,
    pub reset_bond_indirect: wgpu::ComputePipeline,
    pub extract_bonds: wgpu::ComputePipeline,
    pub clamp_bond_indirect: wgpu::ComputePipeline,
    pub reset_picked: wgpu::ComputePipeline,
    pub find_particle: wgpu::ComputePipeline,

    pub bgl_spatial_hash: wgpu::BindGroupLayout,
    pub bgl_verlet: wgpu::BindGroupLayout,
    pub bgl_local_count: wgpu::BindGroupLayout,
    pub bgl_sw_build: wgpu::BindGroupLayout,
    pub bgl_sw_eval: wgpu::BindGroupLayout,
    pub bgl_forces: wgpu::BindGroupLayout,
    pub bgl_reduce: wgpu::BindGroupLayout,
    pub bgl_reactions: wgpu::BindGroupLayout,
    pub bgl_color: wgpu::BindGroupLayout,
    pub bgl_bonds: wgpu::BindGroupLayout,
    pub bgl_pick: wgpu::BindGroupLayout,
}

fn make_shader_and_layout(
    device: &wgpu::Device,
    shader_label: &str,
    source: &str,
    bgl_label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
    pl_label: &str,
) -> (
    wgpu::ShaderModule,
    wgpu::BindGroupLayout,
    wgpu::PipelineLayout,
) {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(shader_label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(bgl_label),
        entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(pl_label),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    (module, bgl, pl)
}

struct SpatialHashStage {
    bgl: wgpu::BindGroupLayout,
    zero_cells: wgpu::ComputePipeline,
    count_cells: wgpu::ComputePipeline,
    scatter_particles: wgpu::ComputePipeline,
}

struct IntegrationStage {
    bgl: wgpu::BindGroupLayout,
    verlet_half: wgpu::ComputePipeline,
    apply_clusters: wgpu::ComputePipeline,
}

struct ForcesStage {
    bgl_local_count: wgpu::BindGroupLayout,
    local_count: wgpu::ComputePipeline,
    bgl_sw_build: wgpu::BindGroupLayout,
    bgl_sw_eval: wgpu::BindGroupLayout,
    sw_build_neighbors: wgpu::ComputePipeline,
    sw_eval_three_body: wgpu::ComputePipeline,
    bgl_forces: wgpu::BindGroupLayout,
    compute_forces_only: wgpu::ComputePipeline,
    compute_forces_and_step: wgpu::ComputePipeline,
}

struct ReductionStage {
    bgl: wgpu::BindGroupLayout,
    reduce_particles: wgpu::ComputePipeline,
    reduce_partials: wgpu::ComputePipeline,
    thermostat_compute_scale: wgpu::ComputePipeline,
    thermostat_apply: wgpu::ComputePipeline,
}

struct ReactionStage {
    bgl: wgpu::BindGroupLayout,
    zero_claims: wgpu::ComputePipeline,
    apply_pair_reactions: wgpu::ComputePipeline,
    apply_convert_to: wgpu::ComputePipeline,
}

struct ColorStage {
    bgl: wgpu::BindGroupLayout,
    reduce_metric_minmax: wgpu::ComputePipeline,
    finalize_metric_minmax: wgpu::ComputePipeline,
    write_colors: wgpu::ComputePipeline,
}

struct BondStage {
    bgl: wgpu::BindGroupLayout,
    reset_bond_indirect: wgpu::ComputePipeline,
    extract_bonds: wgpu::ComputePipeline,
    clamp_bond_indirect: wgpu::ComputePipeline,
}

struct PickStage {
    bgl: wgpu::BindGroupLayout,
    reset_picked: wgpu::ComputePipeline,
    find_particle: wgpu::ComputePipeline,
}

impl ComputePipelines {
    pub fn new(device: &wgpu::Device) -> anyhow::Result<Self> {
        let prefix_sum = PrefixSumPipeline::new(device, MAX_GRID_CELLS)?;
        let sim_sz = Some(std::mem::size_of::<SimUniformsGpu>() as u64);
        let vis_sz = Some(std::mem::size_of::<VisualUniformsGpu>() as u64);

        let spatial_hash = Self::build_spatial_hash_stage(device, sim_sz);
        let integration = Self::build_integration_stage(device, sim_sz);
        let forces = Self::build_forces_stage(device, sim_sz);
        let reduction = Self::build_reduction_stage(device, sim_sz);
        let reactions = Self::build_reaction_stage(device, sim_sz);
        let color = Self::build_color_stage(device, sim_sz, vis_sz);
        let bonds = Self::build_bond_stage(device, sim_sz, vis_sz);
        let pick = Self::build_pick_stage(device);

        Ok(Self {
            prefix_sum,
            zero_cells: spatial_hash.zero_cells,
            count_cells: spatial_hash.count_cells,
            scatter_particles: spatial_hash.scatter_particles,
            verlet_half: integration.verlet_half,
            apply_clusters: integration.apply_clusters,
            local_count: forces.local_count,
            sw_build_neighbors: forces.sw_build_neighbors,
            sw_eval_three_body: forces.sw_eval_three_body,
            compute_forces_only: forces.compute_forces_only,
            compute_forces_and_step: forces.compute_forces_and_step,
            reduce_particles: reduction.reduce_particles,
            reduce_partials: reduction.reduce_partials,
            thermostat_compute_scale: reduction.thermostat_compute_scale,
            thermostat_apply: reduction.thermostat_apply,
            zero_claims: reactions.zero_claims,
            apply_pair_reactions: reactions.apply_pair_reactions,
            apply_convert_to: reactions.apply_convert_to,
            reduce_metric_minmax: color.reduce_metric_minmax,
            finalize_metric_minmax: color.finalize_metric_minmax,
            write_colors: color.write_colors,
            reset_bond_indirect: bonds.reset_bond_indirect,
            extract_bonds: bonds.extract_bonds,
            clamp_bond_indirect: bonds.clamp_bond_indirect,
            reset_picked: pick.reset_picked,
            find_particle: pick.find_particle,
            bgl_spatial_hash: spatial_hash.bgl,
            bgl_verlet: integration.bgl,
            bgl_local_count: forces.bgl_local_count,
            bgl_sw_build: forces.bgl_sw_build,
            bgl_sw_eval: forces.bgl_sw_eval,
            bgl_forces: forces.bgl_forces,
            bgl_reduce: reduction.bgl,
            bgl_reactions: reactions.bgl,
            bgl_color: color.bgl,
            bgl_bonds: bonds.bgl,
            bgl_pick: pick.bgl,
        })
    }

    fn build_pick_stage(device: &wgpu::Device) -> PickStage {
        let pick_sz = Some(std::mem::size_of::<PickParamsGpu>() as u64);
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "pick_particle_wgsl",
            crate::shaders::PICK_PARTICLE,
            "bgl_pick",
            &[
                bgl_uniform(0, false, pick_sz),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
            "pl_pick",
        );
        PickStage {
            bgl,
            reset_picked: make_compute_pipeline(
                device,
                "reset_picked",
                &pl,
                &module,
                "reset_picked",
            ),
            find_particle: make_compute_pipeline(
                device,
                "find_particle",
                &pl,
                &module,
                "find_particle",
            ),
        }
    }

    fn build_spatial_hash_stage(device: &wgpu::Device, sim_sz: Option<u64>) -> SpatialHashStage {
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "spatial_hash_wgsl",
            crate::shaders::SPATIAL_HASH,
            "bgl_spatial_hash",
            &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
            "pl_spatial_hash",
        );
        SpatialHashStage {
            bgl,
            zero_cells: make_compute_pipeline(device, "zero_cells", &pl, &module, "zero_cells"),
            count_cells: make_compute_pipeline(device, "count_cells", &pl, &module, "count_cells"),
            scatter_particles: make_compute_pipeline(
                device,
                "scatter_particles",
                &pl,
                &module,
                "scatter_particles",
            ),
        }
    }

    fn build_integration_stage(device: &wgpu::Device, sim_sz: Option<u64>) -> IntegrationStage {
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "verlet_half_wgsl",
            crate::shaders::VERLET_HALF,
            "bgl_verlet",
            &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
            "pl_verlet",
        );
        IntegrationStage {
            bgl,
            verlet_half: make_compute_pipeline(device, "verlet_half", &pl, &module, "verlet_half"),
            apply_clusters: make_compute_pipeline(
                device,
                "apply_clusters",
                &pl,
                &module,
                "apply_clusters",
            ),
        }
    }

    fn build_forces_stage(device: &wgpu::Device, sim_sz: Option<u64>) -> ForcesStage {
        let (lc_mod, bgl_local_count, pl_lc) = make_shader_and_layout(
            device,
            "local_count_wgsl",
            crate::shaders::LOCAL_COUNT,
            "bgl_local_count",
            &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, true),
            ],
            "pl_local_count",
        );
        let sw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sw_three_body_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::SW_THREE_BODY.into()),
        });
        let bgl_sw_build = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_sw_build"),
            entries: &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ],
        });
        let pl_sw_build = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_sw_build"),
            bind_group_layouts: &[Some(&bgl_sw_build)],
            immediate_size: 0,
        });
        let bgl_sw_eval = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_sw_eval"),
            entries: &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, true),
            ],
        });
        let pl_sw_eval = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_sw_eval"),
            bind_group_layouts: &[Some(&bgl_sw_eval)],
            immediate_size: 0,
        });
        let (fs_mod, bgl_forces, pl_fs) = make_shader_and_layout(
            device,
            "forces_and_step_wgsl",
            crate::shaders::FORCES_AND_STEP,
            "bgl_forces",
            &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, true),
                bgl_storage(7, true),
                bgl_storage(8, false),
            ],
            "pl_forces",
        );
        ForcesStage {
            bgl_local_count,
            local_count: make_compute_pipeline(
                device,
                "compute_local_count",
                &pl_lc,
                &lc_mod,
                "compute_local_count",
            ),
            bgl_sw_build,
            bgl_sw_eval,
            sw_build_neighbors: make_compute_pipeline(
                device,
                "sw_build_neighbors",
                &pl_sw_build,
                &sw_mod,
                "sw_build_neighbors",
            ),
            sw_eval_three_body: make_compute_pipeline(
                device,
                "sw_eval_three_body",
                &pl_sw_eval,
                &sw_mod,
                "sw_eval_three_body",
            ),
            bgl_forces,
            compute_forces_only: make_compute_pipeline(
                device,
                "compute_forces_only",
                &pl_fs,
                &fs_mod,
                "compute_forces_only",
            ),
            compute_forces_and_step: make_compute_pipeline(
                device,
                "compute_forces_and_step",
                &pl_fs,
                &fs_mod,
                "compute_forces_and_step",
            ),
        }
    }

    fn build_reduction_stage(device: &wgpu::Device, sim_sz: Option<u64>) -> ReductionStage {
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "reduce_stats_wgsl",
            crate::shaders::REDUCE_STATS,
            "bgl_reduce",
            &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
            ],
            "pl_reduce",
        );
        ReductionStage {
            bgl,
            reduce_particles: make_compute_pipeline(
                device,
                "reduce_particles",
                &pl,
                &module,
                "reduce_particles",
            ),
            reduce_partials: make_compute_pipeline(
                device,
                "reduce_partials",
                &pl,
                &module,
                "reduce_partials",
            ),
            thermostat_compute_scale: make_compute_pipeline(
                device,
                "thermostat_compute_scale",
                &pl,
                &module,
                "thermostat_compute_scale",
            ),
            thermostat_apply: make_compute_pipeline(
                device,
                "thermostat_apply",
                &pl,
                &module,
                "thermostat_apply",
            ),
        }
    }

    fn build_reaction_stage(device: &wgpu::Device, sim_sz: Option<u64>) -> ReactionStage {
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "reactions_wgsl",
            crate::shaders::REACTIONS,
            "bgl_reactions",
            &[
                bgl_uniform(0, true, sim_sz),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, true),
                bgl_storage(7, false),
            ],
            "pl_reactions",
        );
        ReactionStage {
            bgl,
            zero_claims: make_compute_pipeline(device, "zero_claims", &pl, &module, "zero_claims"),
            apply_pair_reactions: make_compute_pipeline(
                device,
                "apply_pair_reactions",
                &pl,
                &module,
                "apply_pair_reactions",
            ),
            apply_convert_to: make_compute_pipeline(
                device,
                "apply_convert_to",
                &pl,
                &module,
                "apply_convert_to",
            ),
        }
    }

    fn build_color_stage(
        device: &wgpu::Device,
        sim_sz: Option<u64>,
        vis_sz: Option<u64>,
    ) -> ColorStage {
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "color_and_bonds_wgsl",
            crate::shaders::COLOR_AND_BONDS,
            "bgl_color",
            &[
                bgl_uniform(0, false, sim_sz),
                bgl_uniform(1, false, vis_sz),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
            "pl_color",
        );
        ColorStage {
            bgl,
            reduce_metric_minmax: make_compute_pipeline(
                device,
                "reduce_metric_minmax",
                &pl,
                &module,
                "reduce_metric_minmax",
            ),
            finalize_metric_minmax: make_compute_pipeline(
                device,
                "finalize_metric_minmax",
                &pl,
                &module,
                "finalize_metric_minmax",
            ),
            write_colors: make_compute_pipeline(
                device,
                "write_colors",
                &pl,
                &module,
                "write_colors",
            ),
        }
    }

    fn build_bond_stage(
        device: &wgpu::Device,
        sim_sz: Option<u64>,
        vis_sz: Option<u64>,
    ) -> BondStage {
        let (module, bgl, pl) = make_shader_and_layout(
            device,
            "extract_bonds_wgsl",
            crate::shaders::EXTRACT_BONDS,
            "bgl_bonds",
            &[
                bgl_uniform(0, false, sim_sz),
                bgl_uniform(1, false, vis_sz),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
            "pl_bonds",
        );
        BondStage {
            bgl,
            reset_bond_indirect: make_compute_pipeline(
                device,
                "reset_bond_indirect",
                &pl,
                &module,
                "reset_bond_indirect",
            ),
            extract_bonds: make_compute_pipeline(
                device,
                "extract_bonds",
                &pl,
                &module,
                "extract_bonds",
            ),
            clamp_bond_indirect: make_compute_pipeline(
                device,
                "clamp_bond_indirect",
                &pl,
                &module,
                "clamp_bond_indirect",
            ),
        }
    }
}

/// Lazily allocated GPU buffers and bind groups for precomputed Stillinger-Weber 3-body passes.
pub struct SwBuffers {
    pub sw_bonds: wgpu::Buffer,
    pub sw_counts: wgpu::Buffer,
    pub sw_triplets: wgpu::Buffer,
    pub bg_sw_build: wgpu::BindGroup,
    pub bg_sw_eval: wgpu::BindGroup,
}

pub struct GpuBuffers {
    pub particle_cap: usize,
    pub order_params_cap: usize,
    pub cluster_upload_cap: usize,
    pub species_cap: usize,
    pub reaction_cap: usize,
    pub total_cells: u32,
    pub uniform_stride: u64,

    pub uniform_ring: wgpu::Buffer,
    pub uniform_static: wgpu::Buffer,
    pub visual_uniforms: wgpu::Buffer,

    pub particles_a: wgpu::Buffer,
    pub particles_b: wgpu::Buffer,
    pub aux_a: wgpu::Buffer,
    pub aux_b: wgpu::Buffer,
    pub particle_colors: wgpu::Buffer,
    pub order_params: wgpu::Buffer,
    pub cluster_upload: wgpu::Buffer,
    pub virial: wgpu::Buffer,

    pub cell_counts: wgpu::Buffer,
    pub cell_offsets: wgpu::Buffer,
    pub cell_cursor: wgpu::Buffer,

    pub species: wgpu::Buffer,
    pub pair_table: wgpu::Buffer,
    pub reactions: wgpu::Buffer,
    pub reaction_claims: wgpu::Buffer,

    pub partial_stats: wgpu::Buffer,
    pub partial_minmax: wgpu::Buffer,
    pub stats_out: wgpu::Buffer,
    pub stats_readback: wgpu::Buffer,
    pub thermo_state: wgpu::Buffer,

    pub bond_instances: wgpu::Buffer,
    pub bond_indirect: wgpu::Buffer,

    pub pick_params: wgpu::Buffer,
    pub picked_out: wgpu::Buffer,

    pub bg_spatial_hash: wgpu::BindGroup,
    pub bg_verlet: wgpu::BindGroup,
    pub bg_local_count: wgpu::BindGroup,
    pub bg_forces: wgpu::BindGroup,
    pub bg_reduce: wgpu::BindGroup,
    pub bg_reactions: wgpu::BindGroup,
    pub bg_color: wgpu::BindGroup,
    pub bg_bonds: wgpu::BindGroup,
    pub bg_pick: wgpu::BindGroup,
    pub sw: Option<SwBuffers>,
    pub prefix_sum_dispatch: PrefixSumDispatch,
}

fn create_rw_storage(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    copy_src: bool,
) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(64),
        usage,
        mapped_at_creation: false,
    })
}

struct UniformBuffers {
    uniform_stride: u64,
    uniform_ring: wgpu::Buffer,
    uniform_static: wgpu::Buffer,
    visual_uniforms: wgpu::Buffer,
}

struct ParticleBuffers {
    particles_a: wgpu::Buffer,
    particles_b: wgpu::Buffer,
    aux_a: wgpu::Buffer,
    aux_b: wgpu::Buffer,
    particle_colors: wgpu::Buffer,
    order_params: wgpu::Buffer,
    cluster_upload: wgpu::Buffer,
    virial: wgpu::Buffer,
}

struct GridBuffers {
    cell_counts: wgpu::Buffer,
    cell_offsets: wgpu::Buffer,
    cell_cursor: wgpu::Buffer,
}

struct InteractionBuffers {
    species: wgpu::Buffer,
    pair_table: wgpu::Buffer,
    reactions: wgpu::Buffer,
    reaction_claims: wgpu::Buffer,
}

struct StatsBuffers {
    partial_stats: wgpu::Buffer,
    partial_minmax: wgpu::Buffer,
    stats_out: wgpu::Buffer,
    stats_readback: wgpu::Buffer,
    thermo_state: wgpu::Buffer,
}

struct BondBuffers {
    bond_instances: wgpu::Buffer,
    bond_indirect: wgpu::Buffer,
}

struct PickBuffers {
    pick_params: wgpu::Buffer,
    picked_out: wgpu::Buffer,
}

struct AllocatedBuffers {
    uniforms: UniformBuffers,
    particles: ParticleBuffers,
    grid: GridBuffers,
    interactions: InteractionBuffers,
    stats: StatsBuffers,
    bonds: BondBuffers,
    pick: PickBuffers,
}

struct ComputeBindGroups {
    bg_spatial_hash: wgpu::BindGroup,
    bg_verlet: wgpu::BindGroup,
    bg_local_count: wgpu::BindGroup,
    bg_forces: wgpu::BindGroup,
    bg_reduce: wgpu::BindGroup,
    bg_reactions: wgpu::BindGroup,
    bg_color: wgpu::BindGroup,
    bg_bonds: wgpu::BindGroup,
    bg_pick: wgpu::BindGroup,
}

pub(crate) enum SwTransition {
    Keep,
    Clear,
    Install(SwBuffers),
}

pub(crate) enum PreparedBufferTransition {
    Replace(Box<GpuBuffers>),
    Reuse {
        prefix_sum: Option<(PrefixSumDispatch, u32)>,
        sw: SwTransition,
    },
}

impl GpuBuffers {
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &mut ComputePipelines,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        sw_enabled: bool,
    ) -> anyhow::Result<Self> {
        let buffers = Self::allocate_uncommitted(
            device,
            pipelines,
            particle_count,
            species_count,
            reaction_count,
            total_cells,
            sw_enabled,
        )?;
        pipelines
            .prefix_sum
            .commit_dispatch(queue, &buffers.prefix_sum_dispatch);
        Ok(buffers)
    }

    /// Validates all GPU limits and allocates a complete `GpuBuffers` set without writing
    /// prefix-sum uniform buffers or mutating `PrefixSumPipeline::cached_count`.
    /// Call `pipelines.prefix_sum.commit_dispatch(queue, &buffers.prefix_sum_dispatch)` once
    /// the caller is ready to commit the transition.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_uncommitted(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        particle_count: usize,
        species_count: usize,
        reaction_count: usize,
        total_cells: u32,
        sw_enabled: bool,
    ) -> anyhow::Result<Self> {
        if particle_count > MAX_PARTICLE_COUNT as usize {
            anyhow::bail!(
                "GPU particle count ({particle_count}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT})."
            );
        }
        if species_count > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "GPU species count ({species_count}) exceeds the maximum allowed species count ({MAX_SPECIES_COUNT})."
            );
        }

        let particle_cap = particle_count.max(64);
        let species_cap = species_count.max(1);
        let reaction_cap = reaction_count.max(1);
        let cell_cap = total_cells.clamp(1, MAX_GRID_CELLS);
        // Every size the helpers below compute is checked here first (overflow and device
        // limits), so they can multiply plainly.
        Self::validate_buffer_sizes(device, particle_cap, species_cap, reaction_cap, sw_enabled)?;
        // Grid cells, prefix-sum capacity, dispatch workgroups and binding sizes, all against
        // this device's limits, before anything is allocated.
        GpuLimitsValidator::from_device(device).validate_simulation_workload_with_sw(
            particle_count,
            species_count,
            reaction_count,
            cell_cap,
            sw_enabled,
        )?;
        pipelines.prefix_sum.validate_count(device, cell_cap)?;

        let allocated = AllocatedBuffers {
            uniforms: Self::allocate_uniform_buffers(device),
            particles: Self::allocate_particle_buffers(device, particle_cap),
            grid: Self::allocate_grid_buffers(device),
            interactions: Self::allocate_interaction_buffers(
                device,
                particle_cap,
                species_cap,
                reaction_cap,
            ),
            stats: Self::allocate_stats_buffers(device, particle_cap),
            bonds: Self::allocate_bond_buffers(device),
            pick: Self::allocate_pick_buffers(device),
        };

        let bgs = Self::create_bind_groups(device, pipelines, &allocated);
        let sw = if sw_enabled {
            Some(Self::allocate_sw_buffers(
                device,
                pipelines,
                particle_cap,
                species_cap,
                &allocated.uniforms.uniform_ring,
                &allocated.particles.particles_b,
                &allocated.grid.cell_offsets,
                &allocated.grid.cell_counts,
                &allocated.interactions.pair_table,
                &allocated.particles.particles_a,
            ))
        } else {
            None
        };

        let prefix_sum_dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &allocated.grid.cell_counts,
            &allocated.grid.cell_offsets,
            cell_cap,
        )?;

        let AllocatedBuffers {
            uniforms,
            particles,
            grid,
            interactions,
            stats,
            bonds,
            pick,
        } = allocated;

        Ok(Self {
            particle_cap,
            order_params_cap: particle_cap,
            cluster_upload_cap: particle_cap,
            species_cap,
            reaction_cap,
            total_cells: cell_cap,
            uniform_stride: uniforms.uniform_stride,
            uniform_ring: uniforms.uniform_ring,
            uniform_static: uniforms.uniform_static,
            visual_uniforms: uniforms.visual_uniforms,
            particles_a: particles.particles_a,
            particles_b: particles.particles_b,
            aux_a: particles.aux_a,
            aux_b: particles.aux_b,
            particle_colors: particles.particle_colors,
            order_params: particles.order_params,
            cluster_upload: particles.cluster_upload,
            virial: particles.virial,
            cell_counts: grid.cell_counts,
            cell_offsets: grid.cell_offsets,
            cell_cursor: grid.cell_cursor,
            species: interactions.species,
            pair_table: interactions.pair_table,
            reactions: interactions.reactions,
            reaction_claims: interactions.reaction_claims,
            partial_stats: stats.partial_stats,
            partial_minmax: stats.partial_minmax,
            stats_out: stats.stats_out,
            stats_readback: stats.stats_readback,
            thermo_state: stats.thermo_state,
            bond_instances: bonds.bond_instances,
            bond_indirect: bonds.bond_indirect,
            pick_params: pick.pick_params,
            picked_out: pick.picked_out,
            bg_spatial_hash: bgs.bg_spatial_hash,
            bg_verlet: bgs.bg_verlet,
            bg_local_count: bgs.bg_local_count,
            bg_forces: bgs.bg_forces,
            bg_reduce: bgs.bg_reduce,
            bg_reactions: bgs.bg_reactions,
            bg_color: bgs.bg_color,
            bg_bonds: bgs.bg_bonds,
            bg_pick: bgs.bg_pick,
            sw,
            prefix_sum_dispatch,
        })
    }

    /// Validates a single storage buffer byte size against device buffer and storage binding limits.
    pub(crate) fn checked_storage_bytes(
        device: &wgpu::Device,
        count: usize,
        elem_size: usize,
        label: &str,
    ) -> anyhow::Result<u64> {
        let limits = device.limits();
        let max_allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let bytes = (count as u64)
            .checked_mul(elem_size as u64)
            .ok_or_else(|| anyhow::anyhow!("GPU buffer `{label}` byte size overflow."))?;
        if bytes > max_allowed {
            anyhow::bail!(
                "GPU buffer `{label}` requires {bytes} bytes, exceeding device limit ({max_allowed} bytes)."
            );
        }
        Ok(bytes)
    }

    /// Rejects buffer sizes that overflow or exceed the device's buffer / storage binding limits.
    fn validate_buffer_sizes(
        device: &wgpu::Device,
        particle_cap: usize,
        species_cap: usize,
        reaction_cap: usize,
        sw_enabled: bool,
    ) -> anyhow::Result<()> {
        let checked_bytes = |count: usize, elem_size: usize, label: &str| -> anyhow::Result<u64> {
            Self::checked_storage_bytes(device, count, elem_size, label)
        };

        checked_bytes(
            particle_cap,
            std::mem::size_of::<ParticleGpu>(),
            "particles",
        )?;
        checked_bytes(particle_cap, std::mem::size_of::<AuxParticleGpu>(), "aux")?;
        checked_bytes(
            particle_cap,
            std::mem::size_of::<[f32; 4]>(),
            "particle_colors",
        )?;
        checked_bytes(particle_cap, 4, "particle_scalars")?;
        checked_bytes(particle_cap, 4, "order_params")?;
        checked_bytes(particle_cap, 4, "cluster_upload")?;
        let num_wg_256 = (particle_cap.div_ceil(256).max(1)) as u64;
        num_wg_256
            .checked_mul(16)
            .ok_or_else(|| anyhow::anyhow!("GPU buffer `partial_stats` byte size overflow."))?;
        checked_bytes(
            species_cap,
            std::mem::size_of::<SpeciesGpu>(),
            "species_buf",
        )?;
        let pair_entries = species_cap.checked_mul(species_cap).ok_or_else(|| {
            anyhow::anyhow!("GPU pair table entry count overflow for {species_cap} species.")
        })?;
        checked_bytes(
            pair_entries,
            std::mem::size_of::<PairInteractionGpu>(),
            "pair_table_buf",
        )?;
        checked_bytes(
            reaction_cap,
            std::mem::size_of::<ReactionRuleGpu>(),
            "reactions_buf",
        )?;
        if sw_enabled {
            let sw_slots = particle_cap
                .checked_mul(SW_MAX_BONDS_PER_PARTICLE)
                .ok_or_else(|| anyhow::anyhow!("GPU buffer `sw_bonds` slot count overflow."))?;
            checked_bytes(sw_slots, std::mem::size_of::<SwBondGpu>(), "sw_bonds")?;
            checked_bytes(particle_cap, 4, "sw_counts")?;
            let arm_pairs = species_cap
                .checked_mul(species_cap.checked_add(1).ok_or_else(|| {
                    anyhow::anyhow!("GPU SW triplet table size overflow for {species_cap} species.")
                })?)
                .ok_or_else(|| {
                    anyhow::anyhow!("GPU SW triplet table size overflow for {species_cap} species.")
                })?
                / 2;
            let triplet_entries = species_cap.checked_mul(arm_pairs).ok_or_else(|| {
                anyhow::anyhow!("GPU SW triplet table size overflow for {species_cap} species.")
            })?;
            checked_bytes(
                triplet_entries,
                std::mem::size_of::<SwTripletGpu>(),
                "sw_triplets_buf",
            )?;
        }
        Ok(())
    }

    fn allocate_pick_buffers(device: &wgpu::Device) -> PickBuffers {
        let pick_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pick_params"),
            contents: bytemuck::bytes_of(&PickParamsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let picked_out = create_rw_storage(
            device,
            "picked_out",
            std::mem::size_of::<PickedParticleGpu>() as u64,
            true,
        );
        PickBuffers {
            pick_params,
            picked_out,
        }
    }

    fn allocate_uniform_buffers(device: &wgpu::Device) -> UniformBuffers {
        let align = (device.limits().min_uniform_buffer_offset_alignment as u64).max(256);
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let uniform_stride = align.max(sim_u_sz.div_ceil(align) * align);

        let uniform_ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sim_uniform_ring"),
            size: uniform_stride * (BATCH_UNIFORM_SLOTS as u64),
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let uniform_static = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_uniform_static"),
            contents: bytemuck::bytes_of(&SimUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let visual_uniforms = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("visual_uniforms"),
            contents: bytemuck::bytes_of(&VisualUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        UniformBuffers {
            uniform_stride,
            uniform_ring,
            uniform_static,
            visual_uniforms,
        }
    }

    fn allocate_particle_buffers(device: &wgpu::Device, particle_cap: usize) -> ParticleBuffers {
        let p_bytes = (particle_cap * std::mem::size_of::<ParticleGpu>()) as u64;
        let a_bytes = (particle_cap * std::mem::size_of::<AuxParticleGpu>()) as u64;
        let c_bytes = (particle_cap * std::mem::size_of::<[f32; 4]>()) as u64;
        let f_bytes = (particle_cap * 4) as u64;

        ParticleBuffers {
            particles_a: create_rw_storage(device, "particles_a", p_bytes, true),
            particles_b: create_rw_storage(device, "particles_b", p_bytes, true),
            aux_a: create_rw_storage(device, "aux_a", a_bytes, true),
            aux_b: create_rw_storage(device, "aux_b", a_bytes, true),
            particle_colors: create_rw_storage(device, "particle_colors", c_bytes, true),
            order_params: create_rw_storage(device, "order_params", f_bytes, false),
            cluster_upload: create_rw_storage(device, "cluster_upload", f_bytes, false),
            virial: create_rw_storage(device, "virial", f_bytes, false),
        }
    }

    fn allocate_grid_buffers(device: &wgpu::Device) -> GridBuffers {
        let grid_bytes = (MAX_GRID_CELLS as u64) * 4;
        GridBuffers {
            cell_counts: create_rw_storage(device, "cell_counts", grid_bytes, true),
            cell_offsets: create_rw_storage(device, "cell_offsets", grid_bytes, true),
            cell_cursor: create_rw_storage(device, "cell_cursor", grid_bytes, false),
        }
    }

    fn allocate_interaction_buffers(
        device: &wgpu::Device,
        particle_cap: usize,
        species_cap: usize,
        reaction_cap: usize,
    ) -> InteractionBuffers {
        let f_bytes = (particle_cap * 4) as u64;
        InteractionBuffers {
            species: create_rw_storage(
                device,
                "species_buf",
                (species_cap * std::mem::size_of::<SpeciesGpu>()) as u64,
                false,
            ),
            pair_table: create_rw_storage(
                device,
                "pair_table_buf",
                (species_cap * species_cap * std::mem::size_of::<PairInteractionGpu>()) as u64,
                false,
            ),
            reactions: create_rw_storage(
                device,
                "reactions_buf",
                (reaction_cap * std::mem::size_of::<ReactionRuleGpu>()) as u64,
                false,
            ),
            reaction_claims: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("reaction_claims_and_dispatch"),
                size: (12 + f_bytes).max(64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
        }
    }

    fn allocate_stats_buffers(device: &wgpu::Device, particle_cap: usize) -> StatsBuffers {
        let num_wg_256 = (particle_cap.div_ceil(256).max(1)) as u64;
        let partial_stats = create_rw_storage(device, "partial_stats", num_wg_256 * 16, false);
        let partial_minmax = create_rw_storage(device, "partial_minmax", num_wg_256 * 8, false);
        let stats_out = create_rw_storage(
            device,
            "stats_out",
            std::mem::size_of::<GpuStatsOut>() as u64,
            true,
        );
        let stats_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats_readback"),
            size: std::mem::size_of::<GpuStatsOut>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let thermo_state = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("thermo_state"),
            contents: bytemuck::bytes_of(&ThermoStateGpu::default()),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        StatsBuffers {
            partial_stats,
            partial_minmax,
            stats_out,
            stats_readback,
            thermo_state,
        }
    }

    fn allocate_bond_buffers(device: &wgpu::Device) -> BondBuffers {
        let bond_instances = create_rw_storage(
            device,
            "bond_instances",
            (MAX_GPU_BONDS as u64) * (std::mem::size_of::<BondInstanceGpu>() as u64),
            false,
        );
        let bond_indirect = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bond_indirect"),
            contents: bytemuck::bytes_of(&DrawIndirectArgsGpu {
                vertex_count: 72,
                instance_count: 0,
                first_vertex: 0,
                first_instance: 0,
            }),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        BondBuffers {
            bond_instances,
            bond_indirect,
        }
    }

    fn create_bind_groups(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        allocated: &AllocatedBuffers,
    ) -> ComputeBindGroups {
        let AllocatedBuffers {
            uniforms,
            particles,
            grid,
            interactions,
            stats,
            bonds,
            pick,
        } = allocated;
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &uniforms.uniform_ring,
            offset: 0,
            size: NonZeroU64::new(sim_u_sz),
        });

        ComputeBindGroups {
            bg_spatial_hash: Self::create_spatial_hash_bg(
                device,
                &pipelines.bgl_spatial_hash,
                &dyn_ring,
                particles,
                grid,
            ),
            bg_verlet: Self::create_verlet_bg(device, &pipelines.bgl_verlet, &dyn_ring, particles),
            bg_local_count: Self::create_local_count_bg(
                device,
                &pipelines.bgl_local_count,
                &dyn_ring,
                particles,
                grid,
            ),
            bg_forces: Self::create_forces_bg(
                device,
                &pipelines.bgl_forces,
                &dyn_ring,
                particles,
                grid,
                interactions,
            ),
            bg_reduce: Self::create_reduce_bg(
                device,
                &pipelines.bgl_reduce,
                &dyn_ring,
                particles,
                stats,
            ),
            bg_reactions: Self::create_reactions_bg(
                device,
                &pipelines.bgl_reactions,
                dyn_ring,
                particles,
                grid,
                interactions,
            ),
            bg_color: Self::create_color_bg(
                device,
                &pipelines.bgl_color,
                uniforms,
                particles,
                interactions,
                stats,
            ),
            bg_bonds: Self::create_bonds_bg(
                device,
                &pipelines.bgl_bonds,
                uniforms,
                particles,
                grid,
                interactions,
                bonds,
            ),
            bg_pick: Self::create_pick_bg(device, &pipelines.bgl_pick, particles, pick),
        }
    }

    fn create_pick_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        particles: &ParticleBuffers,
        pick: &PickBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_pick"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pick.pick_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.aux_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pick.picked_out.as_entire_binding(),
                },
            ],
        })
    }

    fn create_spatial_hash_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dyn_ring: &wgpu::BindingResource<'_>,
        particles: &ParticleBuffers,
        grid: &GridBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_spatial_hash"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.aux_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: grid.cell_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: grid.cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grid.cell_cursor.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: particles.particles_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: particles.aux_b.as_entire_binding(),
                },
            ],
        })
    }

    fn create_verlet_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dyn_ring: &wgpu::BindingResource<'_>,
        particles: &ParticleBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_verlet"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.aux_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: particles.cluster_upload.as_entire_binding(),
                },
            ],
        })
    }

    fn create_local_count_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dyn_ring: &wgpu::BindingResource<'_>,
        particles: &ParticleBuffers,
        grid: &GridBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_local_count"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.aux_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: grid.cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: grid.cell_counts.as_entire_binding(),
                },
            ],
        })
    }

    fn create_forces_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dyn_ring: &wgpu::BindingResource<'_>,
        particles: &ParticleBuffers,
        grid: &GridBuffers,
        interactions: &InteractionBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_forces"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.aux_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: grid.cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grid.cell_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: interactions.species.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: interactions.pair_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: particles.virial.as_entire_binding(),
                },
            ],
        })
    }

    fn create_reduce_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dyn_ring: &wgpu::BindingResource<'_>,
        particles: &ParticleBuffers,
        stats: &StatsBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_reduce"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.virial.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: stats.partial_stats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: stats.stats_out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: stats.thermo_state.as_entire_binding(),
                },
            ],
        })
    }

    fn create_reactions_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        dyn_ring: wgpu::BindingResource<'_>,
        particles: &ParticleBuffers,
        grid: &GridBuffers,
        interactions: &InteractionBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_reactions"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles.particles_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: interactions.species.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: interactions.reactions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grid.cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: grid.cell_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: interactions.reaction_claims.as_entire_binding(),
                },
            ],
        })
    }

    fn create_color_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &UniformBuffers,
        particles: &ParticleBuffers,
        interactions: &InteractionBuffers,
        stats: &StatsBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_color"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.uniform_static.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniforms.visual_uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: particles.aux_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: interactions.species.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: particles.order_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: stats.thermo_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: particles.particle_colors.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: stats.partial_minmax.as_entire_binding(),
                },
            ],
        })
    }

    fn create_bonds_bg(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniforms: &UniformBuffers,
        particles: &ParticleBuffers,
        grid: &GridBuffers,
        interactions: &InteractionBuffers,
        bonds: &BondBuffers,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_bonds"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.uniform_static.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniforms.visual_uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: particles.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: interactions.pair_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: grid.cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grid.cell_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bonds.bond_instances.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: bonds.bond_indirect.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_sw_buffers(
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        particle_cap: usize,
        species_cap: usize,
        uniform_ring: &wgpu::Buffer,
        particles_b: &wgpu::Buffer,
        cell_offsets: &wgpu::Buffer,
        cell_counts: &wgpu::Buffer,
        pair_table: &wgpu::Buffer,
        particles_a: &wgpu::Buffer,
    ) -> SwBuffers {
        let sw_bonds_bytes =
            (particle_cap * SW_MAX_BONDS_PER_PARTICLE * std::mem::size_of::<SwBondGpu>()) as u64;
        let sw_counts_bytes = (particle_cap * 4) as u64;
        let sw_triplets_bytes =
            (sw_triplet_count(species_cap) * std::mem::size_of::<SwTripletGpu>()) as u64;
        let sw_bonds = create_rw_storage(device, "sw_bonds", sw_bonds_bytes, false);
        let sw_counts = create_rw_storage(device, "sw_counts", sw_counts_bytes, false);
        let sw_triplets = create_rw_storage(device, "sw_triplets_buf", sw_triplets_bytes, false);

        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: uniform_ring,
            offset: 0,
            size: NonZeroU64::new(sim_u_sz),
        });

        let bg_sw_build = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_sw_build"),
            layout: &pipelines.bgl_sw_build,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring.clone(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pair_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: sw_bonds.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: sw_counts.as_entire_binding(),
                },
            ],
        });

        let bg_sw_eval = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_sw_eval"),
            layout: &pipelines.bgl_sw_eval,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particles_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_offsets.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pair_table.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: sw_bonds.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: sw_counts.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: sw_triplets.as_entire_binding(),
                },
            ],
        });

        SwBuffers {
            sw_bonds,
            sw_counts,
            sw_triplets,
            bg_sw_build,
            bg_sw_eval,
        }
    }

    /// Validates and prepares any Stillinger-Weber buffer transition without mutating `self`.
    pub(crate) fn prepare_sw_transition(
        &self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_enabled: bool,
    ) -> anyhow::Result<SwTransition> {
        if sw_enabled {
            if self.sw.is_none() {
                GpuLimitsValidator::from_device(device)
                    .validate_sw_buffers(self.particle_cap, self.species_cap)?;
                Ok(SwTransition::Install(Self::allocate_sw_buffers(
                    device,
                    pipelines,
                    self.particle_cap,
                    self.species_cap,
                    &self.uniform_ring,
                    &self.particles_b,
                    &self.cell_offsets,
                    &self.cell_counts,
                    &self.pair_table,
                    &self.particles_a,
                )))
            } else {
                Ok(SwTransition::Keep)
            }
        } else if self.sw.is_some() {
            Ok(SwTransition::Clear)
        } else {
            Ok(SwTransition::Keep)
        }
    }

    /// Applies a previously validated [`SwTransition`] infallibly.
    pub(crate) fn apply_sw_transition(&mut self, transition: SwTransition) {
        match transition {
            SwTransition::Keep => {}
            SwTransition::Clear => self.sw = None,
            SwTransition::Install(sw) => self.sw = Some(sw),
        }
    }

    /// Validates and builds a new prefix-sum dispatch when `total_cells` changes, without
    /// writing GPU scan uniforms or mutating `self` or `PrefixSumPipeline::cached_count`.
    pub(crate) fn prepare_prefix_sum_dispatch(
        &self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        total_cells: u32,
    ) -> anyhow::Result<Option<(PrefixSumDispatch, u32)>> {
        let clamped = total_cells.clamp(1, MAX_GRID_CELLS);
        if clamped == self.total_cells {
            return Ok(None);
        }
        let dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &self.cell_counts,
            &self.cell_offsets,
            clamped,
        )?;
        Ok(Some((dispatch, clamped)))
    }

    /// Lazily allocates Stillinger-Weber neighbor buffers when `sw_enabled` becomes true,
    /// and releases them when `sw_enabled` becomes false.
    pub fn sync_sw_buffers(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        sw_enabled: bool,
    ) -> anyhow::Result<()> {
        let transition = self.prepare_sw_transition(device, pipelines, sw_enabled)?;
        self.apply_sw_transition(transition);
        Ok(())
    }

    pub fn refresh_prefix_sum_count(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipelines: &mut ComputePipelines,
        total_cells: u32,
    ) -> anyhow::Result<()> {
        let total_cells = total_cells.clamp(1, MAX_GRID_CELLS);
        let dispatch = pipelines.prefix_sum.build_dispatch(
            device,
            &self.cell_counts,
            &self.cell_offsets,
            total_cells,
        )?;
        pipelines.prefix_sum.commit_dispatch(queue, &dispatch);
        self.prefix_sum_dispatch = dispatch;
        self.total_cells = total_cells;
        Ok(())
    }

    fn max_overlay_elements(device: &wgpu::Device) -> usize {
        let limits = device.limits();
        let max_allowed = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        ((max_allowed / 4) as usize).min(MAX_DENSE_ORIG_ID_LEN)
    }

    /// Grows `cluster_upload` to fit `required_len` (capped at `MAX_DENSE_ORIG_ID_LEN` and device
    /// storage buffer limits) and recreates `bg_verlet` if reallocated.
    /// Returns the number of elements that can safely be uploaded (`<= self.cluster_upload_cap`).
    pub fn ensure_cluster_upload_capacity(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        required_len: usize,
    ) -> usize {
        let max_elems = Self::max_overlay_elements(device);
        let clamped_req = required_len.min(max_elems);
        if required_len > max_elems {
            log::warn!(
                "Clamping cluster overlay upload from {required_len} to {max_elems} entries (dense orig_id cap / device limit)"
            );
        }
        if clamped_req > self.cluster_upload_cap {
            let new_cap = clamped_req
                .max(self.cluster_upload_cap.saturating_mul(2))
                .min(max_elems)
                .max(64);
            match Self::checked_storage_bytes(device, new_cap, 4, "cluster_upload") {
                Ok(bytes) => {
                    self.cluster_upload = create_rw_storage(device, "cluster_upload", bytes, false);
                    self.cluster_upload_cap = new_cap;
                    self.rebuild_verlet_bg(device, pipelines);
                }
                Err(err) => {
                    log::warn!("Unable to grow cluster_upload buffer: {err:#}");
                }
            }
        }
        clamped_req.min(self.cluster_upload_cap)
    }

    /// Grows `order_params` to fit `required_len` (capped at `MAX_DENSE_ORIG_ID_LEN` and device
    /// storage buffer limits) and recreates `bg_color` if reallocated.
    /// Returns the number of elements that can safely be uploaded (`<= self.order_params_cap`).
    pub fn ensure_order_params_capacity(
        &mut self,
        device: &wgpu::Device,
        pipelines: &ComputePipelines,
        required_len: usize,
    ) -> usize {
        let max_elems = Self::max_overlay_elements(device);
        let clamped_req = required_len.min(max_elems);
        if required_len > max_elems {
            log::warn!(
                "Clamping order parameter upload from {required_len} to {max_elems} entries (dense orig_id cap / device limit)"
            );
        }
        if clamped_req > self.order_params_cap {
            let new_cap = clamped_req
                .max(self.order_params_cap.saturating_mul(2))
                .min(max_elems)
                .max(64);
            match Self::checked_storage_bytes(device, new_cap, 4, "order_params") {
                Ok(bytes) => {
                    self.order_params = create_rw_storage(device, "order_params", bytes, false);
                    self.order_params_cap = new_cap;
                    self.rebuild_color_bg(device, pipelines);
                }
                Err(err) => {
                    log::warn!("Unable to grow order_params buffer: {err:#}");
                }
            }
        }
        clamped_req.min(self.order_params_cap)
    }

    fn rebuild_verlet_bg(&mut self, device: &wgpu::Device, pipelines: &ComputePipelines) {
        let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
        let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.uniform_ring,
            offset: 0,
            size: NonZeroU64::new(sim_u_sz),
        });
        self.bg_verlet = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_verlet"),
            layout: &pipelines.bgl_verlet,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dyn_ring,
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.aux_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.cluster_upload.as_entire_binding(),
                },
            ],
        });
    }

    fn rebuild_color_bg(&mut self, device: &wgpu::Device, pipelines: &ComputePipelines) {
        self.bg_color = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_color"),
            layout: &pipelines.bgl_color,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_static.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.visual_uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.aux_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.species.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.order_params.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.thermo_state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.particle_colors.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: self.partial_minmax.as_entire_binding(),
                },
            ],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_sim_uniform_preserves_256_byte_alignment() {
        assert_eq!(std::mem::size_of::<SimUniformsGpu>(), 160);
        assert_eq!(std::mem::size_of::<PadSimUniform>(), 256);
    }
}
