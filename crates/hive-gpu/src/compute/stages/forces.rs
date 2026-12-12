use crate::compute::buffers::{GridBuffers, InteractionBuffers, ParticleBuffers};
use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};

pub const LOCAL_COUNT_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "local_count",
    shader_name: "local_count.wgsl",
    shader_label: "local_count_wgsl",
    bgl_label: "bgl_local_count",
    pl_label: "pl_local_count",
    bg_label: "bg_local_count",
    entry_points: &["compute_local_count"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", true),
        BindingSpec::storage(2, "aux", false),
        BindingSpec::storage(3, "cell_offsets", true),
        BindingSpec::storage(4, "cell_counts", true),
    ],
};

pub const SW_BUILD_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "sw_build",
    shader_name: "sw_three_body.wgsl",
    shader_label: "sw_three_body_wgsl",
    bgl_label: "bgl_sw_build",
    pl_label: "pl_sw_build",
    bg_label: "bg_sw_build",
    entry_points: &["sw_build_neighbors"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles_in", true),
        BindingSpec::storage(2, "cell_offsets", true),
        BindingSpec::storage(3, "cell_counts", true),
        BindingSpec::storage(4, "pair_table", true),
        BindingSpec::storage(5, "sw_bonds", false),
        BindingSpec::storage(6, "sw_counts", false),
    ],
};

pub const SW_EVAL_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "sw_eval",
    shader_name: "sw_three_body.wgsl",
    shader_label: "sw_three_body_wgsl",
    bgl_label: "bgl_sw_eval",
    pl_label: "pl_sw_eval",
    bg_label: "bg_sw_eval",
    entry_points: &["sw_eval_three_body"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles_in", true),
        BindingSpec::storage(2, "cell_offsets", true),
        BindingSpec::storage(3, "cell_counts", true),
        BindingSpec::storage(4, "pair_table", true),
        BindingSpec::storage(5, "sw_bonds", false),
        BindingSpec::storage(6, "sw_counts", false),
        BindingSpec::storage(7, "particles_out", false),
        BindingSpec::storage(8, "virial_out", false),
    ],
};

pub const FORCES_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "forces",
    shader_name: "forces_and_step.wgsl",
    shader_label: "forces_and_step_wgsl",
    bgl_label: "bgl_forces",
    pl_label: "pl_forces",
    bg_label: "bg_forces",
    entry_points: &["compute_forces_only", "compute_forces_and_step"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles_in", true),
        BindingSpec::storage(2, "aux_in", true),
        BindingSpec::storage(3, "particles_out", false),
        BindingSpec::storage(4, "cell_offsets", true),
        BindingSpec::storage(5, "cell_counts", true),
        BindingSpec::storage(6, "species", true),
        BindingSpec::storage(7, "pair_table", true),
        BindingSpec::storage(8, "virial_out", false),
    ],
};

pub(crate) struct ForcesStage {
    pub bgl_local_count: wgpu::BindGroupLayout,
    pub local_count: wgpu::ComputePipeline,
    pub bgl_sw_build: wgpu::BindGroupLayout,
    pub bgl_sw_eval: wgpu::BindGroupLayout,
    pub sw_build_neighbors: wgpu::ComputePipeline,
    pub sw_eval_three_body: wgpu::ComputePipeline,
    pub bgl_forces: wgpu::BindGroupLayout,
    pub compute_forces_only: wgpu::ComputePipeline,
    pub compute_forces_and_step: wgpu::ComputePipeline,
}

pub(crate) fn build_forces_stage(device: &wgpu::Device) -> ForcesStage {
    let (lc_mod, bgl_local_count, pl_lc) =
        LOCAL_COUNT_STAGE.create_shader_and_layout(device, crate::shaders::LOCAL_COUNT);

    let sw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(SW_BUILD_STAGE.shader_label),
        source: wgpu::ShaderSource::Wgsl(crate::shaders::SW_THREE_BODY.into()),
    });
    let bgl_sw_build = SW_BUILD_STAGE.create_bind_group_layout(device);
    let pl_sw_build = SW_BUILD_STAGE.create_pipeline_layout(device, &bgl_sw_build);
    let bgl_sw_eval = SW_EVAL_STAGE.create_bind_group_layout(device);
    let pl_sw_eval = SW_EVAL_STAGE.create_pipeline_layout(device, &bgl_sw_eval);

    let (fs_mod, bgl_forces, pl_fs) =
        FORCES_STAGE.create_shader_and_layout(device, crate::shaders::FORCES_AND_STEP);

    ForcesStage {
        bgl_local_count,
        local_count: LOCAL_COUNT_STAGE.make_pipeline(
            device,
            "compute_local_count",
            &pl_lc,
            &lc_mod,
            "compute_local_count",
        ),
        bgl_sw_build,
        bgl_sw_eval,
        sw_build_neighbors: SW_BUILD_STAGE.make_pipeline(
            device,
            "sw_build_neighbors",
            &pl_sw_build,
            &sw_mod,
            "sw_build_neighbors",
        ),
        sw_eval_three_body: SW_EVAL_STAGE.make_pipeline(
            device,
            "sw_eval_three_body",
            &pl_sw_eval,
            &sw_mod,
            "sw_eval_three_body",
        ),
        bgl_forces,
        compute_forces_only: FORCES_STAGE.make_pipeline(
            device,
            "compute_forces_only",
            &pl_fs,
            &fs_mod,
            "compute_forces_only",
        ),
        compute_forces_and_step: FORCES_STAGE.make_pipeline(
            device,
            "compute_forces_and_step",
            &pl_fs,
            &fs_mod,
            "compute_forces_and_step",
        ),
    }
}

pub(crate) fn create_local_count_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: &wgpu::BindingResource<'_>,
    particles: &ParticleBuffers,
    grid: &GridBuffers,
) -> wgpu::BindGroup {
    LOCAL_COUNT_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring.clone(),
            particles.particles_b.as_entire_binding(),
            particles.aux_b.as_entire_binding(),
            grid.cell_offsets.as_entire_binding(),
            grid.cell_counts.as_entire_binding(),
        ],
    )
}

pub(crate) fn create_forces_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: &wgpu::BindingResource<'_>,
    particles: &ParticleBuffers,
    grid: &GridBuffers,
    interactions: &InteractionBuffers,
) -> wgpu::BindGroup {
    FORCES_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring.clone(),
            particles.particles_b.as_entire_binding(),
            particles.aux_b.as_entire_binding(),
            particles.particles_a.as_entire_binding(),
            grid.cell_offsets.as_entire_binding(),
            grid.cell_counts.as_entire_binding(),
            interactions.species.as_entire_binding(),
            interactions.pair_table.as_entire_binding(),
            particles.virial.as_entire_binding(),
        ],
    )
}
