use crate::compute::buffers::{ParticleBuffers, StatsBuffers};
use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};

pub const REDUCE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "reduce",
    shader_name: "reduce_stats.wgsl",
    shader_label: "reduce_stats_wgsl",
    bgl_label: "bgl_reduce",
    pl_label: "pl_reduce",
    bg_label: "bg_reduce",
    entry_points: &[
        "reduce_particles",
        "reduce_partials",
        "thermostat_compute_scale",
        "thermostat_apply",
        "barostat_rescale",
    ],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", false),
        BindingSpec::storage(2, "virial_in", true),
        BindingSpec::storage(3, "partial_stats", false),
        BindingSpec::storage(4, "stats_out", false),
        BindingSpec::storage(5, "thermo_state", false),
    ],
};

pub(crate) struct ReductionStage {
    pub bgl: wgpu::BindGroupLayout,
    pub reduce_particles: wgpu::ComputePipeline,
    pub reduce_partials: wgpu::ComputePipeline,
    pub thermostat_compute_scale: wgpu::ComputePipeline,
    pub thermostat_apply: wgpu::ComputePipeline,
    pub barostat_rescale: wgpu::ComputePipeline,
}

pub(crate) fn build_reduction_stage(device: &wgpu::Device) -> ReductionStage {
    let (module, bgl, pl) =
        REDUCE_STAGE.create_shader_and_layout(device, crate::shaders::REDUCE_STATS);
    ReductionStage {
        bgl,
        reduce_particles: REDUCE_STAGE.make_pipeline(
            device,
            "reduce_particles",
            &pl,
            &module,
            "reduce_particles",
        ),
        reduce_partials: REDUCE_STAGE.make_pipeline(
            device,
            "reduce_partials",
            &pl,
            &module,
            "reduce_partials",
        ),
        thermostat_compute_scale: REDUCE_STAGE.make_pipeline(
            device,
            "thermostat_compute_scale",
            &pl,
            &module,
            "thermostat_compute_scale",
        ),
        thermostat_apply: REDUCE_STAGE.make_pipeline(
            device,
            "thermostat_apply",
            &pl,
            &module,
            "thermostat_apply",
        ),
        barostat_rescale: REDUCE_STAGE.make_pipeline(
            device,
            "barostat_rescale",
            &pl,
            &module,
            "barostat_rescale",
        ),
    }
}

pub(crate) fn create_reduce_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: &wgpu::BindingResource<'_>,
    particles: &ParticleBuffers,
    stats: &StatsBuffers,
) -> wgpu::BindGroup {
    REDUCE_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring.clone(),
            particles.particles_a.as_entire_binding(),
            particles.virial.as_entire_binding(),
            stats.partial_stats.as_entire_binding(),
            stats.stats_out.as_entire_binding(),
            stats.thermo_state.as_entire_binding(),
        ],
    )
}
