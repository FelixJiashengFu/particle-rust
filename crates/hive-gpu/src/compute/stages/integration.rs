use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};

pub const VERLET_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "verlet",
    shader_name: "verlet_half.wgsl",
    shader_label: "verlet_half_wgsl",
    bgl_label: "bgl_verlet",
    pl_label: "pl_verlet",
    bg_label: "bg_verlet",
    entry_points: &["verlet_half", "apply_clusters"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles", false),
        BindingSpec::storage(2, "aux", false),
        BindingSpec::storage(3, "cluster_by_orig", true),
    ],
};

pub(crate) struct IntegrationStage {
    pub bgl: wgpu::BindGroupLayout,
    pub verlet_half: wgpu::ComputePipeline,
    pub apply_clusters: wgpu::ComputePipeline,
}

pub(crate) fn build_integration_stage(device: &wgpu::Device) -> IntegrationStage {
    let (module, bgl, pl) =
        VERLET_STAGE.create_shader_and_layout(device, crate::shaders::VERLET_HALF);
    IntegrationStage {
        bgl,
        verlet_half: VERLET_STAGE.make_pipeline(device, "verlet_half", &pl, &module, "verlet_half"),
        apply_clusters: VERLET_STAGE.make_pipeline(
            device,
            "apply_clusters",
            &pl,
            &module,
            "apply_clusters",
        ),
    }
}

pub(crate) struct VerletBgBuffers<'a> {
    pub particles_a: &'a wgpu::Buffer,
    pub aux_a: &'a wgpu::Buffer,
    pub cluster_upload: &'a wgpu::Buffer,
}

pub(crate) fn create_verlet_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: &wgpu::BindingResource<'_>,
    buffers: VerletBgBuffers<'_>,
) -> wgpu::BindGroup {
    VERLET_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring.clone(),
            buffers.particles_a.as_entire_binding(),
            buffers.aux_a.as_entire_binding(),
            buffers.cluster_upload.as_entire_binding(),
        ],
    )
}
