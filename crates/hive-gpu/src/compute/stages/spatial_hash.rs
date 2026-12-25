use crate::compute::buffers::{GridBuffers, ParticleBuffers};
use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};

pub const SPATIAL_HASH_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "spatial_hash",
    shader_name: "spatial_hash.wgsl",
    shader_label: "spatial_hash_wgsl",
    bgl_label: "bgl_spatial_hash",
    pl_label: "pl_spatial_hash",
    bg_label: "bg_spatial_hash",
    entry_points: &[
        "zero_cells",
        "count_cells",
        "list_particles",
        "scatter_particles",
    ],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles_src", true),
        BindingSpec::storage(2, "aux_src", true),
        BindingSpec::storage(3, "cell_counts", false),
        BindingSpec::storage(4, "cell_offsets", true),
        BindingSpec::storage(5, "cell_cursor", false),
        BindingSpec::storage(6, "particles_dst", false),
        BindingSpec::storage(7, "aux_dst", false),
        BindingSpec::storage(8, "cell_items", false),
    ],
};

pub(crate) struct SpatialHashStage {
    pub bgl: wgpu::BindGroupLayout,
    pub zero_cells: wgpu::ComputePipeline,
    pub count_cells: wgpu::ComputePipeline,
    pub list_particles: wgpu::ComputePipeline,
    pub scatter_particles: wgpu::ComputePipeline,
}

pub(crate) fn build_spatial_hash_stage(device: &wgpu::Device) -> SpatialHashStage {
    let (module, bgl, pl) =
        SPATIAL_HASH_STAGE.create_shader_and_layout(device, crate::shaders::SPATIAL_HASH);
    SpatialHashStage {
        bgl,
        zero_cells: SPATIAL_HASH_STAGE.make_pipeline(
            device,
            "zero_cells",
            &pl,
            &module,
            "zero_cells",
        ),
        count_cells: SPATIAL_HASH_STAGE.make_pipeline(
            device,
            "count_cells",
            &pl,
            &module,
            "count_cells",
        ),
        list_particles: SPATIAL_HASH_STAGE.make_pipeline(
            device,
            "list_particles",
            &pl,
            &module,
            "list_particles",
        ),
        scatter_particles: SPATIAL_HASH_STAGE.make_pipeline(
            device,
            "scatter_particles",
            &pl,
            &module,
            "scatter_particles",
        ),
    }
}

pub(crate) fn create_spatial_hash_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: &wgpu::BindingResource<'_>,
    particles: &ParticleBuffers,
    grid: &GridBuffers,
) -> wgpu::BindGroup {
    SPATIAL_HASH_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring.clone(),
            particles.particles_a.as_entire_binding(),
            particles.aux_a.as_entire_binding(),
            grid.cell_counts.as_entire_binding(),
            grid.cell_offsets.as_entire_binding(),
            grid.cell_cursor.as_entire_binding(),
            particles.particles_b.as_entire_binding(),
            particles.aux_b.as_entire_binding(),
            grid.cell_items.as_entire_binding(),
        ],
    )
}
