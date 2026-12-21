use std::num::NonZeroU64;

use hive_core::SimUniformsGpu;

use crate::compute::buffers::create_rw_storage;
use crate::compute::stages::forces::{SW_BUILD_STAGE, SW_EVAL_STAGE};
use crate::compute::ComputePipelines;
use crate::limits::SwBufferPlan;

/// Lazily allocated GPU buffers and bind groups for precomputed Stillinger-Weber 3-body passes.
pub struct SwBuffers {
    pub sw_bonds: wgpu::Buffer,
    pub sw_counts: wgpu::Buffer,
    pub sw_triplets: wgpu::Buffer,
    pub bg_sw_build: wgpu::BindGroup,
    pub bg_sw_eval: wgpu::BindGroup,
}

/// Shared GPU buffer references required to bind the Stillinger-Weber build and eval stages.
pub(crate) struct SwBufferBindings<'a> {
    pub uniform_ring: &'a wgpu::Buffer,
    pub particles_b: &'a wgpu::Buffer,
    pub cell_offsets: &'a wgpu::Buffer,
    pub cell_counts: &'a wgpu::Buffer,
    pub pair_table: &'a wgpu::Buffer,
    pub particles_a: &'a wgpu::Buffer,
}

pub(crate) fn allocate_sw_buffers(
    device: &wgpu::Device,
    pipelines: &ComputePipelines,
    plan: &SwBufferPlan,
    bindings: SwBufferBindings<'_>,
) -> SwBuffers {
    let sw_bonds = create_rw_storage(device, plan.sw_bonds.label, plan.sw_bonds.size_bytes, false);
    let sw_counts = create_rw_storage(
        device,
        plan.sw_counts.label,
        plan.sw_counts.size_bytes,
        false,
    );
    let sw_triplets = create_rw_storage(
        device,
        plan.sw_triplets.label,
        plan.sw_triplets.size_bytes,
        false,
    );
    let sim_u_sz = std::mem::size_of::<SimUniformsGpu>() as u64;
    let dyn_ring = wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: bindings.uniform_ring,
        offset: 0,
        size: NonZeroU64::new(sim_u_sz),
    });

    let bg_sw_build = SW_BUILD_STAGE.create_bind_group(
        device,
        &pipelines.bgl_sw_build,
        &[
            dyn_ring.clone(),
            bindings.particles_b.as_entire_binding(),
            bindings.cell_offsets.as_entire_binding(),
            bindings.cell_counts.as_entire_binding(),
            bindings.pair_table.as_entire_binding(),
            sw_bonds.as_entire_binding(),
            sw_counts.as_entire_binding(),
        ],
    );

    let bg_sw_eval = SW_EVAL_STAGE.create_bind_group(
        device,
        &pipelines.bgl_sw_eval,
        &[
            dyn_ring,
            bindings.particles_b.as_entire_binding(),
            bindings.cell_offsets.as_entire_binding(),
            bindings.cell_counts.as_entire_binding(),
            bindings.pair_table.as_entire_binding(),
            sw_bonds.as_entire_binding(),
            sw_counts.as_entire_binding(),
            bindings.particles_a.as_entire_binding(),
            sw_triplets.as_entire_binding(),
        ],
    );

    SwBuffers {
        sw_bonds,
        sw_counts,
        sw_triplets,
        bg_sw_build,
        bg_sw_eval,
    }
}
