mod buffers;
pub mod descriptors;
pub mod stages;
mod sw_buffers;

use bytemuck::{Pod, Zeroable};
use hive_core::{SimUniformsGpu, MAX_GRID_CELLS};

pub(crate) use buffers::{create_rw_storage, PreparedBufferTransition, SwTransition};
pub use buffers::{GpuBufferAllocDesc, GpuBuffers};
/// Upper bound on dense `orig_id`-indexed overlay GPU buffers (`cluster_upload`, `order_params`).
/// Matches `hive_analytics::spatial::MAX_DENSE_ORIG_ID_LEN`.
pub const MAX_DENSE_ORIG_ID_LEN: usize = 1_048_576;

pub use descriptors::{
    BindingKind, BindingSpec, ComputeStageDescriptor, RenderBindingKind, RenderBindingSpec,
    RenderStageDescriptor, VertexAttributeSpec, VertexBufferLayoutSpec,
    ALL_COMPUTE_STAGE_DESCRIPTORS, ALL_RENDER_STAGE_DESCRIPTORS, BACKGROUND_RENDER_STAGE,
    BLIT_RENDER_STAGE, BONDS_RENDER_STAGE, GLASS_DOWNSAMPLE_RENDER_STAGE, GLASS_RENDER_STAGE,
    LINES_RENDER_STAGE, LINE_VERTEX_ATTRIBUTES, LINE_VERTEX_BUFFER_LAYOUTS,
    MAX_STORAGE_BUFFERS_PER_BIND_GROUP, PREFIX_SUM_STAGE, SPHERE_RENDER_STAGE, TRAILS_RENDER_STAGE,
};
pub use stages::forces::{FORCES_STAGE, LOCAL_COUNT_STAGE, SW_BUILD_STAGE, SW_EVAL_STAGE};
pub use stages::integration::VERLET_STAGE;
pub use stages::progress::PROGRESS_STAGE;
pub use stages::reactions::REACTIONS_STAGE;
pub use stages::reduction::REDUCE_STAGE;
pub use stages::spatial_hash::SPATIAL_HASH_STAGE;
pub use stages::stress::{STRESS_PAIR_STAGE, STRESS_REDUCE_STAGE, STRESS_THREE_BODY_STAGE};
pub use stages::visualization::{BONDS_STAGE, COLOR_STAGE, PICK_STAGE};
pub use sw_buffers::SwBuffers;

use crate::prefix_sum::PrefixSumPipeline;

pub const BATCH_UNIFORM_SLOTS: usize = 64;

/// Shared WGSL header (numeric guard constants and 32-bit PCG / Box-Muller RNG helpers),
/// `// #include`d by the physics shaders at build time; kept in parity with `hive_core::potentials`.
pub const COMMON_PHYSICS_WGSL: &str = include_str!("../shaders/common_physics.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PadSimUniform(pub SimUniformsGpu, pub [u32; 24]);

pub struct ComputePipelines {
    pub prefix_sum: PrefixSumPipeline,
    pub zero_cells: wgpu::ComputePipeline,
    pub count_cells: wgpu::ComputePipeline,
    pub list_particles: wgpu::ComputePipeline,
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
    pub barostat_rescale: wgpu::ComputePipeline,
    pub zero_claims: wgpu::ComputePipeline,
    pub clear_bids: wgpu::ComputePipeline,
    pub propose_reactions: wgpu::ComputePipeline,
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

impl ComputePipelines {
    pub fn new(device: &wgpu::Device) -> anyhow::Result<Self> {
        let prefix_sum = PrefixSumPipeline::new(device, MAX_GRID_CELLS)?;

        let spatial_hash = stages::spatial_hash::build_spatial_hash_stage(device);
        let integration = stages::integration::build_integration_stage(device);
        let forces = stages::forces::build_forces_stage(device);
        let reduction = stages::reduction::build_reduction_stage(device);
        let reactions = stages::reactions::build_reaction_stage(device);
        let color = stages::visualization::build_color_stage(device);
        let bonds = stages::visualization::build_bond_stage(device);
        let pick = stages::visualization::build_pick_stage(device);

        Ok(Self {
            prefix_sum,
            zero_cells: spatial_hash.zero_cells,
            count_cells: spatial_hash.count_cells,
            list_particles: spatial_hash.list_particles,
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
            barostat_rescale: reduction.barostat_rescale,
            zero_claims: reactions.zero_claims,
            clear_bids: reactions.clear_bids,
            propose_reactions: reactions.propose_reactions,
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
