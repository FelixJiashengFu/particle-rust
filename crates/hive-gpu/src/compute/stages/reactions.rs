use crate::compute::buffers::{GridBuffers, InteractionBuffers, ParticleBuffers};
use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor, SIM_UNIFORM_SIZE};

pub const REACTIONS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "reactions",
    shader_name: "reactions.wgsl",
    shader_label: "reactions_wgsl",
    bgl_label: "bgl_reactions",
    pl_label: "pl_reactions",
    bg_label: "bg_reactions",
    entry_points: &["zero_claims", "apply_pair_reactions", "apply_convert_to"],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", true, SIM_UNIFORM_SIZE),
        BindingSpec::storage(1, "particles_in", true),
        BindingSpec::storage(2, "particles_out", false),
        BindingSpec::storage(3, "species", true),
        BindingSpec::storage(4, "reactions", true),
        BindingSpec::storage(5, "cell_offsets", true),
        BindingSpec::storage(6, "cell_counts", true),
        BindingSpec::storage(7, "reaction_state", false),
    ],
};

pub(crate) struct ReactionStage {
    pub bgl: wgpu::BindGroupLayout,
    pub zero_claims: wgpu::ComputePipeline,
    pub apply_pair_reactions: wgpu::ComputePipeline,
    pub apply_convert_to: wgpu::ComputePipeline,
}

pub(crate) fn build_reaction_stage(device: &wgpu::Device) -> ReactionStage {
    let (module, bgl, pl) =
        REACTIONS_STAGE.create_shader_and_layout(device, crate::shaders::REACTIONS);
    ReactionStage {
        bgl,
        zero_claims: REACTIONS_STAGE.make_pipeline(
            device,
            "zero_claims",
            &pl,
            &module,
            "zero_claims",
        ),
        apply_pair_reactions: REACTIONS_STAGE.make_pipeline(
            device,
            "apply_pair_reactions",
            &pl,
            &module,
            "apply_pair_reactions",
        ),
        apply_convert_to: REACTIONS_STAGE.make_pipeline(
            device,
            "apply_convert_to",
            &pl,
            &module,
            "apply_convert_to",
        ),
    }
}

pub(crate) fn create_reactions_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    dyn_ring: wgpu::BindingResource<'_>,
    particles: &ParticleBuffers,
    grid: &GridBuffers,
    interactions: &InteractionBuffers,
) -> wgpu::BindGroup {
    REACTIONS_STAGE.create_bind_group(
        device,
        layout,
        &[
            dyn_ring,
            particles.particles_b.as_entire_binding(),
            particles.particles_a.as_entire_binding(),
            interactions.species.as_entire_binding(),
            interactions.reactions.as_entire_binding(),
            grid.cell_offsets.as_entire_binding(),
            grid.cell_counts.as_entire_binding(),
            interactions.reaction_claims.as_entire_binding(),
        ],
    )
}
