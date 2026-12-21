use crate::compute::buffers::{
    BondBuffers, GridBuffers, InteractionBuffers, ParticleBuffers, PickBuffers, UniformBuffers,
};
use crate::compute::descriptors::{
    BindingSpec, ComputeStageDescriptor, PICK_PARAMS_SIZE, SIM_UNIFORM_SIZE, VIS_UNIFORM_SIZE,
};

pub const TRAIL_UPDATE_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "trail_update",
    shader_name: "trail_update.wgsl",
    shader_label: "trail_update_wgsl",
    bgl_label: "bgl_trail_update",
    pl_label: "pl_trail_update",
    bg_label: "bg_trail_update",
    entry_points: &["cs_main", "sync_styles"],
    bindings: &[
        BindingSpec::uniform(
            0,
            "trail",
            false,
            Some(std::mem::size_of::<crate::types::TrailUniformsGpu>() as u64),
        ),
        BindingSpec::storage(1, "particles", true),
        BindingSpec::storage(2, "trail_meta", false),
        BindingSpec::storage(3, "trail_positions", false),
        BindingSpec::uniform(4, "visual", false, VIS_UNIFORM_SIZE),
        BindingSpec::storage(5, "particle_colors", true),
        BindingSpec::storage(6, "trail_style", false),
    ],
};

pub const COLOR_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "color",
    shader_name: "color_and_bonds.wgsl",
    shader_label: "color_and_bonds_wgsl",
    bgl_label: "bgl_color",
    pl_label: "pl_color",
    bg_label: "bg_color",
    entry_points: &[
        "reduce_metric_minmax",
        "finalize_metric_minmax",
        "write_colors",
    ],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", false, SIM_UNIFORM_SIZE),
        BindingSpec::uniform(1, "visual", false, VIS_UNIFORM_SIZE),
        BindingSpec::storage(2, "particles", true),
        BindingSpec::storage(3, "aux", true),
        BindingSpec::storage(4, "species", true),
        BindingSpec::storage(5, "order_params", true),
        BindingSpec::storage(6, "thermo_state", false),
        BindingSpec::storage(7, "particle_colors", false),
        BindingSpec::storage(8, "partial_minmax", false),
    ],
};

pub const BONDS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "bonds",
    shader_name: "extract_bonds.wgsl",
    shader_label: "extract_bonds_wgsl",
    bgl_label: "bgl_bonds",
    pl_label: "pl_bonds",
    bg_label: "bg_bonds",
    entry_points: &[
        "reset_bond_indirect",
        "extract_bonds",
        "clamp_bond_indirect",
    ],
    bindings: &[
        BindingSpec::uniform(0, "uniforms", false, SIM_UNIFORM_SIZE),
        BindingSpec::uniform(1, "visual", false, VIS_UNIFORM_SIZE),
        BindingSpec::storage(2, "particles", true),
        BindingSpec::storage(3, "pair_table", true),
        BindingSpec::storage(4, "cell_offsets", true),
        BindingSpec::storage(5, "cell_counts", true),
        BindingSpec::storage(6, "bond_instances", false),
        BindingSpec::storage(7, "bond_indirect", false),
        BindingSpec::storage(8, "particle_colors", true),
    ],
};

pub const PICK_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "pick",
    shader_name: "pick_particle.wgsl",
    shader_label: "pick_particle_wgsl",
    bgl_label: "bgl_pick",
    pl_label: "pl_pick",
    bg_label: "bg_pick",
    entry_points: &["reset_picked", "find_particle"],
    bindings: &[
        BindingSpec::uniform(0, "params", false, PICK_PARAMS_SIZE),
        BindingSpec::storage(1, "particles", true),
        BindingSpec::storage(2, "aux", true),
        BindingSpec::storage(3, "out_picked", false),
    ],
};

pub(crate) struct ColorStage {
    pub bgl: wgpu::BindGroupLayout,
    pub reduce_metric_minmax: wgpu::ComputePipeline,
    pub finalize_metric_minmax: wgpu::ComputePipeline,
    pub write_colors: wgpu::ComputePipeline,
}

pub(crate) struct BondStage {
    pub bgl: wgpu::BindGroupLayout,
    pub reset_bond_indirect: wgpu::ComputePipeline,
    pub extract_bonds: wgpu::ComputePipeline,
    pub clamp_bond_indirect: wgpu::ComputePipeline,
}

pub(crate) struct PickStage {
    pub bgl: wgpu::BindGroupLayout,
    pub reset_picked: wgpu::ComputePipeline,
    pub find_particle: wgpu::ComputePipeline,
}

pub(crate) fn build_color_stage(device: &wgpu::Device) -> ColorStage {
    let (module, bgl, pl) =
        COLOR_STAGE.create_shader_and_layout(device, crate::shaders::COLOR_AND_BONDS);
    ColorStage {
        bgl,
        reduce_metric_minmax: COLOR_STAGE.make_pipeline(
            device,
            "reduce_metric_minmax",
            &pl,
            &module,
            "reduce_metric_minmax",
        ),
        finalize_metric_minmax: COLOR_STAGE.make_pipeline(
            device,
            "finalize_metric_minmax",
            &pl,
            &module,
            "finalize_metric_minmax",
        ),
        write_colors: COLOR_STAGE.make_pipeline(
            device,
            "write_colors",
            &pl,
            &module,
            "write_colors",
        ),
    }
}

pub(crate) fn build_bond_stage(device: &wgpu::Device) -> BondStage {
    let (module, bgl, pl) =
        BONDS_STAGE.create_shader_and_layout(device, crate::shaders::EXTRACT_BONDS);
    BondStage {
        bgl,
        reset_bond_indirect: BONDS_STAGE.make_pipeline(
            device,
            "reset_bond_indirect",
            &pl,
            &module,
            "reset_bond_indirect",
        ),
        extract_bonds: BONDS_STAGE.make_pipeline(
            device,
            "extract_bonds",
            &pl,
            &module,
            "extract_bonds",
        ),
        clamp_bond_indirect: BONDS_STAGE.make_pipeline(
            device,
            "clamp_bond_indirect",
            &pl,
            &module,
            "clamp_bond_indirect",
        ),
    }
}

pub(crate) fn build_pick_stage(device: &wgpu::Device) -> PickStage {
    let (module, bgl, pl) =
        PICK_STAGE.create_shader_and_layout(device, crate::shaders::PICK_PARTICLE);
    PickStage {
        bgl,
        reset_picked: PICK_STAGE.make_pipeline(
            device,
            "reset_picked",
            &pl,
            &module,
            "reset_picked",
        ),
        find_particle: PICK_STAGE.make_pipeline(
            device,
            "find_particle",
            &pl,
            &module,
            "find_particle",
        ),
    }
}

pub(crate) struct ColorBgBuffers<'a> {
    pub uniform_static: &'a wgpu::Buffer,
    pub visual_uniforms: &'a wgpu::Buffer,
    pub particles_a: &'a wgpu::Buffer,
    pub aux_a: &'a wgpu::Buffer,
    pub species: &'a wgpu::Buffer,
    pub order_params: &'a wgpu::Buffer,
    pub thermo_state: &'a wgpu::Buffer,
    pub particle_colors: &'a wgpu::Buffer,
    pub partial_minmax: &'a wgpu::Buffer,
}

pub(crate) fn create_color_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: ColorBgBuffers<'_>,
) -> wgpu::BindGroup {
    COLOR_STAGE.create_bind_group(
        device,
        layout,
        &[
            buffers.uniform_static.as_entire_binding(),
            buffers.visual_uniforms.as_entire_binding(),
            buffers.particles_a.as_entire_binding(),
            buffers.aux_a.as_entire_binding(),
            buffers.species.as_entire_binding(),
            buffers.order_params.as_entire_binding(),
            buffers.thermo_state.as_entire_binding(),
            buffers.particle_colors.as_entire_binding(),
            buffers.partial_minmax.as_entire_binding(),
        ],
    )
}

pub(crate) fn create_bonds_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniforms: &UniformBuffers,
    particles: &ParticleBuffers,
    grid: &GridBuffers,
    interactions: &InteractionBuffers,
    bonds: &BondBuffers,
) -> wgpu::BindGroup {
    BONDS_STAGE.create_bind_group(
        device,
        layout,
        &[
            uniforms.uniform_static.as_entire_binding(),
            uniforms.visual_uniforms.as_entire_binding(),
            particles.particles_a.as_entire_binding(),
            interactions.pair_table.as_entire_binding(),
            grid.cell_offsets.as_entire_binding(),
            grid.cell_counts.as_entire_binding(),
            bonds.bond_instances.as_entire_binding(),
            bonds.bond_indirect.as_entire_binding(),
            particles.particle_colors.as_entire_binding(),
        ],
    )
}

pub(crate) fn create_pick_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    particles: &ParticleBuffers,
    pick: &PickBuffers,
) -> wgpu::BindGroup {
    PICK_STAGE.create_bind_group(
        device,
        layout,
        &[
            pick.pick_params.as_entire_binding(),
            particles.particles_a.as_entire_binding(),
            particles.aux_a.as_entire_binding(),
            pick.picked_out.as_entire_binding(),
        ],
    )
}
