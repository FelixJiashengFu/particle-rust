use crate::compute::descriptors::{BindingSpec, ComputeStageDescriptor};

pub const PROGRESS_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "progress",
    shader_name: "progress.wgsl",
    shader_label: "progress_wgsl",
    bgl_label: "bgl_progress",
    pl_label: "pl_progress",
    bg_label: "bg_progress",
    entry_points: &["count_steps"],
    bindings: &[BindingSpec::storage(0, "progress", false)],
};
