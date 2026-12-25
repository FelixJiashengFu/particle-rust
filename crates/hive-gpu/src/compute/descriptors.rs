mod render;

use std::num::NonZeroU64;

use hive_core::SimUniformsGpu;

use crate::readback::PickParamsGpu;
use crate::types::VisualUniformsGpu;

pub use render::{
    RenderBindingKind, RenderBindingSpec, RenderStageDescriptor, VertexAttributeSpec,
    VertexBufferLayoutSpec, ALL_RENDER_STAGE_DESCRIPTORS, BACKGROUND_RENDER_STAGE,
    BLIT_RENDER_STAGE, BONDS_RENDER_STAGE, GLASS_DOWNSAMPLE_RENDER_STAGE, GLASS_RENDER_STAGE,
    LINES_RENDER_STAGE, LINE_VERTEX_ATTRIBUTES, LINE_VERTEX_BUFFER_LAYOUTS, SPHERE_RENDER_STAGE,
    TRAILS_RENDER_STAGE,
};

/// Maximum storage buffers allowed in a single compute bind group under WebGPU defaults.
pub const MAX_STORAGE_BUFFERS_PER_BIND_GROUP: usize = 8;

pub(crate) const SIM_UNIFORM_SIZE: Option<u64> = Some(std::mem::size_of::<SimUniformsGpu>() as u64);
pub(crate) const VIS_UNIFORM_SIZE: Option<u64> =
    Some(std::mem::size_of::<VisualUniformsGpu>() as u64);
pub(crate) const PICK_PARAMS_SIZE: Option<u64> = Some(std::mem::size_of::<PickParamsGpu>() as u64);

/// Buffer binding kind for a single compute shader slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Uniform {
        dynamic: bool,
        min_size: Option<u64>,
    },
    Storage {
        read_only: bool,
    },
}

/// Declarative description of one `@group(0) @binding(N)` slot in a compute stage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BindingSpec {
    pub binding: u32,
    pub name: &'static str,
    pub kind: BindingKind,
}

impl BindingSpec {
    pub const fn uniform(
        binding: u32,
        name: &'static str,
        dynamic: bool,
        min_size: Option<u64>,
    ) -> Self {
        Self {
            binding,
            name,
            kind: BindingKind::Uniform { dynamic, min_size },
        }
    }

    pub const fn storage(binding: u32, name: &'static str, read_only: bool) -> Self {
        Self {
            binding,
            name,
            kind: BindingKind::Storage { read_only },
        }
    }

    pub fn to_layout_entry(&self) -> wgpu::BindGroupLayoutEntry {
        let (ty, has_dynamic_offset, min_binding_size) = match self.kind {
            BindingKind::Uniform { dynamic, min_size } => (
                wgpu::BufferBindingType::Uniform,
                dynamic,
                min_size.and_then(NonZeroU64::new),
            ),
            BindingKind::Storage { read_only } => {
                (wgpu::BufferBindingType::Storage { read_only }, false, None)
            }
        };
        wgpu::BindGroupLayoutEntry {
            binding: self.binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            },
            count: None,
        }
    }
}

/// Pure-Rust declarative specification of a compute stage's shader, bind-group layout,
/// and entry points. Constructs both `wgpu::BindGroupLayoutEntry` slices and
/// `wgpu::BindGroupEntry` bindings from one ordered slot list, and is validated on CPU
/// against `naga` in `tests/wgsl_validation.rs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ComputeStageDescriptor {
    pub name: &'static str,
    pub shader_name: &'static str,
    pub shader_label: &'static str,
    pub bgl_label: &'static str,
    pub pl_label: &'static str,
    pub bg_label: &'static str,
    pub entry_points: &'static [&'static str],
    pub bindings: &'static [BindingSpec],
}

impl ComputeStageDescriptor {
    /// Counts how many storage buffer bindings this stage declares.
    pub const fn storage_buffer_count(&self) -> usize {
        let mut count = 0;
        let mut i = 0;
        while i < self.bindings.len() {
            if matches!(self.bindings[i].kind, BindingKind::Storage { .. }) {
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Builds `wgpu::BindGroupLayoutEntry` items from the ordered `bindings` slice.
    pub fn layout_entries(&self) -> Vec<wgpu::BindGroupLayoutEntry> {
        self.bindings
            .iter()
            .map(BindingSpec::to_layout_entry)
            .collect()
    }

    /// Creates the `wgpu::BindGroupLayout` for this stage.
    pub fn create_bind_group_layout(&self, device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let entries = self.layout_entries();
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(self.bgl_label),
            entries: &entries,
        })
    }

    /// Creates the `wgpu::PipelineLayout` for this stage's bind-group layout.
    pub fn create_pipeline_layout(
        &self,
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
    ) -> wgpu::PipelineLayout {
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(self.pl_label),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        })
    }

    /// Compiles the shader module and creates this stage's bind-group and pipeline layouts.
    pub fn create_shader_and_layout(
        &self,
        device: &wgpu::Device,
        source: &str,
    ) -> (
        wgpu::ShaderModule,
        wgpu::BindGroupLayout,
        wgpu::PipelineLayout,
    ) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(self.shader_label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let bgl = self.create_bind_group_layout(device);
        let pl = self.create_pipeline_layout(device, &bgl);
        (module, bgl, pl)
    }

    /// Creates a `wgpu::BindGroup` by zipping `resources` with the ordered `bindings` list.
    pub fn create_bind_group<'a>(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        resources: &[wgpu::BindingResource<'a>],
    ) -> wgpu::BindGroup {
        assert_eq!(
            resources.len(),
            self.bindings.len(),
            "compute stage `{}` expects {} binding resources, got {}",
            self.name,
            self.bindings.len(),
            resources.len(),
        );
        let entries: Vec<wgpu::BindGroupEntry<'a>> = self
            .bindings
            .iter()
            .zip(resources.iter())
            .map(|(spec, resource)| wgpu::BindGroupEntry {
                binding: spec.binding,
                resource: resource.clone(),
            })
            .collect();
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(self.bg_label),
            layout,
            entries: &entries,
        })
    }

    /// Creates a `wgpu::ComputePipeline` for one of this stage's declared entry points.
    pub fn make_pipeline(
        &self,
        device: &wgpu::Device,
        label: &str,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
    ) -> wgpu::ComputePipeline {
        debug_assert!(
            self.entry_points.contains(&entry),
            "entry point `{entry}` not declared in compute stage `{}`",
            self.name,
        );
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    }
}

/// Declarative descriptor for the multi-level Blelloch exclusive prefix sum stage.
pub const PREFIX_SUM_STAGE: ComputeStageDescriptor = ComputeStageDescriptor {
    name: "prefix_sum",
    shader_name: "prefix_sum.wgsl",
    shader_label: "prefix_sum_shader",
    bgl_label: "prefix_sum_bgl",
    pl_label: "prefix_sum_layout",
    bg_label: "prefix_sum_bg",
    entry_points: &["scan_blocks", "add_offsets"],
    bindings: &[
        BindingSpec::uniform(0, "params", false, None),
        BindingSpec::storage(1, "src", true),
        BindingSpec::storage(2, "dst", false),
        BindingSpec::storage(3, "block_sums", false),
    ],
};

/// Complete table of all compute stage descriptors for CPU `naga` validation.
pub const ALL_COMPUTE_STAGE_DESCRIPTORS: &[&ComputeStageDescriptor] = &[
    &PREFIX_SUM_STAGE,
    &super::stages::spatial_hash::SPATIAL_HASH_STAGE,
    &super::stages::integration::VERLET_STAGE,
    &super::stages::forces::LOCAL_COUNT_STAGE,
    &super::stages::forces::SW_BUILD_STAGE,
    &super::stages::forces::SW_EVAL_STAGE,
    &super::stages::forces::FORCES_STAGE,
    &super::stages::reduction::REDUCE_STAGE,
    &super::stages::stress::STRESS_PAIR_STAGE,
    &super::stages::stress::STRESS_THREE_BODY_STAGE,
    &super::stages::stress::STRESS_REDUCE_STAGE,
    &super::stages::reactions::REACTIONS_STAGE,
    &super::stages::progress::PROGRESS_STAGE,
    &super::stages::visualization::TRAIL_UPDATE_STAGE,
    &super::stages::visualization::COLOR_STAGE,
    &super::stages::visualization::BONDS_STAGE,
    &super::stages::visualization::PICK_STAGE,
];
