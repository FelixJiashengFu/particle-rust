use std::mem::{offset_of, size_of};
use std::num::NonZeroU64;

use hive_core::SimUniformsGpu;

use crate::readback::PickParamsGpu;
use crate::types::{LineVertexGpu, VisualUniformsGpu};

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
    &super::stages::reactions::REACTIONS_STAGE,
    &super::stages::visualization::TRAIL_UPDATE_STAGE,
    &super::stages::visualization::COLOR_STAGE,
    &super::stages::visualization::BONDS_STAGE,
    &super::stages::visualization::PICK_STAGE,
];

/// Resource binding kind for a single render or compositor shader slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RenderBindingKind {
    Uniform { min_size: Option<u64> },
    Storage { read_only: bool },
    Texture2DFloat { filterable: bool },
    SamplerFiltering,
}

/// Declarative description of one `@group(0) @binding(N)` slot in a render stage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RenderBindingSpec {
    pub binding: u32,
    pub name: &'static str,
    pub visibility: wgpu::ShaderStages,
    pub kind: RenderBindingKind,
}

impl RenderBindingSpec {
    pub const fn uniform(
        binding: u32,
        name: &'static str,
        visibility: wgpu::ShaderStages,
        min_size: Option<u64>,
    ) -> Self {
        Self {
            binding,
            name,
            visibility,
            kind: RenderBindingKind::Uniform { min_size },
        }
    }

    pub const fn storage_ro(
        binding: u32,
        name: &'static str,
        visibility: wgpu::ShaderStages,
    ) -> Self {
        Self {
            binding,
            name,
            visibility,
            kind: RenderBindingKind::Storage { read_only: true },
        }
    }

    pub const fn texture_2d_float(
        binding: u32,
        name: &'static str,
        visibility: wgpu::ShaderStages,
        filterable: bool,
    ) -> Self {
        Self {
            binding,
            name,
            visibility,
            kind: RenderBindingKind::Texture2DFloat { filterable },
        }
    }

    pub const fn sampler_filtering(
        binding: u32,
        name: &'static str,
        visibility: wgpu::ShaderStages,
    ) -> Self {
        Self {
            binding,
            name,
            visibility,
            kind: RenderBindingKind::SamplerFiltering,
        }
    }

    pub fn to_layout_entry(&self) -> wgpu::BindGroupLayoutEntry {
        let ty = match self.kind {
            RenderBindingKind::Uniform { min_size } => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: min_size.and_then(NonZeroU64::new),
            },
            RenderBindingKind::Storage { read_only } => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            RenderBindingKind::Texture2DFloat { filterable } => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            RenderBindingKind::SamplerFiltering => {
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
            }
        };
        wgpu::BindGroupLayoutEntry {
            binding: self.binding,
            visibility: self.visibility,
            ty,
            count: None,
        }
    }
}

/// Declarative description of one `@location(N)` vertex buffer attribute.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VertexAttributeSpec {
    pub shader_location: u32,
    pub name: &'static str,
    pub offset: u64,
    pub format: wgpu::VertexFormat,
}

impl VertexAttributeSpec {
    pub const fn new(
        shader_location: u32,
        name: &'static str,
        offset: u64,
        format: wgpu::VertexFormat,
    ) -> Self {
        Self {
            shader_location,
            name,
            offset,
            format,
        }
    }

    pub const fn to_wgpu(&self) -> wgpu::VertexAttribute {
        wgpu::VertexAttribute {
            format: self.format,
            offset: self.offset,
            shader_location: self.shader_location,
        }
    }
}

/// Declarative description of one vertex buffer slot for a render stage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VertexBufferLayoutSpec {
    pub array_stride: u64,
    pub step_mode: wgpu::VertexStepMode,
    pub attributes: &'static [VertexAttributeSpec],
}

impl VertexBufferLayoutSpec {
    pub fn to_wgpu_attributes(&self) -> Vec<wgpu::VertexAttribute> {
        self.attributes
            .iter()
            .map(VertexAttributeSpec::to_wgpu)
            .collect()
    }
}

/// Pure-Rust declarative specification of a render or compositor stage's shader,
/// bind-group layout, entry points, and optional vertex buffer layouts.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RenderStageDescriptor {
    pub name: &'static str,
    pub shader_name: &'static str,
    pub shader_label: &'static str,
    pub bgl_label: &'static str,
    pub pl_label: &'static str,
    pub bg_label: &'static str,
    pub vertex_entry: &'static str,
    pub fragment_entry: &'static str,
    pub bindings: &'static [RenderBindingSpec],
    pub vertex_buffers: &'static [VertexBufferLayoutSpec],
}

impl RenderStageDescriptor {
    /// Builds `wgpu::BindGroupLayoutEntry` items from the ordered `bindings` slice.
    pub fn layout_entries(&self) -> Vec<wgpu::BindGroupLayoutEntry> {
        self.bindings
            .iter()
            .map(RenderBindingSpec::to_layout_entry)
            .collect()
    }

    /// Creates the `wgpu::BindGroupLayout` for this render stage.
    pub fn create_bind_group_layout(&self, device: &wgpu::Device) -> wgpu::BindGroupLayout {
        let entries = self.layout_entries();
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(self.bgl_label),
            entries: &entries,
        })
    }

    /// Creates the `wgpu::PipelineLayout` for this render stage's bind-group layout.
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
            "render stage `{}` expects {} binding resources, got {}",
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
}

pub const LINE_VERTEX_ATTRIBUTES: &[VertexAttributeSpec] = &[
    VertexAttributeSpec::new(
        0,
        "pos",
        offset_of!(LineVertexGpu, pos) as u64,
        wgpu::VertexFormat::Float32x4,
    ),
    VertexAttributeSpec::new(
        1,
        "color",
        offset_of!(LineVertexGpu, color) as u64,
        wgpu::VertexFormat::Float32x4,
    ),
];

pub const LINE_VERTEX_BUFFER_LAYOUTS: &[VertexBufferLayoutSpec] = &[VertexBufferLayoutSpec {
    array_stride: size_of::<LineVertexGpu>() as u64,
    step_mode: wgpu::VertexStepMode::Vertex,
    attributes: LINE_VERTEX_ATTRIBUTES,
}];

pub const BACKGROUND_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "background",
    shader_name: "background.wgsl",
    shader_label: "background_wgsl",
    bgl_label: "bgl_background",
    pl_label: "pl_background",
    bg_label: "bg_background",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[RenderBindingSpec::uniform(
        0,
        "bg",
        wgpu::ShaderStages::FRAGMENT,
        None,
    )],
    vertex_buffers: &[],
};

pub const BLIT_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "blit",
    shader_name: "blit.wgsl",
    shader_label: "blit_wgsl",
    bgl_label: "bgl_blit",
    pl_label: "pl_blit",
    bg_label: "bg_blit",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[
        RenderBindingSpec::texture_2d_float(0, "offscreen_tex", wgpu::ShaderStages::FRAGMENT, true),
        RenderBindingSpec::sampler_filtering(1, "offscreen_samp", wgpu::ShaderStages::FRAGMENT),
        RenderBindingSpec::uniform(2, "blit_params", wgpu::ShaderStages::FRAGMENT, None),
    ],
    vertex_buffers: &[],
};

pub const BONDS_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "render_bonds",
    shader_name: "bonds.wgsl",
    shader_label: "bonds_wgsl",
    bgl_label: "bgl_render_bonds",
    pl_label: "pl_bonds",
    bg_label: "bg_render_bonds",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[
        RenderBindingSpec::uniform(0, "camera", wgpu::ShaderStages::VERTEX_FRAGMENT, None),
        RenderBindingSpec::uniform(1, "visual", wgpu::ShaderStages::VERTEX_FRAGMENT, None),
        RenderBindingSpec::storage_ro(2, "bonds", wgpu::ShaderStages::VERTEX),
    ],
    vertex_buffers: &[],
};

pub const GLASS_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "glass",
    shader_name: "glass.wgsl",
    shader_label: "glass_wgsl",
    bgl_label: "bgl_glass",
    pl_label: "pl_glass",
    bg_label: "bg_glass",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[
        RenderBindingSpec::uniform(0, "globals", wgpu::ShaderStages::VERTEX_FRAGMENT, None),
        RenderBindingSpec::uniform(1, "shapes", wgpu::ShaderStages::VERTEX_FRAGMENT, None),
        RenderBindingSpec::texture_2d_float(2, "backdrop_tex", wgpu::ShaderStages::FRAGMENT, true),
        RenderBindingSpec::sampler_filtering(3, "backdrop_samp", wgpu::ShaderStages::FRAGMENT),
    ],
    vertex_buffers: &[],
};

pub const GLASS_DOWNSAMPLE_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "glass_downsample",
    shader_name: "glass_downsample.wgsl",
    shader_label: "glass_downsample_wgsl",
    bgl_label: "bgl_glass_downsample",
    pl_label: "pl_glass_downsample",
    bg_label: "bg_glass_downsample",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[
        RenderBindingSpec::texture_2d_float(0, "src_tex", wgpu::ShaderStages::FRAGMENT, true),
        RenderBindingSpec::sampler_filtering(1, "src_samp", wgpu::ShaderStages::FRAGMENT),
    ],
    vertex_buffers: &[],
};

pub const SPHERE_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "impostor_sphere",
    shader_name: "impostor_sphere.wgsl",
    shader_label: "impostor_sphere_wgsl",
    bgl_label: "bgl_impostor_sphere",
    pl_label: "pl_sphere",
    bg_label: "bg_render_sphere",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[
        RenderBindingSpec::uniform(0, "camera", wgpu::ShaderStages::VERTEX_FRAGMENT, None),
        RenderBindingSpec::uniform(1, "visual", wgpu::ShaderStages::VERTEX_FRAGMENT, None),
        RenderBindingSpec::storage_ro(2, "particles", wgpu::ShaderStages::VERTEX),
        RenderBindingSpec::storage_ro(3, "particle_colors", wgpu::ShaderStages::VERTEX),
    ],
    vertex_buffers: &[],
};

pub const LINES_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "render_lines",
    shader_name: "lines.wgsl",
    shader_label: "lines_wgsl",
    bgl_label: "bgl_render_lines",
    pl_label: "pl_lines",
    bg_label: "bg_lines",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[RenderBindingSpec::uniform(
        0,
        "camera",
        wgpu::ShaderStages::VERTEX,
        None,
    )],
    vertex_buffers: LINE_VERTEX_BUFFER_LAYOUTS,
};

pub const TRAILS_RENDER_STAGE: RenderStageDescriptor = RenderStageDescriptor {
    name: "render_trails",
    shader_name: "trails.wgsl",
    shader_label: "trails_wgsl",
    bgl_label: "bgl_render_trails",
    pl_label: "pl_trails",
    bg_label: "bg_trail_render",
    vertex_entry: "vs_main",
    fragment_entry: "fs_main",
    bindings: &[
        RenderBindingSpec::uniform(0, "camera", wgpu::ShaderStages::VERTEX, None),
        RenderBindingSpec::uniform(1, "trail", wgpu::ShaderStages::VERTEX, None),
        RenderBindingSpec::storage_ro(2, "trail_meta", wgpu::ShaderStages::VERTEX),
        RenderBindingSpec::storage_ro(3, "trail_positions", wgpu::ShaderStages::VERTEX),
        RenderBindingSpec::storage_ro(4, "trail_style", wgpu::ShaderStages::VERTEX),
    ],
    vertex_buffers: &[],
};
/// Complete table of all render and compositor stage descriptors for CPU `naga` validation.
pub const ALL_RENDER_STAGE_DESCRIPTORS: &[&RenderStageDescriptor] = &[
    &BACKGROUND_RENDER_STAGE,
    &BLIT_RENDER_STAGE,
    &BONDS_RENDER_STAGE,
    &GLASS_RENDER_STAGE,
    &GLASS_DOWNSAMPLE_RENDER_STAGE,
    &SPHERE_RENDER_STAGE,
    &LINES_RENDER_STAGE,
    &TRAILS_RENDER_STAGE,
];
