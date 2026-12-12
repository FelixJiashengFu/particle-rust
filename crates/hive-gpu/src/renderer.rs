use std::path::Path;

use anyhow::Context;
use glam::Vec3;
use hive_core::BoundaryMode;
use wgpu::util::DeviceExt;

use crate::camera::Camera3D;
use crate::engine::GpuSimulation;
use crate::readback::map_buffer_read_sync;
use crate::types::{
    BackgroundUniformsGpu, BrushMode, CameraUniformsGpu, LineVertexGpu, SceneBackground,
    TrailMetaGpu, TrailUniformsGpu, VisualOptions, MAX_TRAIL_PARTICLES, TRAIL_RING_SLOTS,
};

const OFFSCREEN_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const OFFSCREEN_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const INITIAL_LINE_VERTEX_CAP: usize = 16_384;

/// Parameters required to render a frame into [`SceneRenderer`]'s offscreen color and depth targets.
pub struct OffscreenRenderContext<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub sim: &'a mut GpuSimulation,
    pub camera: &'a Camera3D,
    pub visual: &'a VisualOptions,
    pub width: u32,
    pub height: u32,
}

struct OffscreenTargets {
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

struct RendererBuffers {
    camera_buf: wgpu::Buffer,
    blit_params_buf: wgpu::Buffer,
    background_buf: wgpu::Buffer,
    trail_uniform_buf: wgpu::Buffer,
    line_vbuf: wgpu::Buffer,
}

struct GpuTrailResources {
    capacity: u32,
    meta_buf: wgpu::Buffer,
    positions_buf: wgpu::Buffer,
    bg_update: wgpu::BindGroup,
    bg_render: wgpu::BindGroup,
    bound_sim_id: u64,
    bound_sim_gen: u64,
}

/// Offscreen 3D ray-impostor + bond + overlay renderer shared by `egui_wgpu` and headless PNG export.
pub struct SceneRenderer {
    target_format: wgpu::TextureFormat,
    width: u32,
    height: u32,

    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    sampler: wgpu::Sampler,

    camera_buf: wgpu::Buffer,
    blit_params_buf: wgpu::Buffer,
    background_buf: wgpu::Buffer,
    trail_uniform_buf: wgpu::Buffer,

    line_vbuf: wgpu::Buffer,
    line_vbuf_cap: usize,
    line_vertex_count: u32,

    bgl_sphere: wgpu::BindGroupLayout,
    bgl_bonds: wgpu::BindGroupLayout,
    bgl_blit: wgpu::BindGroupLayout,
    bgl_trail_update: wgpu::BindGroupLayout,
    bgl_trail_render: wgpu::BindGroupLayout,

    sphere_pipeline: wgpu::RenderPipeline,
    bond_pipeline: wgpu::RenderPipeline,
    lines_pipeline: wgpu::RenderPipeline,
    trail_update_pipeline: wgpu::ComputePipeline,
    trail_render_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    background_pipeline: wgpu::RenderPipeline,

    bg_sphere: Option<wgpu::BindGroup>,
    bg_bonds: Option<wgpu::BindGroup>,
    bg_lines: wgpu::BindGroup,
    bg_blit: wgpu::BindGroup,
    bg_background: wgpu::BindGroup,

    bound_sim_id: u64,
    bound_sim_gen: u64,

    trail_gpu: Option<GpuTrailResources>,
    trail_sim_id: u64,
    trail_sim_gen: u64,
    last_trail_step: Option<u64>,
    last_trail_uniforms: Option<TrailUniformsGpu>,
    trail_active_instances: u32,
    trail_vertex_count: u32,
    #[cfg(test)]
    trail_update_dispatch_count: u64,
    #[cfg(test)]
    last_line_vbuf_upload_bytes: usize,
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let width = 1280;
        let height = 720;

        let targets = Self::create_offscreen_targets(device, width, height);
        let buffers = Self::create_uniform_buffers(device, target_format);
        let (bgl_sphere, sphere_pipeline) = Self::create_sphere_pipeline(device);
        let (bgl_bonds, bond_pipeline) = Self::create_bond_pipeline(device);
        let (lines_pipeline, bg_lines) = Self::create_lines_pipeline(device, &buffers.camera_buf);
        let (bgl_trail_update, trail_update_pipeline) = Self::create_trail_update_pipeline(device);
        let (bgl_trail_render, trail_render_pipeline) = Self::create_trail_render_pipeline(device);
        let (background_pipeline, bg_background) =
            Self::create_background_pipeline(device, &buffers.background_buf);
        let (bgl_blit, blit_pipeline, bg_blit) =
            Self::create_blit_pipeline(device, target_format, &targets, &buffers.blit_params_buf);

        Self {
            target_format,
            width,
            height,
            color_tex: targets.color_tex,
            color_view: targets.color_view,
            depth_tex: targets.depth_tex,
            depth_view: targets.depth_view,
            sampler: targets.sampler,
            camera_buf: buffers.camera_buf,
            blit_params_buf: buffers.blit_params_buf,
            background_buf: buffers.background_buf,
            trail_uniform_buf: buffers.trail_uniform_buf,
            line_vbuf: buffers.line_vbuf,
            line_vbuf_cap: INITIAL_LINE_VERTEX_CAP,
            line_vertex_count: 0,
            bgl_sphere,
            bgl_bonds,
            bgl_blit,
            bgl_trail_update,
            bgl_trail_render,
            sphere_pipeline,
            bond_pipeline,
            lines_pipeline,
            trail_update_pipeline,
            trail_render_pipeline,
            blit_pipeline,
            background_pipeline,
            bg_sphere: None,
            bg_bonds: None,
            bg_lines,
            bg_blit,
            bg_background,
            bound_sim_id: 0,
            bound_sim_gen: 0,
            trail_gpu: None,
            trail_sim_id: 0,
            trail_sim_gen: 0,
            last_trail_step: None,
            last_trail_uniforms: None,
            trail_active_instances: 0,
            trail_vertex_count: 0,
            #[cfg(test)]
            trail_update_dispatch_count: 0,
            #[cfg(test)]
            last_line_vbuf_upload_bytes: 0,
        }
    }

    fn create_offscreen_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> OffscreenTargets {
        let (color_tex, color_view) = create_color_target(device, width, height);
        let (depth_tex, depth_view) = create_depth_target(device, width, height);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("offscreen_blit_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        OffscreenTargets {
            color_tex,
            color_view,
            depth_tex,
            depth_view,
            sampler,
        }
    }

    fn create_uniform_buffers(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) -> RendererBuffers {
        let camera_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("render_camera_uniforms"),
            contents: bytemuck::bytes_of(&CameraUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let blit_flags: [f32; 4] = [
            if target_format.is_srgb() { 1.0 } else { 0.0 },
            0.0,
            0.0,
            0.0,
        ];
        let blit_params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("blit_params"),
            contents: bytemuck::cast_slice(&blit_flags),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let background_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("background_uniforms"),
            contents: bytemuck::bytes_of(&BackgroundUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let trail_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("trail_uniforms"),
            contents: bytemuck::bytes_of(&TrailUniformsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let line_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lines_vertex_buffer"),
            size: (INITIAL_LINE_VERTEX_CAP * std::mem::size_of::<LineVertexGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        RendererBuffers {
            camera_buf,
            blit_params_buf,
            background_buf,
            trail_uniform_buf,
            line_vbuf,
        }
    }

    fn offscreen_color_target() -> [Option<wgpu::ColorTargetState>; 1] {
        [Some(wgpu::ColorTargetState {
            format: OFFSCREEN_COLOR_FORMAT,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })]
    }

    fn offscreen_depth_write_state() -> wgpu::DepthStencilState {
        wgpu::DepthStencilState {
            format: OFFSCREEN_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }
    }

    fn create_sphere_pipeline(
        device: &wgpu::Device,
    ) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_impostor_sphere"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("impostor_sphere_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::IMPOSTOR_SPHERE.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_sphere"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let targets = Self::offscreen_color_target();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sphere_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(Self::offscreen_depth_write_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        (bgl, pipeline)
    }

    fn create_bond_pipeline(
        device: &wgpu::Device,
    ) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_render_bonds"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                uniform_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT),
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("bonds_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::BONDS.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_bonds"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let targets = Self::offscreen_color_target();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bond_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(Self::offscreen_depth_write_state()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        (bgl, pipeline)
    }

    fn create_lines_pipeline(
        device: &wgpu::Device,
        camera_buf: &wgpu::Buffer,
    ) -> (wgpu::RenderPipeline, wgpu::BindGroup) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_render_lines"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lines_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::LINES.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_lines"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let line_attrs = wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4];
        let targets = Self::offscreen_color_target();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("lines_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<LineVertexGpu>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &line_attrs,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OFFSCREEN_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_lines"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });
        (pipeline, bg)
    }

    fn create_trail_update_pipeline(
        device: &wgpu::Device,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_trail_update"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                storage_ro_entry(1, wgpu::ShaderStages::COMPUTE),
                storage_rw_entry(2, wgpu::ShaderStages::COMPUTE),
                storage_rw_entry(3, wgpu::ShaderStages::COMPUTE),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trail_update_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::TRAIL_UPDATE.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_trail_update"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trail_update_pipeline"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        (bgl, pipeline)
    }

    fn create_trail_render_pipeline(
        device: &wgpu::Device,
    ) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_render_trails"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX),
                uniform_entry(1, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(2, wgpu::ShaderStages::VERTEX),
                storage_ro_entry(3, wgpu::ShaderStages::VERTEX),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trails_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::TRAILS.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_trails"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let targets = Self::offscreen_color_target();
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("trail_render_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OFFSCREEN_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        });
        (bgl, pipeline)
    }

    fn create_background_pipeline(
        device: &wgpu::Device,
        background_buf: &wgpu::Buffer,
    ) -> (wgpu::RenderPipeline, wgpu::BindGroup) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_background"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::FRAGMENT)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("background_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::BACKGROUND.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_background"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("background_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: OFFSCREEN_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OFFSCREEN_COLOR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_background"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: background_buf.as_entire_binding(),
            }],
        });
        (pipeline, bg)
    }

    fn create_blit_pipeline(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        targets: &OffscreenTargets,
        blit_params_buf: &wgpu::Buffer,
    ) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline, wgpu::BindGroup) {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::BLIT.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_blit"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let blit_target = [Some(wgpu::ColorTargetState {
            format: target_format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &blit_target,
            }),
            multiview_mask: None,
            cache: None,
        });
        let bg = create_blit_bg(
            device,
            &bgl,
            &targets.color_view,
            &targets.sampler,
            blit_params_buf,
        );
        (bgl, pipeline, bg)
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    pub fn offscreen_size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// The offscreen scene colour texture (`Rgba8Unorm`, sRGB-encoded values, `COPY_SRC`), as
    /// the last [`Self::render_to_offscreen`] left it: the backdrop of the liquid glass.
    pub fn color_texture(&self) -> &wgpu::Texture {
        &self.color_tex
    }

    fn ensure_offscreen_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        // Interactive targets follow the window but never exceed the device's texture limit.
        let (w, h) = crate::limits::GpuLimitsValidator::from_device(device)
            .clamp_offscreen_dimensions(width, height);
        if self.width == w && self.height == h {
            return;
        }
        self.width = w;
        self.height = h;
        let (ct, cv) = create_color_target(device, w, h);
        let (dt, dv) = create_depth_target(device, w, h);
        self.color_tex = ct;
        self.color_view = cv;
        self.depth_tex = dt;
        self.depth_view = dv;
        self.bg_blit = create_blit_bg(
            device,
            &self.bgl_blit,
            &self.color_view,
            &self.sampler,
            &self.blit_params_buf,
        );
    }

    fn ensure_sim_bind_groups(&mut self, device: &wgpu::Device, sim: &GpuSimulation) {
        if self.bound_sim_id == sim.id()
            && self.bound_sim_gen == sim.buffer_generation()
            && self.bg_sphere.is_some()
        {
            return;
        }
        self.bg_sphere = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_render_sphere"),
            layout: &self.bgl_sphere,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sim.buffers.visual_uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sim.buffers.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: sim.buffers.particle_colors.as_entire_binding(),
                },
            ],
        }));
        self.bg_bonds = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_render_bonds"),
            layout: &self.bgl_bonds,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sim.buffers.visual_uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sim.buffers.bond_instances.as_entire_binding(),
                },
            ],
        }));
        self.bound_sim_id = sim.id();
        self.bound_sim_gen = sim.buffer_generation();
    }

    fn rebuild_overlay_lines(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim: &GpuSimulation,
        camera: &Camera3D,
        visual: &VisualOptions,
    ) {
        let mut verts: Vec<LineVertexGpu> = Vec::with_capacity(256);
        let cfg = sim.config();
        let is_3d = cfg.simulation.three_dimensions;
        let box_arr = cfg.simulation.size.as_array(is_3d);

        if visual.show_box {
            push_box_wireframe(&mut verts, box_arr, is_3d);
        }
        if visual.show_grid {
            let (cell_size, cells) = cfg.effective_grid();
            push_grid_lines(&mut verts, box_arr, cell_size, cells, is_3d);
        }
        if let Some(bp) = visual.brush_preview {
            if bp.active && bp.radius > 0.0 {
                push_brush_ring(&mut verts, bp.position, bp.radius, bp.mode, camera, is_3d);
            }
        }

        self.line_vertex_count = verts.len() as u32;
        #[cfg(test)]
        {
            self.last_line_vbuf_upload_bytes = 0;
        }
        if !verts.is_empty() {
            if verts.len() > self.line_vbuf_cap {
                self.line_vbuf_cap = verts.len().next_power_of_two();
                self.line_vbuf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("lines_vertex_buffer"),
                    size: (self.line_vbuf_cap * std::mem::size_of::<LineVertexGpu>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
            let bytes = bytemuck::cast_slice(&verts);
            queue.write_buffer(&self.line_vbuf, 0, bytes);
            #[cfg(test)]
            {
                self.last_line_vbuf_upload_bytes = bytes.len();
            }
        }
    }

    fn create_trail_update_bind_group(
        &self,
        device: &wgpu::Device,
        sim: &GpuSimulation,
        meta_buf: &wgpu::Buffer,
        positions_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_trail_update"),
            layout: &self.bgl_trail_update,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.trail_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sim.buffers.particles_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: positions_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn create_trail_render_bind_group(
        &self,
        device: &wgpu::Device,
        meta_buf: &wgpu::Buffer,
        positions_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_trail_render"),
            layout: &self.bgl_trail_render,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.trail_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: positions_buf.as_entire_binding(),
                },
            ],
        })
    }

    fn allocate_trail_resources(
        &self,
        device: &wgpu::Device,
        sim: &GpuSimulation,
        capacity: u32,
    ) -> GpuTrailResources {
        let meta_size = (capacity as u64) * (std::mem::size_of::<TrailMetaGpu>() as u64);
        let pos_size = (capacity as u64)
            * (TRAIL_RING_SLOTS as u64)
            * (std::mem::size_of::<[f32; 4]>() as u64);
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail_meta_buffer"),
            size: meta_size,
            usage,
            mapped_at_creation: false,
        });
        let positions_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("trail_positions_ring_buffer"),
            size: pos_size,
            usage,
            mapped_at_creation: false,
        });
        let bg_update = self.create_trail_update_bind_group(device, sim, &meta_buf, &positions_buf);
        let bg_render = self.create_trail_render_bind_group(device, &meta_buf, &positions_buf);
        GpuTrailResources {
            capacity,
            meta_buf,
            positions_buf,
            bg_update,
            bg_render,
            bound_sim_id: sim.id(),
            bound_sim_gen: sim.buffer_generation(),
        }
    }

    fn prepare_gpu_trails(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        sim: &GpuSimulation,
        visual: &VisualOptions,
    ) {
        let n_particles = sim.particle_count();
        if !visual.show_trails || n_particles == 0 || n_particles > MAX_TRAIL_PARTICLES {
            self.trail_gpu = None;
            self.trail_sim_id = 0;
            self.trail_sim_gen = 0;
            self.last_trail_step = None;
            self.last_trail_uniforms = None;
            self.trail_active_instances = 0;
            self.trail_vertex_count = 0;
            return;
        }

        let sim_id = sim.id();
        let sim_gen = sim.buffer_generation();
        let step = sim.step_count();
        let needed_instances = n_particles
            .max(sim.next_orig_id())
            .clamp(1, MAX_TRAIL_PARTICLES);

        let needs_reset = self.trail_sim_id != sim_id
            || self.trail_sim_gen != sim_gen
            || self.last_trail_step.is_some_and(|prev| step < prev);

        let current_cap = self.trail_gpu.as_ref().map_or(0, |r| r.capacity);
        if current_cap == 0 {
            let cap = needed_instances
                .next_power_of_two()
                .min(MAX_TRAIL_PARTICLES);
            self.trail_gpu = Some(self.allocate_trail_resources(device, sim, cap));
            self.trail_sim_id = sim_id;
            self.trail_sim_gen = sim_gen;
            self.last_trail_step = None;
        } else if current_cap < needed_instances {
            let new_cap = needed_instances
                .next_power_of_two()
                .min(MAX_TRAIL_PARTICLES);
            let new_res = self.allocate_trail_resources(device, sim, new_cap);
            if !needs_reset {
                if let Some(old_res) = &self.trail_gpu {
                    let old_meta_bytes =
                        (old_res.capacity as u64) * (std::mem::size_of::<TrailMetaGpu>() as u64);
                    let old_pos_bytes = (old_res.capacity as u64)
                        * (TRAIL_RING_SLOTS as u64)
                        * (std::mem::size_of::<[f32; 4]>() as u64);
                    encoder.copy_buffer_to_buffer(
                        &old_res.meta_buf,
                        0,
                        &new_res.meta_buf,
                        0,
                        old_meta_bytes,
                    );
                    encoder.copy_buffer_to_buffer(
                        &old_res.positions_buf,
                        0,
                        &new_res.positions_buf,
                        0,
                        old_pos_bytes,
                    );
                }
            } else {
                self.trail_sim_id = sim_id;
                self.trail_sim_gen = sim_gen;
                self.last_trail_step = None;
            }
            self.trail_gpu = Some(new_res);
        } else {
            if needs_reset {
                if let Some(res) = &self.trail_gpu {
                    encoder.clear_buffer(&res.meta_buf, 0, None);
                }
                self.trail_sim_id = sim_id;
                self.trail_sim_gen = sim_gen;
                self.last_trail_step = None;
            }
            let need_rebind = self
                .trail_gpu
                .as_ref()
                .is_some_and(|r| r.bound_sim_id != sim_id || r.bound_sim_gen != sim_gen);
            if need_rebind {
                let bg = {
                    let res = self.trail_gpu.as_ref().expect("trail_gpu present");
                    self.create_trail_update_bind_group(
                        device,
                        sim,
                        &res.meta_buf,
                        &res.positions_buf,
                    )
                };
                if let Some(res) = &mut self.trail_gpu {
                    res.bg_update = bg;
                    res.bound_sim_id = sim_id;
                    res.bound_sim_gen = sim_gen;
                }
            }
        }

        let capacity = self
            .trail_gpu
            .as_ref()
            .expect("trail_gpu allocated")
            .capacity;
        let trail_len = visual.trail_length.clamp(2, TRAIL_RING_SLOTS);
        let cfg = sim.config();
        let is_3d = cfg.simulation.three_dimensions;
        let box_arr = cfg.simulation.size.as_array(is_3d);
        let (use_jump_thresh, jump_thresh2) = if cfg.simulation.boundary == BoundaryMode::Periodic {
            let min_dim = if is_3d {
                box_arr[0].min(box_arr[1]).min(box_arr[2])
            } else {
                box_arr[0].min(box_arr[1])
            };
            (1u32, (min_dim * 0.4).powi(2))
        } else {
            (0u32, 0.0)
        };

        let trail_u = TrailUniformsGpu {
            counts: [n_particles, capacity, trail_len, use_jump_thresh],
            params: [jump_thresh2, 0.0, 0.0, 0.0],
        };
        if self.last_trail_uniforms != Some(trail_u) {
            queue.write_buffer(&self.trail_uniform_buf, 0, bytemuck::bytes_of(&trail_u));
            self.last_trail_uniforms = Some(trail_u);
        }

        self.trail_active_instances = needed_instances.min(capacity);
        self.trail_vertex_count = (trail_len - 1) * 2;

        // Dispatch trail update compute pass only on initial capture or when step_count advances.
        if self.last_trail_step != Some(step) {
            if let Some(res) = &self.trail_gpu {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("trail_update_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.trail_update_pipeline);
                cpass.set_bind_group(0, &res.bg_update, &[]);
                cpass.dispatch_workgroups(n_particles.div_ceil(64), 1, 1);
            }
            self.last_trail_step = Some(step);
            #[cfg(test)]
            {
                self.trail_update_dispatch_count += 1;
            }
        }
    }

    /// Renders particles, dynamic bonds, and overlays into the owned offscreen texture + depth buffer.
    pub fn render_to_offscreen(&mut self, ctx: OffscreenRenderContext<'_>) {
        let OffscreenRenderContext {
            device,
            queue,
            encoder,
            sim,
            camera,
            visual,
            width,
            height,
        } = ctx;
        self.ensure_offscreen_size(device, width, height);
        self.ensure_sim_bind_groups(device, sim);

        let cam_u = camera.to_uniforms(self.width, self.height, visual.sphere_scale.max(0.05));
        queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&cam_u));

        let bg_u = background_uniforms(visual, self.width, self.height);
        queue.write_buffer(&self.background_buf, 0, bytemuck::bytes_of(&bg_u));

        sim.encode_color_and_bonds(encoder, visual, camera.distance);
        self.prepare_gpu_trails(device, queue, encoder, sim, visual);
        self.rebuild_overlay_lines(device, queue, sim, camera, visual);

        let bg = visual.background_color;
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("offscreen_scene_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: bg[0] as f64,
                        g: bg[1] as f64,
                        b: bg[2] as f64,
                        a: bg[3] as f64,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_pipeline(&self.background_pipeline);
        rpass.set_bind_group(0, &self.bg_background, &[]);
        rpass.draw(0..3, 0..1);

        let n_particles = sim.particle_count();
        if n_particles > 0 {
            if let Some(bg_sp) = &self.bg_sphere {
                rpass.set_pipeline(&self.sphere_pipeline);
                rpass.set_bind_group(0, bg_sp, &[]);
                rpass.draw(0..6, 0..n_particles);
            }
            if visual.show_bonds && !sim.config().bond_rules.is_empty() {
                if let Some(bg_bd) = &self.bg_bonds {
                    rpass.set_pipeline(&self.bond_pipeline);
                    rpass.set_bind_group(0, bg_bd, &[]);
                    rpass.draw_indirect(&sim.buffers.bond_indirect, 0);
                }
            }
        }

        if self.line_vertex_count > 0 {
            rpass.set_pipeline(&self.lines_pipeline);
            rpass.set_bind_group(0, &self.bg_lines, &[]);
            rpass.set_vertex_buffer(0, self.line_vbuf.slice(..));
            rpass.draw(0..self.line_vertex_count, 0..1);
        }

        if visual.show_trails && self.trail_vertex_count > 0 && self.trail_active_instances > 0 {
            if let Some(trail_gpu) = &self.trail_gpu {
                rpass.set_pipeline(&self.trail_render_pipeline);
                rpass.set_bind_group(0, &trail_gpu.bg_render, &[]);
                rpass.draw(0..self.trail_vertex_count, 0..self.trail_active_instances);
            }
        }
    }

    /// Blits the rendered offscreen scene texture into an active `RenderPass` (e.g. inside `egui_wgpu::CallbackTrait::paint`).
    pub fn blit_to_pass(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.blit_pipeline);
        render_pass.set_bind_group(0, &self.bg_blit, &[]);
        render_pass.draw(0..3, 0..1);
    }

    /// Renders the simulation to the offscreen target and reads back tightly packed RGBA8 pixels.
    pub fn render_to_rgba(
        &mut self,
        sim: &mut GpuSimulation,
        camera: &Camera3D,
        visual: &VisualOptions,
        width: u32,
        height: u32,
    ) -> anyhow::Result<Vec<u8>> {
        validate_png_dimensions(width, height)?;
        let device = sim.device().clone();
        // Oversized exports are refused before any texture or staging buffer is allocated.
        crate::limits::GpuLimitsValidator::from_device(&device)
            .validate_texture_export(width, height)?;
        let queue = sim.queue().clone();

        let mut encoder = device.create_command_encoder(&Default::default());
        self.render_to_offscreen(OffscreenRenderContext {
            device: &device,
            queue: &queue,
            encoder: &mut encoder,
            sim,
            camera,
            visual,
            width,
            height,
        });

        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bpr = unpadded_bpr.div_ceil(align) * align;
        let readback_size = (padded_bpr as u64) * (height as u64);

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_readback_buffer"),
            size: readback_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        map_buffer_read_sync(&device, &staging, "png_readback", |mapped| {
            let mut pixels = Vec::with_capacity((width * height * 4) as usize);
            for row in 0..height as usize {
                let start = row * (padded_bpr as usize);
                pixels.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
            }
            Ok(pixels)
        })
    }

    /// Renders the simulation to the offscreen target and saves a PNG image to `path`.
    pub fn render_to_png(
        &mut self,
        sim: &mut GpuSimulation,
        camera: &Camera3D,
        visual: &VisualOptions,
        width: u32,
        height: u32,
        path: &Path,
    ) -> anyhow::Result<()> {
        let pixels = self.render_to_rgba(sim, camera, visual, width, height)?;
        save_rgba_png(path, width, height, pixels)
    }
}

fn validate_png_dimensions(width: u32, height: u32) -> anyhow::Result<()> {
    if width == 0 || height == 0 {
        anyhow::bail!("Cannot render PNG with zero dimensions ({width}x{height})");
    }
    Ok(())
}

fn save_rgba_png(path: &Path, width: u32, height: u32, pixels: Vec<u8>) -> anyhow::Result<()> {
    validate_png_dimensions(width, height)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let img = image::RgbaImage::from_raw(width, height, pixels)
        .context("Failed to construct RgbaImage from GPU readback")?;
    img.save(path)
        .with_context(|| format!("Failed to save PNG to {}", path.display()))?;
    Ok(())
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_ro_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_rw_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_color_target(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen_color_tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn create_depth_target(
    device: &wgpu::Device,
    w: u32,
    h: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen_depth_tex"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn create_blit_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg_blit"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params.as_entire_binding(),
            },
        ],
    })
}

fn push_line(verts: &mut Vec<LineVertexGpu>, a: [f32; 3], b: [f32; 3], color: [f32; 4]) {
    verts.push(LineVertexGpu {
        pos: [a[0], a[1], a[2], 1.0],
        color,
    });
    verts.push(LineVertexGpu {
        pos: [b[0], b[1], b[2], 1.0],
        color,
    });
}

fn push_box_wireframe(verts: &mut Vec<LineVertexGpu>, box_arr: [f32; 3], is_3d: bool) {
    let c = [0.35, 0.48, 0.66, 0.72];
    let w = box_arr[0];
    let h = box_arr[1];
    let d = if is_3d { box_arr[2] } else { 0.0 };

    if !is_3d {
        push_line(verts, [0.0, 0.0, 0.0], [w, 0.0, 0.0], c);
        push_line(verts, [w, 0.0, 0.0], [w, h, 0.0], c);
        push_line(verts, [w, h, 0.0], [0.0, h, 0.0], c);
        push_line(verts, [0.0, h, 0.0], [0.0, 0.0, 0.0], c);
    } else {
        let pts = [
            [0.0, 0.0, 0.0],
            [w, 0.0, 0.0],
            [w, h, 0.0],
            [0.0, h, 0.0],
            [0.0, 0.0, d],
            [w, 0.0, d],
            [w, h, d],
            [0.0, h, d],
        ];
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (i, j) in edges {
            push_line(verts, pts[i], pts[j], c);
        }
        let ax_len = w.min(h).min(d) * 0.14;
        push_line(
            verts,
            [0.0, 0.0, 0.0],
            [ax_len, 0.0, 0.0],
            [0.95, 0.35, 0.35, 0.9],
        );
        push_line(
            verts,
            [0.0, 0.0, 0.0],
            [0.0, ax_len, 0.0],
            [0.35, 0.90, 0.45, 0.9],
        );
        push_line(
            verts,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, ax_len],
            [0.35, 0.65, 0.98, 0.9],
        );
    }
}

fn push_grid_lines(
    verts: &mut Vec<LineVertexGpu>,
    box_arr: [f32; 3],
    cell_size: [f32; 3],
    cells: [u32; 3],
    is_3d: bool,
) {
    let c = [0.24, 0.32, 0.44, 0.28];
    let w = box_arr[0];
    let h = box_arr[1];
    let step_x = (cells[0].div_ceil(40)).max(1);
    let step_y = (cells[1].div_ceil(40)).max(1);

    for ix in (step_x..cells[0]).step_by(step_x as usize) {
        let x = (ix as f32 * cell_size[0]).min(w);
        push_line(verts, [x, 0.0, 0.0], [x, h, 0.0], c);
    }
    for iy in (step_y..cells[1]).step_by(step_y as usize) {
        let y = (iy as f32 * cell_size[1]).min(h);
        push_line(verts, [0.0, y, 0.0], [w, y, 0.0], c);
    }
    if is_3d {
        let d = box_arr[2];
        let step_z = (cells[2].div_ceil(24)).max(1);
        for iz in (step_z..cells[2]).step_by(step_z as usize) {
            let z = (iz as f32 * cell_size[2]).min(d);
            push_line(verts, [0.0, 0.0, z], [w, 0.0, z], c);
            push_line(verts, [0.0, 0.0, z], [0.0, h, z], c);
        }
    }
}

fn push_brush_ring(
    verts: &mut Vec<LineVertexGpu>,
    center: [f32; 3],
    radius: f32,
    mode: BrushMode,
    camera: &Camera3D,
    is_3d: bool,
) {
    let col = match mode {
        BrushMode::Attract => [0.22, 0.90, 0.72, 0.90],
        BrushMode::Repel => [0.98, 0.38, 0.38, 0.90],
        BrushMode::Vortex => [0.75, 0.45, 0.98, 0.90],
        BrushMode::Heat => [0.98, 0.68, 0.20, 0.90],
        BrushMode::Freeze => [0.35, 0.82, 1.00, 0.90],
        BrushMode::Off => [0.70, 0.75, 0.85, 0.55],
    };
    let (ax_u, ax_v) = if is_3d {
        let (_, r, u, _) = camera.basis();
        (r, u)
    } else {
        (Vec3::X, Vec3::Y)
    };
    let c = Vec3::from_array(center);
    let segs = 48;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let p0 = c + (ax_u * a0.cos() + ax_v * a0.sin()) * radius;
        let p1 = c + (ax_u * a1.cos() + ax_v * a1.sin()) * radius;
        push_line(verts, p0.to_array(), p1.to_array(), col);
    }
}

/// Uniforms of the backdrop pass for `visual.background`.
fn background_uniforms(visual: &VisualOptions, width: u32, height: u32) -> BackgroundUniformsGpu {
    let bottom = visual.background_color;
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let flat = [bottom[0], bottom[1], bottom[2], 1.0];
    match visual.background {
        SceneBackground::Solid => BackgroundUniformsGpu {
            top: [bottom[0], bottom[1], bottom[2], 0.0],
            mid: flat,
            bottom: flat,
            params: [aspect, 0.5, 0.3, 0.5],
            ..Default::default()
        },
        SceneBackground::Gradient { top, glow } => BackgroundUniformsGpu {
            top: [top[0], top[1], top[2], 1.0],
            mid: flat,
            bottom: flat,
            glow,
            params: [aspect, 0.5, 0.32, 0.55],
            ..Default::default()
        },
        SceneBackground::Styled(style) => {
            let [t, m, b] = style.stops;
            BackgroundUniformsGpu {
                top: [t[0], t[1], t[2], 2.0],
                mid: [m[0], m[1], m[2], 0.0],
                bottom: [b[0], b[1], b[2], 1.0],
                glow: style.glow,
                params: [aspect, style.glow_center[0], style.glow_center[1], 0.55],
                pattern: [
                    style.pattern as u32 as f32,
                    style.pattern_color[3].clamp(0.0, 1.0),
                    style.pattern_scale.clamp(0.25, 8.0),
                    (style.seed % 4096) as f32,
                ],
                pattern_color: [
                    style.pattern_color[0],
                    style.pattern_color[1],
                    style.pattern_color[2],
                    0.0,
                ],
            }
        }
    }
}

#[cfg(test)]
mod backdrop_tests {
    use super::*;
    use crate::types::{BackdropPattern, BackdropStyle};

    #[test]
    fn backdrop_uniform_is_seven_vec4s() {
        assert_eq!(std::mem::size_of::<BackgroundUniformsGpu>(), 7 * 16);
    }

    #[test]
    fn styled_backdrop_carries_its_pattern_and_three_stops() {
        let style = BackdropStyle {
            pattern: BackdropPattern::StarrySky,
            pattern_color: [0.9, 0.9, 1.0, 0.8],
            ..Default::default()
        };
        let visual = VisualOptions {
            background: SceneBackground::Styled(style),
            ..Default::default()
        };
        let u = background_uniforms(&visual, 1600, 900);
        assert_eq!(u.top[3], 2.0, "three-stop mode");
        assert_eq!(u.pattern[0], BackdropPattern::StarrySky as u32 as f32);
        assert!((u.pattern[1] - 0.8).abs() < 1e-6);
        assert!((u.params[0] - 1600.0 / 900.0).abs() < 1e-5);
        let solid = background_uniforms(&VisualOptions::default(), 10, 10);
        assert_eq!(solid.top[3], 0.0);
        assert_eq!(solid.pattern[0], 0.0);
    }

    #[test]
    fn validate_png_dimensions_rejects_zero_width_or_height() {
        assert!(validate_png_dimensions(0, 100).is_err());
        assert!(validate_png_dimensions(100, 0).is_err());
        assert!(validate_png_dimensions(0, 0).is_err());
        assert!(validate_png_dimensions(1, 1).is_ok());
        assert!(validate_png_dimensions(1920, 1080).is_ok());
    }

    fn make_trail_test_config(count: u32, init_temp: Option<f32>) -> hive_core::ValidatedConfig {
        let temp_line = match init_temp {
            Some(t) => format!("  initTemperature: {t}\n"),
            None => String::new(),
        };
        let yaml = format!(
            r#"
simulation:
  count: {count}
  minGridSize: 10.0
  dT: 0.1
{temp_line}  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 40, height: 40, depth: 40 }}
particles:
  A: {{ color: "ff3333", radius: 0.25, distribution: 1 }}
"#
        );
        hive_core::ValidatedConfig::try_from(
            hive_core::parse_yaml_config(&yaml).expect("valid trail test yaml"),
        )
        .expect("validated trail test config")
    }

    #[test]
    fn gpu_trails_draw_suppress_periodic_wrap_and_clear_on_reset() {
        // 1. Stepping a moving particle with show_trails = true draws non-background trail pixels.
        let empty_cfg = make_trail_test_config(0, None);
        let Ok(mut sim) = GpuSimulation::new_headless(&empty_cfg, 42) else {
            eprintln!("Skipping GPU trail test: no wgpu adapter available");
            return;
        };
        let device = sim.device().clone();
        let mut renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
        let mut ref_renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
        let camera = Camera3D::for_box([40.0, 40.0, 0.0], false);

        let visual_trails = VisualOptions {
            show_trails: true,
            trail_length: 32,
            show_box: false,
            show_grid: false,
            background: SceneBackground::Solid,
            background_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        let visual_no_trails = VisualOptions {
            show_trails: false,
            ..visual_trails
        };

        sim.spawn_particle(0, [5.0, 20.0, 0.0], [20.0, 0.0, 0.0]);
        let _ = renderer
            .render_to_rgba(&mut sim, &camera, &visual_trails, 256, 256)
            .expect("initial trail frame");
        let mut with_trails = Vec::new();
        for _ in 0..10 {
            sim.step(1);
            with_trails = renderer
                .render_to_rgba(&mut sim, &camera, &visual_trails, 256, 256)
                .expect("stepped trail frame");
        }
        let without_trails = ref_renderer
            .render_to_rgba(&mut sim, &camera, &visual_no_trails, 256, 256)
            .expect("reference no-trail frame");

        let trail_diff_pixels = with_trails
            .as_chunks::<4>()
            .0
            .iter()
            .zip(without_trails.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            trail_diff_pixels > 20,
            "expected > 20 non-background trail pixels, got {trail_diff_pixels}"
        );

        // 2. Resetting the simulation clears old trails immediately.
        let one_cfg = make_trail_test_config(1, None);
        sim.reload_config(&one_cfg, 7).expect("reload_config");
        let after_reset = renderer
            .render_to_rgba(&mut sim, &camera, &visual_trails, 256, 256)
            .expect("post-reset trail frame");
        let ref_after_reset = ref_renderer
            .render_to_rgba(&mut sim, &camera, &visual_no_trails, 256, 256)
            .expect("post-reset reference frame");
        assert_eq!(
            after_reset, ref_after_reset,
            "old trails must clear immediately on simulation reset"
        );

        // 3. Periodic boundary wrap jumps are suppressed (no line across the middle of the box).
        let mut wrap_sim = GpuSimulation::new_headless(&empty_cfg, 99).expect("GPU headless init");
        let wrap_device = wrap_sim.device().clone();
        let mut wrap_renderer = SceneRenderer::new(&wrap_device, OFFSCREEN_COLOR_FORMAT);
        wrap_sim.spawn_particle(0, [39.0, 20.0, 0.0], [20.0, 0.0, 0.0]);
        let _ = wrap_renderer
            .render_to_rgba(&mut wrap_sim, &camera, &visual_trails, 256, 256)
            .expect("pre-wrap frame");
        wrap_sim.step(1); // wraps from x=39.0 to x=1.0 (dx=-38.0, jump > 0.4 * 40 = 16.0)
        let wrapped_frame = wrap_renderer
            .render_to_rgba(&mut wrap_sim, &camera, &visual_trails, 256, 256)
            .expect("post-wrap frame");

        // Inspect central band x in [96..160]: a wrap-across line would cut straight through it.
        let mut center_non_bg = 0usize;
        for y in 0..256usize {
            for x in 96..160usize {
                let off = (y * 256 + x) * 4;
                if wrapped_frame[off] != 0
                    || wrapped_frame[off + 1] != 0
                    || wrapped_frame[off + 2] != 0
                {
                    center_non_bg += 1;
                }
            }
        }
        assert_eq!(
            center_non_bg, 0,
            "periodic wrap segment must be suppressed, found {center_non_bg} non-background pixels in center band"
        );
    }

    #[test]
    fn gpu_trails_paused_frames_skip_dispatch_and_upload_zero_line_bytes() {
        let cfg = make_trail_test_config(32, Some(4.0));
        let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 42) else {
            eprintln!("Skipping GPU trail regression test: no wgpu adapter available");
            return;
        };
        let device = sim.device().clone();
        let queue = sim.queue().clone();
        let mut renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
        let camera = Camera3D::for_box([40.0, 40.0, 0.0], false);

        let visual_trails_only = VisualOptions {
            show_trails: true,
            trail_length: 32,
            show_box: false,
            show_grid: false,
            ..Default::default()
        };

        // Step 3 times: each stepped frame dispatches trail_update once and uploads 0 bytes to line_vbuf.
        for expected_dispatches in 1..=3u64 {
            sim.step(1);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render_to_offscreen(OffscreenRenderContext {
                device: &device,
                queue: &queue,
                encoder: &mut encoder,
                sim: &mut sim,
                camera: &camera,
                visual: &visual_trails_only,
                width: 128,
                height: 128,
            });
            queue.submit(Some(encoder.finish()));
            assert_eq!(renderer.trail_update_dispatch_count, expected_dispatches);
            assert_eq!(renderer.last_line_vbuf_upload_bytes, 0);
        }

        // Render 5 paused frames: zero additional compute dispatches and zero line_vbuf uploads.
        for _ in 0..5 {
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render_to_offscreen(OffscreenRenderContext {
                device: &device,
                queue: &queue,
                encoder: &mut encoder,
                sim: &mut sim,
                camera: &camera,
                visual: &visual_trails_only,
                width: 128,
                height: 128,
            });
            queue.submit(Some(encoder.finish()));
            assert_eq!(
                renderer.trail_update_dispatch_count, 3,
                "paused frames must skip the trail update compute dispatch"
            );
            assert_eq!(
                renderer.last_line_vbuf_upload_bytes, 0,
                "paused frames with trails enabled must upload zero trail bytes to line_vbuf"
            );
        }

        // With show_box enabled, line_vbuf upload size must be identical with and without trails.
        let visual_box_trails = VisualOptions {
            show_box: true,
            ..visual_trails_only
        };
        let visual_box_no_trails = VisualOptions {
            show_trails: false,
            ..visual_box_trails
        };

        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render_to_offscreen(OffscreenRenderContext {
            device: &device,
            queue: &queue,
            encoder: &mut encoder,
            sim: &mut sim,
            camera: &camera,
            visual: &visual_box_trails,
            width: 128,
            height: 128,
        });
        queue.submit(Some(encoder.finish()));
        let bytes_with_trails = renderer.last_line_vbuf_upload_bytes;
        assert_eq!(renderer.trail_update_dispatch_count, 3);
        assert!(renderer.trail_gpu.is_some());

        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.render_to_offscreen(OffscreenRenderContext {
            device: &device,
            queue: &queue,
            encoder: &mut encoder,
            sim: &mut sim,
            camera: &camera,
            visual: &visual_box_no_trails,
            width: 128,
            height: 128,
        });
        queue.submit(Some(encoder.finish()));
        let bytes_without_trails = renderer.last_line_vbuf_upload_bytes;
        assert_eq!(bytes_with_trails, bytes_without_trails);
        assert!(
            renderer.trail_gpu.is_none(),
            "disabling show_trails must release GPU trail ring buffers"
        );
    }
}
