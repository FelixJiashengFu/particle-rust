use crate::compute::stages::visualization::TRAIL_UPDATE_STAGE;
use crate::compute::{
    BACKGROUND_RENDER_STAGE, BLIT_RENDER_STAGE, BONDS_RENDER_STAGE, LINES_RENDER_STAGE,
    SPHERE_RENDER_STAGE, TRAILS_RENDER_STAGE,
};
use crate::engine::GpuSimulation;
use crate::types::{BackgroundUniformsGpu, SceneBackground, VisualOptions};

use super::targets::{OffscreenTargets, OFFSCREEN_COLOR_FORMAT, OFFSCREEN_DEPTH_FORMAT};

/// Owned bundle of render/compute pipelines and bind-group layouts for [`super::SceneRenderer`].
pub(super) struct RenderPipelineBundle {
    pub(super) bgl_sphere: wgpu::BindGroupLayout,
    pub(super) bgl_bonds: wgpu::BindGroupLayout,
    pub(super) bgl_blit: wgpu::BindGroupLayout,
    pub(super) bgl_trail_update: wgpu::BindGroupLayout,
    pub(super) bgl_trail_render: wgpu::BindGroupLayout,

    pub(super) sphere_pipeline: wgpu::RenderPipeline,
    pub(super) bond_pipeline: wgpu::RenderPipeline,
    pub(super) lines_pipeline: wgpu::RenderPipeline,
    pub(super) trail_update_pipeline: wgpu::ComputePipeline,
    pub(super) trail_style_pipeline: wgpu::ComputePipeline,
    pub(super) trail_render_pipeline: wgpu::RenderPipeline,
    pub(super) blit_pipeline: wgpu::RenderPipeline,
    pub(super) background_pipeline: wgpu::RenderPipeline,
}

pub(super) struct InitialStaticBindGroups {
    pub(super) bg_lines: wgpu::BindGroup,
    pub(super) bg_blit: wgpu::BindGroup,
    pub(super) bg_background: wgpu::BindGroup,
}

impl RenderPipelineBundle {
    pub(super) fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        targets: &OffscreenTargets,
        camera_buf: &wgpu::Buffer,
        background_buf: &wgpu::Buffer,
        blit_params_buf: &wgpu::Buffer,
    ) -> (Self, InitialStaticBindGroups) {
        let (bgl_sphere, sphere_pipeline) = create_sphere_pipeline(device);
        let (bgl_bonds, bond_pipeline) = create_bond_pipeline(device);
        let (lines_pipeline, bg_lines) = create_lines_pipeline(device, camera_buf);
        let (bgl_trail_update, trail_update_pipeline, trail_style_pipeline) =
            create_trail_update_pipelines(device);
        let (bgl_trail_render, trail_render_pipeline) = create_trail_render_pipeline(device);
        let (background_pipeline, bg_background) =
            create_background_pipeline(device, background_buf);
        let (bgl_blit, blit_pipeline, bg_blit) =
            create_blit_pipeline(device, target_format, targets, blit_params_buf);

        let bundle = Self {
            bgl_sphere,
            bgl_bonds,
            bgl_blit,
            bgl_trail_update,
            bgl_trail_render,
            sphere_pipeline,
            bond_pipeline,
            lines_pipeline,
            trail_update_pipeline,
            trail_style_pipeline,
            trail_render_pipeline,
            blit_pipeline,
            background_pipeline,
        };
        let static_bgs = InitialStaticBindGroups {
            bg_lines,
            bg_blit,
            bg_background,
        };
        (bundle, static_bgs)
    }

    pub(super) fn create_sphere_bg(
        &self,
        device: &wgpu::Device,
        camera_buf: &wgpu::Buffer,
        sim: &GpuSimulation,
    ) -> wgpu::BindGroup {
        SPHERE_RENDER_STAGE.create_bind_group(
            device,
            &self.bgl_sphere,
            &[
                camera_buf.as_entire_binding(),
                sim.buffers.visual_uniforms.as_entire_binding(),
                sim.buffers.particles_a.as_entire_binding(),
                sim.buffers.particle_colors.as_entire_binding(),
            ],
        )
    }

    pub(super) fn create_bonds_bg(
        &self,
        device: &wgpu::Device,
        camera_buf: &wgpu::Buffer,
        sim: &GpuSimulation,
    ) -> wgpu::BindGroup {
        BONDS_RENDER_STAGE.create_bind_group(
            device,
            &self.bgl_bonds,
            &[
                camera_buf.as_entire_binding(),
                sim.buffers.visual_uniforms.as_entire_binding(),
                sim.buffers.bond_instances.as_entire_binding(),
            ],
        )
    }

    pub(super) fn create_blit_bg(
        &self,
        device: &wgpu::Device,
        targets: &OffscreenTargets,
        blit_params_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        create_blit_bg(
            device,
            &self.bgl_blit,
            targets.color_view(),
            targets.sampler(),
            blit_params_buf,
        )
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

fn offscreen_depth_read_state(compare: wgpu::CompareFunction) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: OFFSCREEN_DEPTH_FORMAT,
        depth_write_enabled: Some(false),
        depth_compare: Some(compare),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

fn create_sphere_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let (module, bgl, pl) =
        SPHERE_RENDER_STAGE.create_shader_and_layout(device, crate::shaders::IMPOSTOR_SPHERE);
    let targets = offscreen_color_target();
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sphere_pipeline"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(SPHERE_RENDER_STAGE.vertex_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(offscreen_depth_write_state()),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(SPHERE_RENDER_STAGE.fragment_entry),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });
    (bgl, pipeline)
}

fn create_bond_pipeline(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let (module, bgl, pl) =
        BONDS_RENDER_STAGE.create_shader_and_layout(device, crate::shaders::BONDS);
    let targets = offscreen_color_target();
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bond_pipeline"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(BONDS_RENDER_STAGE.vertex_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(offscreen_depth_write_state()),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(BONDS_RENDER_STAGE.fragment_entry),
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
    let (module, bgl, pl) =
        LINES_RENDER_STAGE.create_shader_and_layout(device, crate::shaders::LINES);
    let vb_spec = &LINES_RENDER_STAGE.vertex_buffers[0];
    let line_attrs = vb_spec.to_wgpu_attributes();
    let targets = offscreen_color_target();
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("lines_pipeline"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(LINES_RENDER_STAGE.vertex_entry),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: vb_spec.array_stride,
                step_mode: vb_spec.step_mode,
                attributes: &line_attrs,
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(offscreen_depth_read_state(wgpu::CompareFunction::LessEqual)),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(LINES_RENDER_STAGE.fragment_entry),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    });
    let bg = LINES_RENDER_STAGE.create_bind_group(device, &bgl, &[camera_buf.as_entire_binding()]);
    (pipeline, bg)
}

fn create_trail_update_pipelines(
    device: &wgpu::Device,
) -> (
    wgpu::BindGroupLayout,
    wgpu::ComputePipeline,
    wgpu::ComputePipeline,
) {
    let (module, bgl, pl) =
        TRAIL_UPDATE_STAGE.create_shader_and_layout(device, crate::shaders::TRAIL_UPDATE);
    let update =
        TRAIL_UPDATE_STAGE.make_pipeline(device, "trail_update_pipeline", &pl, &module, "cs_main");
    let style = TRAIL_UPDATE_STAGE.make_pipeline(
        device,
        "trail_style_pipeline",
        &pl,
        &module,
        "sync_styles",
    );
    (bgl, update, style)
}

fn create_trail_render_pipeline(
    device: &wgpu::Device,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let (module, bgl, pl) =
        TRAILS_RENDER_STAGE.create_shader_and_layout(device, crate::shaders::TRAILS);
    let targets = offscreen_color_target();
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("trail_render_pipeline"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(TRAILS_RENDER_STAGE.vertex_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(offscreen_depth_read_state(wgpu::CompareFunction::LessEqual)),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(TRAILS_RENDER_STAGE.fragment_entry),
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
    let (module, bgl, pl) =
        BACKGROUND_RENDER_STAGE.create_shader_and_layout(device, crate::shaders::BACKGROUND);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("background_pipeline"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(BACKGROUND_RENDER_STAGE.vertex_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(offscreen_depth_read_state(wgpu::CompareFunction::Always)),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(BACKGROUND_RENDER_STAGE.fragment_entry),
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
    let bg = BACKGROUND_RENDER_STAGE.create_bind_group(
        device,
        &bgl,
        &[background_buf.as_entire_binding()],
    );
    (pipeline, bg)
}

fn create_blit_pipeline(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    targets: &OffscreenTargets,
    blit_params_buf: &wgpu::Buffer,
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline, wgpu::BindGroup) {
    let (module, bgl, pl) =
        BLIT_RENDER_STAGE.create_shader_and_layout(device, crate::shaders::BLIT);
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
            entry_point: Some(BLIT_RENDER_STAGE.vertex_entry),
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
            entry_point: Some(BLIT_RENDER_STAGE.fragment_entry),
            compilation_options: Default::default(),
            targets: &blit_target,
        }),
        multiview_mask: None,
        cache: None,
    });
    let bg = create_blit_bg(
        device,
        &bgl,
        targets.color_view(),
        targets.sampler(),
        blit_params_buf,
    );
    (bgl, pipeline, bg)
}

fn create_blit_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    BLIT_RENDER_STAGE.create_bind_group(
        device,
        layout,
        &[
            wgpu::BindingResource::TextureView(view),
            wgpu::BindingResource::Sampler(sampler),
            params.as_entire_binding(),
        ],
    )
}

/// Uniforms of the backdrop pass for `visual.background`.
pub(super) fn background_uniforms(
    visual: &VisualOptions,
    width: u32,
    height: u32,
) -> BackgroundUniformsGpu {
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
