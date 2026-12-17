mod overlays;
mod pipelines;
mod targets;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trail_visibility_tests;
mod trails;

use std::path::Path;

use wgpu::util::DeviceExt;

use crate::camera::Camera3D;
use crate::engine::GpuSimulation;
use crate::types::{BackgroundUniformsGpu, CameraUniformsGpu, VisualOptions};

use overlays::OverlayLineBuffer;
use pipelines::{background_uniforms, RenderPipelineBundle};
use targets::{save_rgba_png, validate_png_dimensions, OffscreenTargets};
use trails::{TrailPrepareContext, TrailRendererState};
pub use trails::{TrailReplaySeed, TrailSeedKey};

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
    pub replay_trail_seed: Option<&'a TrailReplaySeed>,
}

/// Lightweight per-renderer telemetry recorded cleanly for diagnostics and tests.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderFrameStats {
    pub offscreen_render_count: u64,
    pub trail_update_dispatch_count: u64,
    pub trail_seed_upload_count: u64,
    pub last_line_vbuf_upload_bytes: usize,
    pub trails_allocated: bool,
}

/// Offscreen 3D ray-impostor + bond + overlay renderer shared by `egui_wgpu` and headless PNG export.
pub struct SceneRenderer {
    target_format: wgpu::TextureFormat,
    targets: OffscreenTargets,
    pipelines: RenderPipelineBundle,
    camera_buf: wgpu::Buffer,
    blit_params_buf: wgpu::Buffer,
    background_buf: wgpu::Buffer,
    bg_sphere: Option<wgpu::BindGroup>,
    bg_bonds: Option<wgpu::BindGroup>,
    bg_lines: wgpu::BindGroup,
    bg_blit: wgpu::BindGroup,
    bg_background: wgpu::BindGroup,
    bound_sim_id: u64,
    bound_sim_gen: u64,
    trails: TrailRendererState,
    overlays: OverlayLineBuffer,
    frame_stats: RenderFrameStats,
}

impl SceneRenderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let targets = OffscreenTargets::new(device, 1280, 720);
        let (camera_buf, blit_params_buf, background_buf) =
            create_uniform_buffers(device, target_format);
        let (pipelines, static_bgs) = RenderPipelineBundle::new(
            device,
            target_format,
            &targets,
            &camera_buf,
            &background_buf,
            &blit_params_buf,
        );

        Self {
            target_format,
            targets,
            pipelines,
            camera_buf,
            blit_params_buf,
            background_buf,
            bg_sphere: None,
            bg_bonds: None,
            bg_lines: static_bgs.bg_lines,
            bg_blit: static_bgs.bg_blit,
            bg_background: static_bgs.bg_background,
            bound_sim_id: 0,
            bound_sim_gen: 0,
            trails: TrailRendererState::new(device),
            overlays: OverlayLineBuffer::new(device),
            frame_stats: RenderFrameStats::default(),
        }
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    pub fn offscreen_size(&self) -> [u32; 2] {
        self.targets.size()
    }

    /// The offscreen scene colour texture (`Rgba8Unorm`, sRGB-encoded values, `COPY_SRC`), as
    /// the last [`Self::render_to_offscreen`] left it: the backdrop of the liquid glass.
    pub fn color_texture(&self) -> &wgpu::Texture {
        self.targets.color_tex()
    }

    /// Returns lightweight telemetry recorded by this renderer.
    pub fn frame_stats(&self) -> RenderFrameStats {
        RenderFrameStats {
            trails_allocated: self.trails.is_allocated(),
            ..self.frame_stats
        }
    }

    fn ensure_offscreen_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if self.targets.ensure_size(device, width, height) {
            self.bg_blit =
                self.pipelines
                    .create_blit_bg(device, &self.targets, &self.blit_params_buf);
        }
    }

    fn ensure_sim_bind_groups(&mut self, device: &wgpu::Device, sim: &GpuSimulation) {
        if self.bound_sim_id == sim.id()
            && self.bound_sim_gen == sim.buffer_generation()
            && self.bg_sphere.is_some()
        {
            return;
        }
        self.bg_sphere = Some(
            self.pipelines
                .create_sphere_bg(device, &self.camera_buf, sim),
        );
        self.bg_bonds = Some(
            self.pipelines
                .create_bonds_bg(device, &self.camera_buf, sim),
        );
        self.bound_sim_id = sim.id();
        self.bound_sim_gen = sim.buffer_generation();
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
            replay_trail_seed,
        } = ctx;
        self.ensure_offscreen_size(device, width, height);
        self.ensure_sim_bind_groups(device, sim);

        let w = self.targets.width();
        let h = self.targets.height();
        let cam_u = camera.to_uniforms(w, h, visual.sphere_scale.max(0.05));
        queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&cam_u));

        let bg_u = background_uniforms(visual, w, h);
        queue.write_buffer(&self.background_buf, 0, bytemuck::bytes_of(&bg_u));

        sim.encode_color_and_bonds(encoder, visual, camera.distance);
        let trail_res = self.trails.prepare(TrailPrepareContext {
            device,
            queue,
            encoder,
            sim,
            visual,
            camera_buf: &self.camera_buf,
            pipelines: &self.pipelines,
            replay_trail_seed,
        });
        if trail_res.update_dispatched {
            self.frame_stats.trail_update_dispatch_count += 1;
        }
        if trail_res.seed_uploaded {
            self.frame_stats.trail_seed_upload_count += 1;
        }
        self.frame_stats.last_line_vbuf_upload_bytes =
            self.overlays.rebuild(device, queue, sim, camera, visual);

        self.encode_scene_render_pass(encoder, sim, visual);
        self.frame_stats.offscreen_render_count =
            self.frame_stats.offscreen_render_count.saturating_add(1);
    }

    fn encode_scene_render_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        sim: &GpuSimulation,
        visual: &VisualOptions,
    ) {
        let bg = visual.background_color;
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("offscreen_scene_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: self.targets.color_view(),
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
                view: self.targets.depth_view(),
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

        rpass.set_pipeline(&self.pipelines.background_pipeline);
        rpass.set_bind_group(0, &self.bg_background, &[]);
        rpass.draw(0..3, 0..1);

        let n_particles = sim.particle_count();
        if n_particles > 0 {
            if let Some(bg_sp) = &self.bg_sphere {
                rpass.set_pipeline(&self.pipelines.sphere_pipeline);
                rpass.set_bind_group(0, bg_sp, &[]);
                rpass.draw(0..6, 0..n_particles);
            }
            if visual.show_bonds && !sim.config().bond_rules.is_empty() {
                if let Some(bg_bd) = &self.bg_bonds {
                    rpass.set_pipeline(&self.pipelines.bond_pipeline);
                    rpass.set_bind_group(0, bg_bd, &[]);
                    rpass.draw_indirect(&sim.buffers.bond_indirect, 0);
                }
            }
        }

        self.overlays
            .draw(&mut rpass, &self.pipelines.lines_pipeline, &self.bg_lines);
        self.trails
            .draw(&mut rpass, &self.pipelines, visual.show_trails);
    }

    /// Blits the rendered offscreen scene texture into an active `RenderPass` (e.g. inside `egui_wgpu::CallbackTrait::paint`).
    pub fn blit_to_pass(&self, render_pass: &mut wgpu::RenderPass<'_>) {
        render_pass.set_pipeline(&self.pipelines.blit_pipeline);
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
        self.render_to_rgba_with_trail_seed(sim, camera, visual, width, height, None)
    }

    /// Renders the simulation with an optional replay trail seed and reads back RGBA8 pixels.
    pub fn render_to_rgba_with_trail_seed(
        &mut self,
        sim: &mut GpuSimulation,
        camera: &Camera3D,
        visual: &VisualOptions,
        width: u32,
        height: u32,
        replay_trail_seed: Option<&TrailReplaySeed>,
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
            replay_trail_seed,
        });
        self.targets
            .readback_rgba(&device, &queue, encoder, width, height)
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

fn create_uniform_buffers(
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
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
    (camera_buf, blit_params_buf, background_buf)
}
