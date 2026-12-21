//! Liquid glass compositor: refracting, frosted glass surfaces drawn over the rendered scene.
//!
//! The shading is a WGSL port of the lens shader of
//! [Liquid Glass UI](https://github.com/bilalgursen/liquid-glass) (MIT, © 2026 Bilal Abdullah
//! Gürşen); see `shaders/glass.wgsl` for what was kept. The compositor keeps a mip chain of the
//! scene so frost of any width costs the same, and draws every glass shape of a frame as one
//! instanced quad, inside whatever render pass the caller hands it (the `egui_wgpu` paint
//! callback in the studio, an offscreen pass in tests).

mod material;
#[cfg(test)]
mod tests;

use wgpu::util::DeviceExt;

pub use material::{
    GlassFrame, GlassGlobalsGpu, GlassMaterial, GlassPress, GlassShape, GlassShapeGpu,
    GLASS_DESIGN_HEIGHT,
};

/// Most glass shapes one frame can draw.
pub use crate::shader_data::MAX_GLASS_SHAPES;

const BACKDROP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MAX_BACKDROP_MIPS: u32 = 8;

struct Backdrop {
    texture: wgpu::Texture,
    size: [u32; 2],
    mip_count: u32,
    mip_views: Vec<wgpu::TextureView>,
    down_bind_groups: Vec<wgpu::BindGroup>,
    glass_bind_group: wgpu::BindGroup,
}

/// Draws liquid glass shapes over a scene texture.
pub struct GlassCompositor {
    target_format: wgpu::TextureFormat,
    sampler: wgpu::Sampler,
    globals_buf: wgpu::Buffer,
    shapes_buf: wgpu::Buffer,
    bgl_glass: wgpu::BindGroupLayout,
    bgl_down: wgpu::BindGroupLayout,
    glass_pipeline: wgpu::RenderPipeline,
    down_pipeline: wgpu::RenderPipeline,
    backdrop: Option<Backdrop>,
    shape_count: u32,
    target_px: [u32; 2],
}

impl GlassCompositor {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("glass_backdrop_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let globals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glass_globals"),
            contents: bytemuck::bytes_of(&GlassGlobalsGpu::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let shapes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glass_shapes"),
            contents: bytemuck::cast_slice(&[GlassShapeGpu::default(); MAX_GLASS_SHAPES]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let (glass_mod, bgl_glass, pl_glass) = crate::compute::GLASS_RENDER_STAGE
            .create_shader_and_layout(device, crate::shaders::GLASS);
        let (down_mod, bgl_down, pl_down) = crate::compute::GLASS_DOWNSAMPLE_RENDER_STAGE
            .create_shader_and_layout(device, crate::shaders::GLASS_DOWNSAMPLE);

        let glass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("glass_pipeline"),
            layout: Some(&pl_glass),
            vertex: wgpu::VertexState {
                module: &glass_mod,
                entry_point: Some(crate::compute::GLASS_RENDER_STAGE.vertex_entry),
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
                module: &glass_mod,
                entry_point: Some(crate::compute::GLASS_RENDER_STAGE.fragment_entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let down_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("glass_downsample_pipeline"),
            layout: Some(&pl_down),
            vertex: wgpu::VertexState {
                module: &down_mod,
                entry_point: Some(crate::compute::GLASS_DOWNSAMPLE_RENDER_STAGE.vertex_entry),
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
                module: &down_mod,
                entry_point: Some(crate::compute::GLASS_DOWNSAMPLE_RENDER_STAGE.fragment_entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: BACKDROP_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            target_format,
            sampler,
            globals_buf,
            shapes_buf,
            bgl_glass,
            bgl_down,
            glass_pipeline,
            down_pipeline,
            backdrop: None,
            shape_count: 0,
            target_px: [1, 1],
        }
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Number of shapes the last [`Self::prepare`] queued.
    pub fn shape_count(&self) -> u32 {
        self.shape_count
    }

    /// Mip levels of the backdrop chain (0 before the first prepare with shapes).
    pub fn backdrop_mip_count(&self) -> u32 {
        self.backdrop.as_ref().map_or(0, |b| b.mip_count)
    }

    fn ensure_backdrop(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        let size = [size[0].max(1), size[1].max(1)];
        if self.backdrop.as_ref().is_some_and(|b| b.size == size) {
            return;
        }
        let max_mips = 32 - size[0].min(size[1]).leading_zeros();
        let mip_count = max_mips.clamp(1, MAX_BACKDROP_MIPS);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("glass_backdrop"),
            size: wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BACKDROP_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mip_views: Vec<wgpu::TextureView> = (0..mip_count)
            .map(|level| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("glass_backdrop_mip"),
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        // Level i is drawn from level i - 1.
        let down_bind_groups = (1..mip_count as usize)
            .map(|level| {
                crate::compute::GLASS_DOWNSAMPLE_RENDER_STAGE.create_bind_group(
                    device,
                    &self.bgl_down,
                    &[
                        wgpu::BindingResource::TextureView(&mip_views[level - 1]),
                        wgpu::BindingResource::Sampler(&self.sampler),
                    ],
                )
            })
            .collect();
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("glass_backdrop_full"),
            ..Default::default()
        });
        let glass_bind_group = crate::compute::GLASS_RENDER_STAGE.create_bind_group(
            device,
            &self.bgl_glass,
            &[
                self.globals_buf.as_entire_binding(),
                self.shapes_buf.as_entire_binding(),
                wgpu::BindingResource::TextureView(&full_view),
                wgpu::BindingResource::Sampler(&self.sampler),
            ],
        );
        self.backdrop = Some(Backdrop {
            texture,
            size,
            mip_count,
            mip_views,
            down_bind_groups,
            glass_bind_group,
        });
    }

    /// Copies the scene into the backdrop chain, blurs it level by level and uploads `shapes`
    /// (at most [`MAX_GLASS_SHAPES`]; later ones are dropped). `scene` must have `COPY_SRC` usage
    /// and the [`wgpu::TextureFormat::Rgba8Unorm`] format. With no shapes nothing is encoded.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene: &wgpu::Texture,
        frame: &GlassFrame,
        shapes: &[GlassShape],
    ) {
        self.target_px = [frame.target_px[0].max(1), frame.target_px[1].max(1)];
        let count = shapes.len().min(MAX_GLASS_SHAPES);
        self.shape_count = count as u32;
        if count == 0 {
            return;
        }
        debug_assert_eq!(scene.format(), BACKDROP_FORMAT);
        let size = [scene.width(), scene.height()];
        self.ensure_backdrop(device, size);
        let Some(backdrop) = &self.backdrop else {
            return;
        };

        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: scene,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &backdrop.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
        );
        for (i, bg) in backdrop.down_bind_groups.iter().enumerate() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("glass_downsample_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &backdrop.mip_views[i + 1],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.down_pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }

        let tw = self.target_px[0] as f32;
        let th = self.target_px[1] as f32;
        let globals = GlassGlobalsGpu {
            screen: [tw, th, 1.0 / tw, 1.0 / th],
            scene: [
                frame.scene_rect_px[0],
                frame.scene_rect_px[1],
                frame.scene_rect_px[2].max(1.0),
                frame.scene_rect_px[3].max(1.0),
            ],
            params: [
                if self.target_format.is_srgb() {
                    1.0
                } else {
                    0.0
                },
                (backdrop.mip_count - 1) as f32,
                frame.frost_taps.clamp(8, 32) as f32,
                0.0,
            ],
            surface: [frame.surface[0], frame.surface[1], frame.surface[2], 1.0],
        };
        queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        let packed: Vec<GlassShapeGpu> = shapes[..count]
            .iter()
            .map(|s| s.to_gpu(frame.pixels_per_point))
            .collect();
        queue.write_buffer(&self.shapes_buf, 0, bytemuck::cast_slice(&packed));
    }

    /// Draws the shapes queued by the last [`Self::prepare`] into `pass`, whose target must be
    /// `target_format` and `GlassFrame::target_px` in size.
    pub fn paint(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.shape_count == 0 {
            return;
        }
        let Some(backdrop) = &self.backdrop else {
            return;
        };
        pass.set_viewport(
            0.0,
            0.0,
            self.target_px[0] as f32,
            self.target_px[1] as f32,
            0.0,
            1.0,
        );
        pass.set_pipeline(&self.glass_pipeline);
        pass.set_bind_group(0, &backdrop.glass_bind_group, &[]);
        pass.draw(0..6, 0..self.shape_count);
    }
}
