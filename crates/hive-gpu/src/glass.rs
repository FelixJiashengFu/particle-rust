//! Liquid glass compositor: refracting, frosted glass surfaces drawn over the rendered scene.
//!
//! The shading is a WGSL port of the lens shader of
//! [Liquid Glass UI](https://github.com/bilalgursen/liquid-glass) (MIT, © 2026 Bilal Abdullah
//! Gürşen); see `shaders/glass.wgsl` for what was kept. The compositor keeps a mip chain of the
//! scene so frost of any width costs the same, and draws every glass shape of a frame as one
//! instanced quad, inside whatever render pass the caller hands it (the `egui_wgpu` paint
//! callback in the studio, an offscreen pass in tests).

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

/// Most glass shapes one frame can draw.
pub use crate::shader_data::MAX_GLASS_SHAPES;

/// The kit designs its shading for a lens this many design units tall.
pub const GLASS_DESIGN_HEIGHT: f32 = 120.0;

const BACKDROP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const MAX_BACKDROP_MIPS: u32 = 8;

/// The look of one glass surface. Lengths in design units unless they say px.
///
/// [`GlassMaterial::default`] is the kit's clear glass at rest; the named constructors are the
/// materials the studio uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassMaterial {
    /// Tint colour, sRGB in `0..=1`.
    pub tint: [f32; 3],
    /// How much of the tint covers what shows through (0 = clear, 1 = flat colour).
    pub tint_cover: f32,
    /// Frosted blur of what shows through: a gaussian deviation in physical px (0 = sharp).
    pub frost_px: f32,
    /// How much of the frost shows over the sharp bend (0..=1).
    pub frost_mix: f32,
    /// How far the rim bends what lies beneath (kit: 44).
    pub refraction: f32,
    /// Colour split along the bend (kit: 0.12).
    pub dispersion: f32,
    /// Magnification of the middle (kit: 0; the tabs lens magnifies).
    pub magnify: f32,
    /// Width of the bevel that shades the rim (kit: 50.4).
    pub bevel: f32,
    /// Light strength: 0 = flat liquid, 1 = full glass lighting.
    pub strength: f32,
    /// Multipliers of the rim light, fresnel, inner shading, top reflection and caustic (kit: 1).
    pub rim: f32,
    pub fresnel: f32,
    pub inner: f32,
    pub reflection: f32,
    pub caustic: f32,
    /// × the rim light's line width (kit: 1).
    pub rim_width: f32,
    /// Saturation of what shows through (kit: 1).
    pub saturation: f32,
    /// × how far in the bend reaches (kit: 1) and its falloff exponent (kit: 1.6).
    pub bend_depth: f32,
    pub bend_curve: f32,
    /// Blur of clear glass in its middle and at its rim, in mip levels (kit: 0.35, 2.2).
    pub clear_blur: [f32; 2],
    /// Drop shadow strength, softness and offset (kit at rest: 0.066, 20.4, 11).
    pub shadow: f32,
    pub shadow_softness: f32,
    pub shadow_offset: f32,
    /// A flat rim line just inside the edge: sRGB colour and opacity, and its width in px.
    pub line: [f32; 4],
    pub line_width_px: f32,
    /// How much the rim mirrors what surrounds the glass (0 = nothing, 1 = the kit's clear glass).
    pub mirror: f32,
}

impl Default for GlassMaterial {
    fn default() -> Self {
        Self {
            tint: [1.0, 1.0, 1.0],
            tint_cover: 0.0,
            frost_px: 0.0,
            frost_mix: 1.0,
            refraction: 44.0,
            dispersion: 0.12,
            magnify: 0.0,
            bevel: GLASS_DESIGN_HEIGHT * 0.42,
            strength: 1.0,
            rim: 1.0,
            fresnel: 1.0,
            inner: 1.0,
            reflection: 1.0,
            caustic: 1.0,
            rim_width: 1.0,
            saturation: 1.0,
            bend_depth: 1.0,
            bend_curve: 1.6,
            clear_blur: [0.35, 2.2],
            shadow: 0.066,
            shadow_softness: 20.4,
            shadow_offset: 11.0,
            line: [1.0, 1.0, 1.0, 0.0],
            line_width_px: 1.0,
            mirror: 1.0,
        }
    }
}

impl GlassMaterial {
    /// Dark frosted glass for large panels on a dark scene (the kit's dark card, with a white
    /// line just inside the rim).
    pub fn panel_dark() -> Self {
        Self {
            tint: [0.075, 0.09, 0.125],
            tint_cover: 0.58,
            frost_px: 16.0,
            refraction: 30.0,
            dispersion: 0.08,
            saturation: 1.45,
            shadow: 0.16,
            shadow_softness: 30.0,
            shadow_offset: 14.0,
            line: [1.0, 1.0, 1.0, 0.16],
            mirror: 0.85,
            ..Self::default()
        }
    }

    /// The floating dock and status pills: lighter frost, a little more of the scene shows.
    pub fn dock_dark() -> Self {
        Self {
            tint_cover: 0.46,
            frost_px: 11.0,
            refraction: 40.0,
            line: [1.0, 1.0, 1.0, 0.2],
            ..Self::panel_dark()
        }
    }

    /// Clear, slightly magnifying glass: the lens that travels between tabs.
    pub fn lens() -> Self {
        Self {
            tint: [0.72, 0.84, 1.0],
            tint_cover: 0.12,
            frost_px: 0.0,
            refraction: 44.0,
            dispersion: 0.12,
            magnify: 0.16,
            saturation: 1.25,
            shadow: 0.1,
            line: [1.0, 1.0, 1.0, 0.28],
            mirror: 1.0,
            ..Self::default()
        }
    }

    /// Glass in its own colour (an accent chip): no mirror, a flat tint thinning at the rim.
    pub fn tinted(rgb: [f32; 3], cover: f32) -> Self {
        Self {
            tint: rgb,
            tint_cover: cover.clamp(0.0, 1.0),
            frost_px: 6.0,
            mirror: 0.0,
            line: [1.0, 1.0, 1.0, 0.18],
            ..Self::default()
        }
    }

    /// The same glass with almost nothing of the scene showing through (accessibility). Frost and
    /// mirror would not show under such a tint, so they are skipped: this is also the cheap mode
    /// for weak GPUs.
    pub fn opaque(mut self) -> Self {
        self.tint_cover = self.tint_cover.max(0.94);
        self.mirror = 0.0;
        self.frost_px = 0.0;
        self
    }
}

/// The light of a press: centred `offset_px` from the shape's centre, `radius_px` wide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassPress {
    pub offset_px: [f32; 2],
    pub radius_px: f32,
    /// 0 = none; LIGHT.strengthDark of the kit is 0.16, a press brings up to 1.
    pub amount: f32,
}

/// One glass surface of a frame, in physical pixels of the render target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassShape {
    /// `[min_x, min_y, max_x, max_y]` in physical px.
    pub rect: [f32; 4],
    /// Corner radius in physical px (clamped to a pill).
    pub radius: f32,
    pub material: GlassMaterial,
    pub press: Option<GlassPress>,
    /// Overall opacity, for fading a surface in and out.
    pub opacity: f32,
}

impl GlassShape {
    pub fn new(rect: [f32; 4], radius: f32, material: GlassMaterial) -> Self {
        Self {
            rect,
            radius,
            material,
            press: None,
            opacity: 1.0,
        }
    }

    /// Physical px per design unit: a shape's shorter side measured against the kit's 120-unit
    /// lens, between 16 and 96 points, so large panels keep a bevel of a button's proportions.
    pub fn unit(&self, pixels_per_point: f32) -> f32 {
        let ppp = finite_or(pixels_per_point, 1.0).max(0.25);
        let w = (self.rect[2] - self.rect[0]).abs();
        let h = (self.rect[3] - self.rect[1]).abs();
        finite_or(w.min(h), 0.0).clamp(16.0 * ppp, 96.0 * ppp) / GLASS_DESIGN_HEIGHT
    }

    /// Packs the shape for the shader.
    pub fn to_gpu(&self, pixels_per_point: f32) -> GlassShapeGpu {
        let m = &self.material;
        let unit = self.unit(pixels_per_point);
        let x0 = finite_or(self.rect[0].min(self.rect[2]), 0.0);
        let x1 = finite_or(self.rect[0].max(self.rect[2]), 0.0);
        let y0 = finite_or(self.rect[1].min(self.rect[3]), 0.0);
        let y1 = finite_or(self.rect[1].max(self.rect[3]), 0.0);
        let half = [((x1 - x0) * 0.5).max(0.5), ((y1 - y0) * 0.5).max(0.5)];
        let centre = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
        let radius = finite_or(self.radius, 0.0).clamp(0.0, half[0].min(half[1]));
        let strength = finite_or(m.strength, 1.0).clamp(0.0, 3.0);
        let shadow = finite_or(m.shadow, 0.0).max(0.0);
        let softness = finite_or(m.shadow_softness, 20.0).max(1.0);
        let offset = finite_or(m.shadow_offset, 0.0);
        let margin = if shadow > 0.0 {
            (offset.abs() * 1.6 + softness * 1.5) * unit + 16.0
        } else {
            2.0
        };
        let press = self.press.unwrap_or(GlassPress {
            offset_px: [0.0, 0.0],
            radius_px: 1.0,
            amount: 0.0,
        });
        GlassShapeGpu {
            rect: [centre[0], centre[1], half[0], half[1]],
            form: [radius, finite_or(m.bevel, 50.4).max(2.0), unit, margin],
            optics: [
                finite_or(m.refraction, 0.0),
                finite_or(m.dispersion, 0.0).max(0.0),
                finite_or(m.magnify, 0.0).max(0.0),
                finite_or(m.frost_px, 0.0).max(0.0),
            ],
            tint: [
                finite_or(m.tint[0], 1.0).clamp(0.0, 1.0),
                finite_or(m.tint[1], 1.0).clamp(0.0, 1.0),
                finite_or(m.tint[2], 1.0).clamp(0.0, 1.0),
                finite_or(m.tint_cover, 0.0).clamp(0.0, 1.0),
            ],
            look: [
                0.55 * strength * finite_or(m.rim, 1.0).max(0.0),
                0.02 * finite_or(m.fresnel, 1.0).max(0.0),
                0.1 * strength * finite_or(m.inner, 1.0).max(0.0),
                0.3 * strength * finite_or(m.reflection, 1.0).max(0.0),
            ],
            look2: [
                0.08 * strength * finite_or(m.caustic, 1.0).max(0.0),
                finite_or(m.saturation, 1.0).max(0.0),
                0.35 * finite_or(m.bend_depth, 1.0).max(0.05),
                finite_or(m.bend_curve, 1.6).max(0.05),
            ],
            shadow: [shadow * strength.max(0.25), softness, offset, 0.0],
            line: [
                finite_or(m.line[0], 1.0).clamp(0.0, 1.0),
                finite_or(m.line[1], 1.0).clamp(0.0, 1.0),
                finite_or(m.line[2], 1.0).clamp(0.0, 1.0),
                finite_or(m.line[3], 0.0).clamp(0.0, 1.0),
            ],
            press: [
                finite_or(press.offset_px[0], 0.0),
                finite_or(press.offset_px[1], 0.0),
                finite_or(press.radius_px, 1.0).max(1.0),
                finite_or(press.amount, 0.0).clamp(0.0, 1.0),
            ],
            extra: [
                finite_or(m.line_width_px, 0.0).max(0.0),
                finite_or(m.clear_blur[0], 0.0).max(0.0),
                finite_or(m.clear_blur[1], 0.0).max(0.0),
                0.02 * strength * finite_or(m.reflection, 1.0).max(0.0),
            ],
            misc: [
                finite_or(m.mirror, 0.0).clamp(0.0, 2.0),
                finite_or(m.frost_mix, 1.0).clamp(0.0, 1.0),
                finite_or(self.opacity, 1.0).clamp(0.0, 1.0),
                finite_or(m.rim_width, 1.0).max(0.05),
            ],
        }
    }
}

fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// One glass shape as `glass.wgsl` reads it (11 × `vec4<f32>`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GlassShapeGpu {
    pub rect: [f32; 4],
    pub form: [f32; 4],
    pub optics: [f32; 4],
    pub tint: [f32; 4],
    pub look: [f32; 4],
    pub look2: [f32; 4],
    pub shadow: [f32; 4],
    pub line: [f32; 4],
    pub press: [f32; 4],
    pub extra: [f32; 4],
    pub misc: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
struct GlassGlobalsGpu {
    screen: [f32; 4],
    scene: [f32; 4],
    params: [f32; 4],
    surface: [f32; 4],
}

/// Where the scene lies on the render target, and how the frame is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassFrame {
    /// Render target size in physical px.
    pub target_px: [u32; 2],
    /// The scene texture's rect on the target: `[x, y, width, height]` in physical px.
    pub scene_rect_px: [f32; 4],
    /// Points to pixels, for sizing each shape's design unit.
    pub pixels_per_point: f32,
    /// Colour of the page where the scene is transparent (sRGB).
    pub surface: [f32; 3],
    /// Frost taps per pixel (8..=32; the kit takes 32).
    pub frost_taps: u32,
}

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
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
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

        let texture_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl_glass = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_glass"),
            entries: &[
                uniform_entry(0),
                uniform_entry(1),
                texture_entry(2),
                sampler_entry(3),
            ],
        });
        let bgl_down = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_glass_downsample"),
            entries: &[texture_entry(0), sampler_entry(1)],
        });

        let glass_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glass_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::GLASS.into()),
        });
        let down_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("glass_downsample_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::shaders::GLASS_DOWNSAMPLE.into()),
        });

        let pl_glass = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_glass"),
            bind_group_layouts: &[Some(&bgl_glass)],
            immediate_size: 0,
        });
        let pl_down = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_glass_downsample"),
            bind_group_layouts: &[Some(&bgl_down)],
            immediate_size: 0,
        });

        let glass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("glass_pipeline"),
            layout: Some(&pl_glass),
            vertex: wgpu::VertexState {
                module: &glass_mod,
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
                module: &glass_mod,
                entry_point: Some("fs_main"),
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
                module: &down_mod,
                entry_point: Some("fs_main"),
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
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_glass_downsample"),
                    layout: &self.bgl_down,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&mip_views[level - 1]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                })
            })
            .collect();
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("glass_backdrop_full"),
            ..Default::default()
        });
        let glass_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_glass"),
            layout: &self.bgl_glass,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.shapes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&full_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_layout_matches_wgsl_struct() {
        assert_eq!(std::mem::size_of::<GlassShapeGpu>(), 11 * 16);
        assert_eq!(std::mem::size_of::<GlassGlobalsGpu>(), 4 * 16);
        // The uniform array of shapes must fit the WebGPU default uniform binding limit.
        assert!(std::mem::size_of::<GlassShapeGpu>() * MAX_GLASS_SHAPES <= 16 * 1024);
    }

    #[test]
    fn unit_is_bounded_for_pills_and_panels() {
        let pill = GlassShape::new([0.0, 0.0, 200.0, 40.0], 20.0, GlassMaterial::lens());
        assert!((pill.unit(1.0) - 40.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
        let panel = GlassShape::new([0.0, 0.0, 360.0, 800.0], 24.0, GlassMaterial::panel_dark());
        assert!((panel.unit(1.0) - 96.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
        assert!((panel.unit(2.0) - 192.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
        let tiny = GlassShape::new([0.0, 0.0, 4.0, 4.0], 2.0, GlassMaterial::default());
        assert!((tiny.unit(1.0) - 16.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
    }

    #[test]
    fn packing_orders_rect_and_clamps_radius() {
        let shape = GlassShape::new([300.0, 140.0, 100.0, 40.0], 500.0, GlassMaterial::lens());
        let g = shape.to_gpu(1.0);
        assert_eq!(g.rect, [200.0, 90.0, 100.0, 50.0]);
        assert_eq!(g.form[0], 50.0, "radius is clamped to a pill");
        assert!(g.form[3] > 16.0, "a shadow needs room past the shape");
    }

    #[test]
    fn packing_sanitises_non_finite_input() {
        let material = GlassMaterial {
            refraction: f32::NAN,
            tint_cover: f32::INFINITY,
            frost_px: -3.0,
            shadow: f32::NAN,
            ..GlassMaterial::panel_dark()
        };
        let mut shape = GlassShape::new([0.0, 0.0, f32::NAN, 50.0], f32::NAN, material);
        shape.opacity = f32::NAN;
        let g = shape.to_gpu(f32::NAN);
        let all: Vec<f32> = bytemuck::cast_slice::<GlassShapeGpu, f32>(&[g]).to_vec();
        assert!(all.iter().all(|v| v.is_finite()), "{g:?}");
        assert_eq!(g.optics[3], 0.0);
        assert_eq!(g.misc[2], 1.0);
    }

    #[test]
    fn kit_constants_are_carried_into_the_uniforms() {
        let g =
            GlassShape::new([0.0, 0.0, 120.0, 120.0], 60.0, GlassMaterial::default()).to_gpu(1.0);
        assert!((g.look[0] - 0.55).abs() < 1e-6, "uRim = 0.55 × strength");
        assert!((g.look[1] - 0.02).abs() < 1e-6, "uFresnel = 0.02");
        assert!((g.look[2] - 0.1).abs() < 1e-6, "uInner = 0.1 × strength");
        assert!((g.look[3] - 0.3).abs() < 1e-6, "uTopRefl = 0.3 × strength");
        assert!(
            (g.look2[0] - 0.08).abs() < 1e-6,
            "uCaustic = 0.08 × strength"
        );
        assert!(
            (g.look2[2] - 0.35).abs() < 1e-6,
            "uEdgeBand = 0.35 × bendDepth"
        );
        assert!((g.look2[3] - 1.6).abs() < 1e-6, "uBendCurve = 1.6");
        assert!(
            (g.extra[3] - 0.02).abs() < 1e-6,
            "uTopBase = 0.02 × strength"
        );
    }

    #[test]
    fn opaque_material_hides_the_scene() {
        let m = GlassMaterial::panel_dark().opaque();
        assert!(m.tint_cover >= 0.94);
        assert_eq!(m.mirror, 0.0);
        assert_eq!(m.frost_px, 0.0, "no frost work under an opaque tint");
    }
}
