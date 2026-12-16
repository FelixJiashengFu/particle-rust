use std::path::Path;

use anyhow::Context;

use crate::readback::map_buffer_read_sync;

pub(super) const OFFSCREEN_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(super) const OFFSCREEN_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Owned offscreen color/depth render targets and blit sampler.
pub(super) struct OffscreenTargets {
    width: u32,
    height: u32,
    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,
    depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

impl OffscreenTargets {
    pub(super) fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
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
        Self {
            width,
            height,
            color_tex,
            color_view,
            depth_tex,
            depth_view,
            sampler,
        }
    }

    pub(super) fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    pub(super) fn width(&self) -> u32 {
        self.width
    }

    pub(super) fn height(&self) -> u32 {
        self.height
    }

    pub(super) fn color_tex(&self) -> &wgpu::Texture {
        &self.color_tex
    }

    pub(super) fn color_view(&self) -> &wgpu::TextureView {
        &self.color_view
    }

    pub(super) fn depth_view(&self) -> &wgpu::TextureView {
        &self.depth_view
    }

    pub(super) fn sampler(&self) -> &wgpu::Sampler {
        &self.sampler
    }

    /// Ensures the offscreen targets match the clamped dimensions. Returns `true` if resized.
    pub(super) fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        let (w, h) = crate::limits::GpuLimitsValidator::from_device(device)
            .clamp_offscreen_dimensions(width, height);
        if self.width == w && self.height == h {
            return false;
        }
        self.width = w;
        self.height = h;
        let (ct, cv) = create_color_target(device, w, h);
        let (dt, dv) = create_depth_target(device, w, h);
        self.color_tex = ct;
        self.color_view = cv;
        self.depth_tex = dt;
        self.depth_view = dv;
        true
    }

    /// Copies the offscreen color texture into a staging buffer and reads back packed RGBA8 pixels.
    pub(super) fn readback_rgba(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        width: u32,
        height: u32,
    ) -> anyhow::Result<Vec<u8>> {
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

        map_buffer_read_sync(device, &staging, "png_readback", |mapped| {
            let mut pixels = Vec::with_capacity((width * height * 4) as usize);
            for row in 0..height as usize {
                let start = row * (padded_bpr as usize);
                pixels.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
            }
            Ok(pixels)
        })
    }
}

pub(super) fn validate_png_dimensions(width: u32, height: u32) -> anyhow::Result<()> {
    if width == 0 || height == 0 {
        anyhow::bail!("Cannot render PNG with zero dimensions ({width}x{height})");
    }
    Ok(())
}

pub(super) fn save_rgba_png(
    path: &Path,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
) -> anyhow::Result<()> {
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
