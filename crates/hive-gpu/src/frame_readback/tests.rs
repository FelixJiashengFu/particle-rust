use super::{FrameReadbackRing, READBACK_RING_SLOTS};
use pollster::block_on;
use std::time::{Duration, Instant};

fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = crate::engine::request_headless_adapter(&instance).ok()?;
    block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("frame_readback_test_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .ok()
}

fn create_solid_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba: [u8; 4],
) -> wgpu::Texture {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_frame_src"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let data = rgba.repeat((width * height) as usize);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    tex
}

#[test]
fn ring_reuses_buffers_and_strips_row_padding() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("Skipping frame_readback GPU test: no suitable GPU adapter available");
        return;
    };

    // Width 37 -> unpadded_bpr = 148, padded_bpr = 256 (tests row-padding stripping).
    let (w, h) = (37u32, 19u32);
    let mut ring = FrameReadbackRing::new();
    let colors = [
        [10u8, 20, 30, 255],
        [40, 50, 60, 255],
        [70, 80, 90, 255],
        [100, 110, 120, 255],
    ];

    for color in colors {
        let tex = create_solid_texture(&device, &queue, w, h, color);
        let mut encoder = device.create_command_encoder(&Default::default());
        let encoded = ring
            .encode_copy(&device, &mut encoder, &tex, w, h)
            .expect("encode_copy");
        assert!(encoded);
        queue.submit(Some(encoder.finish()));

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut got = Vec::new();
        while got.is_empty() {
            got = ring.poll(&device);
            assert!(Instant::now() < deadline, "timed out polling frame ring");
            if got.is_empty() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].width, w);
        assert_eq!(got[0].height, h);
        assert_eq!(got[0].pixels.len(), (w * h * 4) as usize);
        assert_eq!(&got[0].pixels[0..4], &color);
        assert_eq!(&got[0].pixels[got[0].pixels.len() - 4..], &color);
    }

    assert_eq!(ring.slot_count(), READBACK_RING_SLOTS);
    assert_eq!(
        ring.allocation_count(),
        1,
        "steady-state capture at fixed dimensions must not reallocate staging buffers"
    );
}

#[test]
fn ring_saturation_resize_and_drain_release_buffers() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("Skipping frame_readback GPU test: no suitable GPU adapter available");
        return;
    };

    let mut ring = FrameReadbackRing::new();
    let tex_a = create_solid_texture(&device, &queue, 16, 12, [11, 22, 33, 255]);
    let tex_b = create_solid_texture(&device, &queue, 16, 12, [44, 55, 66, 255]);

    // Fill both slots without polling; a 3rd encode must return Ok(false).
    let mut enc1 = device.create_command_encoder(&Default::default());
    assert!(ring
        .encode_copy(&device, &mut enc1, &tex_a, 16, 12)
        .unwrap());
    queue.submit(Some(enc1.finish()));

    let mut enc2 = device.create_command_encoder(&Default::default());
    assert!(ring
        .encode_copy(&device, &mut enc2, &tex_b, 16, 12)
        .unwrap());
    queue.submit(Some(enc2.finish()));

    assert!(!ring.has_idle_slot());
    assert_eq!(ring.inflight_count(), READBACK_RING_SLOTS);

    let mut enc3 = device.create_command_encoder(&Default::default());
    assert!(!ring
        .encode_copy(&device, &mut enc3, &tex_a, 16, 12)
        .unwrap());

    // Drain returns both frames in submission order and releases all staging buffers.
    let drained = ring.drain(&device);
    assert_eq!(drained.len(), 2);
    assert_eq!(&drained[0].pixels[0..4], &[11, 22, 33, 255]);
    assert_eq!(&drained[1].pixels[0..4], &[44, 55, 66, 255]);
    assert_eq!(ring.slot_count(), 0);
    assert!(!ring.has_inflight());

    // Mid-flight resize while a slot is PendingMap/Mapping must reallocate without validation errors.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut enc_old = device.create_command_encoder(&Default::default());
    assert!(ring
        .encode_copy(&device, &mut enc_old, &tex_a, 16, 12)
        .unwrap());
    queue.submit(Some(enc_old.finish()));
    let _ = ring.poll(&device);

    let tex_resized = create_solid_texture(&device, &queue, 24, 10, [99, 88, 77, 255]);
    let mut enc_new = device.create_command_encoder(&Default::default());
    assert!(ring
        .encode_copy(&device, &mut enc_new, &tex_resized, 24, 10)
        .unwrap());
    queue.submit(Some(enc_new.finish()));

    let after_resize = ring.drain(&device);
    assert!(
        block_on(scope.pop()).is_none(),
        "no wgpu validation errors on resize"
    );
    assert_eq!(after_resize.len(), 1);
    assert_eq!((after_resize[0].width, after_resize[0].height), (24, 10));
    assert_eq!(&after_resize[0].pixels[0..4], &[99, 88, 77, 255]);
    assert_eq!(ring.slot_count(), 0);
}

#[test]
fn ring_rejects_oversized_dimensions_before_allocating() {
    let Some((device, queue)) = headless_device() else {
        eprintln!("Skipping frame_readback GPU test: no suitable GPU adapter available");
        return;
    };

    let mut ring = FrameReadbackRing::new();
    let tex = create_solid_texture(&device, &queue, 4, 4, [1, 2, 3, 255]);
    let mut enc = device.create_command_encoder(&Default::default());
    let too_wide = device.limits().max_texture_dimension_2d + 1;
    let err = ring
        .encode_copy(&device, &mut enc, &tex, too_wide, 4)
        .expect_err("oversized width must be rejected");
    assert!(!err.to_string().is_empty());
    assert_eq!(ring.slot_count(), 0);
    assert_eq!(ring.allocation_count(), 0);
}
