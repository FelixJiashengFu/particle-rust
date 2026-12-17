//! Renders a simulation, then liquid glass over it, into an offscreen target and checks the
//! pixels: glass frosts and tints what lies beneath, casts its shadow below itself and leaves
//! everything else exactly as the scene blit drew it. Needs a GPU adapter (or lavapipe).

#![allow(clippy::too_many_lines)]

use hive_core::{find_preset, parse_yaml_config, ValidatedConfig};
use hive_gpu::{
    Camera3D, CameraPreset, GlassCompositor, GlassFrame, GlassMaterial, GlassPress, GlassShape,
    GpuSimulation, OffscreenRenderContext, SceneBackground, SceneRenderer, VisualOptions,
};

const W: u32 = 480;
const H: u32 = 320;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct Rig {
    sim: GpuSimulation,
    renderer: SceneRenderer,
    glass: GlassCompositor,
    camera: Camera3D,
    target: wgpu::Texture,
}

fn rig(yaml: &str) -> Rig {
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut sim = GpuSimulation::new_headless(&cfg, 3).expect("GPU adapter");
    sim.step(40);
    let is_3d = cfg.simulation.three_dimensions;
    let box_arr = cfg.simulation.size.as_array(is_3d);
    let mut camera = Camera3D::for_box(box_arr, is_3d);
    camera.apply_preset(CameraPreset::AutoFit, box_arr, is_3d);
    let renderer = SceneRenderer::new(sim.device(), FORMAT);
    let glass = GlassCompositor::new(sim.device(), FORMAT);
    let target = sim.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("glass_test_target"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    Rig {
        sim,
        renderer,
        glass,
        camera,
        target,
    }
}

/// Scene, then blit, then glass, into the target; returns tightly packed RGBA8.
fn draw(rig: &mut Rig, visual: &VisualOptions, shapes: &[GlassShape]) -> Vec<u8> {
    let device = rig.sim.device().clone();
    let queue = rig.sim.queue().clone();
    let mut enc = device.create_command_encoder(&Default::default());
    rig.renderer.render_to_offscreen(OffscreenRenderContext {
        device: &device,
        queue: &queue,
        encoder: &mut enc,
        sim: &mut rig.sim,
        camera: &rig.camera,
        visual,
        width: W,
        height: H,
        replay_trail_seed: None,
    });
    let frame = GlassFrame {
        target_px: [W, H],
        scene_rect_px: [0.0, 0.0, W as f32, H as f32],
        pixels_per_point: 1.0,
        surface: [0.0, 0.0, 0.0],
        frost_taps: 32,
    };
    rig.glass.prepare(
        &device,
        &queue,
        &mut enc,
        rig.renderer.color_texture(),
        &frame,
        shapes,
    );
    let view = rig.target.create_view(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("glass_test_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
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
        rig.renderer.blit_to_pass(&mut pass);
        rig.glass.paint(&mut pass);
    }
    let bpr =
        (W * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("glass_test_readback"),
        size: (bpr * H) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &rig.target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let mapped = slice.get_mapped_range().expect("mapped range");
    let mut out = Vec::with_capacity((W * H * 4) as usize);
    for row in 0..H as usize {
        let start = row * bpr as usize;
        out.extend_from_slice(&mapped[start..start + (W * 4) as usize]);
    }
    out
}

/// Saves a frame as PNG when `HIVE_GLASS_DUMP` names a folder (for looking at the glass).
fn dump(name: &str, img: &[u8]) {
    if let Ok(dir) = std::env::var("HIVE_GLASS_DUMP") {
        let path = std::path::Path::new(&dir).join(format!("{name}.png"));
        let _ = image::RgbaImage::from_raw(W, H, img.to_vec()).map(|i| i.save(path));
    }
}

fn px(img: &[u8], x: u32, y: u32) -> [f32; 4] {
    let i = ((y * W + x) * 4) as usize;
    [
        img[i] as f32,
        img[i + 1] as f32,
        img[i + 2] as f32,
        img[i + 3] as f32,
    ]
}

fn luma(p: [f32; 4]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}

/// Mean and variance of luma over a box.
fn stats(img: &[u8], x0: u32, y0: u32, x1: u32, y1: u32) -> (f32, f32) {
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    let mut n = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let l = luma(px(img, x, y));
            sum += l;
            sum2 += l * l;
            n += 1.0;
        }
    }
    let mean = sum / n;
    (mean, sum2 / n - mean * mean)
}

fn studio_visual() -> VisualOptions {
    VisualOptions {
        background: SceneBackground::studio(),
        ..Default::default()
    }
}

#[test]
fn no_shapes_leaves_the_scene_untouched() {
    let mut rig = rig(include_str!(
        "../../../tests/fixtures/water_hexagonal_ice.yml"
    ));
    let visual = studio_visual();
    let a = draw(&mut rig, &visual, &[]);
    assert_eq!(rig.glass.shape_count(), 0);
    let b = draw(&mut rig, &visual, &[]);
    assert_eq!(a, b, "the same frame twice draws the same pixels");
    assert!(a.chunks(4).all(|p| p[3] == 255));
}

#[test]
fn frosted_panel_smooths_tints_and_casts_a_shadow() {
    let mut rig = rig(include_str!(
        "../../../tests/fixtures/water_hexagonal_ice.yml"
    ));
    let visual = studio_visual();
    let plain = draw(&mut rig, &visual, &[]);
    let panel = GlassShape::new(
        [120.0, 60.0, 360.0, 220.0],
        24.0,
        GlassMaterial::panel_dark(),
    );
    let glassy = draw(&mut rig, &visual, &[panel]);
    dump("frosted_plain", &plain);
    dump("frosted_panel", &glassy);
    assert!(rig.glass.backdrop_mip_count() >= 6);
    assert!(glassy.chunks(4).all(|p| p[3] == 255));

    // Inside: the frost smooths the particles out and the dark tint keeps it readable.
    let (plain_mean, plain_var) = stats(&plain, 160, 100, 320, 180);
    let (glass_mean, glass_var) = stats(&glassy, 160, 100, 320, 180);
    assert!(
        glass_var < plain_var * 0.5,
        "frost should smooth the scene: var {glass_var} vs {plain_var}"
    );
    assert!(
        glass_mean < 140.0,
        "dark glass stays dark: {glass_mean} (scene {plain_mean})"
    );

    // Far away (past the shadow's reach) nothing changes.
    for &(x, y) in &[(5, 5), (W - 5, 5), (5, H - 5), (W - 5, H - 5)] {
        assert_eq!(px(&plain, x, y), px(&glassy, x, y), "pixel {x},{y} changed");
    }

    // Just below the panel the shadow darkens the scene.
    let (below_plain, _) = stats(&plain, 160, 232, 320, 240);
    let (below_glass, _) = stats(&glassy, 160, 232, 320, 240);
    assert!(
        below_glass < below_plain,
        "shadow: {below_glass} vs {below_plain}"
    );
}

#[test]
fn clear_lens_bends_and_a_press_lights_it() {
    let mut rig = rig(find_preset("07_ionic_nacl_crystal").unwrap().yaml);
    let visual = studio_visual();
    let plain = draw(&mut rig, &visual, &[]);
    let lens = GlassShape::new([140.0, 120.0, 340.0, 200.0], 40.0, GlassMaterial::lens());
    let clear = draw(&mut rig, &visual, &[lens]);
    // Clear glass shows the scene, but not pixel for pixel: the rim bends it.
    let mut changed = 0usize;
    for y in 122..198 {
        for x in 142..338 {
            if px(&plain, x, y) != px(&clear, x, y) {
                changed += 1;
            }
        }
    }
    assert!(changed > 500, "the lens changed only {changed} pixels");

    let mut pressed = lens;
    pressed.press = Some(GlassPress {
        offset_px: [0.0, 0.0],
        radius_px: 60.0,
        amount: 0.8,
    });
    let lit = draw(&mut rig, &visual, &[pressed]);
    dump("lens_clear", &clear);
    dump("lens_pressed", &lit);
    let (clear_mean, _) = stats(&clear, 225, 150, 255, 170);
    let (lit_mean, _) = stats(&lit, 225, 150, 255, 170);
    assert!(
        lit_mean > clear_mean + 40.0,
        "press light: {lit_mean} vs {clear_mean}"
    );
}

#[test]
fn opacity_zero_draws_nothing_and_shapes_past_the_limit_are_dropped() {
    let mut rig = rig(find_preset("01_morse_liquids").unwrap().yaml);
    let visual = VisualOptions::default();
    let plain = draw(&mut rig, &visual, &[]);
    let mut ghost = GlassShape::new(
        [50.0, 50.0, 300.0, 250.0],
        20.0,
        GlassMaterial::panel_dark(),
    );
    ghost.opacity = 0.0;
    let faded = draw(&mut rig, &visual, &[ghost]);
    assert_eq!(plain, faded);

    let many = vec![ghost; hive_gpu::MAX_GLASS_SHAPES + 7];
    let _ = draw(&mut rig, &visual, &many);
    assert_eq!(rig.glass.shape_count() as usize, hive_gpu::MAX_GLASS_SHAPES);
}

#[test]
fn gradient_backdrop_differs_from_solid_and_selection_halo_draws() {
    let mut rig = rig(find_preset("07_ionic_nacl_crystal").unwrap().yaml);
    let solid = draw(&mut rig, &VisualOptions::default(), &[]);
    let gradient = draw(&mut rig, &studio_visual(), &[]);
    // Top-left corner: solid background colour vs the gradient's lighter top.
    assert!(luma(px(&gradient, 2, 2)) > luma(px(&solid, 2, 2)));

    // Select the particle nearest the camera, so nothing stands in front of its halo.
    let snap = rig.sim.readback_snapshot().expect("snapshot readback");
    let (forward, _, _, _) = rig.camera.basis();
    let nearest = (0..snap.len())
        .min_by(|&a, &b| {
            let da = glam::Vec3::from_array(snap.positions[a]).dot(forward);
            let db = glam::Vec3::from_array(snap.positions[b]).dot(forward);
            da.total_cmp(&db)
        })
        .unwrap();
    let selected = VisualOptions {
        selected_orig_id: Some(snap.orig_ids[nearest]),
        ..Default::default()
    };
    let halo = draw(&mut rig, &selected, &[]);
    dump("halo", &halo);
    dump("gradient", &gradient);
    let cyanish = halo
        .chunks(4)
        .zip(solid.chunks(4))
        .filter(|(h, s)| h != s && h[2] > 180 && h[1] > 160 && h[0] < 150)
        .count();
    assert!(cyanish > 10, "selection halo pixels: {cyanish}");
}
