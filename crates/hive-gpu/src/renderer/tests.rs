use crate::camera::Camera3D;
use crate::engine::GpuSimulation;
use crate::types::{
    BackdropPattern, BackdropStyle, BackgroundUniformsGpu, SceneBackground, VisualOptions,
};

use super::pipelines::background_uniforms;
use super::targets::{validate_png_dimensions, OFFSCREEN_COLOR_FORMAT};
use super::{OffscreenRenderContext, SceneRenderer};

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

    let mut wrap_sim = GpuSimulation::new_headless(&empty_cfg, 99).expect("GPU headless init");
    let wrap_device = wrap_sim.device().clone();
    let mut wrap_renderer = SceneRenderer::new(&wrap_device, OFFSCREEN_COLOR_FORMAT);
    wrap_sim.spawn_particle(0, [39.0, 20.0, 0.0], [20.0, 0.0, 0.0]);
    let _ = wrap_renderer
        .render_to_rgba(&mut wrap_sim, &camera, &visual_trails, 256, 256)
        .expect("pre-wrap frame");
    wrap_sim.step(1);
    let wrapped_frame = wrap_renderer
        .render_to_rgba(&mut wrap_sim, &camera, &visual_trails, 256, 256)
        .expect("post-wrap frame");

    let mut center_non_bg = 0usize;
    for y in 0..256usize {
        for x in 96..160usize {
            let off = (y * 256 + x) * 4;
            if wrapped_frame[off] != 0 || wrapped_frame[off + 1] != 0 || wrapped_frame[off + 2] != 0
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
            replay_trail_seed: None,
        });
        queue.submit(Some(encoder.finish()));
        let stats = renderer.frame_stats();
        assert_eq!(stats.trail_update_dispatch_count, expected_dispatches);
        assert_eq!(stats.last_line_vbuf_upload_bytes, 0);
    }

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
            replay_trail_seed: None,
        });
        queue.submit(Some(encoder.finish()));
        let stats = renderer.frame_stats();
        assert_eq!(
            stats.trail_update_dispatch_count, 3,
            "paused frames must skip the trail update compute dispatch"
        );
        assert_eq!(
            stats.last_line_vbuf_upload_bytes, 0,
            "paused frames with trails enabled must upload zero trail bytes to line_vbuf"
        );
    }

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
        replay_trail_seed: None,
    });
    queue.submit(Some(encoder.finish()));
    let bytes_with_trails = renderer.frame_stats().last_line_vbuf_upload_bytes;
    assert_eq!(renderer.frame_stats().trail_update_dispatch_count, 3);
    assert!(renderer.frame_stats().trails_allocated);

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
        replay_trail_seed: None,
    });
    queue.submit(Some(encoder.finish()));
    let bytes_without_trails = renderer.frame_stats().last_line_vbuf_upload_bytes;
    assert_eq!(bytes_with_trails, bytes_without_trails);
    assert!(
        !renderer.frame_stats().trails_allocated,
        "disabling show_trails must release GPU trail ring buffers"
    );
}

#[test]
fn paused_and_camera_orbit_frames_skip_color_and_bond_passes() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 6.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 24, height: 24, depth: 24 }
particles:
  A: { color: "ff5533", radius: 0.8, mass: 1.0, distribution: 1 }
bond_rules:
  - pair: "A-A"
    cutoff: 4.0
    radius: 0.18
    style: solid
"#;
    let cfg = hive_core::ValidatedConfig::try_from(
        hive_core::parse_yaml_config(yaml).expect("valid bonded yaml"),
    )
    .expect("validated bonded config");
    let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 19) else {
        eprintln!("Skipping renderer visual cache test: no wgpu adapter available");
        return;
    };
    sim.spawn_particle(0, [10.0, 12.0, 12.0], [0.0; 3]);
    sim.spawn_particle(0, [12.5, 12.0, 12.0], [0.0; 3]);
    sim.spawn_particle(0, [15.0, 12.0, 12.0], [0.0; 3]);

    let device = sim.device().clone();
    let queue = sim.queue().clone();
    let mut renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let mut camera = Camera3D::for_box([24.0, 24.0, 24.0], true);
    let visual = VisualOptions {
        show_bonds: true,
        show_box: false,
        show_grid: false,
        ..Default::default()
    };

    // Initial render populates color and bond buffers.
    let first_rgba = renderer
        .render_to_rgba(&mut sim, &camera, &visual, 128, 128)
        .expect("initial render");
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // Repeated paused frames perform zero uniform uploads and zero compute dispatches
    // while producing identical rendered pixels.
    sim.reset_visual_pass_stats();
    for _ in 0..3 {
        let repeat_rgba = renderer
            .render_to_rgba(&mut sim, &camera, &visual, 128, 128)
            .expect("paused render");
        assert_eq!(repeat_rgba, first_rgba);
        assert_eq!(sim.visual_pass_stats(), Default::default());
    }

    // Pure camera orbit (unchanged cam_distance) also performs zero uploads and dispatches.
    camera.yaw += 0.4;
    camera.pitch += 0.2;
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_to_offscreen(OffscreenRenderContext {
        device: &device,
        queue: &queue,
        encoder: &mut enc,
        sim: &mut sim,
        camera: &camera,
        visual: &visual,
        width: 128,
        height: 128,
        replay_trail_seed: None,
    });
    queue.submit(Some(enc.finish()));
    assert_eq!(
        sim.visual_pass_stats(),
        Default::default(),
        "pure camera orbit must skip visual_uniforms upload and all color/bond dispatches"
    );

    // Zooming changes cam_distance -> uploads visual_uniforms only, zero compute dispatches.
    camera.distance *= 1.5;
    let mut enc = device.create_command_encoder(&Default::default());
    renderer.render_to_offscreen(OffscreenRenderContext {
        device: &device,
        queue: &queue,
        encoder: &mut enc,
        sim: &mut sim,
        camera: &camera,
        visual: &visual,
        width: 128,
        height: 128,
        replay_trail_seed: None,
    });
    queue.submit(Some(enc.finish()));
    let zoom_stats = sim.visual_pass_stats();
    assert_eq!(zoom_stats.visual_uniform_uploads, 1);
    assert_eq!(zoom_stats.uniform_static_uploads, 0);
    assert_eq!(zoom_stats.uniform_ring_uploads, 0);
    assert_eq!(zoom_stats.color_pass_dispatches, 0);
    assert_eq!(zoom_stats.bond_reset_dispatches, 0);
    assert_eq!(zoom_stats.bond_extract_dispatches, 0);
}
