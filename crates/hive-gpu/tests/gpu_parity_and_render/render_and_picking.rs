#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

#[test]
fn headless_render_to_png_produces_valid_non_black_image() {
    let yaml = include_str!("../../../../tests/fixtures/water_hexagonal_ice.yml");
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
    gpu.step(150);

    let mut renderer = SceneRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let mut cam = Camera3D::for_box(box_arr, cfg.simulation.three_dimensions);
    cam.apply_preset(CameraPreset::Iso, box_arr, true);

    let _tmp_dir = tempfile::tempdir().unwrap();
    let out_path: PathBuf = _tmp_dir.path().join("hive_gpu_test_water.png");

    let visual = VisualOptions {
        color_mode: ColorMode::Type,
        colormap: Colormap::Inferno,
        show_bonds: true,
        show_box: true,
        show_grid: true,
        show_hidden_sites: true,
        show_trails: true,
        trail_length: 8,
        selected_orig_id: Some(0),
        brush_preview: Some(BrushPreview {
            active: true,
            mode: BrushMode::Attract,
            position: [24.0, 24.0, 24.0],
            radius: 10.0,
            strength: 2.0,
        }),
        ..Default::default()
    };

    renderer
        .render_to_png(&mut gpu, &cam, &visual, 640, 480, &out_path)
        .expect("render_to_png");

    let img = image::open(&out_path).expect("valid PNG").to_rgba8();
    assert_eq!(img.width(), 640);
    assert_eq!(img.height(), 480);

    // Verify rendered pixels differ meaningfully from background
    let bg = visual.background_color;
    let bg_r = (bg[0] * 255.0) as i32;
    let bg_g = (bg[1] * 255.0) as i32;
    let bg_b = (bg[2] * 255.0) as i32;
    let mut non_bg_pixels = 0usize;
    let mut bright_pixels = 0usize;
    for p in img.pixels() {
        let diff =
            (p[0] as i32 - bg_r).abs() + (p[1] as i32 - bg_g).abs() + (p[2] as i32 - bg_b).abs();
        if diff > 30 {
            non_bg_pixels += 1;
        }
        if p[0] > 120 || p[1] > 120 || p[2] > 120 {
            bright_pixels += 1;
        }
    }
    assert!(
        non_bg_pixels > 5_000 && bright_pixels > 500,
        "Rendered PNG appears blank/dark (non_bg={non_bg_pixels}, bright={bright_pixels})"
    );

    // Exercise all 7 color modes and all 6 colormaps in ortho + perspective
    let snap = gpu.readback_snapshot().expect("render snapshot");
    let order: Vec<f32> = vec![0.75; snap.len()];
    let clusters: Vec<i32> = (0..snap.len()).map(|i| (i % 5) as i32).collect();
    gpu.upload_order_params(&order);
    gpu.upload_clusters(&clusters);

    let dev = gpu.device().clone();
    let q = gpu.queue().clone();
    for (idx, &cmode) in ColorMode::ALL.iter().enumerate() {
        let cmap = Colormap::ALL[idx % Colormap::ALL.len()];
        let v = VisualOptions {
            color_mode: cmode,
            colormap: cmap,
            show_bonds: idx % 2 == 0,
            ..Default::default()
        };
        cam.orthographic = idx % 2 == 1;
        let mut enc = dev.create_command_encoder(&Default::default());
        renderer.render_to_offscreen(OffscreenRenderContext {
            device: &dev,
            queue: &q,
            encoder: &mut enc,
            sim: &mut gpu,
            camera: &cam,
            visual: &v,
            width: 320,
            height: 240,
            replay_trail_seed: None,
        });
        q.submit(Some(enc.finish()));
    }
    let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());
}

#[test]
fn snapshot_upload_matches_cpu_and_renders_png() {
    let yaml = include_str!("../../../../tests/fixtures/water_hexagonal_ice.yml");
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut cpu = CpuSimulation::new(&cfg, 42);
    cpu.step(60);
    let cpu_snap = cpu.snapshot();
    assert_eq!(cpu_snap.step, 60);

    let mut gpu =
        GpuSimulation::new_headless_from_snapshot(&cfg, &cpu_snap).expect("snapshot GPU init");
    assert_eq!(gpu.step_count(), cpu_snap.step);
    assert_eq!(gpu.sim_time(), cpu_snap.sim_time);
    assert_eq!(gpu.particle_count() as usize, cpu_snap.len());

    let cpu_stats = cpu.stats();
    let check_upload_stats = |gpu: &GpuSimulation| {
        let stats = gpu.readback_stats().unwrap();
        for (actual, expected) in [
            (stats.sum_v2, cpu_stats.sum_v2),
            (stats.sum_ke, cpu_stats.sum_ke),
            (stats.sum_pe, cpu_stats.sum_pe),
        ] {
            assert!((actual - expected).abs() < 1e-4 * expected.abs().max(1.0));
        }
        assert_eq!(stats.sum_virial, 0.0);
    };
    check_upload_stats(&gpu);
    gpu.step(1);
    gpu.upload_snapshot(&cpu_snap).unwrap();
    check_upload_stats(&gpu);

    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(gpu_snap.step, cpu_snap.step);
    assert_eq!(gpu_snap.sim_time, cpu_snap.sim_time);
    assert_eq!(gpu_snap.len(), cpu_snap.len());

    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }
    for g_idx in 0..gpu_snap.len() {
        let oid = gpu_snap.orig_ids[g_idx];
        let c_idx = cpu_by_orig[oid as usize];
        assert_eq!(gpu_snap.positions[g_idx], cpu_snap.positions[c_idx]);
        assert_eq!(gpu_snap.velocities[g_idx], cpu_snap.velocities[c_idx]);
        assert_eq!(gpu_snap.forces[g_idx], cpu_snap.forces[c_idx]);
        assert_eq!(
            gpu_snap.potential_energies[g_idx],
            cpu_snap.potential_energies[c_idx]
        );
        assert_eq!(
            gpu_snap.unwrapped_positions[g_idx],
            cpu_snap.unwrapped_positions[c_idx]
        );
        assert_eq!(gpu_snap.types[g_idx], cpu_snap.types[c_idx]);
    }

    let mut renderer = SceneRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let mut cam = Camera3D::for_box(box_arr, cfg.simulation.three_dimensions);
    cam.apply_preset(CameraPreset::Iso, box_arr, true);

    let _tmp_dir = tempfile::tempdir().unwrap();
    let out_path: PathBuf = _tmp_dir.path().join("hive_gpu_test_snapshot_water.png");

    let visual = VisualOptions {
        color_mode: ColorMode::Type,
        show_bonds: true,
        show_box: true,
        fog_strength: 0.14,
        ..Default::default()
    };
    renderer
        .render_to_png(&mut gpu, &cam, &visual, 640, 480, &out_path)
        .expect("render_to_png from snapshot");

    let img = image::open(&out_path).expect("valid PNG").to_rgba8();
    assert_eq!(img.width(), 640);
    assert_eq!(img.height(), 480);

    let bg = visual.background_color;
    let bg_r = (bg[0] * 255.0) as i32;
    let bg_g = (bg[1] * 255.0) as i32;
    let bg_b = (bg[2] * 255.0) as i32;
    let mut non_bg_pixels = 0usize;
    let mut bright_pixels = 0usize;
    for p in img.pixels() {
        let diff =
            (p[0] as i32 - bg_r).abs() + (p[1] as i32 - bg_g).abs() + (p[2] as i32 - bg_b).abs();
        if diff > 30 {
            non_bg_pixels += 1;
        }
        if p[0] > 120 || p[1] > 120 || p[2] > 120 {
            bright_pixels += 1;
        }
    }
    assert!(
        non_bg_pixels > 5_000 && bright_pixels > 500,
        "Snapshot-rendered PNG appears blank/dark (non_bg={non_bg_pixels}, bright={bright_pixels})"
    );

    // Verify subsequent GPU stepping remains valid after snapshot load
    gpu.step(1);
    assert_eq!(gpu.step_count(), cpu_snap.step + 1);
    let stepped = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(stepped.len(), cpu_snap.len());
    assert!(stepped
        .positions
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite())));

    // Verify zero-particle CPU snapshot renders cleanly
    let mut empty_cfg = cfg.clone();
    empty_cfg.simulation.count = 0;
    let empty_cpu = CpuSimulation::new(&empty_cfg, 1);
    let empty_snap = empty_cpu.snapshot();
    assert!(empty_snap.is_empty());

    let mut empty_gpu = GpuSimulation::new_headless_from_snapshot(&empty_cfg, &empty_snap)
        .expect("empty snapshot GPU init");
    let empty_path: PathBuf = _tmp_dir.path().join("hive_gpu_test_snapshot_empty.png");
    let mut empty_renderer =
        SceneRenderer::new(empty_gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    empty_renderer
        .render_to_png(&mut empty_gpu, &cam, &visual, 320, 240, &empty_path)
        .expect("render_to_png empty snapshot");
    let empty_img = image::open(&empty_path)
        .expect("valid empty PNG")
        .to_rgba8();
    assert_eq!(empty_img.width(), 320);
    assert_eq!(empty_img.height(), 240);
}

#[test]
fn snapshot_png_export_time_independent_of_cpu_steps() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.6
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let cam = Camera3D::for_box(box_arr, cfg.simulation.three_dimensions);
    let vis = VisualOptions::default();

    let mut cpu_short = CpuSimulation::new(&cfg, 7);
    cpu_short.step(10);
    let snap_short = cpu_short.snapshot();

    let mut cpu_long = CpuSimulation::new(&cfg, 7);
    cpu_long.step(400);
    let snap_long = cpu_long.snapshot();

    let _tmp_dir = tempfile::tempdir().unwrap();
    let out_short = _tmp_dir.path().join("hive_gpu_test_snap_short.png");
    let out_long = _tmp_dir.path().join("hive_gpu_test_snap_long.png");

    let t0 = std::time::Instant::now();
    let mut gpu_short =
        GpuSimulation::new_headless_from_snapshot(&cfg, &snap_short).expect("short snapshot init");
    let mut renderer_short =
        SceneRenderer::new(gpu_short.device(), wgpu::TextureFormat::Rgba8Unorm);
    renderer_short
        .render_to_png(&mut gpu_short, &cam, &vis, 256, 256, &out_short)
        .expect("short render");
    let short_dur = t0.elapsed();
    assert_eq!(gpu_short.step_count(), 10);

    let t1 = std::time::Instant::now();
    let mut gpu_long =
        GpuSimulation::new_headless_from_snapshot(&cfg, &snap_long).expect("long snapshot init");
    let mut renderer_long = SceneRenderer::new(gpu_long.device(), wgpu::TextureFormat::Rgba8Unorm);
    renderer_long
        .render_to_png(&mut gpu_long, &cam, &vis, 256, 256, &out_long)
        .expect("long render");
    let long_dur = t1.elapsed();
    assert_eq!(gpu_long.step_count(), 400);

    // 40x more CPU steps should not cause a proportional jump in snapshot upload + PNG export time.
    assert!(
        long_dur < short_dur * 5 + std::time::Duration::from_secs(2),
        "PNG export time grew unexpectedly with CPU steps: short={short_dur:?}, long={long_dur:?}"
    );
}

#[test]
fn live_radius_override_updates_impostor_sphere_and_picking() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 0.6, mass: 1.0, distribution: 1 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");
    let mut gpu = GpuSimulation::new_headless(&cfg, 11).expect("GPU headless init");
    let center = [10.0, 10.0, 10.0];
    let oid = gpu.spawn_particle(0, center, [0.0, 0.0, 0.0]);
    // Step 0 -> refresh grid & forces via a no-op-like initial step? No, spawn_particle sets grid_dirty;
    // run 1 step with zero velocity/forces so particle stays at center.
    gpu.step(1);

    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let mut cam = Camera3D::for_box(box_arr, true);
    cam.apply_preset(CameraPreset::FrontXZ, box_arr, true);
    let visual = VisualOptions {
        color_mode: ColorMode::Type,
        show_bonds: false,
        show_box: false,
        ..Default::default()
    };

    let mut renderer = SceneRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let _tmp_dir = tempfile::tempdir().unwrap();
    let small_path: PathBuf = _tmp_dir.path().join("hive_gpu_test_radius_small.png");
    let large_path: PathBuf = _tmp_dir.path().join("hive_gpu_test_radius_large.png");

    renderer
        .render_to_png(&mut gpu, &cam, &visual, 256, 256, &small_path)
        .expect("render small radius");
    let snap_small = gpu.readback_snapshot().expect("snap small");

    // Pick at screen center (hits small sphere) and off-center (misses small sphere, hits large sphere).
    assert_eq!(
        cam.pick_particle([0.5, 0.5], 1.0, &snap_small, &visual),
        Some(oid)
    );
    let off_center_uv = [0.56, 0.5];
    assert_eq!(
        cam.pick_particle(off_center_uv, 1.0, &snap_small, &visual),
        None,
        "off-center ray should miss r=0.6 sphere"
    );

    // Apply live radius override WITHOUT stepping.
    let mut overrides = RuntimeOverrides::default();
    overrides.params.insert("particles.A.radius".into(), 3.2);
    gpu.update_overrides(&overrides).unwrap();

    renderer
        .render_to_png(&mut gpu, &cam, &visual, 256, 256, &large_path)
        .expect("render large radius");
    let snap_large = gpu.readback_snapshot().expect("snap large");

    assert_eq!(
        cam.pick_particle(off_center_uv, 1.0, &snap_large, &visual),
        Some(oid),
        "off-center ray should hit r=3.2 sphere after live radius override"
    );

    let count_non_bg = |path: &PathBuf| -> usize {
        let img = image::open(path).expect("valid PNG").to_rgba8();
        let bg = visual.background_color;
        let bg_r = (bg[0] * 255.0) as i32;
        let bg_g = (bg[1] * 255.0) as i32;
        let bg_b = (bg[2] * 255.0) as i32;
        img.pixels()
            .filter(|p| {
                (p[0] as i32 - bg_r).abs() + (p[1] as i32 - bg_g).abs() + (p[2] as i32 - bg_b).abs()
                    > 30
            })
            .count()
    };

    let small_px = count_non_bg(&small_path);
    let large_px = count_non_bg(&large_path);
    assert!(
        small_px > 0 && large_px > small_px * 10,
        "expected impostor sphere area to grow significantly after live radius override: small={small_px} large={large_px}"
    );
}
