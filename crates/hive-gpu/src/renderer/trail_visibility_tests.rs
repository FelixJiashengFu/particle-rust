use crate::camera::Camera3D;
use crate::engine::GpuSimulation;
use crate::types::{
    ColorMode, PlotBrushMode, ScalarFilterMode, SceneBackground, TrailMetaGpu, VisualOptions,
    TRAIL_RING_SLOTS,
};

use super::targets::OFFSCREEN_COLOR_FORMAT;
use super::{SceneRenderer, TrailReplaySeed, TrailSeedKey};

fn make_two_species_trail_config() -> hive_core::ValidatedConfig {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.1
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff0000", radius: 0.25, distribution: 1 }
  Hidden: { color: "00ff00", radius: 0.0, distribution: 0 }
"#;
    hive_core::ValidatedConfig::try_from(
        hive_core::parse_yaml_config(yaml).expect("valid two-species trail yaml"),
    )
    .expect("validated two-species trail config")
}

fn base_trail_visual() -> VisualOptions {
    VisualOptions {
        show_trails: true,
        trail_length: 32,
        show_box: false,
        show_grid: false,
        background: SceneBackground::Solid,
        background_color: [0.0, 0.0, 0.0, 1.0],
        ..Default::default()
    }
}

fn count_non_bg_pixels(rgba: &[u8]) -> usize {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count()
}

fn trail_only_stats(with_trails: &[u8], without_trails: &[u8]) -> (usize, f32, f32, f32) {
    let mut count = 0usize;
    let (mut sr, mut sg, mut sb) = (0.0f32, 0.0f32, 0.0f32);
    for (a, b) in with_trails
        .as_chunks::<4>()
        .0
        .iter()
        .zip(without_trails.as_chunks::<4>().0.iter())
    {
        if a != b {
            count += 1;
            sr += a[0] as f32;
            sg += a[1] as f32;
            sb += a[2] as f32;
        }
    }
    let denom = count.max(1) as f32;
    (count, sr / denom, sg / denom, sb / denom)
}

#[test]
fn gpu_trails_cull_hidden_particles_while_paused_across_all_filters() {
    let cfg = make_two_species_trail_config();
    let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 42) else {
        eprintln!("Skipping GPU trail visibility test: no wgpu adapter available");
        return;
    };
    let device = sim.device().clone();
    let mut renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let mut ref_renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let camera = Camera3D::for_box([40.0, 40.0, 0.0], false);
    let visual = base_trail_visual();
    let visual_no_trails = VisualOptions {
        show_trails: false,
        ..visual
    };

    sim.spawn_particle(0, [5.0, 20.0, 0.0], [15.0, 0.0, 0.0]);
    let _ = renderer
        .render_to_rgba(&mut sim, &camera, &visual, 256, 256)
        .expect("initial frame");
    let mut baseline = Vec::new();
    for _ in 0..8 {
        sim.step(1);
        baseline = renderer
            .render_to_rgba(&mut sim, &camera, &visual, 256, 256)
            .expect("stepped frame");
    }
    let ref_baseline = ref_renderer
        .render_to_rgba(&mut sim, &camera, &visual_no_trails, 256, 256)
        .expect("ref baseline");
    let (diff_cnt, mean_r, _mean_g, mean_b) = trail_only_stats(&baseline, &ref_baseline);
    assert!(
        diff_cnt > 20,
        "expected visible trail pixels, got {diff_cnt}"
    );
    assert!(
        mean_r > mean_b * 2.0,
        "expected red species-tinted trail, got r={mean_r:.1}, b={mean_b:.1}"
    );
    let dispatches_before_pause = renderer.frame_stats().trail_update_dispatch_count;

    // 1. Species mask hide (paused)
    let hidden_species = VisualOptions {
        species_visibility_mask: !1u64,
        ..visual
    };
    let img = renderer
        .render_to_rgba(&mut sim, &camera, &hidden_species, 256, 256)
        .expect("species hidden");
    assert_eq!(count_non_bg_pixels(&img), 0, "species mask must hide trail");

    // 2. Slab slice hide (paused)
    let hidden_slab = VisualOptions {
        slab_axis_mask: 1,
        slab_min: [30.0, 0.0, 0.0],
        slab_max: [40.0, 40.0, 40.0],
        ..visual
    };
    let img = renderer
        .render_to_rgba(&mut sim, &camera, &hidden_slab, 256, 256)
        .expect("slab hidden");
    assert_eq!(count_non_bg_pixels(&img), 0, "slab slice must hide trail");

    // 3. Cluster filter hide: noise + isolate mismatch (paused)
    let hide_noise = VisualOptions {
        hide_cluster_noise: true,
        ..visual
    };
    let img = renderer
        .render_to_rgba(&mut sim, &camera, &hide_noise, 256, 256)
        .expect("cluster noise hidden");
    assert_eq!(
        count_non_bg_pixels(&img),
        0,
        "hide_cluster_noise must hide trail"
    );

    sim.upload_clusters(&[2]);
    let isolate_other = VisualOptions {
        isolate_cluster_id: Some(1),
        ..visual
    };
    let img = renderer
        .render_to_rgba(&mut sim, &camera, &isolate_other, 256, 256)
        .expect("cluster isolate mismatch");
    assert_eq!(
        count_non_bg_pixels(&img),
        0,
        "isolate_cluster_id mismatch must hide trail"
    );

    let isolate_match = VisualOptions {
        isolate_cluster_id: Some(2),
        ..visual
    };
    let img = renderer
        .render_to_rgba(&mut sim, &camera, &isolate_match, 256, 256)
        .expect("cluster isolate match");
    let (iso_cnt, _, _, _) = trail_only_stats(&img, &ref_baseline);
    assert!(
        iso_cnt > 20,
        "matching cluster must restore trail, got {iso_cnt}"
    );

    // 4. Scalar hide (paused, particle speed is 15.0 > 5.0)
    let scalar_hide = VisualOptions {
        scalar_filter_mode: ScalarFilterMode::Hide,
        scalar_filter_metric: ColorMode::Speed,
        scalar_filter_min: 0.0,
        scalar_filter_max: 5.0,
        ..visual
    };
    let img = renderer
        .render_to_rgba(&mut sim, &camera, &scalar_hide, 256, 256)
        .expect("scalar hidden");
    assert_eq!(count_non_bg_pixels(&img), 0, "scalar Hide must hide trail");
    assert_eq!(
        renderer.frame_stats().trail_update_dispatch_count,
        dispatches_before_pause,
        "paused visibility edits must not dispatch ring-buffer position appends"
    );

    // 5. Zero-radius hidden site (species 1 has radius 0.0)
    let mut zero_sim = GpuSimulation::new_headless(&cfg, 99).expect("zero-radius sim");
    let zero_dev = zero_sim.device().clone();
    let mut zero_renderer = SceneRenderer::new(&zero_dev, OFFSCREEN_COLOR_FORMAT);
    let mut zero_ref = SceneRenderer::new(&zero_dev, OFFSCREEN_COLOR_FORMAT);
    let show_hidden_vis = VisualOptions {
        show_hidden_sites: true,
        ..visual
    };
    let show_hidden_no_trails = VisualOptions {
        show_trails: false,
        ..show_hidden_vis
    };
    zero_sim.spawn_particle(1, [5.0, 20.0, 0.0], [15.0, 0.0, 0.0]);
    let _ = zero_renderer
        .render_to_rgba(&mut zero_sim, &camera, &show_hidden_vis, 256, 256)
        .expect("zero-radius init");
    let mut shown_hidden_img = Vec::new();
    for _ in 0..8 {
        zero_sim.step(1);
        shown_hidden_img = zero_renderer
            .render_to_rgba(&mut zero_sim, &camera, &show_hidden_vis, 256, 256)
            .expect("zero-radius step");
    }
    let ref_shown_hidden = zero_ref
        .render_to_rgba(&mut zero_sim, &camera, &show_hidden_no_trails, 256, 256)
        .expect("zero-radius ref");
    let (zh_cnt, _, _, _) = trail_only_stats(&shown_hidden_img, &ref_shown_hidden);
    assert!(
        zh_cnt > 20,
        "zero-radius site should draw trail when show_hidden_sites=true"
    );

    // Toggle show_hidden_sites off while paused -> zero pixels
    let hide_zero_vis = VisualOptions {
        show_hidden_sites: false,
        ..visual
    };
    let img = zero_renderer
        .render_to_rgba(&mut zero_sim, &camera, &hide_zero_vis, 256, 256)
        .expect("zero-radius hidden while paused");
    assert_eq!(
        count_non_bg_pixels(&img),
        0,
        "zero-radius hidden site must draw zero trail pixels"
    );
}

#[test]
fn gpu_trails_match_dimmed_and_plot_brushed_particle_colors() {
    let cfg = make_two_species_trail_config();
    let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 7) else {
        eprintln!("Skipping GPU trail dimming test: no wgpu adapter available");
        return;
    };
    let device = sim.device().clone();
    let mut renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let mut ref_renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let camera = Camera3D::for_box([40.0, 40.0, 0.0], false);
    let visual = base_trail_visual();

    sim.spawn_particle(0, [5.0, 20.0, 0.0], [15.0, 0.0, 0.0]);
    let _ = renderer
        .render_to_rgba(&mut sim, &camera, &visual, 256, 256)
        .expect("init");
    let mut normal = Vec::new();
    for _ in 0..8 {
        sim.step(1);
        normal = renderer
            .render_to_rgba(&mut sim, &camera, &visual, 256, 256)
            .expect("step");
    }
    let no_trails = VisualOptions {
        show_trails: false,
        ..visual
    };
    let ref_normal = ref_renderer
        .render_to_rgba(&mut sim, &camera, &no_trails, 256, 256)
        .expect("ref normal");
    let (norm_cnt, norm_r, _, _) = trail_only_stats(&normal, &ref_normal);
    assert!(
        norm_cnt > 20 && norm_r > 40.0,
        "expected bright red trail: cnt={norm_cnt}, r={norm_r}"
    );

    // Scalar-dimmed while paused
    let scalar_dim = VisualOptions {
        scalar_filter_mode: ScalarFilterMode::Dim,
        scalar_filter_metric: ColorMode::Speed,
        scalar_filter_min: 0.0,
        scalar_filter_max: 5.0,
        ..visual
    };
    let scalar_dim_no_trails = VisualOptions {
        show_trails: false,
        ..scalar_dim
    };
    let dim_img = renderer
        .render_to_rgba(&mut sim, &camera, &scalar_dim, 256, 256)
        .expect("scalar dim");
    let ref_dim = ref_renderer
        .render_to_rgba(&mut sim, &camera, &scalar_dim_no_trails, 256, 256)
        .expect("ref scalar dim");
    let (dim_cnt, dim_r, _, _) = trail_only_stats(&dim_img, &ref_dim);
    assert!(
        dim_cnt > 15,
        "scalar-dimmed trail must remain visible, got {dim_cnt}"
    );
    assert!(
        dim_r < norm_r * 0.5,
        "scalar-dimmed trail must be dimmer than normal: dim_r={dim_r:.1}, norm_r={norm_r:.1}"
    );

    // Plot-brushed (unmatched -> dimmed) while paused
    let brush_dim = VisualOptions {
        plot_brush_mode: PlotBrushMode::Speed,
        plot_brush_min: 0.0,
        plot_brush_max: 5.0,
        ..visual
    };
    let brush_dim_no_trails = VisualOptions {
        show_trails: false,
        ..brush_dim
    };
    let bdim_img = renderer
        .render_to_rgba(&mut sim, &camera, &brush_dim, 256, 256)
        .expect("brush dim");
    let ref_bdim = ref_renderer
        .render_to_rgba(&mut sim, &camera, &brush_dim_no_trails, 256, 256)
        .expect("ref brush dim");
    let (bdim_cnt, bdim_r, _, _) = trail_only_stats(&bdim_img, &ref_bdim);
    assert!(
        bdim_cnt > 15,
        "unbrushed trail must remain visible, got {bdim_cnt}"
    );
    assert!(
        (bdim_r - dim_r).abs() < 2.0,
        "plot-brushed dim ({bdim_r:.1}) should match scalar-dimmed ({dim_r:.1})"
    );

    // Plot-brushed (matched -> full brightness) while paused
    let brush_match = VisualOptions {
        plot_brush_mode: PlotBrushMode::Speed,
        plot_brush_min: 10.0,
        plot_brush_max: 20.0,
        ..visual
    };
    let brush_match_no_trails = VisualOptions {
        show_trails: false,
        ..brush_match
    };
    let bmatch_img = renderer
        .render_to_rgba(&mut sim, &camera, &brush_match, 256, 256)
        .expect("brush match");
    let ref_bmatch = ref_renderer
        .render_to_rgba(&mut sim, &camera, &brush_match_no_trails, 256, 256)
        .expect("ref brush match");
    let (bmatch_cnt, bmatch_r, _, _) = trail_only_stats(&bmatch_img, &ref_bmatch);
    assert!(bmatch_cnt > 20);
    assert!(
        (bmatch_r - norm_r).abs() < 2.0,
        "matched plot-brush trail ({bmatch_r:.1}) should restore full brightness ({norm_r:.1})"
    );
}

#[test]
fn gpu_trails_replay_seed_renders_first_frame_preserves_across_orbits_and_wraps() {
    let cfg = make_two_species_trail_config();
    let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 13) else {
        eprintln!("Skipping GPU replay seed test: no wgpu adapter available");
        return;
    };
    let device = sim.device().clone();
    let mut renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let mut ref_renderer = SceneRenderer::new(&device, OFFSCREEN_COLOR_FORMAT);
    let mut camera = Camera3D::for_box([40.0, 40.0, 0.0], false);
    let visual = base_trail_visual();
    let no_trails = VisualOptions {
        show_trails: false,
        ..visual
    };

    sim.spawn_particle(0, [25.0, 20.0, 0.0], [0.0, 0.0, 0.0]);
    let mut positions = vec![[0.0f32; 4]; TRAIL_RING_SLOTS as usize];
    for (slot, x) in [5.0f32, 9.0, 13.0, 17.0, 21.0, 25.0]
        .into_iter()
        .enumerate()
    {
        positions[slot] = [x, 20.0, 0.0, 1.0];
    }
    let seed = TrailReplaySeed {
        key: TrailSeedKey {
            history_revision: 1,
            cursor: 5,
            trail_length: 32,
        },
        capacity: 1,
        meta: vec![TrailMetaGpu {
            head: 6,
            count: 6,
            _pad0: 0,
            _pad1: 0,
        }],
        positions,
    };

    // First frame renders multi-segment trails immediately.
    let first = renderer
        .render_to_rgba_with_trail_seed(&mut sim, &camera, &visual, 256, 256, Some(&seed))
        .expect("first replay frame");
    let ref_img = ref_renderer
        .render_to_rgba(&mut sim, &camera, &no_trails, 256, 256)
        .expect("ref replay frame");
    let (cnt, _, _, _) = trail_only_stats(&first, &ref_img);
    assert!(
        cnt > 20,
        "expected seeded replay trail on first frame, got {cnt}"
    );
    assert_eq!(renderer.frame_stats().trail_seed_upload_count, 1);
    assert_eq!(renderer.frame_stats().trail_update_dispatch_count, 0);

    // Static camera orbits with the same seed key never re-upload.
    for _ in 0..4 {
        camera.orbit(0.05, 0.0);
        let _ = renderer
            .render_to_rgba_with_trail_seed(&mut sim, &camera, &visual, 256, 256, Some(&seed))
            .expect("orbit frame");
    }
    assert_eq!(renderer.frame_stats().trail_seed_upload_count, 1);

    // Same seed key survives a buffer_generation bump without wiping trails.
    let snap = sim.readback_snapshot().expect("readback");
    sim.upload_snapshot(&snap).expect("re-upload same snapshot");
    let cam_reset = Camera3D::for_box([40.0, 40.0, 0.0], false);
    let after_gen = renderer
        .render_to_rgba_with_trail_seed(&mut sim, &cam_reset, &visual, 256, 256, Some(&seed))
        .expect("post-gen-bump frame");
    let (cnt_after, _, _, _) = trail_only_stats(&after_gen, &ref_img);
    assert!(
        cnt_after > 20,
        "matching replay seed must survive buffer_generation bump"
    );
    assert_eq!(renderer.frame_stats().trail_seed_upload_count, 1);

    // Periodic wrap jump suppression works identically for replay-seeded trails.
    let mut wrap_snap = sim.readback_snapshot().expect("wrap readback");
    wrap_snap.positions[0] = [1.0, 20.0, 0.0];
    sim.upload_snapshot(&wrap_snap).expect("upload wrap snap");
    let mut wrap_positions = vec![[0.0f32; 4]; TRAIL_RING_SLOTS as usize];
    wrap_positions[0] = [39.0, 20.0, 0.0, 1.0];
    wrap_positions[1] = [1.0, 20.0, 0.0, 1.0];
    let wrap_seed = TrailReplaySeed {
        key: TrailSeedKey {
            history_revision: 2,
            cursor: 1,
            trail_length: 32,
        },
        capacity: 1,
        meta: vec![TrailMetaGpu {
            head: 2,
            count: 2,
            _pad0: 0,
            _pad1: 0,
        }],
        positions: wrap_positions,
    };
    let wrapped = renderer
        .render_to_rgba_with_trail_seed(&mut sim, &cam_reset, &visual, 256, 256, Some(&wrap_seed))
        .expect("wrapped replay frame");
    let mut center_non_bg = 0usize;
    for y in 0..256usize {
        for x in 96..160usize {
            let off = (y * 256 + x) * 4;
            if wrapped[off] != 0 || wrapped[off + 1] != 0 || wrapped[off + 2] != 0 {
                center_non_bg += 1;
            }
        }
    }
    assert_eq!(
        center_non_bg, 0,
        "replay-seeded periodic wrap segment must be suppressed"
    );
}
