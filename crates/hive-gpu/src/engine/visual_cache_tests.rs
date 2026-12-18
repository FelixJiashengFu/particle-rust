use hive_core::{
    parse_yaml_config, BoundaryMode, ParticleSnapshot, RuntimeOverrides, ValidatedConfig,
};

use crate::types::{
    ColorMode, Colormap, PlotBrushMode, ScalarFilterMode, VisualOptions, VisualUniformsGpu,
};

use super::visual_cache::{BondPassKey, ColorPassKey, VisualPassStats};
use super::GpuSimulation;

fn make_bonded_test_config(count: u32) -> ValidatedConfig {
    let yaml = format!(
        r#"
simulation:
  count: {count}
  minGridSize: 6.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 24, height: 24, depth: 24 }}
particles:
  A: {{ color: "ff5533", radius: 0.8, mass: 1.0, distribution: 1 }}
  B: {{ color: "3388ff", radius: 0.8, mass: 1.0, distribution: 1 }}
bond_rules:
  - pair: "A-A"
    cutoff: 4.0
    radius: 0.18
    style: solid
"#
    );
    ValidatedConfig::try_from(parse_yaml_config(&yaml).expect("valid yaml"))
        .expect("validated config")
}

fn make_bonded_snapshot(positions: &[[f32; 3]], step: u64) -> ParticleSnapshot {
    let n = positions.len();
    ParticleSnapshot {
        positions: positions.to_vec(),
        velocities: (0..n).map(|i| [0.5 + i as f32, 0.0, 0.0]).collect(),
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        unwrapped_positions: positions.to_vec(),
        types: vec![0; n],
        orig_ids: (0..n as u32).collect(),
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step,
        sim_time: step as f64 * 0.002,
        box_size: [24.0, 24.0, 24.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![0.8, 0.8].into(),
    }
}

fn run_encode_once(sim: &mut GpuSimulation, visual: &VisualOptions, cam_distance: f32) {
    let device = sim.device().clone();
    let queue = sim.queue().clone();
    let mut encoder = device.create_command_encoder(&Default::default());
    sim.encode_color_and_bonds(&mut encoder, visual, cam_distance);
    queue.submit(Some(encoder.finish()));
}

#[test]
fn split_color_and_bond_keys_exclude_unrelated_fields_and_handle_nan() {
    let base = VisualOptions {
        color_mode: ColorMode::Speed,
        colormap: Colormap::Viridis,
        show_bonds: true,
        color_range_min: Some(f32::NAN),
        color_range_max: Some(1.0),
        ..Default::default()
    };
    let vis_base = VisualUniformsGpu::from_options(&base, 50.0);

    // Identical NaN fields produce equal keys and equal raw bytes.
    let vis_same = VisualUniformsGpu::from_options(&base, 50.0);
    assert_eq!(bytemuck::bytes_of(&vis_base), bytemuck::bytes_of(&vis_same));
    assert_eq!(
        ColorPassKey::from_packed(1, 10, &vis_base),
        ColorPassKey::from_packed(1, 10, &vis_same)
    );
    assert_eq!(
        BondPassKey::from_packed(1, 10, true, &vis_base),
        BondPassKey::from_packed(1, 10, true, &vis_same)
    );

    // Render-only changes (lighting, fog, sphere_scale, bg_color, selection, cam_distance)
    // do not change either color or bond pass keys.
    let render_only = VisualOptions {
        ambient: 0.75,
        fog_strength: 0.6,
        sphere_scale: 1.8,
        background_color: [0.2, 0.3, 0.4, 1.0],
        selected_orig_id: Some(3),
        ..base
    };
    let vis_render_only = VisualUniformsGpu::from_options(&render_only, 125.0);
    assert_ne!(
        bytemuck::bytes_of(&vis_base),
        bytemuck::bytes_of(&vis_render_only)
    );
    assert_eq!(
        ColorPassKey::from_packed(1, 10, &vis_base),
        ColorPassKey::from_packed(1, 10, &vis_render_only)
    );
    assert_eq!(
        BondPassKey::from_packed(1, 10, true, &vis_base),
        BondPassKey::from_packed(1, 10, true, &vis_render_only)
    );

    // Colormap, color_mode, manual range, plot brush, and scalar-dim changes dirty color only.
    let color_only = VisualOptions {
        color_mode: ColorMode::Force,
        colormap: Colormap::Plasma,
        color_range_min: Some(0.2),
        color_range_max: Some(2.5),
        plot_brush_mode: PlotBrushMode::Speed,
        plot_brush_min: 0.1,
        plot_brush_max: 1.5,
        scalar_filter_mode: ScalarFilterMode::Dim,
        scalar_filter_min: 0.2,
        scalar_filter_max: 0.8,
        ..base
    };
    let vis_color_only = VisualUniformsGpu::from_options(&color_only, 50.0);
    assert_ne!(
        ColorPassKey::from_packed(1, 10, &vis_base),
        ColorPassKey::from_packed(1, 10, &vis_color_only)
    );
    assert_eq!(
        BondPassKey::from_packed(1, 10, true, &vis_base),
        BondPassKey::from_packed(1, 10, true, &vis_color_only)
    );

    // Bond radius scale dirties bonds only, not colors.
    let bond_rad = VisualOptions {
        bond_radius_scale: 2.0,
        ..base
    };
    let vis_bond_rad = VisualUniformsGpu::from_options(&bond_rad, 50.0);
    assert_eq!(
        ColorPassKey::from_packed(1, 10, &vis_base),
        ColorPassKey::from_packed(1, 10, &vis_bond_rad)
    );
    assert_ne!(
        BondPassKey::from_packed(1, 10, true, &vis_base),
        BondPassKey::from_packed(1, 10, true, &vis_bond_rad)
    );

    // Scalar Hide mode dirties both color and bond keys because it culls via alpha.
    let scalar_hide = VisualOptions {
        scalar_filter_mode: ScalarFilterMode::Hide,
        scalar_filter_min: 0.1,
        scalar_filter_max: 0.9,
        ..base
    };
    let vis_hide = VisualUniformsGpu::from_options(&scalar_hide, 50.0);
    assert_ne!(
        ColorPassKey::from_packed(1, 10, &vis_base),
        ColorPassKey::from_packed(1, 10, &vis_hide)
    );
    assert_ne!(
        BondPassKey::from_packed(1, 10, true, &vis_base),
        BondPassKey::from_packed(1, 10, true, &vis_hide)
    );
}

#[test]
fn encode_color_and_bonds_skips_redundant_passes_and_handles_toggles() {
    let cfg = make_bonded_test_config(0);
    let snap = make_bonded_snapshot(
        &[
            [6.0, 6.0, 6.0],
            [8.0, 6.0, 6.0],
            [10.0, 6.0, 6.0],
            [12.0, 6.0, 6.0],
        ],
        1,
    );
    let Ok(mut sim) = GpuSimulation::new_headless_from_snapshot(&cfg, &snap) else {
        eprintln!("Skipping visual cache GPU test: no wgpu adapter available");
        return;
    };

    let base_visual = VisualOptions {
        color_mode: ColorMode::Speed,
        colormap: Colormap::Inferno,
        show_bonds: true,
        ..Default::default()
    };

    // First call populates visual_uniforms, grid, minmax, colors, and bonds.
    let (colors_initial, bonds_initial) = sim
        .evaluate_visual_readback(&base_visual)
        .expect("initial readback");
    assert_eq!(colors_initial.len(), 4);
    assert!(
        bonds_initial >= 3,
        "expected >= 3 bonds, got {bonds_initial}"
    );
    let stats = sim.visual_pass_stats();
    assert_eq!(stats.visual_uniform_uploads, 1);
    assert_eq!(stats.uniform_static_uploads, 1);
    assert_eq!(stats.uniform_ring_uploads, 1);
    assert_eq!(stats.color_pass_dispatches, 1);
    assert_eq!(stats.minmax_dispatches, 1);
    assert_eq!(stats.bond_reset_dispatches, 1);
    assert_eq!(stats.bond_extract_dispatches, 1);

    // Repeated paused frames upload nothing and dispatch nothing while preserving readbacks.
    sim.reset_visual_pass_stats();
    for _ in 0..3 {
        let (colors_repeat, bonds_repeat) = sim
            .evaluate_visual_readback(&base_visual)
            .expect("repeat readback");
        assert_eq!(colors_repeat, colors_initial);
        assert_eq!(bonds_repeat, bonds_initial);
    }
    assert_eq!(sim.visual_pass_stats(), VisualPassStats::default());

    // Zoom (cam_distance) and lighting changes upload ONLY visual_uniforms.
    sim.reset_visual_pass_stats();
    let lit_visual = VisualOptions {
        ambient: 0.65,
        fog_strength: 0.4,
        selected_orig_id: Some(1),
        ..base_visual
    };
    run_encode_once(&mut sim, &lit_visual, 95.0);
    assert_eq!(
        sim.visual_pass_stats(),
        VisualPassStats {
            visual_uniform_uploads: 1,
            ..Default::default()
        }
    );

    // Colormap change reruns colors only and skips extract_bonds.
    sim.reset_visual_pass_stats();
    let cmap_visual = VisualOptions {
        colormap: Colormap::Viridis,
        ..lit_visual
    };
    let (colors_viridis, bonds_viridis) = sim
        .evaluate_visual_readback(&cmap_visual)
        .expect("viridis readback");
    assert_ne!(colors_viridis, colors_initial);
    assert_eq!(bonds_viridis, bonds_initial);
    assert_eq!(
        sim.visual_pass_stats(),
        VisualPassStats {
            visual_uniform_uploads: 1,
            uniform_static_uploads: 1,
            color_pass_dispatches: 1,
            minmax_dispatches: 1,
            ..Default::default()
        }
    );

    // Toggling show_bonds true -> false runs reset_bond_indirect once so readback sees 0 bonds.
    sim.reset_visual_pass_stats();
    let no_bonds_visual = VisualOptions {
        show_bonds: false,
        ..cmap_visual
    };
    let (_, bonds_off) = sim
        .evaluate_visual_readback(&no_bonds_visual)
        .expect("bonds off readback");
    assert_eq!(bonds_off, 0);
    assert_eq!(
        sim.visual_pass_stats(),
        VisualPassStats {
            visual_uniform_uploads: 1,
            uniform_static_uploads: 1,
            bond_reset_dispatches: 1,
            ..Default::default()
        }
    );

    // Subsequent frame with show_bonds=false does zero work.
    sim.reset_visual_pass_stats();
    let (_, bonds_off_repeat) = sim
        .evaluate_visual_readback(&no_bonds_visual)
        .expect("bonds off repeat");
    assert_eq!(bonds_off_repeat, 0);
    assert_eq!(sim.visual_pass_stats(), VisualPassStats::default());

    // Clearing particles to 0 runs reset_bond_indirect once, then caches empty state.
    let empty_snap = make_bonded_snapshot(&[], 2);
    sim.upload_snapshot(&empty_snap).expect("upload empty");
    sim.reset_visual_pass_stats();
    let (empty_colors, empty_bonds) = sim
        .evaluate_visual_readback(&base_visual)
        .expect("empty readback");
    assert!(empty_colors.is_empty());
    assert_eq!(empty_bonds, 0);
    assert_eq!(
        sim.visual_pass_stats(),
        VisualPassStats {
            visual_uniform_uploads: 1,
            bond_reset_dispatches: 1,
            ..Default::default()
        }
    );
    sim.reset_visual_pass_stats();
    let (_, empty_bonds_repeat) = sim
        .evaluate_visual_readback(&base_visual)
        .expect("empty repeat");
    assert_eq!(empty_bonds_repeat, 0);
    assert_eq!(sim.visual_pass_stats(), VisualPassStats::default());
}

#[test]
fn every_gpu_mutator_invalidates_visual_cache() {
    let cfg = make_bonded_test_config(0);
    let snap = make_bonded_snapshot(&[[6.0, 6.0, 6.0], [8.0, 6.0, 6.0]], 1);
    let Ok(mut sim) = GpuSimulation::new_headless_from_snapshot(&cfg, &snap) else {
        eprintln!("Skipping mutator invalidation GPU test: no wgpu adapter available");
        return;
    };

    let visual = VisualOptions {
        color_mode: ColorMode::OrderParam,
        show_bonds: true,
        ..Default::default()
    };
    let _ = sim.evaluate_visual_readback(&visual).expect("warmup");

    // 1. step() invalidates color/bond passes without clearing visual_uniforms.
    sim.step(1);
    sim.reset_visual_pass_stats();
    let _ = sim.evaluate_visual_readback(&visual).expect("after step");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 0);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 2. update_overrides() no-op keeps cache warm; real override invalidates.
    let same_ov = sim.overrides().clone();
    sim.update_overrides(&same_ov).expect("noop override");
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after noop override");
    assert_eq!(sim.visual_pass_stats(), VisualPassStats::default());

    let mut changed_ov = RuntimeOverrides::default();
    changed_ov.sim.dt = Some(0.001);
    sim.update_overrides(&changed_ov).expect("real override");
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after real override");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 0);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 3. upload_order_params() invalidates cache.
    sim.upload_order_params(&[0.2, 0.9]);
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after order params");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 0);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 4. upload_clusters() invalidates cache.
    sim.upload_clusters(&[0, 1]);
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after clusters");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 0);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 5. spawn_particle() invalidates cache and clears visual_uniforms (including on growth).
    let cap_before = sim.particle_cap();
    for i in 0..=cap_before {
        sim.spawn_particle(0, [10.0 + (i % 5) as f32 * 0.5, 10.0, 10.0], [0.0; 3]);
    }
    assert!(sim.particle_cap() > cap_before, "expected buffer growth");
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after spawn growth");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 1);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 6. upload_snapshot() invalidates cache and clears visual_uniforms.
    sim.upload_snapshot(&snap).expect("upload_snapshot");
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after upload_snapshot");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 1);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 7. reload_config() invalidates cache and clears visual_uniforms.
    let cfg_four = make_bonded_test_config(4);
    sim.reload_config(&cfg_four, 7).expect("reload_config");
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after reload_config");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 1);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);

    // 8. reload_config_with_snapshot() invalidates cache and clears visual_uniforms.
    sim.reload_config_with_snapshot(&cfg, &RuntimeOverrides::default(), &snap)
        .expect("reload_config_with_snapshot");
    sim.reset_visual_pass_stats();
    let _ = sim
        .evaluate_visual_readback(&visual)
        .expect("after reload_config_with_snapshot");
    assert_eq!(sim.visual_pass_stats().visual_uniform_uploads, 1);
    assert_eq!(sim.visual_pass_stats().color_pass_dispatches, 1);
    assert_eq!(sim.visual_pass_stats().bond_extract_dispatches, 1);
}
