#[allow(unused_imports)]
use std::fs;
#[allow(unused_imports)]
use std::path::PathBuf;

#[allow(unused_imports)]
use hive_analytics::{
    read_extended_xyz_frames, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    OrderCutoffCache, RunProvenance, ThermoHistory,
};
#[allow(unused_imports)]
use hive_core::{
    builtin_presets, parse_yaml_config, serialize_yaml_config, CpuSimulation, RuntimeOverrides,
};

#[allow(unused_imports)]
use super::super::driver::{expected_thermo_samples, resolve_thermo_stride};
#[allow(unused_imports)]
use super::super::export::ComputedObservables;
#[allow(unused_imports)]
use super::super::{
    cmd_analyze, cmd_bench, cmd_render, cmd_run, drive_headless_simulation, HeadlessDriverOptions,
    SimBackend,
};
#[allow(unused_imports)]
use super::{cpu_run_args, gzip_stored, tiny_yaml_config, SMALL_TEST_CONFIG_YAML};
#[allow(unused_imports)]
use crate::choices::{BackdropChoice, CameraPresetChoice, ColorModeChoice, ColormapChoice};
#[allow(unused_imports)]
use crate::cli::{
    AnalyzeArgs, BackendChoice, BenchArgs, ConfigSourceArgs, FrameSelector, RenderArgs, RunArgs,
};
#[allow(unused_imports)]
use crate::export_helpers::{APP_VERSION, EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};

#[test]
fn cmd_run_xyz_include_analytics_roundtrip() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");
    let xyz_with = dir.path().join("with_analytics.xyz");
    let mut args_with = cpu_run_args(cfg_path.clone(), 15, dir.path().join("unused1.json"));
    args_with.out_json = None;
    args_with.out_xyz = Some(xyz_with.clone());
    args_with.xyz_every = Some(5);
    args_with.xyz_include_analytics = true;
    cmd_run(args_with).expect("cmd_run with --xyz-include-analytics");
    let frames_with = read_extended_xyz_frames(&xyz_with).expect("read xyz with analytics");
    assert_eq!(
        frames_with.len(),
        4,
        "expected frames at steps 0, 5, 10, 15"
    );
    for (idx, frame) in frames_with.iter().enumerate() {
        assert!(
            frame.order_complete,
            "frame {idx} should have order_complete == true"
        );
        assert!(frame.order.is_some(), "frame {idx} should have order data");
    }
    let raw_with = fs::read_to_string(&xyz_with).expect("read raw xyz");
    assert_eq!(
        raw_with.matches("cluster_id:I:1").count(),
        4,
        "every exported frame should include cluster_id column"
    );
    // Default (xyz_include_analytics = false) omits order and cluster columns on periodic frames
    let xyz_without = dir.path().join("without_analytics.xyz");
    let mut args_without = cpu_run_args(cfg_path, 15, dir.path().join("unused2.json"));
    args_without.out_json = None;
    args_without.out_xyz = Some(xyz_without.clone());
    args_without.xyz_every = Some(5);
    args_without.xyz_include_analytics = false;
    cmd_run(args_without).expect("cmd_run without --xyz-include-analytics");
    let frames_without =
        read_extended_xyz_frames(&xyz_without).expect("read xyz without analytics");
    assert_eq!(frames_without.len(), 4);
    assert!(frames_without.iter().all(|f| !f.order_complete));
}

#[test]
fn cmd_analyze_xyz_and_xyz_gz_roundtrip_and_frame_selection() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");
    let xyz_path = dir.path().join("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path.clone(), 20, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = true;
    cmd_run(run_args).expect("generate multi-frame trajectory");
    // Write gzipped copy (.xyz.gz)
    let gz_path = dir.path().join("traj.xyz.gz");
    let xyz_bytes = fs::read(&xyz_path).expect("read xyz bytes");
    fs::write(&gz_path, gzip_stored(&xyz_bytes)).expect("write xyz.gz");
    // 1. Analyze plain .xyz with inferred config and full bundle directory
    let bundle_dir = dir.path().join("bundle_xyz");
    cmd_analyze(AnalyzeArgs {
        trajectory: xyz_path.clone(),
        config: None,
        preset: None,
        frame: FrameSelector::Last,
        start_step: None,
        stop_step: None,
        out_csv: None,
        out_json: None,
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: Some(bundle_dir.clone()),
        include_curves: true,
        analysis: crate::cli::WindowFractionArgs {
            equilibration_discard: 0.25,
            msd_fit_skip: 0.3,
        },
        analytics: Default::default(),
        materials: Default::default(),
    })
    .expect("analyze plain .xyz");

    let summary_xyz: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(bundle_dir.join("summary.json")).expect("read bundle summary"),
    )
    .expect("parse bundle summary");
    assert_eq!(summary_xyz["schema_version"], "2.0.0");
    assert_eq!(summary_xyz["step"], 20);
    assert_eq!(
        summary_xyz["provenance"]["kinetic_only_pressure_through_step"],
        20
    );
    assert_eq!(summary_xyz["thermodynamics"]["samples_recorded"], 5);
    assert_eq!(summary_xyz["msd"]["samples_recorded"], 5);
    assert_eq!(summary_xyz["order_history"]["samples_recorded"], 5);
    for file in [
        "manifest.json",
        "summary.json",
        "thermodynamics.csv",
        "velocity_histogram.csv",
        "rdf.csv",
        "structure_factor.csv",
        "msd.csv",
        "order_history.csv",
        "density_profile.csv",
        "clusters.csv",
    ] {
        assert!(
            bundle_dir.join(file).is_file(),
            "expected bundle file {file}"
        );
    }

    // 2. Analyze .xyz.gz at --frame 1 with explicit --config and individual CSV outputs
    let json_gz = dir.path().join("frame1_summary.json");
    let csv_gz = dir.path().join("frame1_thermo.csv");
    let speeds_gz = dir.path().join("frame1_speeds.csv");
    let rdf_gz = dir.path().join("frame1_rdf.csv");
    let msd_gz = dir.path().join("frame1_msd.csv");
    let clusters_gz = dir.path().join("frame1_clusters.csv");
    let sq_gz = dir.path().join("frame1_sq.csv");
    let density_gz = dir.path().join("frame1_density.csv");
    let materials_gz = dir.path().join("frame1_materials.csv");

    cmd_analyze(AnalyzeArgs {
        trajectory: gz_path.clone(),
        config: Some(cfg_path.clone()),
        preset: None,
        frame: FrameSelector::Index(1),
        start_step: None,
        stop_step: None,
        out_csv: Some(csv_gz.clone()),
        out_json: Some(json_gz.clone()),
        out_speeds: Some(speeds_gz.clone()),
        out_rdf: Some(rdf_gz.clone()),
        out_msd: Some(msd_gz.clone()),
        out_clusters: Some(clusters_gz.clone()),
        out_sq: Some(sq_gz.clone()),
        out_density: Some(density_gz.clone()),
        out_materials: Some(materials_gz.clone()),
        out_mixing: None,
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    })
    .expect("analyze .xyz.gz at frame 1");

    let summary_gz: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_gz).expect("read frame1 summary"))
            .expect("parse frame1 summary");
    assert_eq!(summary_gz["schema_version"], "2.0.0");
    assert_eq!(
        summary_gz["step"], 5,
        "static observables must come from frame 1 (step 5)"
    );
    assert_eq!(
        summary_gz["provenance"]["kinetic_only_pressure_through_step"],
        5
    );
    assert_eq!(summary_gz["thermodynamics"]["samples_recorded"], 2);
    assert_eq!(summary_gz["msd"]["samples_recorded"], 2);
    assert_eq!(summary_gz["order_history"]["samples_recorded"], 2);
    for p in [
        &csv_gz,
        &speeds_gz,
        &rdf_gz,
        &msd_gz,
        &clusters_gz,
        &sq_gz,
        &density_gz,
        &materials_gz,
    ] {
        let meta = fs::metadata(p).expect("csv metadata");
        assert!(meta.len() > 0, "expected non-empty CSV {}", p.display());
    }

    // 3. Out-of-range --frame must fail with an error mentioning the frame count (5)
    let err = cmd_analyze(AnalyzeArgs {
        trajectory: gz_path,
        config: None,
        preset: None,
        frame: FrameSelector::Index(99),
        start_step: None,
        stop_step: None,
        out_csv: None,
        out_json: None,
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    })
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("5"),
        "expected out-of-range frame error to print frame count 5, got: {err}"
    );
}

#[test]
fn cmd_analyze_frame0_and_analytics_cli_overrides_and_step_window() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path().join("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path.clone(), 20, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = true;
    cmd_run(run_args).expect("generate multi-frame trajectory");

    // 1. --frame 0 produces step-0 thermodynamics and single-frame series counts.
    let frame0_json = dir.path().join("frame0.json");
    cmd_analyze(AnalyzeArgs {
        trajectory: xyz_path.clone(),
        config: Some(cfg_path.clone()),
        preset: None,
        frame: FrameSelector::Index(0),
        start_step: None,
        stop_step: None,
        out_csv: None,
        out_json: Some(frame0_json.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    })
    .expect("analyze --frame 0");

    let sum0: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&frame0_json).expect("read frame0"))
            .expect("parse frame0");
    assert_eq!(sum0["step"], 0);
    assert_eq!(sum0["provenance"]["kinetic_only_pressure_through_step"], 0);
    assert_eq!(sum0["thermodynamics"]["samples_recorded"], 1);
    assert_eq!(sum0["msd"]["samples_recorded"], 1);
    assert_eq!(sum0["order_history"]["samples_recorded"], 1);

    // 2. --start-step / --stop-step and all AnalyticsCliArgs overrides apply across CSVs and JSON.
    let window_json = dir.path().join("window.json");
    let window_rdf = dir.path().join("window_rdf.csv");
    let window_sq = dir.path().join("window_sq.csv");
    let window_density = dir.path().join("window_density.csv");
    let window_speeds = dir.path().join("window_speeds.csv");
    let window_clusters = dir.path().join("window_clusters.csv");
    cmd_analyze(AnalyzeArgs {
        trajectory: xyz_path,
        config: Some(cfg_path),
        preset: None,
        frame: FrameSelector::Last,
        start_step: Some(5),
        stop_step: Some(15),
        out_csv: None,
        out_json: Some(window_json.clone()),
        out_speeds: Some(window_speeds.clone()),
        out_rdf: Some(window_rdf.clone()),
        out_msd: None,
        out_clusters: Some(window_clusters.clone()),
        out_sq: Some(window_sq.clone()),
        out_density: Some(window_density.clone()),
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: crate::cli::AnalyticsCliArgs {
            rdf_r_max: Some(6.5),
            rdf_bins: Some(32),
            sq_q_points: Some(48),
            density_axis: Some("y".to_string()),
            density_bins: Some(12),
            velocity_bins: Some(16),
            dbscan_radius: Some(4.5),
            dbscan_min_points: Some(2),
            dbscan_species: Some(vec!["0".to_string()]),
            max_heavy_particles: Some(5000),
            ..Default::default()
        },
        materials: Default::default(),
    })
    .expect("analyze with step window and analytics overrides");
    let sum_w: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&window_json).expect("read window"))
            .expect("parse window");
    assert_eq!(sum_w["step"], 15);
    assert_eq!(
        sum_w["provenance"]["kinetic_only_pressure_through_step"],
        15
    );
    assert_eq!(sum_w["thermodynamics"]["samples_recorded"], 3);
    assert_eq!(sum_w["msd"]["samples_recorded"], 3);
    assert_eq!(sum_w["order_history"]["samples_recorded"], 3);
    let params = &sum_w["provenance"]["analytics_params"];
    assert!((params["rdf_r_max"].as_f64().unwrap() - 6.5).abs() < 1e-5);
    assert_eq!(params["rdf_bins"], 32);
    assert_eq!(params["sq_q_points"], 48);
    assert_eq!(params["density_axis"], 1);
    assert_eq!(params["density_bins"], 12);
    assert_eq!(params["velocity_bins"], 16);
    assert!((params["dbscan_radius"].as_f64().unwrap() - 4.5).abs() < 1e-5);
    assert_eq!(params["dbscan_min_points"], 2);
    assert_eq!(params["dbscan_species_filter"], serde_json::json!([0]));
    assert_eq!(params["max_heavy_particles"], 5000);

    // Standalone CSV row counts match the overridden bin / q-point counts.
    assert_eq!(
        fs::read_to_string(&window_rdf)
            .expect("rdf csv")
            .lines()
            .count(),
        33
    );
    assert_eq!(
        fs::read_to_string(&window_sq)
            .expect("sq csv")
            .lines()
            .count(),
        49
    );
    assert_eq!(
        fs::read_to_string(&window_density)
            .expect("density csv")
            .lines()
            .count(),
        13
    );
    assert_eq!(
        fs::read_to_string(&window_speeds)
            .expect("speeds csv")
            .lines()
            .count(),
        17
    );
    assert!(
        fs::read_to_string(&window_clusters)
            .expect("clusters csv")
            .lines()
            .count()
            > 1
    );
}

#[test]
fn cmd_render_from_xyz_snapshot_and_frame_error() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path().join("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path, 10, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    cmd_run(run_args).expect("generate trajectory for render");

    // Out-of-range --frame must fail before GPU init and print frame count (3)
    let out_err = cmd_render(RenderArgs {
        source: ConfigSourceArgs::default(),
        config_file: None,
        from_xyz: Some(xyz_path.clone()),
        frame: Some(FrameSelector::Index(10)),
        steps: 500,
        out: dir.path().join("never.png"),
        width: 160,
        height: 120,
        color_mode: ColorModeChoice::Cluster,
        colormap: ColormapChoice::Viridis,
        bonds: false,
        seed: 42,
        camera: None,
        backdrop: BackdropChoice::Solid,
        theme: Some("nebula".to_string()),
        set: Vec::new(),
    })
    .unwrap_err()
    .to_string();
    assert!(
        out_err.contains("3"),
        "expected out-of-range frame error to print frame count 3, got: {out_err}"
    );

    // Render frame 1 to PNG (skips cleanly if no GPU/software adapter is present)
    let png_path = dir.path().join("frame1.png");
    let res = cmd_render(RenderArgs {
        source: ConfigSourceArgs::default(),
        config_file: None,
        from_xyz: Some(xyz_path),
        frame: Some(FrameSelector::Index(1)),
        steps: 500,
        out: png_path.clone(),
        width: 160,
        height: 120,
        color_mode: ColorModeChoice::Cluster,
        colormap: ColormapChoice::Viridis,
        bonds: false,
        seed: 42,
        camera: Some(CameraPresetChoice::Xy),
        backdrop: BackdropChoice::Solid,
        theme: Some("nebula".to_string()),
        set: Vec::new(),
    });
    match res {
        Ok(()) => {
            let bytes = fs::read(&png_path).expect("read rendered png");
            assert!(
                bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
                "rendered file should be a valid PNG"
            );
        }
        Err(err) => {
            let msg = format!("{err:#}");
            assert!(
                msg.contains("No suitable GPU") || msg.contains("adapter"),
                "unexpected cmd_render --from-xyz error: {msg}"
            );
        }
    }
}

#[test]
fn drive_headless_simulation_avoids_duplicate_final_readback_and_uses_scalar_fast_path() {
    let single_yaml = r#"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 28, height: 28, depth: 28 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.5, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
"#;
    let single_cfg = parse_yaml_config(single_yaml).expect("parse single-species config");
    let overrides = RuntimeOverrides::default();

    // 1. Single-species thermo-only: uses 16-byte stats fast path for intermediate samples
    //    (steps 0, 5, 10, 15) and exactly 1 full readback at final step 20 (no duplicate).
    let mut sim_scalar = SimBackend::try_new(&single_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create scalar sim");
    let out_scalar = drive_headless_simulation(
        &mut sim_scalar,
        &single_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 20,
            thermo_every: Some(5),
            order_every: None,
            need_thermo: true,
            need_msd: false,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("scalar drive_headless_simulation");
    assert_eq!(out_scalar.stats_only_readbacks, 4);
    assert_eq!(out_scalar.full_readbacks, 1);
    assert_eq!(out_scalar.history.len(), 5);
    assert_eq!(out_scalar.final_snap.step, 20);

    // 2. Single-species with MSD enabled: uses full batched readbacks at steps 0, 5, 10, 15, 20
    //    and reuses step 20 after the loop (5 full readbacks total, never 6).
    let mut sim_full = SimBackend::try_new(&single_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create full sim");
    let out_full = drive_headless_simulation(
        &mut sim_full,
        &single_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 20,
            thermo_every: Some(5),
            order_every: None,
            need_thermo: true,
            need_msd: true,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("full drive_headless_simulation");
    assert_eq!(out_full.stats_only_readbacks, 0);
    assert_eq!(out_full.full_readbacks, 5);
    assert_eq!(out_full.history.len(), 5);
    assert_eq!(out_full.msd.history().len(), 5);
    assert_eq!(out_full.final_snap.step, 20);

    // Scalar fast path thermo history must match full snapshot thermo history.
    for (a, b) in out_scalar
        .history
        .points()
        .iter()
        .zip(out_full.history.points().iter())
    {
        assert_eq!(a.step, b.step);
        assert!((a.time - b.time).abs() <= 1e-12);
        assert_eq!(a.per_species_msqv.len(), 1);
        assert_eq!(b.per_species_msqv.len(), 1);
        for (va, vb, label) in [
            (a.kinetic_energy, b.kinetic_energy, "ke"),
            (a.potential_energy, b.potential_energy, "pe"),
            (a.total_energy, b.total_energy, "etot"),
            (a.temperature, b.temperature, "temp"),
            (a.msqv, b.msqv, "msqv"),
            (a.pressure, b.pressure, "pressure"),
            (a.per_species_msqv[0], b.per_species_msqv[0], "sp0_msqv"),
        ] {
            let tol = 1e-5 * va.abs().max(vb.abs()).max(1.0);
            assert!(
                (va - vb).abs() <= tol,
                "step {} {label}: scalar={va} vs full={vb}",
                a.step
            );
        }
    }

    // 3. Multi-species thermo-only falls back to full readbacks (to populate per_species_msqv)
    //    and still performs no duplicate final-step readback.
    let multi_yaml = r#"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 28, height: 28, depth: 28 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
    let multi_cfg = parse_yaml_config(multi_yaml).expect("parse multi-species config");
    let mut sim_multi = SimBackend::try_new(&multi_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create multi sim");
    let out_multi = drive_headless_simulation(
        &mut sim_multi,
        &multi_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 20,
            thermo_every: Some(5),
            order_every: None,
            need_thermo: true,
            need_msd: false,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("multi-species drive_headless_simulation");
    assert_eq!(out_multi.stats_only_readbacks, 0);
    assert_eq!(out_multi.full_readbacks, 5);
    assert!(out_multi
        .history
        .points()
        .iter()
        .all(|pt| pt.per_species_msqv.len() == 2));

    // 4. When the final step was not sampled in-loop (e.g. xyz_stride=10, steps=25),
    //    one final readback runs after the loop.
    let dir = tempfile::tempdir().expect("create temp test dir");
    let xyz_path = dir.path().join("traj.xyz");
    let mut sim_xyz = SimBackend::try_new(&single_cfg, BackendChoice::Cpu, 77, &overrides)
        .expect("create xyz sim");
    let out_xyz = drive_headless_simulation(
        &mut sim_xyz,
        &single_cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 25,
            thermo_every: None,
            order_every: None,
            need_thermo: false,
            need_msd: false,
            record_order_history: false,
            max_heavy_particles: 1000,
            out_xyz: Some(&xyz_path),
            xyz_stride: Some(10),
        },
    )
    .expect("xyz drive_headless_simulation");
    // Steps 0, 10, 20 in loop + 1 final readback at step 25.
    assert_eq!(out_xyz.full_readbacks, 4);
    assert_eq!(out_xyz.stats_only_readbacks, 0);
    assert_eq!(out_xyz.final_snap.step, 25);
    assert_eq!(out_xyz.last_xyz_step, Some(20));
}

#[test]
fn record_order_sample_uses_cutoff_estimator_and_produces_monotonic_curves() {
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse test config");
    let mut sim = SimBackend::try_new(&cfg, BackendChoice::Cpu, 13, &RuntimeOverrides::default())
        .expect("create cpu sim");

    let mut direct_history = Vec::new();
    for step in 0..=4 {
        if step > 0 {
            sim.step(5);
        }
        let (snap, _) = sim.snapshot_with_stats().expect("snapshot");
        let expected = hive_analytics::compute_primary_global_order(&snap, None) as f64;
        OrderCutoffCache::new().record_sample(&mut direct_history, &snap, 20_000);
        let recorded = direct_history.last().expect("recorded sample");
        assert!((recorded[0] - snap.sim_time).abs() <= 1e-12);
        assert!(recorded[1].is_finite());
        assert_eq!(
                recorded[1], expected,
                "record_order_sample must use compute_primary_global_order(snap, None) without compute_rdf"
            );
    }
    assert_eq!(direct_history.len(), 5);
    for win in direct_history.windows(2) {
        assert!(
            win[1][0] > win[0][0],
            "timestamps must be strictly increasing: {} <= {}",
            win[1][0],
            win[0][0]
        );
    }

    // Respects max_heavy_particles guard.
    let (snap, _) = sim.snapshot_with_stats().expect("snapshot");
    let mut guarded_history = Vec::new();
    OrderCutoffCache::new().record_sample(
        &mut guarded_history,
        &snap,
        snap.len().saturating_sub(1),
    );
    assert!(guarded_history.is_empty());

    // End-to-end --include-curves and --out-dir produce finite, monotonically timestamped curves.
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    std::fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write test config");

    let curves_path = dir.path().join("curves.json");
    let mut curves_args = cpu_run_args(cfg_path.clone(), 20, curves_path.clone());
    curves_args.include_curves = true;
    cmd_run(curves_args).expect("include-curves cmd_run should succeed");

    let curves_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&curves_path).expect("read curves.json"))
            .expect("parse curves.json");
    let rows = curves_json["curves"]["order_history"]
        .as_array()
        .expect("curves.order_history array");
    assert_eq!(rows.len(), 21);
    let mut prev_t = f64::NEG_INFINITY;
    for row in rows {
        let t = row[0].as_f64().expect("curve time");
        let val = row[1].as_f64().expect("curve value");
        assert!(t.is_finite() && val.is_finite());
        assert!(
            t > prev_t,
            "expected strictly increasing times: {t} <= {prev_t}"
        );
        prev_t = t;
    }
    let latest = curves_json["order_history"]["latest"]["value"]
        .as_f64()
        .expect("latest value");
    let psi6 = curves_json["order_parameters"]["psi6_global"]
        .as_f64()
        .expect("psi6_global");
    assert!((latest - psi6).abs() <= 1e-6);

    let bundle_dir = dir.path().join("bundle");
    let mut dir_args = cpu_run_args(cfg_path, 20, dir.path().join("unused.json"));
    dir_args.out_json = None;
    dir_args.out_dir = Some(bundle_dir.clone());
    cmd_run(dir_args).expect("out-dir cmd_run should succeed");

    let order_csv = std::fs::read_to_string(bundle_dir.join("order_history.csv"))
        .expect("read order_history.csv");
    let mut csv_prev_t = f64::NEG_INFINITY;
    let mut csv_count = 0usize;
    for line in order_csv
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("time,") && !l.is_empty())
    {
        let mut parts = line.split(',');
        let t: f64 = parts.next().expect("csv time").parse().expect("parse time");
        let v: f64 = parts
            .next()
            .expect("csv value")
            .parse()
            .expect("parse value");
        assert!(t.is_finite() && v.is_finite());
        assert!(t > csv_prev_t, "CSV timestamps must be strictly increasing");
        csv_prev_t = t;
        csv_count += 1;
    }
    assert_eq!(csv_count, 21);
}

#[test]
fn computed_observables_populates_cached_observables_and_reuses_in_pipeline() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = CpuSimulation::try_new(&cfg, 42).expect("create cpu sim");
    sim.step(15);
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = export_cfg.params.sanitized();

    let mut args = cpu_run_args(
        dir.path().join("cfg.yml"),
        15,
        dir.path().join("summary.json"),
    );
    args.out_xyz = Some(dir.path().join("final.xyz"));
    args.out_rdf = Some(dir.path().join("rdf.csv"));
    args.out_clusters = Some(dir.path().join("clusters.csv"));
    args.out_speeds = Some(dir.path().join("speeds.csv"));
    args.out_sq = Some(dir.path().join("sq.csv"));
    args.out_density = Some(dir.path().join("density.csv"));
    args.out_dir = Some(dir.path().join("bundle"));

    let mut computed =
        ComputedObservables::compute_for_run(&args, &cfg, &final_snap, &export_cfg, None);

    // Verify all 6 snapshot observables are populated in CachedObservables with step: Some(final_snap.step).
    let cached = computed.as_cached(
        final_snap.step,
        final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );
    assert_eq!(cached.step, Some(final_snap.step));
    assert!(cached.rdf.is_some(), "cached.rdf should be populated");
    assert!(cached.order.is_some(), "cached.order should be populated");
    assert!(
        cached.clusters.is_some(),
        "cached.clusters should be populated"
    );
    assert!(
        cached.velocity_hist.is_some(),
        "cached.velocity_hist should be populated"
    );
    assert!(
        cached.structure_factor.is_some(),
        "cached.structure_factor should be populated"
    );
    assert!(
        cached.density_profile.is_some(),
        "cached.density_profile should be populated"
    );

    // Tag each cached observable with a distinct sentinel to prove AnalyticsExportPipeline::build
    // reuses all 6 cached values instead of recomputing them.
    computed.velocity_hist.as_mut().unwrap().mean_speed = 999.25;
    computed.density_profile.as_mut().unwrap().segregation = 0.777;
    computed.rdf.as_mut().unwrap().total_gr[0] = 42.5;
    computed.structure_factor.as_mut().unwrap().s[0] = 123.5;
    computed.order.as_mut().unwrap().psi6_global = 0.888;
    computed.clusters.as_mut().unwrap().noise_count = 777;

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let history = ThermoHistory::new(4);
    let cached_sentinels = computed.as_cached(
        final_snap.step,
        final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached: cached_sentinels,
        force_recompute: false,
    });

    assert_eq!(bundle.velocity_hist.mean_speed, 999.25);
    assert_eq!(bundle.density_profile.as_ref().unwrap().segregation, 0.777);
    assert_eq!(bundle.rdf.as_ref().unwrap().total_gr[0], 42.5);
    assert_eq!(bundle.structure_factor.as_ref().unwrap().s[0], 123.5);
    assert_eq!(bundle.order.as_ref().unwrap().psi6_global, 0.888);
    assert_eq!(bundle.clusters.as_ref().unwrap().noise_count, 777);
}

#[test]
fn computed_observables_respects_max_heavy_particles_guard() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = CpuSimulation::try_new(&cfg, 42).expect("create cpu sim");
    sim.step(5);
    let final_snap = sim.snapshot();
    assert_eq!(final_snap.len(), 64);

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params.max_heavy_particles = 16; // Below final_snap.len() (64)
    export_cfg.params = export_cfg.params.sanitized();

    let mut args = cpu_run_args(
        dir.path().join("cfg.yml"),
        5,
        dir.path().join("summary.json"),
    );
    args.out_xyz = Some(dir.path().join("final.xyz"));
    args.out_rdf = Some(dir.path().join("rdf.csv"));
    args.out_clusters = Some(dir.path().join("clusters.csv"));
    args.out_speeds = Some(dir.path().join("speeds.csv"));
    args.out_sq = Some(dir.path().join("sq.csv"));
    args.out_density = Some(dir.path().join("density.csv"));

    let computed =
        ComputedObservables::compute_for_run(&args, &cfg, &final_snap, &export_cfg, None);
    let cached = computed.as_cached(
        final_snap.step,
        final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );

    assert_eq!(cached.step, Some(final_snap.step));
    // O(N) observables remain cached even when above max_heavy_particles.
    assert!(cached.velocity_hist.is_some());
    assert!(cached.density_profile.is_some());
    // Heavy observables are withheld so AnalyticsExportPipeline enforces max_heavy_particles.
    assert!(cached.rdf.is_none());
    assert!(cached.structure_factor.is_none());
    assert!(cached.order.is_none());
    assert!(cached.clusters.is_none());

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let history = ThermoHistory::new(4);
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(sim.stats().sum_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached,
        force_recompute: false,
    });

    assert!(bundle.rdf.is_none());
    assert!(bundle.structure_factor.is_none());
    assert!(bundle.order.is_none());
    assert!(bundle.clusters.is_none());
    assert!(!bundle.caveats.omitted_observables.is_empty());
}

#[test]
fn adapt_config_clears_initial_cell_for_cropped_crystal_snapshots() {
    use crate::config_io::load_config_source;
    use hive_analytics::adapt_config_to_trajectory_frame;
    use hive_core::{ensure_valid_config, BoundaryMode, ParticleSnapshot};

    let make_snap = |count: usize, is_3d: bool, box_size: [f32; 3]| ParticleSnapshot {
        positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        velocities: vec![[0.0; 3]; count],
        forces: vec![[0.0; 3]; count],
        potential_energies: vec![0.0; count],
        unwrapped_positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        types: vec![0; count],
        orig_ids: (0..count as u32).collect(),
        local_counts: vec![0.0; count],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["C".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    };

    let loaded_2d = load_config_source(None, Some("21_graphene"), "01_morse_liquids").unwrap();
    let snap_2d = make_snap(100, false, [20.0, 20.0, 1.0]);
    let adapted_2d = adapt_config_to_trajectory_frame(&loaded_2d.config, &snap_2d)
        .expect("cropped graphene snapshot should adapt cleanly");
    assert_eq!(adapted_2d.simulation.count, 100);
    assert!(adapted_2d.simulation.initial_cell.is_none());
    assert!(!adapted_2d.simulation.initial_lattice);
    ensure_valid_config(&adapted_2d).expect("adapted graphene config should be valid");

    let loaded_3d = load_config_source(None, Some("30_nial_b2"), "01_morse_liquids").unwrap();
    let snap_3d = make_snap(100, true, [12.0, 12.0, 12.0]);
    let adapted_3d = adapt_config_to_trajectory_frame(&loaded_3d.config, &snap_3d)
        .expect("cropped NiAl snapshot should adapt cleanly");
    assert_eq!(adapted_3d.simulation.count, 100);
    assert!(adapted_3d.simulation.initial_cell.is_none());
    assert!(!adapted_3d.simulation.initial_lattice);
    ensure_valid_config(&adapted_3d).expect("adapted NiAl config should be valid");
}

#[test]
fn adapt_config_clears_initial_lattice_for_non_square_and_non_cube_snapshots() {
    use crate::config_io::load_config_source;
    use hive_analytics::adapt_config_to_trajectory_frame;
    use hive_core::{ensure_valid_config, BoundaryMode, ParticleSnapshot};

    let make_snap = |count: usize, is_3d: bool, box_size: [f32; 3]| ParticleSnapshot {
        positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        velocities: vec![[0.0; 3]; count],
        forces: vec![[0.0; 3]; count],
        potential_energies: vec![0.0; count],
        unwrapped_positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        types: vec![0; count],
        orig_ids: (0..count as u32).collect(),
        local_counts: vec![0.0; count],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    };

    let dir = tempfile::tempdir().expect("create temp dir");
    let cfg_2d_path = dir.path().join("lattice_2d.yml");
    fs::write(
        &cfg_2d_path,
        r#"
name: "2D Lattice Config"
simulation:
  count: 64
  threeDimensions: false
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#,
    )
    .expect("write 2D lattice yaml");
    let loaded_2d = load_config_source(Some(&cfg_2d_path), None, "01_morse_liquids").unwrap();
    let adapted_2d = adapt_config_to_trajectory_frame(
        &loaded_2d.config,
        &make_snap(99, false, [40.0, 40.0, 1.0]),
    )
    .expect("non-square 2D lattice snapshot should adapt cleanly");
    assert_eq!(adapted_2d.simulation.count, 99);
    assert!(adapted_2d.simulation.initial_cell.is_none());
    assert!(!adapted_2d.simulation.initial_lattice);
    ensure_valid_config(&adapted_2d).expect("adapted 2D config should be valid");

    let cfg_3d_path = dir.path().join("lattice_3d.yml");
    fs::write(
        &cfg_3d_path,
        r#"
name: "3D Lattice Config"
simulation:
  count: 64
  threeDimensions: true
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0, depth: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#,
    )
    .expect("write 3D lattice yaml");
    let loaded_3d = load_config_source(Some(&cfg_3d_path), None, "01_morse_liquids").unwrap();
    let adapted_3d = adapt_config_to_trajectory_frame(
        &loaded_3d.config,
        &make_snap(100, true, [40.0, 40.0, 40.0]),
    )
    .expect("non-cube 3D lattice snapshot should adapt cleanly");
    assert_eq!(adapted_3d.simulation.count, 100);
    assert!(adapted_3d.simulation.initial_cell.is_none());
    assert!(!adapted_3d.simulation.initial_lattice);
    ensure_valid_config(&adapted_3d).expect("adapted 3D config should be valid");
}
