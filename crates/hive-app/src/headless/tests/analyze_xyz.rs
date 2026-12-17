use std::fs;

use hive_analytics::read_extended_xyz_frames;

use super::super::{cmd_analyze, cmd_run};
use super::{cpu_run_args, gzip_stored, SMALL_TEST_CONFIG_YAML};
use crate::cli::{AnalyzeArgs, FrameSelector};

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
