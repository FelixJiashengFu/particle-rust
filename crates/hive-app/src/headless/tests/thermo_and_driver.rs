#[allow(unused_imports)]
use std::fs;
#[allow(unused_imports)]
use std::path::PathBuf;

#[allow(unused_imports)]
use hive_analytics::{
    read_extended_xyz_frames, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    RunProvenance, ThermoHistory,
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
fn color_mode_and_colormap_mappings_cover_all_variants() {
    for m in ColorModeChoice::ALL {
        let gpu_m = m.to_gpu();
        assert_eq!(gpu_m.label(), m.label());
    }
    for c in ColormapChoice::ALL {
        let gpu_c = c.to_gpu();
        assert_eq!(gpu_c.label(), c.label());
    }
}

#[test]
fn thermo_stride_and_expected_samples_calculations() {
    assert_eq!(resolve_thermo_stride(1000, None, false), None);
    assert_eq!(resolve_thermo_stride(1000, Some(5), false), None);
    assert_eq!(resolve_thermo_stride(1000, None, true), Some(2));
    assert_eq!(resolve_thermo_stride(5000, None, true), Some(12));
    assert_eq!(resolve_thermo_stride(100, None, true), Some(1));
    assert_eq!(resolve_thermo_stride(0, None, true), Some(1));
    assert_eq!(resolve_thermo_stride(1000, Some(0), true), Some(2));
    assert_eq!(resolve_thermo_stride(1000, Some(7), true), Some(7));

    assert_eq!(expected_thermo_samples(0, 1), 1);
    assert_eq!(expected_thermo_samples(1000, 2), 501);
    assert_eq!(expected_thermo_samples(5000, 12), 418);
    assert_eq!(expected_thermo_samples(4500, 1), 4501);
    assert_eq!(expected_thermo_samples(5, 10), 2);
}

#[test]
fn xyz_every_500_does_not_starve_thermo_statistics() {
    let _tmp_dir = tempfile::tempdir().expect("create temp test dir");
    let dir = _tmp_dir.path().to_path_buf();
    let cfg_path = dir.join("tiny.yml");
    let json_path = dir.join("summary.json");
    let xyz_path = dir.join("traj.xyz");
    std::fs::write(&cfg_path, tiny_yaml_config()).expect("write tiny config");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        steps: 1000,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: Some(xyz_path.clone()),
        out_csv: None,
        out_json: Some(json_path.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        restart: Default::default(),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: Some(500),
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run with --xyz-every 500");

    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read summary json"))
            .expect("parse summary json");
    assert_eq!(json["thermodynamics"]["samples_recorded"], 501);
    assert!(
        !json["statistics"]["thermo"].is_null(),
        "statistics.thermo should be populated even with --xyz-every 500"
    );
    let n_used = json["statistics"]["thermo"]["temperature"]["n"]
        .as_u64()
        .expect("thermo temperature n");
    assert_eq!(n_used, 401);

    // XYZ should only contain 3 frames: step 0, step 500, step 1000 (each 4 particles -> 6 lines/frame).
    let xyz_text = std::fs::read_to_string(&xyz_path).expect("read xyz");
    let frame_headers: Vec<&str> = xyz_text
        .lines()
        .filter(|line| line.starts_with("Lattice="))
        .collect();
    assert_eq!(frame_headers.len(), 3, "expected 3 XYZ frames");
    assert!(frame_headers[0].contains("Step=0"));
    assert!(frame_headers[1].contains("Step=500"));
    assert!(frame_headers[2].contains("Step=1000"));
}

#[test]
fn history_retains_more_than_4096_samples_without_truncation() {
    let _tmp_dir = tempfile::tempdir().expect("create temp test dir");
    let dir = _tmp_dir.path().to_path_buf();
    let cfg_path = dir.join("tiny.yml");
    let csv_path = dir.join("thermo.csv");
    let json_path = dir.join("summary.json");
    std::fs::write(&cfg_path, tiny_yaml_config()).expect("write tiny config");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        steps: 4500,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: None,
        out_csv: Some(csv_path.clone()),
        out_json: Some(json_path.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        restart: Default::default(),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs {
            thermo_every: Some(1),
            ..Default::default()
        },
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run with 4500 steps and --thermo-every 1");

    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read summary json"))
            .expect("parse summary json");
    assert_eq!(json["thermodynamics"]["samples_recorded"], 4501);

    let csv_text = std::fs::read_to_string(&csv_path).expect("read csv");
    // 1 header line + 4501 data rows
    assert_eq!(csv_text.lines().count(), 4502);
}

#[test]
fn thermo_every_zero_and_zero_steps_edge_cases() {
    let _tmp_dir = tempfile::tempdir().expect("create temp test dir");
    let dir = _tmp_dir.path().to_path_buf();
    let cfg_path = dir.join("tiny.yml");
    let json_zero_stride = dir.join("zero_stride.json");
    let json_zero_steps = dir.join("zero_steps.json");
    std::fs::write(&cfg_path, tiny_yaml_config()).expect("write tiny config");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path.clone()),
            preset: None,
        },
        steps: 100,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: None,
        out_csv: None,
        out_json: Some(json_zero_stride.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        restart: Default::default(),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs {
            thermo_every: Some(0),
            ..Default::default()
        },
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run with --thermo-every 0 should not stall");

    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&json_zero_stride).expect("read zero_stride json"),
    )
    .expect("parse zero_stride json");
    assert_eq!(json["thermodynamics"]["samples_recorded"], 101);
    assert!(!json["statistics"]["thermo"].is_null());

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        steps: 0,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: None,
        out_csv: None,
        out_json: Some(json_zero_steps.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_mixing: None,
        out_dir: None,
        restart: Default::default(),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run with 0 steps should succeed");

    let json0: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&json_zero_steps).expect("read zero_steps json"),
    )
    .expect("parse zero_steps json");
    assert_eq!(json0["thermodynamics"]["samples_recorded"], 1);
    assert!(json0["statistics"]["thermo"].is_null());
}

#[test]
fn cmd_run_out_json_includes_diffusion_fit_for_multi_step_run() {
    let _tmp_dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_file = _tmp_dir.path().join("multi_step_cfg.yml");
    let json_file = _tmp_dir.path().join("multi_step_summary.json");
    fs::write(&cfg_file, SMALL_TEST_CONFIG_YAML).expect("write test config");

    cmd_run(cpu_run_args(cfg_file.clone(), 20, json_file.clone())).expect("cmd_run should succeed");

    let raw = fs::read_to_string(&json_file).expect("read summary json");
    let val: serde_json::Value = serde_json::from_str(&raw).expect("parse summary json");
    let diff = &val["statistics"]["diffusion"];
    assert!(
        diff.is_object(),
        "expected statistics.diffusion object, got: {diff}"
    );

    let d = diff["d"].as_f64().expect("diffusion.d should be a number");
    let slope = diff["slope"]
        .as_f64()
        .expect("diffusion.slope should be a number");
    let r2 = diff["r2"]
        .as_f64()
        .expect("diffusion.r2 should be a number");
    let n = diff["n"]
        .as_u64()
        .expect("diffusion.n should be an integer");

    assert!(d.is_finite(), "diffusion.d must be finite: {d}");
    assert!(slope.is_finite(), "diffusion.slope must be finite: {slope}");
    assert!(r2.is_finite(), "diffusion.r2 must be finite: {r2}");
    assert!(n >= 3, "diffusion.n must be >= 3: {n}");
}

#[test]
fn cmd_run_out_json_writes_null_diffusion_when_too_few_samples() {
    let _tmp_dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_file = _tmp_dir.path().join("short_run_cfg.yml");
    let json_file = _tmp_dir.path().join("short_run_summary.json");
    fs::write(&cfg_file, SMALL_TEST_CONFIG_YAML).expect("write test config");

    // Initial sample + 3 stepped samples = 4 samples (< 5 minimum for diffusion_fit)
    cmd_run(cpu_run_args(cfg_file.clone(), 3, json_file.clone()))
        .expect("short cmd_run should succeed");

    let raw = fs::read_to_string(&json_file).expect("read summary json");
    let val: serde_json::Value = serde_json::from_str(&raw).expect("parse summary json");
    assert_eq!(val["statistics"]["equilibration_discard"], EXPORT_DISCARD);
    assert_eq!(val["statistics"]["msd_fit_skip"], EXPORT_MSD_FIT_SKIP);
    assert!(
        val["statistics"]["diffusion"].is_null(),
        "expected statistics.diffusion to be null, got: {}",
        val["statistics"]["diffusion"]
    );
}

#[test]
fn cmd_run_exports_non_null_diffusion_and_custom_window_fractions() {
    let _tmp_dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_file = _tmp_dir.path().join("custom_windows_cfg.yml");
    let json_file = _tmp_dir.path().join("custom_windows_summary.json");
    fs::write(&cfg_file, SMALL_TEST_CONFIG_YAML).expect("write test config");

    let mut args = cpu_run_args(cfg_file.clone(), 60, json_file.clone());
    args.analysis.equilibration_discard = 0.25;
    args.analysis.msd_fit_skip = 0.4;
    cmd_run(args).expect("headless cpu run");

    let raw = fs::read_to_string(&json_file).expect("read summary json");
    let val: serde_json::Value = serde_json::from_str(&raw).expect("parse summary json");

    assert_eq!(val["statistics"]["equilibration_discard"], 0.25);
    assert_eq!(val["statistics"]["msd_fit_skip"], 0.4);
    assert!(
        val["statistics"]["diffusion"].is_object(),
        "expected non-null statistics.diffusion, got: {}",
        val["statistics"]["diffusion"]
    );
    assert!(val["statistics"]["diffusion"]["d"].is_number());
    assert!(val["statistics"]["diffusion"]["n"].as_u64().unwrap_or(0) >= 3);
}
