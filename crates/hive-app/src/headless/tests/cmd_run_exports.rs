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
fn cmd_run_requires_config_or_preset() {
    let res = cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: None,
        },
        steps: 5,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: None,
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
    });
    assert!(res.is_err());
}

#[test]
fn cmd_run_cpu_exports_diffusion_json_csv_and_xyz() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.count = 32;
    let cfg_path = dir.path().join("small.yml");
    std::fs::write(
        &cfg_path,
        serialize_yaml_config(&cfg).expect("serialize config"),
    )
    .expect("write config");

    let json_path = dir.path().join("summary.json");
    let csv_path = dir.path().join("thermo.csv");
    let xyz_path = dir.path().join("traj.xyz");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        steps: 60,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: Some(xyz_path.clone()),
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
        xyz_every: Some(5),
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run cpu should succeed");

    let json_text = std::fs::read_to_string(&json_path).expect("read summary json");
    let summary: serde_json::Value = serde_json::from_str(&json_text).expect("parse summary json");
    assert_eq!(summary["backend"], "cpu");
    assert_eq!(summary["step"], 60);
    assert_eq!(summary["particle_count"], 32);
    assert!(
        !summary["statistics"]["diffusion"].is_null(),
        "expected non-null statistics.diffusion, got: {}",
        summary["statistics"]
    );

    let csv_text = std::fs::read_to_string(&csv_path).expect("read thermo csv");
    assert!(csv_text.lines().count() > 2);

    let xyz_text = std::fs::read_to_string(&xyz_path).expect("read xyz");
    assert!(!xyz_text.is_empty());
}

#[test]
fn cmd_run_exports_materials_bundle_and_standalone_csv() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let bundle_dir = dir.path().join("bundle");
    let standalone_csv = dir.path().join("standalone_materials.csv");
    let cfg_path = dir.path().join("small.yml");
    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.count = 32;
    std::fs::write(
        &cfg_path,
        serialize_yaml_config(&cfg).expect("serialize config"),
    )
    .expect("write config");

    let mut args = cpu_run_args(cfg_path, 15, dir.path().join("summary.json"));
    args.out_json = None;
    args.out_dir = Some(bundle_dir.clone());
    args.out_materials = Some(standalone_csv.clone());
    args.materials.materials_slabs = Some(12);
    args.materials.materials_cutoff = Some(2.0);
    cmd_run(args).expect("cmd_run with materials bundle and standalone csv");

    let bundle_csv =
        std::fs::read_to_string(bundle_dir.join("materials.csv")).expect("bundle materials.csv");
    let standalone = std::fs::read_to_string(&standalone_csv).expect("standalone materials.csv");
    assert_eq!(bundle_csv, standalone);
    assert_eq!(bundle_csv.lines().count(), 13); // 1 header + 12 slabs

    let summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(bundle_dir.join("summary.json")).expect("read summary.json"),
    )
    .expect("parse summary.json");
    assert_eq!(summary["materials"]["bins"], 12);
    assert_eq!(summary["materials"]["cutoff"], 2.0);

    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(bundle_dir.join("manifest.json")).expect("read manifest.json"),
    )
    .expect("parse manifest.json");
    assert!(manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["dataset"] == "materials" && f["path"] == "materials.csv"));
}

#[test]
fn cmd_bench_cpu_runs_small_counts() {
    cmd_bench(BenchArgs {
        counts: vec![16, 32],
        steps: 5,
        backend: BackendChoice::Cpu,
        seed: 7,
        preset: Some("01_morse_liquids".to_string()),
    })
    .expect("cmd_bench cpu should succeed");
}

#[test]
fn cmd_run_oled_bundle_and_out_materials_exports_morphology() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let bundle_dir = dir.path().join("bundle");
    let standalone_csv = dir.path().join("standalone_materials.csv");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
        },
        steps: 20,
        backend: BackendChoice::Cpu,
        seed: 42,
        start_from: None,
        start_frame: Default::default(),
        out_xyz: None,
        out_csv: None,
        out_json: None,
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: Some(standalone_csv.clone()),
        out_mixing: None,
        out_dir: Some(bundle_dir.clone()),
        restart: Default::default(),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        xyz_include_analytics: false,
        set: vec!["simulation.count=64".to_string()],
        analysis: crate::cli::AnalysisWindowArgs::default(),
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run oled bundle should succeed");

    assert!(bundle_dir.join("materials.csv").is_file());
    assert!(standalone_csv.is_file());
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(bundle_dir.join("manifest.json")).unwrap())
            .unwrap();
    assert!(manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["dataset"] == "materials" && f["path"] == "materials.csv"));
    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(bundle_dir.join("summary.json")).unwrap())
            .unwrap();
    assert!(summary["materials"].is_object());
    assert!(summary["materials"]["pair_count"].is_u64());
    assert!(summary["materials"]["coordination_a"].is_number());
    assert!(summary["materials"]["overlap"].is_number());
}

#[test]
fn cmd_run_cli_set_override_persists_over_annealing_and_disables_reactions() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("anneal.yml");
    let json_path = dir.path().join("summary.json");
    let xyz_path = dir.path().join("final.xyz");
    let yaml = r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  conversionRate: 1
  size: { width: 32, height: 32 }
particles:
  A:
    color: "ff0000"
    radius: 1.0
    distribution: 1
    convertTo: { type: B, chance: 1.0 }
  B:
    color: "00ff00"
    radius: 1.0
    distribution: 1
annealing:
  - name: quench
    durationSteps: 200
    startTargetV2: 0.1
    endTargetV2: 0.05
    strength: 10.0
    enabled: true
"#;
    fs::write(&cfg_path, yaml).expect("write annealing config");

    let mut args = cpu_run_args(cfg_path, 80, json_path.clone());
    args.out_xyz = Some(xyz_path.clone());
    args.set = vec![
        "simulation.target_velocity=6.0".to_string(),
        "simulation.conversionRate=0".to_string(),
    ];
    cmd_run(args).expect("cmd_run with annealing overrides");

    let val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read summary"))
            .expect("parse summary");
    let temp = val["thermodynamics"]["temperature"]
        .as_f64()
        .expect("temperature");
    // In 2D with m=1, T = <v^2> / 2, so target_velocity=6.0 gives T ~ 3.0 (vs ~0.05 if annealed).
    assert!(
        temp > 1.5,
        "expected CLI target_velocity override to persist over annealing, got T={temp}"
    );
    // With conversionRate=0, species A particles must not convert to B.
    let xyz = fs::read_to_string(&xyz_path).expect("read xyz");
    let a_count = xyz
        .lines()
        .skip(2)
        .filter(|line| line.starts_with("A "))
        .count();
    assert!(
        a_count > 0,
        "expected conversionRate=0 to prevent A -> B conversion, xyz:\n{xyz}"
    );
}

#[test]
fn cmd_run_records_decimated_order_history_and_stats_with_override() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    std::fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write test config");

    // 1. Summary-only --out-json: records decimated order history and populates stats.
    let summary_only_path = dir.path().join("summary_only.json");
    cmd_run(cpu_run_args(
        cfg_path.clone(),
        200,
        summary_only_path.clone(),
    ))
    .expect("summary-only cmd_run should succeed");

    let summary_only: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&summary_only_path).expect("read summary_only.json"),
    )
    .expect("parse summary_only.json");
    // For steps=200, thermo_stride=1, default order_stride=(200/64)=3 -> 68 samples (0,3,..,198,200).
    let decimated_samples = summary_only["order_history"]["samples_recorded"]
        .as_u64()
        .expect("samples_recorded");
    assert_eq!(decimated_samples, 68);
    assert!(summary_only["order_history"]["stats"].is_object());
    for key in [
        "mean",
        "std",
        "sem",
        "inefficiency",
        "drift",
        "span",
        "min",
        "max",
    ] {
        assert!(
            summary_only["order_history"]["stats"][key]
                .as_f64()
                .is_some_and(|v| v.is_finite()),
            "expected finite order_history.stats.{key}"
        );
    }
    let latest_val = summary_only["order_history"]["latest"]["value"]
        .as_f64()
        .expect("summary_only order_history.latest.value");
    let order_param_val = summary_only["order_parameters"]["psi6_global"]
        .as_f64()
        .expect("summary_only order_parameters.psi6_global");
    assert!(latest_val.is_finite());
    assert!(
        (latest_val - order_param_val).abs() <= 1e-6,
        "latest={latest_val} should match order_parameters.psi6_global={order_param_val}"
    );

    // 2. --out-json --include-curves with --order-every 1: retains full tick resolution.
    let curves_path = dir.path().join("summary_curves.json");
    let mut curves_args = cpu_run_args(cfg_path.clone(), 20, curves_path.clone());
    curves_args.include_curves = true;
    curves_args.analysis.order_every = Some(1);
    cmd_run(curves_args).expect("include-curves cmd_run should succeed");

    let with_curves: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&curves_path).expect("read summary_curves.json"),
    )
    .expect("parse summary_curves.json");
    assert_eq!(with_curves["order_history"]["samples_recorded"], 21);
    assert!(with_curves["order_history"]["stats"].is_object());
    let curve_rows = with_curves["curves"]["order_history"]
        .as_array()
        .expect("curves.order_history array");
    assert_eq!(curve_rows.len(), 21);

    // 3. --out-dir: writes order_history.csv matching summary.json sample count.
    let bundle_dir = dir.path().join("bundle");
    let mut dir_args = cpu_run_args(cfg_path, 20, dir.path().join("unused.json"));
    dir_args.out_json = None;
    dir_args.out_dir = Some(bundle_dir.clone());
    cmd_run(dir_args).expect("out-dir cmd_run should succeed");

    let bundle_summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(bundle_dir.join("summary.json"))
            .expect("read bundle summary.json"),
    )
    .expect("parse bundle summary.json");
    assert_eq!(bundle_summary["order_history"]["samples_recorded"], 21);
    assert!(bundle_summary["order_history"]["stats"].is_object());

    let order_csv = std::fs::read_to_string(bundle_dir.join("order_history.csv"))
        .expect("read bundle order_history.csv");
    let data_rows = order_csv
        .lines()
        .filter(|line| !line.starts_with('#') && !line.starts_with("time,") && !line.is_empty())
        .count();
    assert_eq!(data_rows, 21);
}
