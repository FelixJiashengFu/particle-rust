use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use hive_analytics::{
    read_extended_xyz_frames, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    RunProvenance, ThermoHistory,
};
use hive_core::{
    builtin_presets, parse_yaml_config, serialize_yaml_config, CpuSimulation, RuntimeOverrides,
};

use super::driver::{expected_thermo_samples, resolve_thermo_stride, OrderCutoffCache};
use super::export::ComputedObservables;
use super::{
    cmd_analyze, cmd_bench, cmd_render, cmd_run, drive_headless_simulation, HeadlessDriverOptions,
    SimBackend,
};
use crate::choices::{BackdropChoice, CameraPresetChoice, ColorModeChoice, ColormapChoice};
use crate::cli::{
    AnalyzeArgs, BackendChoice, BenchArgs, ConfigSourceArgs, FrameSelector, RenderArgs, RunArgs,
};
use crate::export_helpers::{APP_VERSION, EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};

fn temp_test_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "particle_hive_headless_{tag}_{}_{}",
        std::process::id(),
        id
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn tiny_yaml_config() -> &'static str {
    r#"
name: "Tiny Headless Test"
simulation:
  count: 8
  minGridSize: 5.0
  dT: 0.005
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: langevin
  targetVelocity: 2.0
  size:
    width: 20
    height: 20
    depth: 20
particles:
  A:
    color: "38bdf8"
    radius: 0.5
    distribution: 1
"#
}

const SMALL_TEST_CONFIG_YAML: &str = r#"
name: "Headless MSD Test"
simulation:
  count: 64
  minGridSize: 12.0
  dT: 0.004
  conversionRate: 100
  maxVelocity: 10.0
  maxForce: 5000.0
  targetVelocity: 2.5
  targetVelocityStrength: 2.0
  threeDimensions: false
  passesPerFrame: 1
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  size:
    width: 40
    height: 40
    depth: 40
particles:
  ligand:
    color: "38bdf8"
    radius: 1.35
    distribution: 2
  monomer:
    color: "f43f5e"
    radius: 1.35
    distribution: 1
interactions:
  morse:
    ligand-monomer:
      De: 10.0
      a: 1.2
      re: 2.8
    ligand-ligand:
      De: 2.0
      a: 1.0
      re: 4.5
    monomer-monomer:
      De: 2.0
      a: 1.0
      re: 4.5
"#;

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn temp_path(name: &str) -> TempFileGuard {
    TempFileGuard(std::env::temp_dir().join(format!(
        "particle_hive_rs_headless_{}_{}",
        std::process::id(),
        name
    )))
}

fn cpu_run_args(config: PathBuf, steps: u64, out_json: PathBuf) -> RunArgs {
    RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(config),
            preset: None,
        },
        steps,
        backend: BackendChoice::Cpu,
        seed: 42,
        out_xyz: None,
        out_csv: None,
        out_json: Some(out_json),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_dir: None,

        include_curves: false,
        render_png: None,
        width: 640,
        height: 480,
        xyz_every: None,
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        materials: Default::default(),
        analytics: Default::default(),
    }
}

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "particle_hive_rs_{label}_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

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
    let dir = temp_test_dir("xyz_every_500");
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
        out_dir: None,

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

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn history_retains_more_than_4096_samples_without_truncation() {
    let dir = temp_test_dir("history_retention");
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
        out_dir: None,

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

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn thermo_every_zero_and_zero_steps_edge_cases() {
    let dir = temp_test_dir("edge_cases");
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
        out_dir: None,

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
        out_dir: None,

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

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cmd_run_out_json_includes_diffusion_fit_for_multi_step_run() {
    let cfg_file = temp_path("multi_step_cfg.yml");
    let json_file = temp_path("multi_step_summary.json");
    fs::write(&cfg_file.0, SMALL_TEST_CONFIG_YAML).expect("write test config");

    cmd_run(cpu_run_args(cfg_file.0.clone(), 20, json_file.0.clone()))
        .expect("cmd_run should succeed");

    let raw = fs::read_to_string(&json_file.0).expect("read summary json");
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
    let cfg_file = temp_path("short_run_cfg.yml");
    let json_file = temp_path("short_run_summary.json");
    fs::write(&cfg_file.0, SMALL_TEST_CONFIG_YAML).expect("write test config");

    // Initial sample + 3 stepped samples = 4 samples (< 5 minimum for diffusion_fit)
    cmd_run(cpu_run_args(cfg_file.0.clone(), 3, json_file.0.clone()))
        .expect("short cmd_run should succeed");

    let raw = fs::read_to_string(&json_file.0).expect("read summary json");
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
    let cfg_file = temp_path("custom_windows_cfg.yml");
    let json_file = temp_path("custom_windows_summary.json");
    fs::write(&cfg_file.0, SMALL_TEST_CONFIG_YAML).expect("write test config");

    let mut args = cpu_run_args(cfg_file.0.clone(), 60, json_file.0.clone());
    args.analysis.equilibration_discard = 0.25;
    args.analysis.msd_fit_skip = 0.4;
    cmd_run(args).expect("headless cpu run");

    let raw = fs::read_to_string(&json_file.0).expect("read summary json");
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
        out_dir: None,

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
    let dir = TempTestDir::new("cmd_run_cpu");
    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.count = 32;
    let cfg_path = dir.path("small.yml");
    std::fs::write(
        &cfg_path,
        serialize_yaml_config(&cfg).expect("serialize config"),
    )
    .expect("write config");

    let json_path = dir.path("summary.json");
    let csv_path = dir.path("thermo.csv");
    let xyz_path = dir.path("traj.xyz");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        steps: 60,
        backend: BackendChoice::Cpu,
        seed: 42,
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
        out_dir: None,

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
    let dir = TempTestDir::new("cmd_run_materials");
    let bundle_dir = dir.path("bundle");
    let standalone_csv = dir.path("standalone_materials.csv");
    let cfg_path = dir.path("small.yml");
    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.count = 32;
    std::fs::write(
        &cfg_path,
        serialize_yaml_config(&cfg).expect("serialize config"),
    )
    .expect("write config");

    let mut args = cpu_run_args(cfg_path, 15, dir.path("summary.json"));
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
    let dir = TempTestDir::new("oled_materials_bundle");
    let bundle_dir = dir.path("bundle");
    let standalone_csv = dir.path("standalone_materials.csv");

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
        },
        steps: 20,
        backend: BackendChoice::Cpu,
        seed: 42,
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
        out_dir: Some(bundle_dir.clone()),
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
    let dir = TempTestDir::new("cmd_run_anneal_override");
    let cfg_path = dir.path("anneal.yml");
    let json_path = dir.path("summary.json");
    let xyz_path = dir.path("final.xyz");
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
    let dir = TempTestDir::new("order_history_decimated");
    let cfg_path = dir.path("small.yml");
    std::fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write test config");

    // 1. Summary-only --out-json: records decimated order history and populates stats.
    let summary_only_path = dir.path("summary_only.json");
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
    let curves_path = dir.path("summary_curves.json");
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
    let bundle_dir = dir.path("bundle");
    let mut dir_args = cpu_run_args(cfg_path, 20, dir.path("unused.json"));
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

#[test]
fn drive_headless_simulation_decimates_order_and_caches_estimated_cutoff() {
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = SimBackend::try_new(&cfg, BackendChoice::Cpu, 42, &Default::default())
        .expect("create CPU sim");
    let run = drive_headless_simulation(
        &mut sim,
        &cfg,
        &HeadlessDriverOptions {
            xyz_clusters: None,
            steps: 400,
            thermo_every: None,
            order_every: None,
            need_thermo: true,
            need_msd: true,
            record_order_history: true,
            max_heavy_particles: 20_000,
            out_xyz: None,
            xyz_stride: None,
        },
    )
    .expect("drive simulation");

    // Thermo records all 401 ticks; order is decimated to stride 6 (68 samples: 0,6,..,396,400).
    assert_eq!(run.history.len(), 401);
    assert_eq!(run.order_history.len(), 68);
    // Nearest-neighbor cutoff is refreshed on sample 0 and every 8th order sample: ceil(68 / 8) = 9.
    assert_eq!(run.order_cutoff_refreshes, 9);
}

#[test]
fn cmd_run_unifies_order_diagnostics_history_and_standalone_bundle_csvs() {
    let dir = TempTestDir::new("cmd_run_unify_exports");
    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.count = 64;
    let cfg_path = dir.path("morse64.yml");
    std::fs::write(
        &cfg_path,
        serialize_yaml_config(&cfg).expect("serialize config"),
    )
    .expect("write config");

    let json_path = dir.path("summary.json");
    let bundle_dir = dir.path("bundle");
    let rdf_path = dir.path("standalone_rdf.csv");
    let density_path = dir.path("standalone_density.csv");
    let sq_path = dir.path("standalone_sq.csv");
    let speeds_path = dir.path("standalone_speeds.csv");

    cmd_run(RunArgs {
        materials: Default::default(),
        analytics: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        steps: 40,
        backend: BackendChoice::Cpu,
        seed: 42,
        out_xyz: None,
        out_csv: None,
        out_json: Some(json_path.clone()),
        out_speeds: Some(speeds_path.clone()),
        out_rdf: Some(rdf_path.clone()),
        out_msd: None,
        out_clusters: None,
        out_sq: Some(sq_path.clone()),
        out_density: Some(density_path.clone()),
        out_dir: Some(bundle_dir.clone()),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        xyz_include_analytics: false,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs {
            thermo_every: Some(10),
            order_every: None,
            equilibration_discard: EXPORT_DISCARD,
            msd_fit_skip: EXPORT_MSD_FIT_SKIP,
        },
        out_materials: None,
    })
    .expect("cmd_run with bundle and standalone exports should succeed");

    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read summary json"))
            .expect("parse summary json");
    let ord = summary["order_parameters"]
        .as_object()
        .expect("order_parameters object");
    let expected_keys = [
        "psi4_global",
        "psi6_global",
        "q4_global",
        "q6_global",
        "psi4_local_mean",
        "psi6_local_mean",
        "q4_local_mean",
        "q6_local_mean",
        "cutoff_used",
        "qualified_fraction",
        "mean_neighbors",
    ];
    assert_eq!(ord.len(), expected_keys.len());
    for key in expected_keys {
        assert!(
            ord[key].as_f64().is_some_and(|v| v.is_finite()),
            "expected finite numeric order_parameters.{key}"
        );
    }

    let psi6 = summary["order_parameters"]["psi6_global"]
        .as_f64()
        .expect("psi6_global");
    let latest_val = summary["order_history"]["latest"]["value"]
        .as_f64()
        .expect("order_history.latest.value");
    assert!(
        (psi6 - latest_val).abs() < 1e-6,
        "order_parameters.psi6_global ({psi6}) != order_history.latest.value ({latest_val})"
    );

    let standalone_rdf = std::fs::read_to_string(&rdf_path).expect("read standalone rdf");
    let bundle_rdf = std::fs::read_to_string(bundle_dir.join("rdf.csv")).expect("read bundle rdf");
    assert_eq!(standalone_rdf.lines().count(), 81);
    assert_eq!(bundle_rdf.lines().count(), 81);
    assert_eq!(standalone_rdf, bundle_rdf);

    let standalone_density =
        std::fs::read_to_string(&density_path).expect("read standalone density");
    let bundle_density = std::fs::read_to_string(bundle_dir.join("density_profile.csv"))
        .expect("read bundle density");
    assert_eq!(standalone_density.lines().count(), 41);
    assert_eq!(bundle_density.lines().count(), 41);
    assert_eq!(standalone_density, bundle_density);

    let standalone_sq = std::fs::read_to_string(&sq_path).expect("read standalone sq");
    let bundle_sq =
        std::fs::read_to_string(bundle_dir.join("structure_factor.csv")).expect("read bundle sq");
    assert_eq!(standalone_sq, bundle_sq);

    let standalone_speeds = std::fs::read_to_string(&speeds_path).expect("read standalone speeds");
    let bundle_speeds = std::fs::read_to_string(bundle_dir.join("velocity_histogram.csv"))
        .expect("read bundle speeds");
    assert_eq!(standalone_speeds, bundle_speeds);
}

#[test]
fn cmd_run_unifies_dbscan_clusters_across_all_outputs_on_nacl() {
    let dir = TempTestDir::new("nacl_unified_dbscan");
    let clusters_path = dir.path("clusters.csv");
    let xyz_path = dir.path("final.xyz");
    let json_path = dir.path("summary.json");
    let bundle_dir = dir.path("bundle");

    cmd_run(RunArgs {
        xyz_include_analytics: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("07_ionic_nacl_crystal".to_string()),
        },
        steps: 50,
        backend: BackendChoice::Cpu,
        seed: 42,
        out_xyz: Some(xyz_path.clone()),
        out_csv: None,
        out_json: Some(json_path.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: Some(clusters_path.clone()),
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_dir: Some(bundle_dir.clone()),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    })
    .expect("cmd_run nacl with unified clusters");

    let standalone_clusters =
        std::fs::read_to_string(&clusters_path).expect("read standalone clusters");
    let bundle_clusters =
        std::fs::read_to_string(bundle_dir.join("clusters.csv")).expect("read bundle clusters");
    assert_eq!(
        standalone_clusters, bundle_clusters,
        "--out-clusters and --out-dir/clusters.csv must match byte-for-byte"
    );

    let csv_cluster_ids: Vec<i32> = standalone_clusters
        .lines()
        .skip(1)
        .map(|line| {
            line.split(',')
                .nth(1)
                .expect("cluster_id col")
                .parse::<i32>()
                .expect("parse cluster_id")
        })
        .collect();
    assert_eq!(csv_cluster_ids.len(), 512);

    let xyz_snaps = hive_analytics::read_extended_xyz(&xyz_path).expect("read xyz");
    assert_eq!(xyz_snaps.len(), 1);
    let xyz_snap = &xyz_snaps[0];
    let xyz_raw_cids = xyz_snap
        .cluster_ids
        .as_ref()
        .expect("single-frame xyz should include cluster_id");
    let mut xyz_cluster_by_orig_id = vec![-1i32; csv_cluster_ids.len()];
    for (i, &oid) in xyz_snap.orig_ids.iter().enumerate() {
        let raw = xyz_raw_cids[i];
        xyz_cluster_by_orig_id[oid as usize] = if raw == u32::MAX { -1 } else { raw as i32 };
    }
    assert_eq!(
        xyz_cluster_by_orig_id, csv_cluster_ids,
        "--out-xyz cluster_id column must match --out-clusters"
    );

    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read summary json"))
            .expect("parse summary json");
    let bundle_summary: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(bundle_dir.join("summary.json")).expect("read bundle json"),
    )
    .expect("parse bundle json");
    assert_eq!(summary["clusters"], bundle_summary["clusters"]);
    let radius = summary["provenance"]["analytics_params"]["dbscan_radius"]
        .as_f64()
        .expect("dbscan_radius");
    assert!((radius - 3.25).abs() < 1e-6);

    let noise_from_csv = csv_cluster_ids.iter().filter(|&&id| id < 0).count();
    assert_eq!(
        summary["clusters"]["noise_count"].as_u64(),
        Some(noise_from_csv as u64)
    );

    // Verify custom CLI analytics flags propagate to provenance and exported CSVs.
    let custom_dir = dir.path("custom_bundle");
    let custom_json = dir.path("custom_summary.json");
    cmd_run(RunArgs {
        xyz_include_analytics: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("07_ionic_nacl_crystal".to_string()),
        },
        steps: 5,
        backend: BackendChoice::Cpu,
        seed: 42,
        out_xyz: None,
        out_csv: None,
        out_json: Some(custom_json.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_dir: Some(custom_dir.clone()),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        set: Vec::new(),
        analysis: crate::cli::AnalysisWindowArgs::default(),
        analytics: crate::cli::AnalyticsCliArgs {
            rdf_r_max: Some(10.5),
            rdf_bins: Some(24),
            sq_q_points: Some(40),
            density_axis: Some("y".to_string()),
            density_bins: Some(12),
            velocity_bins: Some(16),
            dbscan_radius: Some(4.0),
            dbscan_min_points: Some(4),
            dbscan_species: Some(vec!["0".to_string()]),
            max_heavy_particles: Some(1000),
        },
        materials: Default::default(),
    })
    .expect("cmd_run with custom analytics flags");

    let custom_summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&custom_json).expect("read custom summary"))
            .expect("parse custom summary");
    let ap = &custom_summary["provenance"]["analytics_params"];
    assert_eq!(ap["rdf_r_max"], 10.5);
    assert_eq!(ap["rdf_bins"], 24);
    assert_eq!(ap["sq_q_points"], 40);
    assert_eq!(ap["density_axis"], 1);
    assert_eq!(ap["density_bins"], 12);
    assert_eq!(ap["velocity_bins"], 16);
    assert_eq!(ap["dbscan_radius"], 4.0);
    assert_eq!(ap["dbscan_min_points"], 4);
    assert_eq!(ap["dbscan_species_filter"], serde_json::json!([0]));
    assert_eq!(ap["max_heavy_particles"], 1000);

    assert_eq!(
        std::fs::read_to_string(custom_dir.join("rdf.csv"))
            .expect("read rdf.csv")
            .lines()
            .count(),
        25
    );
    assert_eq!(
        std::fs::read_to_string(custom_dir.join("density_profile.csv"))
            .expect("read density_profile.csv")
            .lines()
            .count(),
        13
    );
    assert_eq!(
        std::fs::read_to_string(custom_dir.join("velocity_histogram.csv"))
            .expect("read velocity_histogram.csv")
            .lines()
            .count(),
        17
    );
}

#[test]
fn cmd_run_rejects_invalid_structural_cli_flags_before_simulation() {
    let dir = TempTestDir::new("cmd_run_invalid_structural");
    let json_path = dir.path("should_not_exist.json");

    // 2D preset rejects --density-axis z
    let mut bad_axis = cpu_run_args(dir.path("unused.yml"), 5, json_path.clone());
    bad_axis.source.config = None;
    bad_axis.source.preset = Some("01_morse_liquids".to_string());
    bad_axis.analytics.density_axis = Some("z".to_string());
    assert!(cmd_run(bad_axis).is_err());
    assert!(!json_path.exists());

    // Non-positive or non-finite --dbscan-radius fails before simulation instead of falling back to 3.6
    for bad_r in [0.0, -2.0, f32::NAN, f32::INFINITY] {
        let mut bad_radius = cpu_run_args(dir.path("unused.yml"), 5, json_path.clone());
        bad_radius.source.config = None;
        bad_radius.source.preset = Some("19_oled_bilayer_interface".to_string());
        bad_radius.analytics.dbscan_radius = Some(bad_r);
        assert!(cmd_run(bad_radius).is_err());
        assert!(!json_path.exists());
    }

    // Unknown --dbscan-species fails before simulation
    let mut bad_species = cpu_run_args(dir.path("unused.yml"), 5, json_path.clone());
    bad_species.source.config = None;
    bad_species.source.preset = Some("19_oled_bilayer_interface".to_string());
    bad_species.analytics.dbscan_species = Some(vec!["UnknownSpecies".to_string()]);
    assert!(cmd_run(bad_species).is_err());
    assert!(!json_path.exists());
}

#[test]
fn cmd_run_oled_bilayer_defaults_to_y_density_axis_and_matches_cluster_exports() {
    let dir = TempTestDir::new("cmd_run_oled_structural");
    let json_path = dir.path("summary.json");
    let clusters_path = dir.path("clusters.csv");
    let density_path = dir.path("density.csv");
    let bundle_dir = dir.path("bundle");

    // 1. Default structural params on preset 19 (OLED bilayer)
    let mut args = cpu_run_args(dir.path("unused.yml"), 15, json_path.clone());
    args.source.config = None;
    args.source.preset = Some("19_oled_bilayer_interface".to_string());
    args.set = vec!["simulation.count=64".to_string()];
    args.out_clusters = Some(clusters_path.clone());
    args.out_density = Some(density_path.clone());
    args.out_dir = Some(bundle_dir.clone());
    cmd_run(args).expect("oled bilayer cmd_run should succeed");

    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read summary"))
            .expect("parse summary");
    assert_eq!(summary["provenance"]["analytics_params"]["density_axis"], 1);
    assert_eq!(summary["density_profile"]["axis"], 1);

    let standalone_density =
        std::fs::read_to_string(&density_path).expect("read standalone density");
    let bundle_density = std::fs::read_to_string(bundle_dir.join("density_profile.csv"))
        .expect("read bundle density");
    assert_eq!(standalone_density, bundle_density);

    let standalone_clusters =
        std::fs::read_to_string(&clusters_path).expect("read standalone clusters");
    let bundle_clusters =
        std::fs::read_to_string(bundle_dir.join("clusters.csv")).expect("read bundle clusters");
    assert_eq!(standalone_clusters, bundle_clusters);

    let mut unique_clusters = std::collections::BTreeSet::new();
    let mut noise_count = 0usize;
    for line in standalone_clusters.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cid: i32 = line
            .split(',')
            .nth(1)
            .expect("cluster_id column")
            .parse()
            .expect("parse cluster_id");
        if cid < 0 {
            noise_count += 1;
        } else {
            unique_clusters.insert(cid);
        }
    }
    assert_eq!(
        summary["clusters"]["num_clusters"].as_u64(),
        Some(unique_clusters.len() as u64)
    );
    assert_eq!(
        summary["clusters"]["noise_count"].as_u64(),
        Some(noise_count as u64)
    );

    // 2. Explicit structural CLI overrides on preset 19
    let json_ovr = dir.path("summary_override.json");
    let clusters_ovr = dir.path("clusters_override.csv");
    let density_ovr = dir.path("density_override.csv");
    let mut ovr_args = cpu_run_args(dir.path("unused.yml"), 15, json_ovr.clone());
    ovr_args.source.config = None;
    ovr_args.source.preset = Some("19_oled_bilayer_interface".to_string());
    ovr_args.set = vec!["simulation.count=64".to_string()];
    ovr_args.out_clusters = Some(clusters_ovr.clone());
    ovr_args.out_density = Some(density_ovr.clone());
    ovr_args.analytics = crate::cli::AnalyticsCliArgs {
        density_axis: Some("z".to_string()),
        density_bins: Some(12),
        dbscan_radius: Some(2.2),
        dbscan_min_points: Some(2),
        dbscan_species: Some(vec!["HTL".to_string()]),
        ..Default::default()
    };
    cmd_run(ovr_args).expect("oled bilayer override cmd_run should succeed");

    let ovr_summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_ovr).expect("read override json"))
            .expect("parse override json");
    assert_eq!(
        ovr_summary["provenance"]["analytics_params"]["density_axis"],
        2
    );
    assert_eq!(
        ovr_summary["provenance"]["analytics_params"]["density_bins"],
        12
    );
    assert!(
        (ovr_summary["provenance"]["analytics_params"]["dbscan_radius"]
            .as_f64()
            .unwrap()
            - 2.2)
            .abs()
            < 1e-5
    );
    assert_eq!(
        ovr_summary["provenance"]["analytics_params"]["dbscan_min_points"],
        2
    );
    assert_eq!(
        ovr_summary["provenance"]["analytics_params"]["dbscan_species_filter"],
        serde_json::json!([0])
    );
    assert_eq!(ovr_summary["density_profile"]["axis"], 2);
    let density_rows = std::fs::read_to_string(&density_ovr)
        .expect("read override density")
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .count();
    assert_eq!(density_rows, 12);

    let ovr_clusters_csv = std::fs::read_to_string(&clusters_ovr).expect("read override clusters");
    let mut ovr_unique = std::collections::BTreeSet::new();
    for line in ovr_clusters_csv.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cid: i32 = line
            .split(',')
            .nth(1)
            .expect("cluster_id column")
            .parse()
            .expect("parse cluster_id");
        if cid >= 0 {
            ovr_unique.insert(cid);
        }
    }
    assert_eq!(
        ovr_summary["clusters"]["num_clusters"].as_u64(),
        Some(ovr_unique.len() as u64)
    );
}
fn gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 32);
    // Standard GZIP header: ID1, ID2, CM=DEFLATE, FLG=0, MTIME=0, XFL=0, OS=255
    out.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff]);

    let mut offset = 0usize;
    loop {
        let remaining = data.len() - offset;
        let chunk_len = remaining.min(u16::MAX as usize);
        let is_final = offset + chunk_len >= data.len();
        out.push(if is_final { 0x01 } else { 0x00 });
        let len_u16 = chunk_len as u16;
        out.extend_from_slice(&len_u16.to_le_bytes());
        out.extend_from_slice(&(!len_u16).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + chunk_len]);
        offset += chunk_len;
        if is_final {
            break;
        }
    }

    // IEEE 802.3 CRC32
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc ^= 0xffff_ffff;
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[test]
fn cmd_run_xyz_include_analytics_roundtrip() {
    let dir = TempTestDir::new("xyz_include_analytics");
    let cfg_path = dir.path("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_with = dir.path("with_analytics.xyz");
    let mut args_with = cpu_run_args(cfg_path.clone(), 15, dir.path("unused1.json"));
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
    let xyz_without = dir.path("without_analytics.xyz");
    let mut args_without = cpu_run_args(cfg_path, 15, dir.path("unused2.json"));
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
    let dir = TempTestDir::new("cmd_analyze");
    let cfg_path = dir.path("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path.clone(), 20, dir.path("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = true;
    cmd_run(run_args).expect("generate multi-frame trajectory");

    // Write gzipped copy (.xyz.gz)
    let gz_path = dir.path("traj.xyz.gz");
    let xyz_bytes = fs::read(&xyz_path).expect("read xyz bytes");
    fs::write(&gz_path, gzip_stored(&xyz_bytes)).expect("write xyz.gz");

    // 1. Analyze plain .xyz with inferred config and full bundle directory
    let bundle_dir = dir.path("bundle_xyz");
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
    let json_gz = dir.path("frame1_summary.json");
    let csv_gz = dir.path("frame1_thermo.csv");
    let speeds_gz = dir.path("frame1_speeds.csv");
    let rdf_gz = dir.path("frame1_rdf.csv");
    let msd_gz = dir.path("frame1_msd.csv");
    let clusters_gz = dir.path("frame1_clusters.csv");
    let sq_gz = dir.path("frame1_sq.csv");
    let density_gz = dir.path("frame1_density.csv");
    let materials_gz = dir.path("frame1_materials.csv");

    cmd_analyze(AnalyzeArgs {
        trajectory: gz_path.clone(),
        config: Some(cfg_path),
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
fn cmd_analyze_frame_zero_step_window_analytics_flags_and_clusters() {
    let dir = TempTestDir::new("cmd_analyze_flags_slicing");
    let cfg_path = dir.path("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path.clone(), 20, dir.path("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = true;
    cmd_run(run_args).expect("generate multi-frame trajectory");

    let frames = hive_analytics::read_extended_xyz_frames(&xyz_path).expect("read xyz");
    let cfg = hive_core::parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse cfg");
    let frame0_thermo = hive_analytics::compute_thermo(&frames[0].snapshot, &cfg, 0.0);

    // 1. --frame 0 must record 1 sample and match frame 0 temperature
    let json_f0 = dir.path("frame0_summary.json");
    let clusters_f0 = dir.path("frame0_clusters.csv");
    cmd_analyze(AnalyzeArgs {
        trajectory: xyz_path.clone(),
        config: Some(cfg_path.clone()),
        preset: None,
        frame: FrameSelector::Index(0),
        start_step: None,
        stop_step: None,
        out_csv: None,
        out_json: Some(json_f0.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: Some(clusters_f0.clone()),
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: crate::cli::AnalyticsCliArgs {
            rdf_r_max: Some(5.0),
            rdf_bins: Some(64),
            sq_q_points: Some(48),
            density_axis: Some("y".to_string()),
            density_bins: Some(16),
            velocity_bins: Some(24),
            dbscan_radius: Some(0.05),
            dbscan_min_points: Some(4),
            dbscan_species: Some(vec!["ligand".to_string()]),
            max_heavy_particles: Some(500),
        },
        materials: Default::default(),
    })
    .expect("analyze frame 0 with analytics flags");

    let summary_f0: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_f0).expect("read frame0 summary"))
            .expect("parse frame0 summary");
    assert_eq!(summary_f0["step"], 0);
    assert_eq!(summary_f0["thermodynamics"]["samples_recorded"], 1);
    assert_eq!(summary_f0["msd"]["samples_recorded"], 1);
    assert_eq!(summary_f0["order_history"]["samples_recorded"], 1);
    assert_eq!(
        summary_f0["provenance"]["kinetic_only_pressure_through_step"],
        0
    );
    let json_temp = summary_f0["thermodynamics"]["temperature"]
        .as_f64()
        .expect("temperature");
    assert!(
        (json_temp - frame0_thermo.temperature as f64).abs() < 1e-4,
        "expected step-0 temperature {}, got {json_temp}",
        frame0_thermo.temperature
    );
    let ap = &summary_f0["provenance"]["analytics_params"];
    assert_eq!(ap["rdf_r_max"], 5.0);
    assert_eq!(ap["rdf_bins"], 64);
    assert_eq!(ap["sq_q_points"], 48);
    assert_eq!(ap["density_axis"], 1);
    assert_eq!(ap["density_bins"], 16);
    assert_eq!(ap["velocity_bins"], 24);
    assert!((ap["dbscan_radius"].as_f64().unwrap() - 0.05).abs() < 1e-6);
    assert_eq!(ap["dbscan_min_points"], 4);
    assert_eq!(ap["dbscan_species_filter"], serde_json::json!([0]));
    assert_eq!(ap["max_heavy_particles"], 500);

    // With dbscan_radius=0.05 and min_points=4, standalone clusters CSV must assign all particles to noise (-1).
    let clusters_csv = fs::read_to_string(&clusters_f0).expect("read clusters csv");
    let cluster_rows: Vec<&str> = clusters_csv.lines().skip(1).collect();
    assert!(!cluster_rows.is_empty());
    assert!(
        cluster_rows
            .iter()
            .all(|line| line.split(',').nth(1) == Some("-1")),
        "expected all particles to be noise with radius=0.05, got:\n{clusters_csv}"
    );

    // 2. --start-step / --stop-step filters frames to [5..=15] (3 frames: steps 5, 10, 15)
    let json_win = dir.path("window_summary.json");
    cmd_analyze(AnalyzeArgs {
        trajectory: xyz_path.clone(),
        config: Some(cfg_path.clone()),
        preset: None,
        frame: FrameSelector::Last,
        start_step: Some(5),
        stop_step: Some(15),
        out_csv: None,
        out_json: Some(json_win.clone()),
        out_speeds: None,
        out_rdf: None,
        out_msd: None,
        out_clusters: None,
        out_sq: None,
        out_density: None,
        out_materials: None,
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    })
    .expect("analyze step window 5..=15");
    let summary_win: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&json_win).expect("read window summary"))
            .expect("parse window summary");
    assert_eq!(summary_win["step"], 15);
    assert_eq!(summary_win["thermodynamics"]["samples_recorded"], 3);
    assert_eq!(
        summary_win["provenance"]["kinetic_only_pressure_through_step"],
        15
    );

    // 3. Invalid analytics flag value must fail with a clear error
    let err = cmd_analyze(AnalyzeArgs {
        trajectory: xyz_path,
        config: Some(cfg_path),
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
        out_dir: None,
        include_curves: false,
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: crate::cli::AnalyticsCliArgs {
            rdf_r_max: Some(-1.0),
            ..Default::default()
        },
        materials: Default::default(),
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("--rdf-r-max"), "got: {err}");
}

#[test]
fn cmd_render_from_xyz_snapshot_and_frame_error() {
    let dir = TempTestDir::new("cmd_render_from_xyz");
    let cfg_path = dir.path("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path, 10, dir.path("unused.json"));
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
        out: dir.path("never.png"),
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
    let png_path = dir.path("frame1.png");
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
    let dir = TempTestDir::new("unsampled_final_readback");
    let xyz_path = dir.path("traj.xyz");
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
    let dir = TempTestDir::new("order_history_estimator_curves");
    let cfg_path = dir.path("small.yml");
    std::fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write test config");

    let curves_path = dir.path("curves.json");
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

    let bundle_dir = dir.path("bundle");
    let mut dir_args = cpu_run_args(cfg_path, 20, dir.path("unused.json"));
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
    let dir = TempTestDir::new("computed_observables_cache");
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = CpuSimulation::try_new(&cfg, 42).expect("create cpu sim");
    sim.step(15);
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = export_cfg.params.sanitized();

    let mut args = cpu_run_args(dir.path("cfg.yml"), 15, dir.path("summary.json"));
    args.out_xyz = Some(dir.path("final.xyz"));
    args.out_rdf = Some(dir.path("rdf.csv"));
    args.out_clusters = Some(dir.path("clusters.csv"));
    args.out_speeds = Some(dir.path("speeds.csv"));
    args.out_sq = Some(dir.path("sq.csv"));
    args.out_density = Some(dir.path("density.csv"));
    args.out_dir = Some(dir.path("bundle"));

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
        thermo_history: &history,
        virial: final_virial,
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
    let dir = TempTestDir::new("computed_observables_heavy_guard");
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = CpuSimulation::try_new(&cfg, 42).expect("create cpu sim");
    sim.step(5);
    let final_snap = sim.snapshot();
    assert_eq!(final_snap.len(), 64);

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params.max_heavy_particles = 16; // Below final_snap.len() (64)
    export_cfg.params = export_cfg.params.sanitized();

    let mut args = cpu_run_args(dir.path("cfg.yml"), 5, dir.path("summary.json"));
    args.out_xyz = Some(dir.path("final.xyz"));
    args.out_rdf = Some(dir.path("rdf.csv"));
    args.out_clusters = Some(dir.path("clusters.csv"));
    args.out_speeds = Some(dir.path("speeds.csv"));
    args.out_sq = Some(dir.path("sq.csv"));
    args.out_density = Some(dir.path("density.csv"));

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
        thermo_history: &history,
        virial: sim.stats().sum_virial,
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
