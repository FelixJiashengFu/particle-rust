use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use hive_analytics::{
    AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, RunProvenance,
    ThermoHistory,
};
use hive_core::{
    builtin_presets, parse_yaml_config, serialize_yaml_config, CpuSimulation, RuntimeOverrides,
};

use super::driver::{expected_thermo_samples, resolve_thermo_stride};
use super::export::ComputedObservables;
use super::{cmd_bench, cmd_run};
use crate::choices::{ColorModeChoice, ColormapChoice};
use crate::cli::{AnalysisWindowArgs, BackendChoice, BenchArgs, ConfigSourceArgs, RunArgs};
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
        source: ConfigSourceArgs {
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
        set: Vec::new(),
        analysis: AnalysisWindowArgs::default(),
        materials: Default::default(),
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

    let mut args = cpu_run_args(cfg_path, 1000, json_path.clone());
    args.out_xyz = Some(xyz_path.clone());
    args.width = 320;
    args.height = 240;
    args.xyz_every = Some(500);
    cmd_run(args).expect("cmd_run with --xyz-every 500");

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

    let mut args = cpu_run_args(cfg_path, 4500, json_path.clone());
    args.out_csv = Some(csv_path.clone());
    args.width = 320;
    args.height = 240;
    args.analysis.thermo_every = Some(1);
    cmd_run(args).expect("cmd_run with 4500 steps and --thermo-every 1");

    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).expect("read summary json"))
            .expect("parse summary json");
    assert_eq!(json["thermodynamics"]["samples_recorded"], 4501);

    let csv_text = std::fs::read_to_string(&csv_path).expect("read csv");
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

    let mut args = cpu_run_args(cfg_path.clone(), 100, json_zero_stride.clone());
    args.width = 320;
    args.height = 240;
    args.analysis.thermo_every = Some(0);
    cmd_run(args).expect("cmd_run with --thermo-every 0 should not stall");

    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&json_zero_stride).expect("read zero_stride json"),
    )
    .expect("parse zero_stride json");
    assert_eq!(json["thermodynamics"]["samples_recorded"], 101);
    assert!(!json["statistics"]["thermo"].is_null());

    let mut args0 = cpu_run_args(cfg_path, 0, json_zero_steps.clone());
    args0.width = 320;
    args0.height = 240;
    cmd_run(args0).expect("cmd_run with 0 steps should succeed");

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
        source: ConfigSourceArgs::default(),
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
        set: Vec::new(),
        analysis: AnalysisWindowArgs::default(),
        materials: Default::default(),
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

    let mut args = cpu_run_args(cfg_path, 60, json_path.clone());
    args.out_xyz = Some(xyz_path.clone());
    args.out_csv = Some(csv_path.clone());
    args.width = 320;
    args.height = 240;
    args.xyz_every = Some(5);
    cmd_run(args).expect("cmd_run cpu should succeed");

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
    assert_eq!(bundle_csv.lines().count(), 13);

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
        source: ConfigSourceArgs {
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
        set: vec!["simulation.count=64".to_string()],
        analysis: AnalysisWindowArgs::default(),
        materials: Default::default(),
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
    assert!(
        temp > 1.5,
        "expected CLI target_velocity override to persist over annealing, got T={temp}"
    );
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
fn cmd_run_gates_order_history_to_curves_and_bundle_dir() {
    let dir = TempTestDir::new("order_history_gating");
    let cfg_path = dir.path("small.yml");
    std::fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write test config");

    let summary_only_path = dir.path("summary_only.json");
    cmd_run(cpu_run_args(
        cfg_path.clone(),
        20,
        summary_only_path.clone(),
    ))
    .expect("summary-only cmd_run should succeed");

    let summary_only: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&summary_only_path).expect("read summary_only.json"),
    )
    .expect("parse summary_only.json");
    assert_eq!(summary_only["order_history"]["samples_recorded"], 1);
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

    let curves_path = dir.path("summary_curves.json");
    let mut curves_args = cpu_run_args(cfg_path.clone(), 20, curves_path.clone());
    curves_args.include_curves = true;
    cmd_run(curves_args).expect("include-curves cmd_run should succeed");

    let with_curves: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&curves_path).expect("read summary_curves.json"),
    )
    .expect("parse summary_curves.json");
    assert_eq!(with_curves["order_history"]["samples_recorded"], 21);
    let curve_rows = with_curves["curves"]["order_history"]
        .as_array()
        .expect("curves.order_history array");
    assert_eq!(curve_rows.len(), 21);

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

    let order_csv = std::fs::read_to_string(bundle_dir.join("order_history.csv"))
        .expect("read bundle order_history.csv");
    let data_rows = order_csv
        .lines()
        .filter(|line| !line.starts_with('#') && !line.starts_with("time,") && !line.is_empty())
        .count();
    assert_eq!(data_rows, 21);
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
    let clusters_path = dir.path("standalone_clusters.csv");
    let xyz_path = dir.path("final.xyz");

    let mut args = cpu_run_args(cfg_path, 40, json_path.clone());
    args.out_xyz = Some(xyz_path);
    args.out_speeds = Some(speeds_path.clone());
    args.out_rdf = Some(rdf_path.clone());
    args.out_clusters = Some(clusters_path.clone());
    args.out_sq = Some(sq_path.clone());
    args.out_density = Some(density_path.clone());
    args.out_dir = Some(bundle_dir.clone());
    args.width = 320;
    args.height = 240;
    args.analysis = AnalysisWindowArgs {
        thermo_every: Some(10),
        equilibration_discard: EXPORT_DISCARD,
        msd_fit_skip: EXPORT_MSD_FIT_SKIP,
    };
    cmd_run(args).expect("cmd_run with bundle and standalone exports should succeed");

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

    let standalone_clusters =
        std::fs::read_to_string(&clusters_path).expect("read standalone clusters");
    let bundle_clusters =
        std::fs::read_to_string(bundle_dir.join("clusters.csv")).expect("read bundle clusters");
    assert_eq!(standalone_clusters, bundle_clusters);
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

    let provenance = RunProvenance::new(
        APP_VERSION,
        42,
        None,
        None,
        cfg.simulation.dt,
        "cpu",
        false,
        RuntimeOverrides::default(),
        export_cfg.params.clone(),
    );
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

    let provenance = RunProvenance::new(
        APP_VERSION,
        42,
        None,
        None,
        cfg.simulation.dt,
        "cpu",
        false,
        RuntimeOverrides::default(),
        export_cfg.params.clone(),
    );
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
