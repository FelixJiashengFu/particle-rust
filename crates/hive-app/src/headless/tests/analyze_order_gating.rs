use std::fs;
use std::path::PathBuf;

use super::super::{cmd_analyze, cmd_run, hydrate_analysis_trajectory};
use super::{cpu_run_args, SMALL_TEST_CONFIG_YAML};
use crate::cli::{AnalyzeArgs, FrameSelector};

fn base_analyze_args(trajectory: PathBuf) -> AnalyzeArgs {
    AnalyzeArgs {
        trajectory,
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
        out_dir: None,
        include_curves: false,
        seed: None,
        set: Vec::new(),
        analysis: crate::cli::WindowFractionArgs::default(),
        analytics: Default::default(),
        materials: Default::default(),
    }
}

#[test]
fn hydrate_analysis_trajectory_gates_order_history_on_bundle_targets() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    // Generate a trajectory WITHOUT embedded order metrics.
    let xyz_no_order = dir.path().join("no_order.xyz");
    let mut run_args = cpu_run_args(cfg_path.clone(), 20, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_no_order.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = false;
    cmd_run(run_args).expect("generate trajectory without embedded order");

    // Standalone CSV-only run (--out-rdf, no --out-json/--out-dir) skips order_history.
    let mut rdf_only_args = base_analyze_args(xyz_no_order.clone());
    rdf_only_args.out_rdf = Some(dir.path().join("rdf_only.csv"));
    let hydrated_rdf_only =
        hydrate_analysis_trajectory(&rdf_only_args).expect("hydrate rdf-only analysis");
    assert!(
        hydrated_rdf_only.hydrated.order_history.is_empty(),
        "order_history must be skipped when neither --out-json nor --out-dir is set"
    );

    // Bundle run (--out-json alongside --out-rdf) computes full order_history.
    let mut json_and_rdf_args = base_analyze_args(xyz_no_order.clone());
    json_and_rdf_args.out_rdf = Some(dir.path().join("rdf_with_json.csv"));
    json_and_rdf_args.out_json = Some(dir.path().join("summary.json"));
    let hydrated_json =
        hydrate_analysis_trajectory(&json_and_rdf_args).expect("hydrate json+rdf analysis");
    assert_eq!(
        hydrated_json.hydrated.order_history.len(),
        5,
        "order_history must be computed for all 5 frames when --out-json is set"
    );

    // Bundle directory run (--out-dir) also computes full order_history.
    let mut dir_args = base_analyze_args(xyz_no_order.clone());
    dir_args.out_dir = Some(dir.path().join("bundle_dir"));
    let hydrated_dir = hydrate_analysis_trajectory(&dir_args).expect("hydrate out-dir analysis");
    assert_eq!(
        hydrated_dir.hydrated.order_history.len(),
        5,
        "order_history must be computed for all 5 frames when --out-dir is set"
    );

    // Bundle run with --max-heavy-particles below snapshot size still skips order recomputation.
    let mut heavy_guarded_args = base_analyze_args(xyz_no_order);
    heavy_guarded_args.out_json = Some(dir.path().join("summary_guarded.json"));
    heavy_guarded_args.analytics.max_heavy_particles = Some(8);
    let hydrated_guarded =
        hydrate_analysis_trajectory(&heavy_guarded_args).expect("hydrate heavy-guarded analysis");
    assert!(
        hydrated_guarded.hydrated.order_history.is_empty(),
        "max_heavy_particles guard must still skip order recomputation for oversized snapshots"
    );
}

#[test]
fn cmd_analyze_out_rdf_matches_with_and_without_bundle_output() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg_path = dir.path().join("small.yml");
    fs::write(&cfg_path, SMALL_TEST_CONFIG_YAML).expect("write config");

    let xyz_path = dir.path().join("traj.xyz");
    let mut run_args = cpu_run_args(cfg_path, 20, dir.path().join("unused.json"));
    run_args.out_json = None;
    run_args.out_xyz = Some(xyz_path.clone());
    run_args.xyz_every = Some(5);
    run_args.xyz_include_analytics = false;
    cmd_run(run_args).expect("generate trajectory");

    let rdf_standalone = dir.path().join("rdf_standalone.csv");
    let mut standalone_args = base_analyze_args(xyz_path.clone());
    standalone_args.out_rdf = Some(rdf_standalone.clone());
    cmd_analyze(standalone_args).expect("cmd_analyze --out-rdf standalone");

    let rdf_with_json = dir.path().join("rdf_with_json.csv");
    let summary_json = dir.path().join("summary.json");
    let mut bundle_args = base_analyze_args(xyz_path);
    bundle_args.out_rdf = Some(rdf_with_json.clone());
    bundle_args.out_json = Some(summary_json.clone());
    cmd_analyze(bundle_args).expect("cmd_analyze --out-rdf --out-json");

    let standalone_csv = fs::read_to_string(&rdf_standalone).expect("read standalone rdf");
    let bundle_csv = fs::read_to_string(&rdf_with_json).expect("read bundle rdf");
    assert!(!standalone_csv.is_empty());
    assert_eq!(
        standalone_csv, bundle_csv,
        "--out-rdf output must be identical whether or not --out-json is requested"
    );

    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&summary_json).expect("read summary json"))
            .expect("parse summary json");
    assert_eq!(
        summary["order_history"]["samples_recorded"], 5,
        "summary.json must still contain full order_history when --out-json is set"
    );
}
