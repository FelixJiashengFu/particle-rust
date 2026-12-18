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
    let dir = tempfile::tempdir().expect("create temp test dir");
    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.count = 64;
    let cfg_path = dir.path().join("morse64.yml");
    std::fs::write(
        &cfg_path,
        serialize_yaml_config(&cfg).expect("serialize config"),
    )
    .expect("write config");
    let json_path = dir.path().join("summary.json");
    let bundle_dir = dir.path().join("bundle");
    let rdf_path = dir.path().join("standalone_rdf.csv");
    let density_path = dir.path().join("standalone_density.csv");
    let sq_path = dir.path().join("standalone_sq.csv");
    let speeds_path = dir.path().join("standalone_speeds.csv");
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
        out_mixing: None,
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
    let dir = tempfile::tempdir().expect("create temp test dir");
    let clusters_path = dir.path().join("clusters.csv");
    let xyz_path = dir.path().join("final.xyz");
    let json_path = dir.path().join("summary.json");
    let bundle_dir = dir.path().join("bundle");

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
        out_mixing: None,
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
    let custom_dir = dir.path().join("custom_bundle");
    let custom_json = dir.path().join("custom_summary.json");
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
        out_mixing: None,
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
            ..Default::default()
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
    let dir = tempfile::tempdir().expect("create temp test dir");
    let json_path = dir.path().join("should_not_exist.json");

    // 2D preset rejects --density-axis z
    let mut bad_axis = cpu_run_args(dir.path().join("unused.yml"), 5, json_path.clone());
    bad_axis.source.config = None;
    bad_axis.source.preset = Some("01_morse_liquids".to_string());
    bad_axis.analytics.density_axis = Some("z".to_string());
    assert!(cmd_run(bad_axis).is_err());
    assert!(!json_path.exists());

    // Non-positive or non-finite --dbscan-radius fails before simulation instead of falling back to 3.6
    for bad_r in [0.0, -2.0, f32::NAN, f32::INFINITY] {
        let mut bad_radius = cpu_run_args(dir.path().join("unused.yml"), 5, json_path.clone());
        bad_radius.source.config = None;
        bad_radius.source.preset = Some("19_oled_bilayer_interface".to_string());
        bad_radius.analytics.dbscan_radius = Some(bad_r);
        assert!(cmd_run(bad_radius).is_err());
        assert!(!json_path.exists());
    }

    // Unknown --dbscan-species fails before simulation
    let mut bad_species = cpu_run_args(dir.path().join("unused.yml"), 5, json_path.clone());
    bad_species.source.config = None;
    bad_species.source.preset = Some("19_oled_bilayer_interface".to_string());
    bad_species.analytics.dbscan_species = Some(vec!["UnknownSpecies".to_string()]);
    assert!(cmd_run(bad_species).is_err());
    assert!(!json_path.exists());
}

#[test]
fn cmd_run_oled_bilayer_defaults_to_y_density_axis_and_matches_cluster_exports() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let json_path = dir.path().join("summary.json");
    let clusters_path = dir.path().join("clusters.csv");
    let density_path = dir.path().join("density.csv");
    let bundle_dir = dir.path().join("bundle");

    // 1. Default structural params on preset 19 (OLED bilayer)
    let mut args = cpu_run_args(dir.path().join("unused.yml"), 15, json_path.clone());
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
    let json_ovr = dir.path().join("summary_override.json");
    let clusters_ovr = dir.path().join("clusters_override.csv");
    let density_ovr = dir.path().join("density_override.csv");
    let mut ovr_args = cpu_run_args(dir.path().join("unused.yml"), 15, json_ovr.clone());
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
