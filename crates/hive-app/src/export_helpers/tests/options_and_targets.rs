use super::super::*;
use hive_analytics::MsdTracker;
use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation};

#[test]
fn studio_export_bundle_includes_materials_csv_and_summary() {
    let preset = hive_core::find_preset("18_oled_host_guest").expect("oled preset");
    let state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        crate::ui::i18n::UiLang::En,
    )
    .expect("studio state");
    let mut cfg = state.sim.effective_config().clone();
    cfg.simulation.count = 48;
    let sim = hive_core::CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();
    let cache = AnalyticsCache::new();

    let bundle = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert!(bundle.materials.is_some());
    assert!(bundle.summary_json["materials"].is_object());

    let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir_3.path().to_path_buf();
    let manifest = bundle.write_bundle_dir(&dir).expect("write bundle dir");
    assert!(dir.join("materials.csv").is_file());
    assert!(manifest
        .files
        .iter()
        .any(|f| f.dataset == "materials" && f.path == "materials.csv"));
}

#[test]
fn resolve_and_save_materials_csv_handles_precomputed_fallback_and_missing_options() {
    let preset = hive_core::find_preset("18_oled_host_guest").expect("oled preset");
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 48;
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();
    let opts = AnalyticsParams::for_config(&cfg)
        .materials
        .expect("materials opts");

    let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir_4.path().to_path_buf();
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let precomputed_path = dir.join("precomputed.csv");
    let fallback_path = dir.join("fallback.csv");
    let missing_opts_path = dir.join("missing_opts.csv");

    let precomputed =
        hive_analytics::materials_morphology(&snap, opts).expect("compute morphology");
    resolve_and_save_materials_csv(&precomputed_path, Some(&precomputed), &snap, None)
        .expect("save precomputed morphology");
    resolve_and_save_materials_csv(&fallback_path, None, &snap, Some(opts))
        .expect("compute and save fallback morphology");

    assert_eq!(
        std::fs::read_to_string(&precomputed_path).expect("read precomputed"),
        std::fs::read_to_string(&fallback_path).expect("read fallback"),
    );

    let err = resolve_and_save_materials_csv(&missing_opts_path, None, &snap, None)
        .expect_err("missing options should error");
    assert!(err.to_string().contains("No particle species available"));
    assert!(!missing_opts_path.exists());
}

#[test]
fn resolve_analytics_params_validates_and_applies_overrides() {
    use crate::cli::{AnalysisWindowArgs, AnalyticsCliArgs};

    let nacl_preset = hive_core::find_preset("07_ionic_nacl_crystal").expect("nacl preset");
    let nacl_cfg = parse_yaml_config(nacl_preset.yaml).expect("parse nacl");
    let analysis = AnalysisWindowArgs {
        order_every: Default::default(),
        thermo_every: None,
        equilibration_discard: 0.25,
        msd_fit_skip: 0.35,
    };

    let defaults = resolve_analytics_params(
        &nacl_cfg,
        &analysis,
        &AnalyticsCliArgs::default(),
        AnalyticsParams::for_config(&nacl_cfg).materials,
    )
    .expect("default analytics params");
    assert!((defaults.dbscan_radius - 3.25).abs() < 1e-6);
    assert_eq!(defaults.stats_discard, 0.25);
    assert_eq!(defaults.msd_fit_skip, 0.35);

    let custom = AnalyticsCliArgs {
        rdf_r_max: Some(11.5),
        rdf_bins: Some(48),
        sq_q_points: Some(64),
        density_axis: Some("z".to_string()),
        density_bins: Some(20),
        velocity_bins: Some(16),
        dbscan_radius: Some(4.2),
        dbscan_min_points: Some(5),
        dbscan_species: Some(vec![
            nacl_cfg.particles[0].name.to_ascii_lowercase(),
            "1".to_string(),
            "0".to_string(),
        ]),
        order_species: None,
        order_min_neighbors: None,
        max_heavy_particles: Some(1234),
    };
    let resolved =
        resolve_analytics_params(&nacl_cfg, &analysis, &custom, None).expect("custom params");
    assert_eq!(resolved.rdf_r_max, 11.5);
    assert_eq!(resolved.rdf_bins, 48);
    assert_eq!(resolved.sq_q_points, 64);
    assert_eq!(resolved.density_axis, 2);
    assert_eq!(resolved.density_bins, 20);
    assert_eq!(resolved.velocity_bins, 16);
    assert_eq!(resolved.dbscan_radius, 4.2);
    assert_eq!(resolved.dbscan_min_points, 5);
    assert_eq!(resolved.dbscan_species_filter, Some(vec![0, 1]));
    assert_eq!(resolved.max_heavy_particles, 1234);

    // 2D simulation rejects z / 2 axis.
    let cfg_2d = parse_yaml_config(builtin_presets()[0].yaml).expect("parse 2d preset");
    assert!(!cfg_2d.simulation.three_dimensions);
    for bad_axis in ["z", "2", "w"] {
        let cli = AnalyticsCliArgs {
            density_axis: Some(bad_axis.to_string()),
            ..Default::default()
        };
        assert!(
            resolve_analytics_params(&cfg_2d, &analysis, &cli, None).is_err(),
            "expected --density-axis {bad_axis} to fail on 2D config"
        );
    }

    // Invalid numeric ranges and unknown species.
    let bad_cases = [
        AnalyticsCliArgs {
            rdf_r_max: Some(0.0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_r_max: Some(-2.0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_r_max: Some(f32::NAN),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_r_max: Some(f32::INFINITY),
            ..Default::default()
        },
        AnalyticsCliArgs {
            rdf_bins: Some(4),
            ..Default::default()
        },
        AnalyticsCliArgs {
            sq_q_points: Some(8),
            ..Default::default()
        },
        AnalyticsCliArgs {
            density_bins: Some(2),
            ..Default::default()
        },
        AnalyticsCliArgs {
            velocity_bins: Some(4),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_radius: Some(0.0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_radius: Some(f32::NEG_INFINITY),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_min_points: Some(0),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_species: Some(vec!["NoSuchSpecies".to_string()]),
            ..Default::default()
        },
        AnalyticsCliArgs {
            dbscan_species: Some(vec!["99".to_string()]),
            ..Default::default()
        },
    ];
    for (i, bad) in bad_cases.iter().enumerate() {
        assert!(
            resolve_analytics_params(&nacl_cfg, &analysis, bad, None).is_err(),
            "expected invalid case {i} ({bad:?}) to be rejected"
        );
    }
}

#[test]
fn resolve_structural_options_validates_and_resolves_overrides() {
    use crate::cli::AnalyticsCliArgs;
    let resolve_structural_options = |cfg: &hive_core::SimulationConfig, cli: &AnalyticsCliArgs| {
        resolve_analytics_params(cfg, crate::cli::WindowFractionArgs::default(), cli, None)
    };

    let cfg_2d = parse_yaml_config(builtin_presets()[0].yaml).expect("parse 2d preset");
    assert!(!cfg_2d.simulation.three_dimensions);
    let cfg_3d = parse_yaml_config(
        hive_core::find_preset("19_oled_bilayer_interface")
            .expect("oled bilayer preset")
            .yaml,
    )
    .expect("parse 3d preset");
    assert!(cfg_3d.simulation.three_dimensions);

    // Valid 3D overrides with case-insensitive species name + numeric index deduplication
    let resolved = resolve_structural_options(
        &cfg_3d,
        &AnalyticsCliArgs {
            density_axis: Some("Z".to_string()),
            density_bins: Some(64),
            dbscan_radius: Some(2.75),
            dbscan_min_points: Some(5),
            dbscan_species: Some(vec!["htl".to_string(), "0".to_string(), "ETL".to_string()]),
            ..Default::default()
        },
    )
    .expect("valid structural overrides");
    assert_eq!(resolved.density_axis, 2);
    assert_eq!(resolved.density_bins, 64);
    assert_eq!(resolved.dbscan_radius, 2.75);
    assert_eq!(resolved.dbscan_min_points, 5);
    assert_eq!(resolved.dbscan_species_filter, Some(vec![0, 1]));

    // Reject z / 2 axis on 2D config
    for bad_axis in ["z", "2", "w"] {
        let err = resolve_structural_options(
            &cfg_2d,
            &AnalyticsCliArgs {
                density_axis: Some(bad_axis.to_string()),
                ..Default::default()
            },
        );
        assert!(err.is_err(), "expected error for --density-axis {bad_axis}");
    }

    // Reject out-of-range density_bins
    for bad_bins in [0, 3, 401] {
        let err = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                density_bins: Some(bad_bins),
                ..Default::default()
            },
        );
        assert!(err.is_err(), "expected error for --density-bins {bad_bins}");
    }

    // Reject non-positive or non-finite dbscan_radius
    for bad_r in [0.0, -1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                dbscan_radius: Some(bad_r),
                ..Default::default()
            },
        );
        assert!(err.is_err(), "expected error for --dbscan-radius {bad_r}");
    }

    // Reject dbscan_min_points < 1
    assert!(resolve_structural_options(
        &cfg_3d,
        &AnalyticsCliArgs {
            dbscan_min_points: Some(0),
            ..Default::default()
        },
    )
    .is_err());

    // Reject unknown species name, out-of-range index, empty entry
    for bad_species in [vec!["NoSuch"], vec!["99"], vec![""]] {
        let err = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                dbscan_species: Some(bad_species.into_iter().map(str::to_string).collect()),
                ..Default::default()
            },
        );
        assert!(err.is_err());
    }
}

#[test]
fn export_targets_writes_all_outputs_and_respects_heavy_particle_guard() {
    use crate::cli::WindowFractionArgs;
    use hive_analytics::compute_thermo;
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 32;
    let mut sim = CpuSimulation::new(&cfg, 11);
    let mut history = ThermoHistory::new(16);
    let mut msd = MsdTracker::new();
    for i in 0..4 {
        if i > 0 {
            sim.step(3);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        msd.sample(&snap);
    }
    let final_snap = sim.snapshot();
    let dir = tempfile::tempdir().expect("tempdir");

    // Enforce heavy-particle guard below snapshot particle count (32)
    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = resolve_analytics_params(
        &cfg,
        WindowFractionArgs::default(),
        &crate::cli::AnalyticsCliArgs::default(),
        AnalyticsParams::for_config(&cfg).materials,
    )
    .expect("resolve params");
    export_cfg.params.max_heavy_particles = 8;
    export_cfg.params = export_cfg.params.sanitized();

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 11,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let out_csv = dir.path().join("thermo.csv");
    let out_speeds = dir.path().join("speeds.csv");
    let out_rdf = dir.path().join("rdf.csv");
    let out_msd = dir.path().join("msd.csv");
    let out_clusters = dir.path().join("clusters.csv");
    let out_sq = dir.path().join("sq.csv");
    let out_density = dir.path().join("density.csv");
    let out_materials = dir.path().join("materials.csv");
    let out_json = dir.path().join("summary.json");
    let out_dir = dir.path().join("bundle");

    let targets = ExportTargets {
        out_csv: Some(&out_csv),
        out_speeds: Some(&out_speeds),
        out_rdf: Some(&out_rdf),
        out_msd: Some(&out_msd),
        out_clusters: Some(&out_clusters),
        out_sq: Some(&out_sq),
        out_density: Some(&out_density),
        out_materials: Some(&out_materials),
        out_mixing: None,
        out_json: Some(&out_json),
        out_dir: Some(&out_dir),
    };

    targets
        .write_all(ExportFanoutInput {
            config: &cfg,
            snapshot: &final_snap,
            thermo_history: &history,
            virial: sim.stats().sum_virial,
            msd_history: msd.history(),
            msd_origin_time: Some(msd.origin_time()),
            order_history: &[],
            wall_secs: Some(0.05),
            export_config: &export_cfg,
            provenance,
            precomputed: PrecomputedExportObservables::default(),
        })
        .expect("write_all");

    for p in [
        &out_csv,
        &out_speeds,
        &out_rdf,
        &out_msd,
        &out_clusters,
        &out_sq,
        &out_density,
        &out_materials,
        &out_json,
    ] {
        assert!(p.is_file(), "expected output {}", p.display());
    }
    assert!(out_dir.join("manifest.json").is_file());
    assert!(out_dir.join("summary.json").is_file());

    // Heavy observables were guarded out of summary.json / bundle even though standalone RDF/clusters were written
    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_json).expect("read summary"))
            .expect("parse summary");
    assert!(summary["rdf"].is_null());
    assert!(summary["clusters"].is_null());
    assert!(summary["order_parameters"].is_null());
}
#[test]
fn resolve_analytics_params_handles_order_species_and_min_neighbors() {
    let nacl_preset = builtin_presets()
        .iter()
        .find(|p| p.id == "07_ionic_nacl_crystal")
        .expect("07_ionic_nacl_crystal preset");
    let nacl_cfg = parse_yaml_config(nacl_preset.yaml).expect("valid nacl yaml");
    let analysis = crate::cli::WindowFractionArgs::default();
    let cli = crate::cli::AnalyticsCliArgs {
        order_species: Some(vec![
            nacl_cfg.particles[0].name.to_ascii_lowercase(),
            "1".to_string(),
            "0".to_string(),
        ]),
        order_min_neighbors: Some(4),
        ..Default::default()
    };
    let resolved =
        resolve_analytics_params(&nacl_cfg, &analysis, &cli, None).expect("valid order flags");
    assert_eq!(resolved.order_species_filter, Some(vec![0, 1]));
    assert_eq!(resolved.order_min_neighbors, Some(4));

    let bad_species = crate::cli::AnalyticsCliArgs {
        order_species: Some(vec!["NoSuchSpecies".to_string()]),
        ..Default::default()
    };
    assert!(resolve_analytics_params(&nacl_cfg, &analysis, &bad_species, None).is_err());

    let bad_min = crate::cli::AnalyticsCliArgs {
        order_min_neighbors: Some(0),
        ..Default::default()
    };
    assert!(resolve_analytics_params(&nacl_cfg, &analysis, &bad_min, None).is_err());
}
