use super::*;
use crate::ui::i18n::UiLang;
use hive_analytics::{compute_thermo, MsdTracker, ThermoPoint, ANALYTICS_SCHEMA_VERSION};
use hive_core::{
    builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides, ValidatedConfig,
};

fn build_test_pipeline_bundle(
    cfg: &SimulationConfig,
    snap: &ParticleSnapshot,
    history: &ThermoHistory,
    msd: Option<&[MsdPoint]>,
    stats_discard: f64,
    msd_fit_skip: f64,
    wall_secs: Option<f64>,
) -> AnalyticsExportBundle {
    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params.stats_discard = stats_discard;
    export_cfg.params.msd_fit_skip = msd_fit_skip;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: Some("01_morse_liquids".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: cfg,
        snapshot: snap,
        thermo_history: history,
        virial: 0.0,
        msd_history: msd,
        msd_origin_time: None,
        order_history: None,
        wall_secs,
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    })
}

#[test]
fn summary_json_contains_expected_sections() {
    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset"),
    )
    .expect("valid preset");
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();
    let history = ThermoHistory::new(64);
    let bundle = build_test_pipeline_bundle(
        &cfg,
        &snap,
        &history,
        None,
        EXPORT_DISCARD,
        EXPORT_MSD_FIT_SKIP,
        Some(0.12),
    );
    let val = &bundle.summary_json;
    assert_eq!(val["schema_version"], ANALYTICS_SCHEMA_VERSION);
    assert_eq!(val["backend"], "cpu");
    assert_eq!(val["provenance"]["seed"], 42);
    assert_eq!(val["provenance"]["preset_id"], "01_morse_liquids");
    assert!(val["provenance"]["overrides"].is_object());
    assert_eq!(val["particle_count"], cfg.simulation.count);
    assert!(val["thermodynamics"]["temperature"].is_number());
    assert!(val["velocity_histogram"]["mean_speed"].is_number());
    assert!(val["velocity_histogram"]["rms_speed"].is_number());
    assert!(val["density_profile"]["segregation"].is_number());
    assert!(val["order_history"]["latest"]["value"].is_number());
    for field in [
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
    ] {
        assert!(
            val["order_parameters"][field].is_number(),
            "expected numeric order_parameters.{field}"
        );
    }
    assert_eq!(val["statistics"]["equilibration_discard"], EXPORT_DISCARD);
    assert_eq!(val["statistics"]["msd_fit_skip"], EXPORT_MSD_FIT_SKIP);
}

#[test]
fn gui_and_headless_export_builders_produce_identical_stats_and_curves() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .expect("init state");
    // Customize sliders in GUI
    state.analytics.stats_discard = 0.25;
    state.analytics.msd_fit_skip = 0.35;

    let cfg = state.sim.effective_config().clone();
    let mut sim = CpuSimulation::new(&cfg, 42);
    let mut cache = AnalyticsCache::new();
    let mut history = ThermoHistory::new(2048);
    let mut msd = MsdTracker::new();
    let mut order_history = Vec::new();

    for i in 0..10 {
        if i > 0 {
            sim.step(5);
        }
        let snap = sim.snapshot();
        let virial = sim.stats().sum_virial;
        let pt = compute_thermo(&snap, &cfg, virial);
        cache.thermo_history.push(pt.clone());
        history.push(pt);
        cache.msd_tracker.sample(&snap);
        msd.sample(&snap);
        let ord = hive_analytics::compute_order_metrics(&snap, None);
        let val = if snap.is_3d {
            ord.q6_global as f64
        } else {
            ord.psi6_global as f64
        };
        cache.set_order(ord, &snap);
        order_history.push([snap.sim_time, val]);
    }

    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    // Simulate closed Analytics tab: cache has NO velocity_hist, rdf, structure, density, clusters
    assert!(cache.velocity_hist.is_none());
    assert!(cache.rdf.is_none());
    assert!(cache.structure.is_none());
    assert!(cache.density.is_none());
    assert!(cache.clusters.is_none());

    let gui_bundle =
        build_studio_export_bundle(&state, &cache, &final_snap, final_virial, "cpu", true);

    let mut headless_cfg = AnalyticsExportConfig::for_config(&cfg);
    headless_cfg.params.stats_discard = 0.25;
    headless_cfg.params.msd_fit_skip = 0.35;
    headless_cfg.include_curves = true;
    let headless_prov = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: headless_cfg.params.clone(),
    });
    let headless_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: &history,
        virial: final_virial,
        msd_history: Some(msd.history()),
        msd_origin_time: Some(msd.origin_time()),
        order_history: Some(&order_history),
        wall_secs: None,
        export_config: headless_cfg,
        provenance: headless_prov,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    // Closed Analytics tab must still compute all observables on export
    assert!(gui_bundle.rdf.is_some());
    assert!(gui_bundle.structure_factor.is_some());
    assert!(gui_bundle.density_profile.is_some());
    assert!(gui_bundle.clusters.is_some());
    assert!(gui_bundle.materials.is_some());
    assert!(gui_bundle.diffusion.is_some());

    // Exact schema and value parity between GUI and headless
    assert_eq!(gui_bundle.summary_json, headless_bundle.summary_json);
    assert!(gui_bundle.summary_json["materials"]["count_a"].is_number());

    let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
    let base = _tmp_dir_1.path().to_path_buf();
    let gui_dir = base.join("gui");
    let cli_dir = base.join("cli");
    gui_bundle
        .write_bundle_dir(&gui_dir)
        .expect("write gui bundle");
    headless_bundle
        .write_bundle_dir(&cli_dir)
        .expect("write cli bundle");
    assert_eq!(
        std::fs::read_to_string(gui_dir.join("materials.csv")).expect("gui materials.csv"),
        std::fs::read_to_string(cli_dir.join("materials.csv")).expect("cli materials.csv"),
    );
}

#[test]
fn changing_gui_sliders_updates_exported_statistics() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        7,
        UiLang::En,
    )
    .expect("init state");
    let cfg = state.sim.effective_config().clone();
    let mut sim = CpuSimulation::new(&cfg, 7);
    let mut cache = AnalyticsCache::new();
    for i in 0..16 {
        if i > 0 {
            sim.step(4);
        }
        let snap = sim.snapshot();
        cache
            .thermo_history
            .push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        cache.msd_tracker.sample(&snap);
    }
    let final_snap = sim.snapshot();
    let virial = sim.stats().sum_virial;

    state.analytics.stats_discard = 0.1;
    state.analytics.msd_fit_skip = 0.1;
    let b1 = build_studio_export_bundle(&state, &cache, &final_snap, virial, "cpu", false);

    state.analytics.stats_discard = 0.5;
    state.analytics.msd_fit_skip = 0.5;
    let b2 = build_studio_export_bundle(&state, &cache, &final_snap, virial, "cpu", false);

    assert!(
        (b1.summary_json["statistics"]["equilibration_discard"]
            .as_f64()
            .unwrap()
            - 0.1)
            .abs()
            < 1e-6
    );
    assert!(
        (b2.summary_json["statistics"]["equilibration_discard"]
            .as_f64()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-6
    );
    assert_ne!(
        b1.summary_json["statistics"]["thermo"]["temperature"]["n"],
        b2.summary_json["statistics"]["thermo"]["temperature"]["n"]
    );
    assert_ne!(
        b1.summary_json["statistics"]["diffusion"]["n"],
        b2.summary_json["statistics"]["diffusion"]["n"]
    );
}

#[test]
fn summary_json_applies_custom_window_fractions() {
    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset"),
    )
    .expect("valid preset");
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();

    let mut history = ThermoHistory::new(64);
    for i in 0..20 {
        history.push(ThermoPoint {
            step: i as u64,
            time: i as f64,
            kinetic_energy: 10.0,
            potential_energy: -5.0,
            total_energy: 5.0,
            temperature: if i < 10 { 100.0 } else { 1.0 },
            msqv: 1.0,
            pressure: 0.5,
            per_species_msqv: vec![],
            per_species_counts: vec![],
        });
    }

    // First half has slope 1.0, second half has slope 4.0 so changing skip alters the fit.
    let msd: Vec<MsdPoint> = (0..21)
        .map(|i| {
            let t = i as f64;
            let m = if i <= 10 { t } else { 10.0 + 4.0 * (t - 10.0) };
            MsdPoint {
                time: t,
                msd: m as f32,
                diffusion_coeff: 0.0,
                per_species_msd: vec![],
                per_species_diffusion: vec![],
            }
        })
        .collect();

    let bundle = build_test_pipeline_bundle(&cfg, &snap, &history, Some(&msd), 0.5, 0.5, Some(0.1));
    let val = &bundle.summary_json;

    assert_eq!(val["statistics"]["equilibration_discard"], 0.5);
    assert_eq!(val["statistics"]["msd_fit_skip"], 0.5);
    assert_eq!(val["statistics"]["thermo"]["temperature"]["n"], 10);
    let mean_t = val["statistics"]["thermo"]["temperature"]["mean"]
        .as_f64()
        .expect("mean temperature");
    assert!((mean_t - 1.0).abs() < 1e-9);

    let diff = &val["statistics"]["diffusion"];
    assert!(diff.is_object(), "diffusion should be populated");
    let slope = diff["slope"].as_f64().expect("diffusion slope");
    assert!((slope - 4.0).abs() < 1e-6);
    assert_eq!(diff["n"], 11);
}

#[test]
fn summary_json_sanitizes_non_finite_and_out_of_range_window_fractions() {
    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset"),
    )
    .expect("valid preset");
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();
    let history = ThermoHistory::new(64);

    let non_finite =
        build_test_pipeline_bundle(&cfg, &snap, &history, None, f64::NAN, f64::INFINITY, None);
    assert_eq!(
        non_finite.summary_json["statistics"]["equilibration_discard"],
        EXPORT_DISCARD
    );
    assert_eq!(
        non_finite.summary_json["statistics"]["msd_fit_skip"],
        EXPORT_MSD_FIT_SKIP
    );

    let clamped = build_test_pipeline_bundle(&cfg, &snap, &history, None, -0.25, 1.5, None);
    assert_eq!(
        clamped.summary_json["statistics"]["equilibration_discard"],
        0.0
    );
    assert_eq!(clamped.summary_json["statistics"]["msd_fit_skip"], 0.9);
}

#[test]
fn summary_json_rejects_non_finite_inputs() {
    let cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    let sim = CpuSimulation::new(&cfg, 42);
    let mut snap = sim.snapshot();
    snap.sim_time = f64::NAN;
    let history = ThermoHistory::new(64);
    let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
    let out_path = _tmp_dir_2.path().join(format!(
        "hive_app_non_finite_summary_{}.json",
        std::process::id()
    ));

    let bundle = build_test_pipeline_bundle(
        &cfg,
        &snap,
        &history,
        None,
        EXPORT_DISCARD,
        EXPORT_MSD_FIT_SKIP,
        Some(0.12),
    );
    assert!(bundle.write_summary_json(&out_path).is_err());

    let mut snap_box = sim.snapshot();
    snap_box.box_size[0] = f32::INFINITY;
    let bundle_box = build_test_pipeline_bundle(
        &cfg,
        &snap_box,
        &history,
        None,
        EXPORT_DISCARD,
        EXPORT_MSD_FIT_SKIP,
        Some(0.12),
    );
    assert!(bundle_box.write_summary_json(&out_path).is_err());
}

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

    let precomputed = materials_morphology(&snap, opts).expect("compute morphology");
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
fn active_selection_export_filters_bundle_records_provenance_and_handles_empty() {
    let yaml = r#"
simulation:
  count: 3
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).expect("state");
    let cache = AnalyticsCache::new();
    let snap = ParticleSnapshot {
        step: 10,
        sim_time: 1.0,
        box_size: [40.0, 40.0, 40.0],
        is_3d: false,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
        unwrapped_positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
        velocities: vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        forces: vec![[0.0; 3]; 3],
        types: vec![0, 0, 1],
        cluster_ids: None,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.0, 1.0].into(),
        orig_ids: vec![0, 1, 2],
        potential_energies: vec![-1.0, -2.0, -5.0],
        local_counts: vec![1.0, 2.0, 3.0],
    };

    // 1. Default AllParticles scope -> full snapshot, provenance.selection is None.
    let full = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(full.summary_json["particle_count"].as_u64(), Some(3));
    assert!(full.provenance.selection.is_none());

    // 2. ActiveSelection scope with ScalarFilterMode::Dim + slab + plot brush ->
    //    excludes dimmed outlier and records full SelectionProvenance.
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Dim;
    state.filters.scalar_filter_metric = ColorModeChoice::Speed;
    state.filters.scalar_filter_min = 0.0;
    state.filters.scalar_filter_max = 5.0;
    state.filters.slab_enabled[0] = true;
    state.filters.slab_min[0] = 0.0;
    state.filters.slab_max[0] = 20.0;
    state.analytics_sim.active_brush = Some(ActivePlotBrush::Velocity { min: 0.0, max: 5.0 });

    let subset = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(subset.summary_json["particle_count"].as_u64(), Some(2));
    let sel = subset
        .provenance
        .selection
        .as_ref()
        .expect("selection provenance");
    assert_eq!(sel.scope, "active_selection");
    assert_eq!(sel.matched_particles, 2);
    assert_eq!(sel.total_particles, 3);
    assert!(sel.scalar_filter.is_some());
    assert!(sel.slab_slices.is_some());
    assert!(sel.plot_brush.is_some());

    let json = serde_json::to_string(&subset.summary_json).expect("serialize summary");
    assert!(json.contains("\"selection\""));
    assert!(json.contains("\"matched_particles\":2"));

    // 3. Empty selection (0 matching particles) produces valid summary + XYZ without panicking.
    state.filters.species_visibility_mask = 0;
    let empty = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(empty.summary_json["particle_count"].as_u64(), Some(0));
    let empty_sel = empty
        .provenance
        .selection
        .as_ref()
        .expect("empty selection provenance");
    assert_eq!(empty_sel.matched_particles, 0);
    assert_eq!(empty_sel.total_particles, 3);

    let dir = tempfile::tempdir().expect("tempdir");
    let xyz_path = dir.path().join("empty_subset.xyz");
    let indices = selection_indices_for_snapshot(&state, &snap, None, None);
    assert!(indices.is_empty());
    let empty_snap = snap.filter_by_indices(&indices);
    save_xyz(
        &xyz_path,
        &empty_snap,
        state.sim.effective_config(),
        None,
        None,
        false,
    )
    .expect("write empty xyz");
    let content = std::fs::read_to_string(&xyz_path).expect("read empty xyz");
    assert!(content.starts_with("0\n"));
}
