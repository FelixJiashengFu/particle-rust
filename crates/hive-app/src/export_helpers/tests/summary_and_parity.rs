use super::super::*;
use super::build_test_pipeline_bundle;
use crate::ui::i18n::UiLang;
use hive_analytics::{compute_thermo, MsdTracker, ThermoPoint, ANALYTICS_SCHEMA_VERSION};
use hive_core::{
    builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides, ValidatedConfig,
};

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
        thermo_history: Some(&history),
        virial: Some(final_virial),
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
