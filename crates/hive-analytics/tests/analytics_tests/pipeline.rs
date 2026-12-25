#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn test_unified_pipeline_bundle_csv_roundtrip_and_particle_guard() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance, ANALYTICS_SCHEMA_VERSION,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    let mut sim = CpuSimulation::new(&cfg, 42);
    let mut history = ThermoHistory::new(256);
    let mut msd = MsdTracker::new();
    let mut order_history = Vec::new();

    for i in 0..12 {
        if i > 0 {
            sim.step(5);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        msd.sample(&snap);
        let ord = compute_order_metrics(&snap, None);
        order_history.push([snap.sim_time, ord.psi6_global as f64]);
    }
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.include_curves = true;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 42,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: Some(msd.history()),
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: Some(0.5),
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    assert_eq!(
        bundle.summary_json["schema_version"],
        ANALYTICS_SCHEMA_VERSION
    );
    assert!(bundle.summary_json["statistics"]["diffusion"]["d"].is_number());
    assert!(bundle.summary_json["curves"]["rdf"]["r_bins"].is_array());
    assert!(bundle.summary_json["curves"]["structure_factor"]["q"].is_array());
    assert!(bundle.summary_json["curves"]["velocity_histogram"]["bin_centers"].is_array());
    assert!(bundle.summary_json["curves"]["density_profile"]["centers"].is_array());
    assert!(bundle.summary_json["curves"]["msd"].is_array());
    assert!(bundle.summary_json["curves"]["order_history"].is_array());
    assert!(bundle.caveats.omitted_reason.is_none());

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    let manifest = bundle.write_bundle_dir(&dir).expect("write bundle dir");
    assert_eq!(manifest.schema_version, ANALYTICS_SCHEMA_VERSION);

    // Verify all 8 CSV files exist and round-trip parse cleanly as pure tabular numeric CSVs
    let expected_csvs = [
        ("thermodynamics.csv", history.len()),
        (
            "velocity_histogram.csv",
            bundle.velocity_hist.bin_centers.len(),
        ),
        ("rdf.csv", bundle.rdf.as_ref().unwrap().r_bins.len()),
        (
            "structure_factor.csv",
            bundle.structure_factor.as_ref().unwrap().q.len(),
        ),
        ("msd.csv", bundle.msd_history.len()),
        ("order_history.csv", bundle.order_history.len()),
        (
            "density_profile.csv",
            bundle.density_profile.as_ref().unwrap().centers.len(),
        ),
        (
            "clusters.csv",
            bundle
                .clusters
                .as_ref()
                .unwrap()
                .assignments_by_orig_id
                .len(),
        ),
    ];

    for (fname, expected_rows) in expected_csvs {
        let text = std::fs::read_to_string(dir.join(fname))
            .unwrap_or_else(|e| panic!("missing {fname}: {e}"));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines.len(),
            expected_rows + 1,
            "{fname} expected {} data rows + 1 header",
            expected_rows
        );
        assert!(
            !lines[0].starts_with('#'),
            "{fname} should not have # comments by default"
        );
        let ncols = lines[0].split(',').count();
        for (row_idx, line) in lines.iter().skip(1).enumerate() {
            let fields: Vec<&str> = line.split(',').collect();
            assert_eq!(
                fields.len(),
                ncols,
                "{fname} row {row_idx} column count mismatch"
            );
            for f in fields {
                assert!(
                    f.parse::<f64>().is_ok(),
                    "{fname} row {row_idx} field `{f}` is not numeric"
                );
            }
        }
    }

    // Verify materials.csv exists and has expected slab rows + header with no # comments by default
    let materials_text =
        std::fs::read_to_string(dir.join("materials.csv")).expect("missing materials.csv");
    let materials_lines: Vec<&str> = materials_text.lines().collect();
    assert_eq!(
        materials_lines.len(),
        bundle.materials.as_ref().unwrap().bins_a.len() + 1,
        "materials.csv expected slab rows + 1 header"
    );
    assert!(
        !materials_lines[0].starts_with('#'),
        "materials.csv should not have # comments by default"
    );

    // Verify manifest.json and summary.json parse cleanly
    let manifest_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
    assert_eq!(manifest_val["files"].as_array().unwrap().len(), 12); // summary.json + 11 CSVs (incl. bonds.csv, mixing.csv)
    assert!(dir.join("bonds.csv").exists());
    assert!(dir.join("mixing.csv").exists());
    assert!(bundle.summary_json["materials"]["count_a"].is_number());
    assert!(bundle.summary_json["mixing"]["contacts"].is_number());
    assert!(bundle.summary_json["curves"]["materials"]["bins_a"].is_array());
    assert!(bundle.summary_json["curves"]["mixing"]["pairs"].is_array());

    // Test particle-count guard omits heavy observables with explicit omitted_reason
    let mut guarded_cfg = export_cfg;
    guarded_cfg.params.max_heavy_particles = 10; // smaller than snapshot.len()
    let guarded = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: Some(msd.history()),
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: None,
        export_config: guarded_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert!(guarded.rdf.is_none());
    assert!(guarded.structure_factor.is_none());
    assert!(guarded.order.is_none());
    assert!(guarded.clusters.is_none());
    assert!(guarded.materials.is_none());
    assert!(guarded.density_profile.is_some()); // O(N) still computed
    assert!(guarded.caveats.omitted_reason.is_some());
    assert!(guarded
        .caveats
        .omitted_observables
        .contains(&"materials_morphology".to_string()));
    assert!(guarded.summary_json["caveats"]["omitted_reason"]
        .as_str()
        .unwrap()
        .contains("max_heavy_particles"));

    guarded
        .write_summary_json(&dir.join("guarded.json"))
        .expect("skipped observables are valid summary and raw-curve nulls");
}

#[test]
fn test_markdown_table_preserves_caveats_drift_err_and_provenance() {
    use hive_analytics::{
        format_thermo_markdown_table, non_canonical_reason, thermo_summary, AnalyticsParams,
        DriftSignificance, Ensemble, ExportCaveats, RunProvenance, ThermoPoint,
    };
    use hive_core::{builtin_presets, parse_yaml_config, RuntimeOverrides, ThermostatMode};

    let mut cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.simulation.thermostat = ThermostatMode::Berendsen;
    // Build a synthetic history with a strong linear temperature drift
    let mut pts = Vec::new();
    for i in 0..40 {
        let t = i as f64 * 0.5;
        pts.push(ThermoPoint {
            step: i as u64,
            time: t,
            kinetic_energy: 100.0 + 5.0 * t as f32,
            potential_energy: -50.0,
            total_energy: 50.0 + 5.0 * t as f32,
            temperature: 1.0 + 0.5 * t as f32,
            msqv: 2.0,
            pressure: 1.0,
            per_species_msqv: vec![2.0],
            per_species_counts: vec![100],
            volume: None,
        });
    }
    let sum = thermo_summary(&pts, 100, false, Ensemble::Nvt, 0.25).expect("thermo summary");
    let mut params = AnalyticsParams::for_config(&cfg);
    params.stats_discard = 0.25;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 123,
        preset_id: Some("01_morse_liquids".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "gpu".to_string(),
        annealing: true,
        overrides: RuntimeOverrides::default(),
        analytics_params: params,
    });
    let caveats = ExportCaveats {
        canonical_fluctuations: false,
        non_canonical_reason: non_canonical_reason(&cfg, true),
        drift_significant: Some(DriftSignificance::from_thermo_summary(&sum)),
        omitted_reason: None,
        omitted_observables: Vec::new(),
        health: Default::default(),
    };

    let md = format_thermo_markdown_table(&sum, &provenance, &caveats);
    assert!(md.contains("drift_err"), "must include drift_err column");
    assert!(md.contains("drift_sig"), "must include drift_sig column");
    assert!(md.contains("⚠ yes"), "must flag significant drift");
    assert!(
        md.contains("not canonical"),
        "must include non-canonical C_V warning"
    );
    assert!(
        md.contains("Berendsen"),
        "must mention Berendsen reason in warning"
    );
    assert!(
        md.contains("stats_discard=0.25"),
        "must include stats_discard"
    );
    assert!(md.contains("seed=123"), "must include seed provenance");
    assert!(
        md.contains("preset=01_morse_liquids"),
        "must include preset provenance"
    );
}

#[test]
fn test_pipeline_serializes_all_order_diagnostics_and_reconciles_final_history() {
    use hive_analytics::{
        AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
        RunProvenance,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 64;
    let mut sim = CpuSimulation::new(&cfg, 42);
    let mut history = ThermoHistory::new(64);
    let mut order_history = Vec::new();

    for i in 0..4 {
        if i > 0 {
            sim.step(5);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        // Deliberately store a stale value on the final timestamp to verify reconciliation.
        let val = if i == 3 { 0.123_456 } else { 0.5 };
        order_history.push([snap.sim_time, val]);
    }
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let export_cfg = AnalyticsExportConfig::for_config(&cfg);
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 42,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: None,
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    let ord = bundle.order.as_ref().expect("order metrics computed");
    let ord_json = &bundle.summary_json["order_parameters"];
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
    assert_eq!(
        ord_json.as_object().expect("order_parameters object").len(),
        expected_keys.len()
    );
    for key in expected_keys {
        let v = ord_json[key]
            .as_f64()
            .unwrap_or_else(|| panic!("missing or non-numeric order_parameters.{key}"));
        assert!(v.is_finite(), "order_parameters.{key} must be finite");
    }
    assert!((ord_json["psi6_global"].as_f64().unwrap() - ord.psi6_global as f64).abs() < 1e-6);
    assert!((ord_json["cutoff_used"].as_f64().unwrap() - ord.cutoff_used as f64).abs() < 1e-6);
    assert!(
        (ord_json["mean_neighbors"].as_f64().unwrap() - ord.mean_neighbors as f64).abs() < 1e-6
    );

    // Final order_history point at matching timestamp must be overwritten, not duplicated.
    assert_eq!(bundle.order_history.len(), order_history.len());
    let latest = &bundle.summary_json["order_history"]["latest"];
    assert!((latest["time"].as_f64().unwrap() - final_snap.sim_time).abs() <= 1e-12);
    assert!((latest["value"].as_f64().unwrap() - ord.psi6_global as f64).abs() < 1e-12);

    // Empty order_history appends the final point cleanly without panicking.
    let empty_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&[]),
        wall_secs: None,
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert_eq!(empty_bundle.order_history.len(), 1);
    let empty_latest = &empty_bundle.summary_json["order_history"]["latest"];
    assert!((empty_latest["time"].as_f64().unwrap() - final_snap.sim_time).abs() <= 1e-12);
    assert!((empty_latest["value"].as_f64().unwrap() - ord.psi6_global as f64).abs() < 1e-12);
}

#[test]
fn test_order_history_stats_population_and_null_handling() {
    use hive_analytics::{
        series_stats, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
        CachedObservables, RunProvenance, SeriesStats,
    };
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 48;
    let mut sim = CpuSimulation::new(&cfg, 7);
    let mut history = ThermoHistory::new(64);
    let mut order_history = Vec::new();

    for i in 0..16 {
        if i > 0 {
            sim.step(2);
        }
        let snap = sim.snapshot();
        history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        order_history.push([snap.sim_time, 0.2 + 0.01 * (i as f64)]);
    }
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params.stats_discard = 0.25;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: "0.3.0".to_string(),
        seed: 7,
        preset_id: Some(preset.id.to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });

    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Sufficient samples -> order_history.stats is populated and matches series_stats.
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&order_history),
        wall_secs: Some(0.1),
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    let times: Vec<f64> = bundle.order_history.iter().map(|p| p[0]).collect();
    let values: Vec<f64> = bundle.order_history.iter().map(|p| p[1]).collect();
    let expected = series_stats(&times, &values, export_cfg.params.stats_discard)
        .expect("expected order SeriesStats for 16 samples");
    let got: SeriesStats =
        serde_json::from_value(bundle.summary_json["order_history"]["stats"].clone())
            .expect("deserialize order_history.stats");
    assert_eq!(got.n, expected.n);
    assert!((got.mean - expected.mean).abs() < 1e-12);
    assert!((got.std - expected.std).abs() < 1e-12);
    assert!((got.sem - expected.sem).abs() < 1e-12);
    assert!((got.inefficiency - expected.inefficiency).abs() < 1e-12);
    assert!((got.drift - expected.drift).abs() < 1e-12);
    assert_eq!(got.drift_err.is_some(), expected.drift_err.is_some());
    bundle
        .write_summary_json(&dir.join("populated.json"))
        .expect("write populated summary JSON");

    // 2. Fewer than 4 post-equilibration samples -> order_history.stats is null and valid.
    let short_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&order_history[..2]),
        wall_secs: Some(0.1),
        export_config: export_cfg.clone(),
        provenance: provenance.clone(),
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert!(short_bundle.summary_json["order_history"]["stats"].is_null());
    short_bundle
        .write_summary_json(&dir.join("short.json"))
        .expect("write short summary JSON with null order_history.stats");

    // 3. Particle guard triggered -> order_history.stats and latest are null and valid.
    let mut guarded_cfg = export_cfg;
    guarded_cfg.params.max_heavy_particles = 10;
    let guarded_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: Some(&[]),
        wall_secs: Some(0.1),
        export_config: guarded_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });
    assert!(guarded_bundle.summary_json["order_history"]["latest"].is_null());
    assert!(guarded_bundle.summary_json["order_history"]["stats"].is_null());
    guarded_bundle
        .write_summary_json(&dir.join("guarded.json"))
        .expect("write guarded summary JSON with null order_history.stats");
}
