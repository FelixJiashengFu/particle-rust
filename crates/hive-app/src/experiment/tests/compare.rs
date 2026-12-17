#[allow(unused_imports)]
use super::super::*;
use super::super::{compare::*, sweep::*};
#[allow(unused_imports)]
use super::{headless_gpu_available, observable_parity_tol};
use hive_core::parse_yaml_config;

#[test]
fn compare_filter_glob_and_sort_tie_breaking_and_single_seed_all_conditions() {
    assert!(matches_filter_pattern(
        "order_parameters.psi6_global",
        "ORDER_PARAMETERS"
    ));
    assert!(matches_filter_pattern(
        "statistics.rdf_shells.first_peak_r",
        "*rdf_shells*"
    ));
    assert!(matches_filter_pattern(
        "order_parameters.q4_global",
        "order_parameters.q?_global"
    ));
    assert!(!matches_filter_pattern(
        "order_parameters.q4_global",
        "order_parameters.q6_*"
    ));

    // Verify single-seed --all-conditions JSON passes validate_json_value (null SEMs allowed)
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");
    let out_json = tmp_root.join("all_single.json");

    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.targetVelocity=1.0,3.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        steps: 10,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,
        materials: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("single-seed sweep");

    // Default sweep without --include-curves or --out-bundles preserves original schema
    let run0: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
            .unwrap();
    assert!(run0.get("curves").is_none());
    assert!(!sweep_dir.join("run_c000_s1").exists());
    let sweep_sum: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();
    assert!(sweep_sum["runs"][0].get("bundle_dir").is_none());

    cmd_compare(CompareArgs {
        strict: Default::default(),
        baseline: vec![sweep_dir],
        against: vec![],
        baseline_condition: Some(1),
        against_condition: None,
        pool_conditions: false,
        all_conditions: true,
        filter: vec![],
        sort_by: CompareSortBy::AbsRelDelta,
        top: None,
        out_json: Some(out_json.clone()),
        out_csv: None,
        out_md: None,
    })
    .expect("single-seed --all-conditions --baseline-condition 1");

    let val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(val["baseline_condition"], 1);
    assert_eq!(val["comparisons"].as_array().unwrap().len(), 1);
    assert_eq!(val["comparisons"][0]["condition_index"], 0);
    assert!(val.get("top").is_none());
    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn single_seed_sweep_propagates_caveats_and_writes_null_uncertainty() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");

    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        include_curves: Default::default(),
        out_bundles: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        steps: 100,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analysis: AnalysisWindowArgs {
            order_every: Default::default(),
            thermo_every: Some(2),
            equilibration_discard: 0.2,
            msd_fit_skip: 0.3,
        },
    })
    .expect("1-seed sweep on 01_morse_liquids");

    let summary: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();

    assert_eq!(
        summary["provenance_summary"]["preset_id"],
        "01_morse_liquids"
    );
    assert_eq!(
        summary["provenance_summary"]["canonical_fluctuations"],
        false
    );
    assert_eq!(summary["provenance_summary"]["non_canonical_runs"], 1);
    assert!(summary["provenance_summary"]["non_canonical_reason"]
        .as_str()
        .unwrap()
        .contains("Berendsen"));
    assert_eq!(summary["analytics_params"]["stats_discard"], 0.2);
    assert_eq!(summary["analytics_params"]["msd_fit_skip"], 0.3);

    let cond0 = &summary["conditions"][0];
    let cond_cav = &cond0["caveats"];
    assert_eq!(cond_cav["canonical_fluctuations"], false);
    assert_eq!(cond_cav["non_canonical_runs"], 1);
    assert!(cond_cav["non_canonical_reason"]
        .as_str()
        .unwrap()
        .contains("Berendsen"));
    assert!(cond_cav["drift_significant_counts"].is_object());
    assert!(cond_cav["omitted_observables"].is_array());

    let obs = cond0["observables"].as_object().unwrap();
    assert!(!obs.is_empty());
    for (key, st) in obs {
        assert_eq!(st["n"], 1, "observable `{key}` should have n=1");
        assert!(
            st["std"].is_null(),
            "single-seed observable `{key}` must serialize std: null, got {}",
            st["std"]
        );
        assert!(
            st["sem"].is_null(),
            "single-seed observable `{key}` must serialize sem: null, got {}",
            st["sem"]
        );
    }

    let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
    let mut lines = csv_text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let row: Vec<&str> = lines.next().unwrap().split(',').collect();
    assert_eq!(header.len(), row.len());
    assert_eq!(header[header.len() - 2], "canonical_fluctuations");
    assert_eq!(header[header.len() - 1], "any_drift_significant");
    assert_eq!(row[row.len() - 2], "false");
    for (col_name, cell) in header.iter().zip(row.iter()) {
        if col_name.ends_with("_std") || col_name.ends_with("_sem") {
            assert!(
                cell.is_empty(),
                "single-seed CSV cell `{col_name}` must be blank, got `{cell}`"
            );
        }
    }

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn sweep_manifest_round_trip_preserves_all_optional_fields() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let sweep_dir = _tmp_dir.path().join("sweep");

    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        include_curves: Default::default(),
        out_bundles: true,
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.target_velocity=1.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=24".to_string()],
        seeds: Some(vec![7]),
        seed_count: None,
        seed_start: 1,
        steps: 40,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analysis: AnalysisWindowArgs {
            order_every: Default::default(),
            thermo_every: Some(2),
            equilibration_discard: 0.2,
            msd_fit_skip: 0.3,
        },
    })
    .expect("sweep with bundles should succeed");

    let raw_text = fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap();
    let raw_json: Value = serde_json::from_str(&raw_text).unwrap();
    let manifest: SweepManifest = serde_json::from_str(&raw_text).unwrap();

    assert!(manifest.provenance_summary.is_some());
    assert!(manifest.analytics_params.is_some());
    assert_eq!(manifest.conditions.len(), 1);
    assert!(manifest.conditions[0].caveats.is_some());
    assert_eq!(manifest.runs.len(), 1);
    assert!(manifest.runs[0].thermo_file.is_some());
    assert!(manifest.runs[0].bundle_dir.is_some());

    let reserialized = to_finite_json_value(&manifest).unwrap();
    assert_eq!(
        reserialized, raw_json,
        "round-tripping SweepManifest must preserve every field written by sweep"
    );
}

#[test]
fn compare_detects_mismatched_electrolyte_settings_welch_stats_and_strict_mode() {
    use crate::cli::MaterialsCliArgs;

    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);
    let base_dir = tmp_root.join("base");
    let cand_dir = tmp_root.join("cand");
    let out_json = tmp_root.join("compare.json");
    let out_csv = tmp_root.join("compare.csv");

    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        include_curves: Default::default(),
        out_bundles: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("15_electrolyte_dilute".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=48".to_string()],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 40,
        backend: BackendChoice::Cpu,
        out_dir: base_dir.clone(),
        out_materials: false,
        materials: MaterialsCliArgs {
            materials_species_a: Some("Cation".to_string()),
            materials_species_b: Some("Anion".to_string()),
            materials_cutoff: Some(4.0),
            materials_axis: None,
            materials_slabs: None,
        },
        analysis: AnalysisWindowArgs {
            order_every: Default::default(),
            thermo_every: Some(2),
            equilibration_discard: 0.2,
            msd_fit_skip: 0.3,
        },
    })
    .expect("baseline electrolyte sweep");

    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        include_curves: Default::default(),
        out_bundles: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("15_electrolyte_dilute".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=48".to_string()],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 40,
        backend: BackendChoice::Cpu,
        out_dir: cand_dir.clone(),
        out_materials: false,
        materials: MaterialsCliArgs {
            materials_species_a: Some("Cation".to_string()),
            materials_species_b: Some("Solvent".to_string()),
            materials_cutoff: Some(6.0),
            materials_axis: None,
            materials_slabs: None,
        },
        analysis: AnalysisWindowArgs {
            order_every: Default::default(),
            thermo_every: Some(2),
            equilibration_discard: 0.5,
            msd_fit_skip: 0.3,
        },
    })
    .expect("candidate electrolyte sweep");

    // Default mode succeeds and records structured warnings, caveats, Welch stats, and tiers.
    cmd_compare(CompareArgs {
        all_conditions: false,
        sort_by: Default::default(),
        top: None,
        filter: Default::default(),
        out_md: Default::default(),
        baseline: vec![base_dir.clone()],
        against: vec![cand_dir.clone()],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        out_json: Some(out_json.clone()),
        out_csv: Some(out_csv.clone()),
        strict: false,
    })
    .expect("default compare should succeed with warnings");

    let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    let warn_codes: BTreeSet<&str> = cmp_val["compatibility_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w["code"].as_str())
        .collect();
    assert!(
        warn_codes.contains("materials_species_mismatch"),
        "missing materials_species_mismatch in {warn_codes:?}"
    );
    assert!(
        warn_codes.contains("materials_cutoff_mismatch"),
        "missing materials_cutoff_mismatch in {warn_codes:?}"
    );
    assert!(
        warn_codes.contains("stats_discard_mismatch"),
        "missing stats_discard_mismatch in {warn_codes:?}"
    );
    assert!(cmp_val["baseline_caveats"].is_object());
    assert!(cmp_val["candidate_caveats"].is_object());

    let obs = cmp_val["observables"].as_array().unwrap();
    let raw_temp = obs
        .iter()
        .find(|o| o["observable"] == "thermodynamics.temperature")
        .expect("thermodynamics.temperature");
    assert_eq!(raw_temp["observable_tier"], "instantaneous_final_frame");

    let mean_temp = obs
        .iter()
        .find(|o| o["observable"] == "statistics.thermo.temperature.mean")
        .expect("statistics.thermo.temperature.mean");
    assert_eq!(mean_temp["observable_tier"], "equilibrated_mean");
    assert!(mean_temp["welch_df"].as_f64().is_some_and(f64::is_finite));
    assert!(mean_temp["p_value"]
        .as_f64()
        .is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p)));
    assert!(mean_temp["fdr_q_value"]
        .as_f64()
        .is_some_and(|q| q.is_finite() && (0.0..=1.0).contains(&q)));

    let std_temp = obs
        .iter()
        .find(|o| o["observable"] == "statistics.thermo.temperature.std")
        .expect("statistics.thermo.temperature.std");
    assert_eq!(std_temp["observable_tier"], "diagnostic");

    // --strict must fail fast and report the mismatches.
    let strict_err = cmd_compare(CompareArgs {
        all_conditions: false,
        sort_by: Default::default(),
        top: None,
        filter: Default::default(),
        out_md: Default::default(),
        baseline: vec![base_dir],
        against: vec![cand_dir],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        out_json: None,
        out_csv: None,
        strict: true,
    })
    .unwrap_err();
    let msg = strict_err.to_string();
    assert!(
        msg.contains("materials_species_mismatch")
            && msg.contains("materials_cutoff_mismatch")
            && msg.contains("stats_discard_mismatch"),
        "unexpected strict error message: {msg}"
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn compare_detects_within_ensemble_heterogeneity() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();

    let make_run = |temp: f64, discard: f64, cutoff: f64| {
        json!({
            "schema_version": "2.0.0",
            "thermodynamics": { "temperature": temp },
            "statistics": { "equilibration_discard": discard, "msd_fit_skip": 0.3 },
            "materials": {
                "species_a_name": "A",
                "species_b_name": "B",
                "cutoff": cutoff,
                "axis": 0,
                "bins": 16,
                "pair_count": 10
            }
        })
    };
    let b1 = tmp_root.join("b1.json");
    let b2 = tmp_root.join("b2.json");
    let c1 = tmp_root.join("c1.json");
    let out_json = tmp_root.join("het.json");

    fs::write(&b1, serde_json::to_vec(&make_run(1.0, 0.2, 4.0)).unwrap()).unwrap();
    fs::write(&b2, serde_json::to_vec(&make_run(1.1, 0.5, 6.0)).unwrap()).unwrap();
    fs::write(&c1, serde_json::to_vec(&make_run(1.2, 0.2, 4.0)).unwrap()).unwrap();

    cmd_compare(CompareArgs {
        all_conditions: false,
        sort_by: Default::default(),
        top: None,
        filter: Default::default(),
        out_md: Default::default(),
        baseline: vec![b1.clone(), b2.clone()],
        against: vec![c1.clone()],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        out_json: Some(out_json.clone()),
        out_csv: None,
        strict: false,
    })
    .expect("default compare with heterogeneity");

    let report: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    let het_fields: BTreeSet<&str> = report["compatibility_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|w| w["code"] == "within_ensemble_heterogeneity" && w["scope"] == "baseline")
        .filter_map(|w| w["field"].as_str())
        .collect();
    assert!(het_fields.contains("stats_discard"), "got {het_fields:?}");
    assert!(
        het_fields.contains("materials.cutoff"),
        "got {het_fields:?}"
    );

    assert!(cmd_compare(CompareArgs {
        all_conditions: false,
        sort_by: Default::default(),
        top: None,
        filter: Default::default(),
        out_md: Default::default(),
        baseline: vec![b1, b2],
        against: vec![c1],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        out_json: None,
        out_csv: None,
        strict: true,
    })
    .is_err());
    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn cmd_sweep_propagates_analytics_flags_and_rejects_invalid_flags_upfront() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);

    // Invalid --density-axis z on a 2D preset must fail fast before creating --out-dir.
    let bad_dir = tmp_root.join("bad_sweep");
    let err = cmd_sweep(SweepArgs {
        include_curves: Default::default(),
        out_bundles: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        steps: 5,
        backend: BackendChoice::Cpu,
        out_dir: bad_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analytics: AnalyticsCliArgs {
            density_axis: Some("z".to_string()),
            ..Default::default()
        },
        analysis: AnalysisWindowArgs::default(),
    })
    .expect_err("expected 2D sweep with --density-axis z to fail");
    assert!(
        err.to_string().contains("--density-axis"),
        "unexpected error: {err}"
    );
    assert!(
        !bad_dir.exists(),
        "out_dir should not be created when analytics flags are invalid"
    );

    let ok_dir = tmp_root.join("ok_sweep");
    cmd_sweep(SweepArgs {
        include_curves: Default::default(),
        out_bundles: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("07_ionic_nacl_crystal".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=64".to_string()],
        seeds: Some(vec![7]),
        seed_count: None,
        seed_start: 1,
        steps: 5,
        backend: BackendChoice::Cpu,
        out_dir: ok_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analytics: AnalyticsCliArgs {
            rdf_r_max: Some(9.5),
            rdf_bins: Some(32),
            sq_q_points: Some(48),
            density_axis: Some("z".to_string()),
            density_bins: Some(16),
            velocity_bins: Some(20),
            dbscan_radius: Some(3.75),
            dbscan_min_points: Some(4),
            dbscan_species: Some(vec!["0".to_string()]),
            max_heavy_particles: Some(2048),
            ..Default::default()
        },
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("cmd_sweep with custom analytics flags");
    let run_val: Value =
        serde_json::from_str(&fs::read_to_string(ok_dir.join("run_c000_s7.json")).unwrap())
            .expect("parse run summary");
    let ap = &run_val["provenance"]["analytics_params"];
    assert_eq!(ap["rdf_r_max"], 9.5);
    assert_eq!(ap["rdf_bins"], 32);
    assert_eq!(ap["sq_q_points"], 48);
    assert_eq!(ap["density_axis"], 2);
    assert_eq!(ap["density_bins"], 16);
    assert_eq!(ap["velocity_bins"], 20);
    assert_eq!(ap["dbscan_radius"], 3.75);
    assert_eq!(ap["dbscan_min_points"], 4);
    assert_eq!(ap["dbscan_species_filter"], json!([0]));
    assert_eq!(ap["max_heavy_particles"], 2048);

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn cmd_sweep_emits_hive_study_v2_manifest_ro_crate_and_checksums() {
    let tmp = tempfile::tempdir().unwrap();
    let sweep_dir = tmp.path().join("sweep_v2");

    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        out_bundles: false,
        include_curves: false,
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.targetVelocity=1.0,4.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![17, 42]),
        seed_count: None,
        seed_start: 1,
        steps: 16,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("cmd_sweep");

    let manifest: StudyManifestV2 =
        serde_json::from_slice(&fs::read(sweep_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest.schema, STUDY_SCHEMA_V2);
    assert_eq!(manifest.study_kind, StudyKind::Sweep);
    assert_eq!(manifest.backend, "cpu");
    assert_eq!(manifest.seeds, vec![17, 42]);
    assert_eq!(manifest.steps, 16);
    assert_eq!(manifest.conditions.len(), 2);
    assert_eq!(manifest.diagnostics.status, "unavailable");
    assert!(sweep_dir.join("run_c000_s17_thermo.csv").is_file());
    assert!(sweep_dir.join("run_c001_s42_thermo.csv").is_file());
    assert!(sweep_dir.join("ro-crate-metadata.json").is_file());

    let sums = fs::read_to_string(sweep_dir.join("SHA256SUMS.txt")).unwrap();
    let mut count = 0usize;
    for line in sums.lines() {
        let (digest, name) = line.split_once("  ").expect("checksum line");
        assert_eq!(digest, sha256_file(&sweep_dir.join(name)).unwrap());
        count += 1;
    }
    assert!(count >= 12);

    // Non-empty existing output directory must be rejected.
    let err = cmd_sweep(SweepArgs {
        analytics: Default::default(),
        out_bundles: false,
        include_curves: false,
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.targetVelocity=1.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![17]),
        seed_count: None,
        seed_start: 1,
        steps: 10,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .unwrap_err();
    assert!(
        err.to_string().contains("not empty"),
        "unexpected error: {err}"
    );
}

#[test]
fn execute_sweep_job_records_single_final_order_sample_without_curves() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();

    let analysis = AnalysisWindowArgs {
        thermo_every: Some(1),
        ..AnalysisWindowArgs::default()
    };

    for (label, is_3d, order_key) in [("2d", false, "psi6_global"), ("3d", true, "q6_global")] {
        let size_yaml = if is_3d {
            "{ width: 20, height: 20, depth: 20 }"
        } else {
            "{ width: 20, height: 20 }"
        };
        let yaml = format!(
            r#"
simulation:
  count: 32
  minGridSize: 5.0
  dT: 0.005
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: {size_yaml}
particles:
  A: {{ color: "38bdf8", radius: 0.5, distribution: 1 }}
"#
        );
        let cfg = parse_yaml_config(&yaml).expect("valid test config");
        let out_path = tmp_root.join(format!("run_{label}.json"));
        let job = SweepJob {
            condition_index: 0,
            seed: 7,
            applied_overrides: BTreeMap::new(),
            out_path: out_path.clone(),
            materials_csv_path: None,
            bundle_dir: None,
            thermo_csv_path: out_path.clone().with_extension("csv"),
        };

        let outcome = execute_sweep_job(
            &SweepExecContext {
                analytics: &Default::default(),
                include_curves: false,
                base_cfg: &cfg,
                preset_id: None,
                config_path: None,
                backend: BackendChoice::Cpu,
                steps: 20,
                materials_opts: None,
                analysis: &analysis,
            },
            &job,
            None,
        )
        .expect("execute_sweep_job should succeed");

        let summary: Value =
            serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).expect("valid JSON");
        assert_eq!(
            summary["order_history"]["samples_recorded"], 1,
            "{label}: sweep job with include_curves=false must record only 1 final order sample"
        );
        assert!(
            summary["curves"].is_null(),
            "{label}: sweep job should not embed curves"
        );

        let latest_val = summary["order_history"]["latest"]["value"]
            .as_f64()
            .expect("order_history.latest.value");
        let order_param_val = summary["order_parameters"][order_key]
            .as_f64()
            .expect("order_parameters primary scalar");
        assert!(latest_val.is_finite());
        assert!(
                (latest_val - order_param_val).abs() <= 1e-6,
                "{label}: order_history.latest.value ({latest_val}) should match order_parameters.{order_key} ({order_param_val})"
            );
        let obs_latest = outcome
            .observables
            .get("order_history.latest.value")
            .copied()
            .expect("extract_numeric_observables must include order_history.latest.value");
        assert!((obs_latest - latest_val).abs() <= 1e-12);
    }

    fs::remove_dir_all(&tmp_root).unwrap();
}

#[test]
fn compare_enforces_bounded_json_reads_and_regular_files() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let valid_path = root.join("valid.json");
    fs::write(&valid_path, r#"{"thermodynamics":{"temperature":1.5}}"#).unwrap();

    // 1. Valid summary JSON file succeeds.
    let text = read_json_file_bounded(&valid_path, "baseline").expect("valid summary JSON");
    assert!(text.contains("temperature"));
    let resolved =
        resolve_summary_json_files(std::slice::from_ref(&valid_path), "baseline", None, false)
            .expect("resolve valid file");
    let loaded = load_ensemble_observables(resolved, "baseline").expect("load valid file");
    assert_eq!(loaded.files, vec![valid_path.clone()]);

    // 2. Oversized summary JSON file (> MAX_SUMMARY_JSON_BYTES) is rejected cleanly.
    let oversized_path = root.join("oversized.json");
    let oversized_bytes = vec![b' '; MAX_SUMMARY_JSON_BYTES + 1];
    fs::write(&oversized_path, &oversized_bytes).unwrap();

    let read_err = read_json_file_bounded(&oversized_path, "baseline")
        .expect_err("oversized JSON should be rejected");
    assert!(
        read_err
            .to_string()
            .contains("exceeds maximum allowed size"),
        "unexpected oversized read error: {read_err:#}"
    );

    let compare_err = cmd_compare(CompareArgs {
        baseline: vec![oversized_path.clone()],
        against: vec![valid_path.clone()],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: None,
        out_csv: None,
        out_md: None,
        strict: false,
    })
    .expect_err("cmd_compare should reject oversized summary JSON");
    assert!(
        compare_err
            .to_string()
            .contains("exceeds maximum allowed size"),
        "unexpected oversized compare error: {compare_err:#}"
    );

    // 3. Oversized sweep_summary.json manifest is also rejected cleanly.
    let sweep_dir = root.join("oversized_sweep");
    fs::create_dir_all(&sweep_dir).unwrap();
    fs::write(sweep_dir.join(SWEEP_SUMMARY_FILENAME), &oversized_bytes).unwrap();
    let manifest_err =
        resolve_summary_json_files(std::slice::from_ref(&sweep_dir), "baseline", None, false)
            .expect_err("oversized sweep manifest should be rejected");
    assert!(
        manifest_err
            .to_string()
            .contains("exceeds maximum allowed size"),
        "unexpected oversized manifest error: {manifest_err:#}"
    );

    // 4. Non-regular path (e.g., directory passed to read_json_file_bounded) is rejected cleanly.
    let dir_err = read_json_file_bounded(&sweep_dir, "baseline")
        .expect_err("directory should be rejected by read_json_file_bounded");
    assert!(
        dir_err.to_string().contains("not a regular file"),
        "unexpected directory error: {dir_err:#}"
    );

    #[cfg(unix)]
    {
        // Symlink pointing to a valid regular JSON file remains supported.
        let valid_link = root.join("valid_link.json");
        std::os::unix::fs::symlink(&valid_path, &valid_link).unwrap();
        let link_resolved =
            resolve_summary_json_files(std::slice::from_ref(&valid_link), "baseline", None, false)
                .expect("symlink to valid regular file should resolve");
        assert_eq!(
            load_ensemble_observables(link_resolved, "baseline")
                .expect("symlink to valid regular file should load")
                .files,
            vec![valid_link]
        );

        // Non-regular device file (/dev/zero) is rejected cleanly without reading unbounded data.
        let dev_zero = PathBuf::from("/dev/zero");
        if dev_zero.exists() {
            let resolve_err = resolve_summary_json_files(
                std::slice::from_ref(&dev_zero),
                "baseline",
                None,
                false,
            )
            .expect_err("/dev/zero must be rejected by resolve_summary_json_files");
            assert!(
                resolve_err.to_string().contains("not a regular file"),
                "unexpected /dev/zero resolve error: {resolve_err:#}"
            );

            let direct_err = read_json_file_bounded(&dev_zero, "baseline")
                .expect_err("/dev/zero must be rejected by read_json_file_bounded");
            assert!(
                direct_err.to_string().contains("not a regular file"),
                "unexpected /dev/zero read error: {direct_err:#}"
            );

            let cmd_err = cmd_compare(CompareArgs {
                baseline: vec![dev_zero],
                against: vec![valid_path.clone()],
                baseline_condition: None,
                against_condition: None,
                pool_conditions: false,
                all_conditions: false,
                filter: vec![],
                sort_by: CompareSortBy::Name,
                top: None,
                out_json: None,
                out_csv: None,
                out_md: None,
                strict: false,
            })
            .expect_err("cmd_compare must reject /dev/zero");
            assert!(
                cmd_err.to_string().contains("not a regular file"),
                "unexpected /dev/zero cmd_compare error: {cmd_err:#}"
            );
        }
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn cmd_sweep_applies_structural_overrides() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&root);
    let out_dir = root.join("sweep");

    cmd_sweep(SweepArgs {
        include_curves: false,
        out_bundles: false,
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("19_oled_bilayer_interface".to_string()),
        },
        params: Vec::new(),
        linspace: Vec::new(),
        set: vec!["simulation.count=48".to_string()],
        seeds: Some(vec![7]),
        seed_count: None,
        seed_start: 1,
        steps: 10,
        backend: BackendChoice::Cpu,
        out_dir: out_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analytics: crate::cli::AnalyticsCliArgs {
            density_axis: Some("z".to_string()),
            density_bins: Some(16),
            dbscan_radius: Some(2.4),
            dbscan_min_points: Some(2),
            dbscan_species: Some(vec!["ETL".to_string()]),
            ..Default::default()
        },
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("cmd_sweep with structural overrides should succeed");

    let run_json: Value = serde_json::from_str(
        &fs::read_to_string(out_dir.join("run_c000_s7.json")).expect("read sweep run json"),
    )
    .expect("parse sweep run json");
    assert_eq!(
        run_json["provenance"]["analytics_params"]["density_axis"],
        2
    );
    assert_eq!(
        run_json["provenance"]["analytics_params"]["density_bins"],
        16
    );
    assert!(
        (run_json["provenance"]["analytics_params"]["dbscan_radius"]
            .as_f64()
            .unwrap()
            - 2.4)
            .abs()
            < 1e-5
    );
    assert_eq!(
        run_json["provenance"]["analytics_params"]["dbscan_min_points"],
        2
    );
    assert_eq!(
        run_json["provenance"]["analytics_params"]["dbscan_species_filter"],
        json!([1])
    );
    assert_eq!(run_json["density_profile"]["axis"], 2);

    fs::remove_dir_all(root).unwrap();
}
