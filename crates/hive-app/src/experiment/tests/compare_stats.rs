use super::super::compare::*;
use super::super::*;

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
