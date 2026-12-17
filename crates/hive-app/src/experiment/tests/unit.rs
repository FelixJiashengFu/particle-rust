use super::super::compare::*;
use super::super::*;
#[allow(unused_imports)]
use super::{headless_gpu_available, observable_parity_tol};
use hive_core::{find_preset, parse_yaml_config};

#[test]
fn comparison_json_keeps_missing_uncertainties_and_rejects_nonfinite_means() {
    let single = ComparisonStats {
        n: 1,
        mean: 1.0,
        std: None,
        sem: None,
        min: 1.0,
        max: 1.0,
    };
    let mut row = ObservableComparison {
        observable: "thermodynamics.temperature".into(),
        baseline: single.clone(),
        candidate: single,
        delta: 0.0,
        rel_delta: Some(0.0),
        combined_sem: None,
        z_score: None,
        welch_df: None,
        p_value: None,
        fdr_q_value: None,
        observable_tier: ObservableTier::InstantaneousFinalFrame,
        baseline_sem_source: SemSource::Unavailable,
        candidate_sem_source: SemSource::Unavailable,
    };
    let rows = comparison_rows_to_json(std::slice::from_ref(&row)).unwrap();
    assert_eq!(rows[0]["baseline"].get("sem"), Some(&Value::Null));
    assert_eq!(rows[0]["sem_source"], "unavailable");
    row.baseline.mean = f64::NAN;
    let err = comparison_rows_to_json(&[row])
        .expect_err("a non-finite mean must not silently become null");
    assert!(err.to_string().contains("baseline.mean"), "{err}");
}

#[test]
fn seed_sequences_are_unique_and_do_not_overflow() {
    assert!(super::super::resolve_seeds(Some(&[7, 7]), None, 1).is_err());
    assert!(super::super::resolve_seeds(None, Some(2), u64::MAX).is_err());
    assert_eq!(
        super::super::resolve_seeds(None, Some(1), u64::MAX).unwrap(),
        vec![u64::MAX]
    );
    assert_eq!(
        super::super::resolve_seeds(None, Some(2), u64::MAX - 1).unwrap(),
        vec![u64::MAX - 1, u64::MAX]
    );
    assert_eq!(
        super::super::resolve_seeds(Some(&[9, 2]), None, 1).unwrap(),
        vec![9, 2]
    );
}

#[test]
fn set_overrides_deduplicate_simulation_and_size_aliases_with_yaml_params() {
    let yaml = r#"
simulation:
  count: 16
  dt: !param;min=0.0005;max=0.01 0.002
  size:
    width: !param;min=20;max=100 50
    height: 50
particles:
  A:
    mass: 1.0
    radius: 1.0
    distribution: 1.0
"#;
    let cfg = parse_yaml_config(yaml).expect("parse yaml");
    let overrides = parse_and_validate_set_overrides(
        &[
            "simulation.dt=0.001".to_string(),
            "simulation.dT=0.005".to_string(),
            "simulation.size.x=80".to_string(),
            "simulation.size.width=90".to_string(),
            "particles.A.Mass=2.5".to_string(),
            "particles.A.mass=3.0".to_string(),
        ],
        &cfg,
    )
    .expect("canonical alias overrides");

    assert_eq!(overrides.params.len(), 3, "params: {:?}", overrides.params);
    assert_eq!(overrides.params.get("simulation.dT"), Some(&0.005));
    assert_eq!(overrides.params.get("simulation.size.width"), Some(&90.0));
    assert_eq!(overrides.params.get("particles.A.mass"), Some(&3.0));

    // Keys match the canonicalized YAML !param paths.
    for spec in &cfg.live_params {
        assert!(
            overrides.params.contains_key(&spec.path),
            "expected override key `{}` in {:?}",
            spec.path,
            overrides.params
        );
    }
}

#[test]
fn linspace_and_cartesian_product_are_deterministic() {
    let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
    let a1 = parse_linspace_axis(
        "interactions.stillinger_weber.Si-Si-Si.lambda=10:30:3",
        &cfg,
    )
    .expect("linspace");
    assert_eq!(a1.values, vec![10.0, 20.0, 30.0]);
    let a2 = parse_param_axis("simulation.targetVelocity=0.5,1.5", &cfg).expect("param");
    let grid = expand_cartesian_grid(&[a1, a2]).expect("cartesian grid");
    assert_eq!(grid.len(), 6);
    assert_eq!(
        grid[0].get("interactions.stillinger_weber.Si-Si-Si.lambda"),
        Some(&10.0)
    );
    assert_eq!(grid[0].get("simulation.targetVelocity"), Some(&0.5));
    assert_eq!(
        grid[5].get("interactions.stillinger_weber.Si-Si-Si.lambda"),
        Some(&30.0)
    );
    assert_eq!(grid[5].get("simulation.targetVelocity"), Some(&1.5));
}

#[test]
fn sweep_and_compare_end_to_end_cpu() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");
    let base_dir = tmp_root.join("base");
    let cand_dir = tmp_root.join("cand");
    let diff_json = tmp_root.join("diff.json");
    let diff_csv = tmp_root.join("diff.csv");

    // 2 values x 2 seeds = 4 runs on CPU
    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.targetVelocity=1.0,4.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 20,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,
        materials: Default::default(),
        analytics: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("cmd_sweep");

    assert!(sweep_dir.join("run_c000_s1.json").is_file());
    assert!(sweep_dir.join("run_c000_s2.json").is_file());
    assert!(sweep_dir.join("run_c001_s1.json").is_file());
    assert!(sweep_dir.join("run_c001_s2.json").is_file());
    assert!(sweep_dir.join(SWEEP_SUMMARY_FILENAME).is_file());
    assert!(sweep_dir.join("sweep_table.csv").is_file());

    let summary_val: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();
    assert_eq!(summary_val["total_runs"], 4);
    assert_eq!(summary_val["conditions"].as_array().unwrap().len(), 2);
    let cond0_obs = summary_val["conditions"][0]["observables"]
        .as_object()
        .unwrap();
    for expected_obs in [
        "statistics.diffusion.d",
        "statistics.diffusion.alpha",
        "density_profile.segregation",
        "velocity_histogram.mean_speed",
        "velocity_histogram.rms_speed",
        "order_history.latest.value",
        "order_parameters.psi6_local_mean",
        "order_parameters.mean_neighbors",
    ] {
        assert!(
            cond0_obs.contains_key(expected_obs),
            "sweep_summary.json missing observable `{expected_obs}`"
        );
    }

    let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
    let csv_lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(csv_lines.len(), 3); // header + 2 conditions
    let header_cols: Vec<&str> = csv_lines[0].split(',').collect();
    let row0_cols: Vec<&str> = csv_lines[1].split(',').collect();
    for expected_col in [
        "statistics.diffusion.d_mean",
        "statistics.diffusion.alpha_mean",
        "density_profile.segregation_mean",
        "velocity_histogram.mean_speed_mean",
        "velocity_histogram.rms_speed_mean",
        "order_history.latest.value_mean",
    ] {
        let col_idx = header_cols
            .iter()
            .position(|&h| h == expected_col)
            .unwrap_or_else(|| panic!("sweep_table.csv missing column `{expected_col}`"));
        assert!(
            !row0_cols[col_idx].is_empty(),
            "sweep_table.csv column `{expected_col}` should be non-empty"
        );
    }

    // Copy condition 0 runs to base_dir and condition 1 runs to cand_dir, then run compare
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&cand_dir).unwrap();
    fs::copy(
        sweep_dir.join("run_c000_s1.json"),
        base_dir.join("run_c000_s1.json"),
    )
    .unwrap();
    fs::copy(
        sweep_dir.join("run_c000_s2.json"),
        base_dir.join("run_c000_s2.json"),
    )
    .unwrap();
    fs::copy(
        sweep_dir.join("run_c001_s1.json"),
        cand_dir.join("run_c001_s1.json"),
    )
    .unwrap();
    fs::copy(
        sweep_dir.join("run_c001_s2.json"),
        cand_dir.join("run_c001_s2.json"),
    )
    .unwrap();

    cmd_compare(CompareArgs {
        baseline: vec![base_dir],
        against: vec![cand_dir],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(diff_json.clone()),
        out_csv: Some(diff_csv.clone()),
        out_md: None,
        strict: false,
    })
    .expect("cmd_compare");

    let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&diff_json).unwrap()).unwrap();
    assert_eq!(cmp_val["baseline_count"], 2);
    assert_eq!(cmp_val["candidate_count"], 2);
    let obs = cmp_val["observables"].as_array().unwrap();
    let obs_names: BTreeSet<&str> = obs
        .iter()
        .filter_map(|o| o["observable"].as_str())
        .collect();
    for required in [
        "thermodynamics.temperature",
        "statistics.diffusion.d",
        "density_profile.segregation",
        "velocity_histogram.mean_speed",
        "velocity_histogram.rms_speed",
        "order_history.latest.value",
        "order_parameters.psi4_global",
        "order_parameters.psi6_global",
        "order_parameters.q4_global",
        "order_parameters.q6_global",
        "order_parameters.psi4_local_mean",
        "order_parameters.psi6_local_mean",
        "order_parameters.q4_local_mean",
        "order_parameters.q6_local_mean",
        "order_parameters.cutoff_used",
        "order_parameters.qualified_fraction",
        "order_parameters.mean_neighbors",
        "materials.pair_count",
    ] {
        assert!(
            obs_names.contains(required),
            "compare missing observable `{required}`"
        );
    }
    for forbidden in [
        "density_profile.axis",
        "density_profile.bins",
        "density_profile.species_count",
        "velocity_histogram.bins",
        "order_history.latest.time",
        "statistics.msd_fit_skip",
        "statistics.equilibration_discard",
        "materials.species_a",
        "materials.species_b",
        "materials.axis_min",
        "materials.axis_length",
        "materials.species_a_id",
        "materials.species_b_id",
        "materials.cutoff",
        "materials.bins",
    ] {
        assert!(
            !obs_names.contains(forbidden),
            "compare should exclude non-observable metadata `{forbidden}`"
        );
    }
    assert!(diff_csv.is_file());

    // Multi-condition sweep directory without condition flags must fail fast with condition list.
    let unpooled_err = cmd_compare(CompareArgs {
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir.clone()],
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
    .unwrap_err();
    let unpooled_msg = unpooled_err.to_string();
    assert!(
        unpooled_msg.contains("0")
            && unpooled_msg.contains("1")
            && unpooled_msg.contains("--baseline-condition")
            && unpooled_msg.contains("--against-condition")
            && unpooled_msg.contains("--pool-conditions"),
        "unexpected multi-condition rejection message: {unpooled_msg}"
    );

    // Selecting condition 0 vs condition 1 directly on sweep_dir must match manually separated dirs.
    let cond_diff_json = tmp_root.join("cond_diff.json");
    let cond_diff_csv = tmp_root.join("cond_diff.csv");
    cmd_compare(CompareArgs {
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir.clone()],
        baseline_condition: Some(0),
        against_condition: Some(1),
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(cond_diff_json.clone()),
        out_csv: Some(cond_diff_csv.clone()),
        out_md: None,
        strict: false,
    })
    .expect("cmd_compare with --baseline-condition 0 --against-condition 1");
    let cond_cmp_val: Value =
        serde_json::from_str(&fs::read_to_string(&cond_diff_json).unwrap()).unwrap();
    assert_eq!(cond_cmp_val["baseline_count"], 2);
    assert_eq!(cond_cmp_val["candidate_count"], 2);
    assert_eq!(cond_cmp_val["observables"], cmp_val["observables"]);
    for row in cond_cmp_val["observables"].as_array().unwrap() {
        let b_n = row["baseline"]["n"].as_u64().unwrap_or(0);
        let c_n = row["candidate"]["n"].as_u64().unwrap_or(0);
        if b_n >= 2 && c_n >= 2 {
            assert_eq!(row["sem_source"], "ensemble");
        }
    }
    assert!(cond_diff_csv.is_file());
    let cond_csv_text = fs::read_to_string(&cond_diff_csv).unwrap();
    assert!(
            cond_csv_text
                .lines()
                .next()
                .unwrap()
                .ends_with(",sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier,compatibility_warning_count,caveat_warning_count,diagnostics_summary"),
            "CSV header should include sem_source, Welch/FDR stats, observable_tier, and diagnostics columns"
        );
    assert!(cond_csv_text.contains("density_profile.segregation,"));
    assert!(cond_csv_text.contains("velocity_histogram.mean_speed,"));
    assert!(cond_csv_text.contains("velocity_histogram.rms_speed,"));
    assert!(cond_csv_text.contains("order_history.latest.value,"));

    // Invalid condition index must fail with available condition indices.
    let bad_cond_err = cmd_compare(CompareArgs {
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir.clone()],
        baseline_condition: Some(9),
        against_condition: Some(1),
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
    .unwrap_err();
    let bad_cond_msg = bad_cond_err.to_string();
    assert!(
        bad_cond_msg.contains("9") && bad_cond_msg.contains("0") && bad_cond_msg.contains("1"),
        "unexpected invalid condition error: {bad_cond_msg}"
    );

    // Explicit --pool-conditions allows pooling all runs in a multi-condition sweep directory.
    let pooled_json = tmp_root.join("pooled_diff.json");
    cmd_compare(CompareArgs {
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: true,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(pooled_json.clone()),
        out_csv: None,
        out_md: None,
        strict: false,
    })
    .expect("cmd_compare with --pool-conditions");
    let pooled_val: Value =
        serde_json::from_str(&fs::read_to_string(&pooled_json).unwrap()).unwrap();
    assert_eq!(pooled_val["baseline_count"], 4);
    assert_eq!(pooled_val["candidate_count"], 4);

    let _ = fs::remove_dir_all(&tmp_root);
}
