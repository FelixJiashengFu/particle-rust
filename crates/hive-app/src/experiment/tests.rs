use super::*;
use super::{compare::*, sweep::*};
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
    assert!(super::resolve_seeds(Some(&[7, 7]), None, 1).is_err());
    assert!(super::resolve_seeds(None, Some(2), u64::MAX).is_err());
    assert_eq!(
        super::resolve_seeds(None, Some(1), u64::MAX).unwrap(),
        vec![u64::MAX]
    );
    assert_eq!(
        super::resolve_seeds(None, Some(2), u64::MAX - 1).unwrap(),
        vec![u64::MAX - 1, u64::MAX]
    );
    assert_eq!(
        super::resolve_seeds(Some(&[9, 2]), None, 1).unwrap(),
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
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_compare_test_{}",
        std::process::id()
    ));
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
                .ends_with(",sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier"),
            "CSV header should include sem_source, Welch/FDR stats, and observable_tier"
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

#[test]
fn sweep_oled_populates_materials_columns_and_per_run_csv() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_oled_materials_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");

    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=64".to_string()],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 20,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: true,
        include_curves: false,
        out_bundles: false,
        materials: Default::default(),
        analytics: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("oled sweep");

    assert!(sweep_dir.join("run_c000_s1_materials.csv").is_file());
    assert!(sweep_dir.join("run_c000_s2_materials.csv").is_file());

    let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
    let header = csv_text.lines().next().unwrap();
    assert!(
        header.contains("materials.pair_count_mean"),
        "expected materials.pair_count_mean in sweep_table.csv header: {header}"
    );
    assert!(
        header.contains("materials.coordination_a_mean"),
        "expected materials.coordination_a_mean in sweep_table.csv header: {header}"
    );
    assert!(
        header.contains("materials.overlap_mean"),
        "expected materials.overlap_mean in sweep_table.csv header: {header}"
    );

    let summary_val: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();
    let obs = &summary_val["conditions"][0]["observables"];
    assert!(obs["materials.pair_count"]["mean"].is_number());
    assert!(obs["materials.coordination_a"]["mean"].is_number());
    assert!(obs["materials.overlap"]["mean"].is_number());

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn sweep_out_materials_computes_on_demand_above_heavy_particle_guard() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_large_materials_{}",
        std::process::id()
    ));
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
        set: vec!["simulation.count=20001".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        steps: 0,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: true,
        materials: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("large-system sweep with --out-materials should succeed");

    let mat_csv = sweep_dir.join("run_c000_s1_materials.csv");
    assert!(
        mat_csv.is_file(),
        "expected on-demand materials CSV at {}",
        mat_csv.display()
    );
    let csv_text = fs::read_to_string(&mat_csv).expect("read materials CSV");
    assert!(
        csv_text.lines().count() > 1,
        "expected non-empty materials CSV, got: {csv_text}"
    );

    let run_summary: Value = serde_json::from_str(
        &fs::read_to_string(sweep_dir.join("run_c000_s1.json")).expect("read run summary"),
    )
    .expect("parse run summary");
    assert!(
        run_summary["materials"].is_null(),
        "summary.json materials should remain omitted above DEFAULT_MAX_HEAVY_PARTICLES"
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn sweep_out_materials_propagates_morphology_error_with_context() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_materials_err_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");

    let err = cmd_sweep(SweepArgs {
        analytics: Default::default(),
        include_curves: Default::default(),
        out_bundles: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=15000".to_string()],
        seeds: Some(vec![7]),
        seed_count: None,
        seed_start: 1,
        steps: 0,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: true,
        materials: crate::cli::MaterialsCliArgs {
            materials_cutoff: Some(100.0),
            ..Default::default()
        },
        analysis: AnalysisWindowArgs::default(),
    })
    .expect_err("sweep should fail when materials_morphology exceeds MAX_CANDIDATES");

    let full_msg = format!("{err:#}");
    assert!(
        full_msg.contains("condition 0"),
        "expected condition index in error: {full_msg}"
    );
    assert!(
        full_msg.contains("seed 7"),
        "expected seed in error: {full_msg}"
    );
    assert!(
        full_msg.contains("run_c000_s7_materials.csv"),
        "expected target CSV path in error: {full_msg}"
    );
    assert!(
        full_msg.contains("25 million"),
        "expected materials_morphology cause in error: {full_msg}"
    );
    assert!(!sweep_dir.join("run_c000_s7_materials.csv").exists());

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn run_and_sweep_produce_identical_v2_summaries_on_oled_host_guest() {
    use crate::cli::RunArgs;
    use crate::headless::cmd_run;
    use hive_analytics::ANALYTICS_SCHEMA_VERSION;

    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_run_vs_sweep_parity_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let run_dir = tmp_root.join("run_bundle");
    let sweep_dir = tmp_root.join("sweep_out");
    let cmp_json = tmp_root.join("cmp.json");

    let analysis = AnalysisWindowArgs {
        thermo_every: Some(2),
        order_every: None,
        equilibration_discard: 0.25,
        msd_fit_skip: 0.35,
    };

    cmd_run(RunArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
        },
        steps: 40,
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
        out_dir: Some(run_dir.clone()),
        include_curves: false,
        render_png: None,
        width: 320,
        height: 240,
        xyz_every: None,
        xyz_include_analytics: false,
        set: vec!["simulation.count=48".to_string()],
        analysis: analysis.clone(),
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_run");

    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=48".to_string()],
        seeds: Some(vec![42]),
        seed_count: None,
        seed_start: 1,
        steps: 40,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,
        materials: Default::default(),
        analytics: Default::default(),
        analysis,
    })
    .expect("cmd_sweep");

    let mut run_val: Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("summary.json")).unwrap()).unwrap();
    let mut sweep_val: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s42.json")).unwrap())
            .unwrap();

    assert_eq!(run_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
    assert_eq!(sweep_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
    assert_eq!(
        sweep_val["provenance"]["analytics_params"]["stats_discard"],
        0.25
    );
    assert_eq!(
        sweep_val["provenance"]["analytics_params"]["msd_fit_skip"],
        0.35
    );
    assert_eq!(
        run_val["statistics"]["diffusion"],
        sweep_val["statistics"]["diffusion"]
    );
    assert_eq!(
        run_val["density_profile"]["segregation"],
        sweep_val["density_profile"]["segregation"]
    );
    assert_eq!(
        run_val["statistics"]["thermo"]["temperature"]["sem"],
        sweep_val["statistics"]["thermo"]["temperature"]["sem"]
    );
    assert_eq!(run_val["order_parameters"], sweep_val["order_parameters"]);
    assert_eq!(sweep_val["order_parameters"].as_object().unwrap().len(), 11);

    assert_eq!(run_val["order_history"]["samples_recorded"], 21);
    assert_eq!(sweep_val["order_history"]["samples_recorded"], 1);
    assert_eq!(
        run_val["order_history"]["latest"],
        sweep_val["order_history"]["latest"]
    );
    assert_eq!(
        run_val["order_history"]["metric"],
        sweep_val["order_history"]["metric"]
    );

    // Aside from wall_seconds timing and order_history.samples_recorded (run --out-dir
    // exports order_history.csv while summary-only sweep records only the final sample),
    // the entire v2.0.0 summary JSON matches identically.
    run_val["wall_seconds"] = Value::Null;
    sweep_val["wall_seconds"] = Value::Null;
    assert!(run_val["order_history"]["stats"].is_object());
    assert!(sweep_val["order_history"]["stats"].is_null());
    run_val["order_history"]["stats"] = Value::Null;
    run_val["order_history"]["samples_recorded"] = Value::Null;
    sweep_val["order_history"]["samples_recorded"] = Value::Null;
    assert_eq!(run_val, sweep_val);

    fs::write(run_dir.join("metadata.json"), "{}").unwrap();
    // Comparing a `run --out-dir` bundle directory (which contains manifest.json) against
    // a `sweep` directory (which contains sweep_summary.json) must count 1 run each.
    cmd_compare(CompareArgs {
        baseline: vec![run_dir],
        against: vec![sweep_dir],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(cmp_json.clone()),
        out_csv: None,
        out_md: None,
        strict: false,
    })
    .expect("cmd_compare bundle vs sweep");
    let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&cmp_json).unwrap()).unwrap();
    assert_eq!(cmp_val["baseline_count"], 1);
    assert_eq!(cmp_val["baseline_files"].as_array().unwrap().len(), 1);
    assert_eq!(cmp_val["candidate_count"], 1);

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn compare_maintains_backward_compatibility_with_legacy_summary_json() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_legacy_compare_compat_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();

    let legacy_path = tmp_root.join("legacy.json");
    let v2_path = tmp_root.join("v2.json");
    let out_json = tmp_root.join("diff.json");

    let legacy = json!({
        "name": "legacy_run",
        "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
        "order_parameters": { "psi6_global": 0.25 },
        "statistics": { "number_density": 0.4, "equilibration_discard": 0.2, "msd_fit_skip": 0.3 },
        "clusters": { "num_clusters": 2 }
    });
    let v2 = json!({
        "schema_version": "2.0.0",
        "name": "v2_run",
        "thermodynamics": { "temperature": 1.5, "pressure": 0.7 },
        "order_parameters": { "psi6_global": 0.35, "psi6_local_mean": 0.4 },
        "density_profile": { "axis": 0, "bins": 40, "segregation": 0.2, "species_count": 2 },
        "velocity_histogram": { "mean_speed": 1.2, "rms_speed": 1.4, "bins": 32 },
        "order_history": { "metric": "psi6", "samples_recorded": 5, "latest": { "time": 1.0, "value": 0.35 } },
        "statistics": { "number_density": 0.4, "equilibration_discard": 0.2, "msd_fit_skip": 0.3 },
        "clusters": { "num_clusters": 3 }
    });

    fs::write(&legacy_path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();
    fs::write(&v2_path, serde_json::to_string_pretty(&v2).unwrap()).unwrap();

    cmd_compare(CompareArgs {
        baseline: vec![legacy_path],
        against: vec![v2_path],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(out_json.clone()),
        out_csv: None,
        out_md: None,
        strict: false,
    })
    .expect("compare legacy vs v2");

    let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    let warn_codes: BTreeSet<&str> = cmp_val["compatibility_warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w["code"].as_str())
        .collect();
    assert!(warn_codes.contains("unverified_provenance"));
    assert!(warn_codes.contains("schema_version_mismatch"));
    let obs_names: BTreeSet<&str> = cmp_val["observables"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|o| o["observable"].as_str())
        .collect();
    assert!(obs_names.contains("thermodynamics.temperature"));
    assert!(obs_names.contains("order_parameters.psi6_global"));
    assert!(obs_names.contains("clusters.num_clusters"));
    assert!(!obs_names.contains("statistics.msd_fit_skip"));

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn sweep_rejects_invalid_set_and_param_overrides_without_panicking() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_invalid_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);

    // 1. --set simulation.count above MAX_PARTICLE_COUNT
    let count_dir = tmp_root.join("invalid_count");
    let err = cmd_sweep(SweepArgs {
        materials: Default::default(),
        analytics: Default::default(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,

        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.count=1000001".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        steps: 1,
        backend: BackendChoice::Cpu,
        out_dir: count_dir.clone(),
        analysis: AnalysisWindowArgs::default(),
    })
    .unwrap_err();
    let err_chain = format!("{err:#}");
    assert!(
        err_chain.contains("condition 0") && err_chain.contains("simulation.count=1000001"),
        "unexpected error for invalid count: {err_chain}"
    );
    assert!(
        !count_dir.exists(),
        "output directory should not be created when upfront validation fails"
    );

    // 2. --set simulation.dT=-1
    let dt_dir = tmp_root.join("invalid_dt");
    let err = cmd_sweep(SweepArgs {
        materials: Default::default(),
        analytics: Default::default(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,

        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![],
        linspace: vec![],
        set: vec!["simulation.dT=-1".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        steps: 1,
        backend: BackendChoice::Cpu,
        out_dir: dt_dir.clone(),
        analysis: AnalysisWindowArgs::default(),
    })
    .unwrap_err();
    let err_chain = format!("{err:#}");
    assert!(
        err_chain.contains("condition 0") && err_chain.contains("simulation.dT=-1"),
        "unexpected error for invalid dT: {err_chain}"
    );
    assert!(
        !dt_dir.exists(),
        "output directory should not be created when upfront validation fails"
    );

    // 3. --param simulation.dT=0.01,-1 (valid first value, invalid second value)
    let param_dir = tmp_root.join("invalid_param_dt");
    let err = cmd_sweep(SweepArgs {
        materials: Default::default(),
        analytics: Default::default(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,

        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.dT=0.01,-1".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 1,
        backend: BackendChoice::Cpu,
        out_dir: param_dir.clone(),
        analysis: AnalysisWindowArgs::default(),
    })
    .unwrap_err();
    let err_chain = format!("{err:#}");
    assert!(
        err_chain.contains("condition 1") && err_chain.contains("simulation.dT=-1"),
        "unexpected error for invalid param sweep: {err_chain}"
    );
    assert!(
            !param_dir.exists(),
            "output directory should not be created or partially populated when a later condition fails"
        );

    // 4. Defense in depth: execute_sweep_job directly rejects invalid config without panicking
    let base_cfg = parse_yaml_config(find_preset("01_morse_liquids").unwrap().yaml).unwrap();
    let mut bad_overrides = BTreeMap::new();
    bad_overrides.insert("simulation.count".to_string(), 1_000_001.0);
    let job = SweepJob {
        materials_csv_path: None,
        bundle_dir: None,

        thermo_csv_path: tmp_root.join("direct_job_thermo.csv"),
        condition_index: 0,
        seed: 1,
        applied_overrides: bad_overrides,
        out_path: tmp_root.join("direct_job.json"),
    };
    let job_err = execute_sweep_job(
        &SweepExecContext {
            base_cfg: &base_cfg,
            preset_id: Some("01_morse_liquids"),
            config_path: None,
            backend: BackendChoice::Cpu,
            steps: 1,
            include_curves: false,
            materials_opts: None,
            analytics: &AnalyticsCliArgs::default(),
            analysis: &AnalysisWindowArgs::default(),
        },
        &job,
        None,
    )
    .err()
    .expect("execute_sweep_job should reject invalid config");
    let job_err_chain = format!("{job_err:#}");
    assert!(
        job_err_chain.contains("condition 0") && job_err_chain.contains("simulation.count=1000001"),
        "unexpected execute_sweep_job error: {job_err_chain}"
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn oversized_axis_and_seed_counts_are_rejected_before_allocation() {
    let cfg = parse_yaml_config(find_preset("01_morse_liquids").unwrap().yaml).unwrap();

    let over_axis = MAX_SWEEP_AXIS_VALUES + 1;
    let linspace_err =
        parse_linspace_axis(&format!("simulation.targetVelocity=1:2:{over_axis}"), &cfg)
            .unwrap_err();
    assert!(linspace_err.to_string().contains(&over_axis.to_string()));
    assert!(linspace_err
        .to_string()
        .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

    let max_usize_err = parse_linspace_axis(
        &format!("simulation.targetVelocity=1:2:{}", usize::MAX),
        &cfg,
    )
    .unwrap_err();
    assert!(max_usize_err
        .to_string()
        .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

    let oversized_param_vals = std::iter::repeat_n("1.0", over_axis)
        .collect::<Vec<_>>()
        .join(",");
    let param_err = parse_param_axis(
        &format!("simulation.targetVelocity={oversized_param_vals}"),
        &cfg,
    )
    .unwrap_err();
    assert!(param_err.to_string().contains(&over_axis.to_string()));
    assert!(param_err
        .to_string()
        .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

    let over_seeds = MAX_SWEEP_SEEDS + 1;
    let seed_count_err = resolve_seeds(None, Some(over_seeds), 1).unwrap_err();
    assert!(seed_count_err.to_string().contains(&over_seeds.to_string()));
    assert!(seed_count_err
        .to_string()
        .contains(&MAX_SWEEP_SEEDS.to_string()));

    let seed_max_err = resolve_seeds(None, Some(usize::MAX), 1).unwrap_err();
    assert!(seed_max_err
        .to_string()
        .contains(&MAX_SWEEP_SEEDS.to_string()));

    let oversized_seed_list: Vec<u64> = (0..over_seeds as u64).collect();
    let seeds_list_err = resolve_seeds(Some(&oversized_seed_list), None, 1).unwrap_err();
    assert!(seeds_list_err.to_string().contains(&over_seeds.to_string()));
    assert!(seeds_list_err
        .to_string()
        .contains(&MAX_SWEEP_SEEDS.to_string()));
}

#[test]
fn cartesian_grid_and_total_jobs_enforce_checked_limits() {
    let a1 = SweepAxis {
        path: "simulation.targetVelocity".to_string(),
        values: vec![1.0; 1_000],
    };
    let a2 = SweepAxis {
        path: "simulation.dT".to_string(),
        values: vec![0.001; 1_000],
    };
    let a3 = SweepAxis {
        path: "simulation.size.x".to_string(),
        values: vec![10.0; 1_000],
    };
    let grid_err = expand_cartesian_grid(&[a1, a2, a3]).unwrap_err();
    assert!(grid_err.to_string().contains(&MAX_SWEEP_JOBS.to_string()));

    let overflow_err = checked_total_jobs(usize::MAX, 2).unwrap_err();
    assert!(overflow_err.to_string().contains("overflows usize"));

    let over_jobs_err = checked_total_jobs(1_000, 101).unwrap_err();
    assert!(over_jobs_err.to_string().contains("101000"));
    assert!(over_jobs_err
        .to_string()
        .contains(&MAX_SWEEP_JOBS.to_string()));
}

#[test]
fn cmd_sweep_rejects_oversized_jobs_without_creating_out_dir() {
    let out_dir = std::env::temp_dir().join(format!(
        "hive_app_oversized_sweep_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&out_dir);

    // 1_000 conditions x 101 seeds = 101_000 > MAX_SWEEP_JOBS (100_000)
    let err = cmd_sweep(SweepArgs {
        materials: Default::default(),
        analytics: Default::default(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,

        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![],
        linspace: vec!["simulation.targetVelocity=1:2:1000".to_string()],
        set: vec![],
        seeds: None,
        seed_count: Some(101),
        seed_start: 1,
        steps: 1,
        backend: BackendChoice::Cpu,
        out_dir: out_dir.clone(),
        analysis: AnalysisWindowArgs::default(),
    })
    .unwrap_err();

    assert!(err.to_string().contains(&MAX_SWEEP_JOBS.to_string()));
    assert!(
        !out_dir.exists(),
        "rejected sweep must not create output directory"
    );
}

#[test]
fn sweep_overrides_persist_over_annealing_schedule() {
    let tmp_root =
        std::env::temp_dir().join(format!("hive_app_sweep_anneal_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();
    let cfg_path = tmp_root.join("anneal.yml");
    let sweep_dir = tmp_root.join("sweep");
    let yaml = r#"
simulation:
  count: 48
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
  size: { width: 32, height: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
annealing:
  - name: quench
    durationSteps: 200
    startTargetV2: 0.1
    endTargetV2: 0.05
    strength: 10.0
    enabled: true
"#;
    fs::write(&cfg_path, yaml).unwrap();

    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path),
            preset: None,
        },
        params: vec!["simulation.target_velocity=0.2,6.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=24".to_string()],
        seeds: Some(vec![1]),
        seed_count: None,
        seed_start: 1,
        analysis: AnalysisWindowArgs::default(),
        steps: 80,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,
        materials: Default::default(),
        analytics: Default::default(),
    })
    .expect("cmd_sweep with annealing overrides");

    let cold: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
            .unwrap();
    let hot: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c001_s1.json")).unwrap())
            .unwrap();
    assert_eq!(cold["particle_count"], 24);
    assert_eq!(hot["particle_count"], 24);
    let t_cold = cold["thermodynamics"]["temperature"].as_f64().unwrap();
    let t_hot = hot["thermodynamics"]["temperature"].as_f64().unwrap();
    assert!(
            t_hot > t_cold + 1.5,
            "expected sweep target_velocity override to persist over annealing: t_cold={t_cold}, t_hot={t_hot}"
        );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn execute_sweep_job_skips_dbscan_above_20k_particles() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_20k_guard_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();

    let yaml = r#"
simulation:
  count: 20001
  minGridSize: 10.0
  dT: 0.001
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: { width: 200, height: 200 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
"#;
    let cfg = parse_yaml_config(yaml).expect("valid 20001-particle config");
    let out_path = tmp_root.join("run_c000_s1.json");
    let job = SweepJob {
        condition_index: 0,
        seed: 1,
        applied_overrides: BTreeMap::new(),
        out_path: out_path.clone(),
        bundle_dir: None,
        thermo_csv_path: tmp_root.join("run_c000_s1_thermo.csv"),
        materials_csv_path: None,
    };

    let outcome = execute_sweep_job(
        &SweepExecContext {
            base_cfg: &cfg,
            preset_id: None,
            config_path: None,
            backend: BackendChoice::Cpu,
            steps: 0,
            include_curves: false,
            materials_opts: None,
            analytics: &AnalyticsCliArgs::default(),
            analysis: &AnalysisWindowArgs::default(),
        },
        &job,
        None,
    )
    .expect("execute_sweep_job should succeed above 20,000 particles");

    let summary: Value =
        serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).expect("valid JSON");
    assert_eq!(summary["particle_count"], 20_001);
    assert!(
        summary["clusters"].is_null(),
        "clusters must be omitted/null above 20,000 particles, got: {}",
        summary["clusters"]
    );
    let omitted = summary["caveats"]["omitted_observables"]
        .as_array()
        .expect("omitted_observables array");
    assert!(
        omitted.iter().any(|v| v.as_str() == Some("clusters")),
        "expected 'clusters' in caveats.omitted_observables, got: {omitted:?}"
    );
    assert!(
        !outcome
            .observables
            .keys()
            .any(|k| k.starts_with("clusters.")),
        "no clusters.* observables should be extracted when DBSCAN is skipped"
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn compare_single_run_uses_blocked_sem_fallback_and_validates_sems() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_compare_blocked_sem_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();

    let run_a_path = tmp_root.join("run_a.json");
    let run_b_path = tmp_root.join("run_b.json");
    let out_json = tmp_root.join("single_diff.json");
    let out_csv = tmp_root.join("single_diff.csv");

    let run_a = json!({
        "schema_version": "2.0.0",
        "name": "run_a",
        "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
        "density_profile": { "axis": 0, "bins": 32, "segregation": 0.15, "species_count": 2 },
        "velocity_histogram": { "mean_speed": 1.1, "rms_speed": 1.3, "bins": 24 },
        "order_history": { "metric": "psi6", "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.42 } },
        "statistics": {
            "number_density": 0.5,
            "thermo": {
                "temperature": { "n": 20, "mean": 1.0, "std": 0.2, "sem": 0.03 },
                "pressure": { "n": 20, "mean": 0.5, "std": 0.1, "sem": -0.05 }
            }
        }
    });
    let run_b = json!({
        "schema_version": "2.0.0",
        "name": "run_b",
        "thermodynamics": { "temperature": 1.6, "pressure": 0.9 },
        "density_profile": { "axis": 0, "bins": 32, "segregation": 0.35, "species_count": 2 },
        "velocity_histogram": { "mean_speed": 1.5, "rms_speed": 1.8, "bins": 24 },
        "order_history": { "metric": "psi6", "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.61 } },
        "statistics": {
            "number_density": 0.5,
            "thermo": {
                "temperature": { "n": 20, "mean": 1.6, "std": 0.25, "sem": 0.04 },
                "pressure": { "n": 20, "mean": 0.9, "std": 0.12, "sem": -0.02 }
            }
        }
    });

    fs::write(&run_a_path, serde_json::to_string_pretty(&run_a).unwrap()).unwrap();
    fs::write(&run_b_path, serde_json::to_string_pretty(&run_b).unwrap()).unwrap();

    cmd_compare(CompareArgs {
        baseline: vec![run_a_path.clone()],
        against: vec![run_b_path.clone()],
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(out_json.clone()),
        out_csv: Some(out_csv.clone()),
        out_md: None,
        strict: false,
    })
    .expect("compare two single v2.0.0 runs");

    let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    let obs = cmp_val["observables"].as_array().unwrap();

    let temp_row = obs
        .iter()
        .find(|o| o["observable"] == "statistics.thermo.temperature.mean")
        .expect("temperature mean row");
    assert_eq!(temp_row["sem_source"], "blocked_single_run");
    assert_eq!(temp_row["observable_tier"], "equilibrated_mean");
    assert!(temp_row["baseline"]["std"].is_null());
    assert!(temp_row["candidate"]["std"].is_null());
    assert!((temp_row["baseline"]["sem"].as_f64().unwrap() - 0.03).abs() < 1e-12);
    assert!((temp_row["candidate"]["sem"].as_f64().unwrap() - 0.04).abs() < 1e-12);
    // combined_sem = sqrt(0.03^2 + 0.04^2) = 0.05; delta = 0.6; z_score = 12.0
    assert!((temp_row["combined_sem"].as_f64().unwrap() - 0.05).abs() < 1e-12);
    assert!((temp_row["z_score"].as_f64().unwrap() - 12.0).abs() < 1e-9);
    assert!(temp_row["welch_df"].is_null());
    assert!(temp_row["p_value"].is_null());
    assert!(temp_row["fdr_q_value"].is_null());

    // Negative blocked SEMs must not be substituted.
    let pressure_row = obs
        .iter()
        .find(|o| o["observable"] == "statistics.thermo.pressure.mean")
        .expect("pressure mean row");
    assert_eq!(pressure_row["sem_source"], "unavailable");
    assert!(pressure_row["combined_sem"].is_null());
    assert!(pressure_row["z_score"].is_null());
    assert!(pressure_row["welch_df"].is_null());
    assert!(pressure_row["p_value"].is_null());
    assert!(pressure_row["fdr_q_value"].is_null());

    // Single-run observables without a blocked SEM have unavailable uncertainty.
    for key in [
        "density_profile.segregation",
        "velocity_histogram.mean_speed",
        "velocity_histogram.rms_speed",
        "order_history.latest.value",
    ] {
        let row = obs
            .iter()
            .find(|o| o["observable"] == key)
            .unwrap_or_else(|| panic!("missing observable `{key}`"));
        assert_eq!(row["sem_source"], "unavailable");
    }

    // CSV output must carry sem_source and computed z_score for temperature mean, with empty Welch/FDR fields.
    let csv_text = fs::read_to_string(&out_csv).unwrap();
    let temp_csv_line = csv_text
        .lines()
        .find(|l| l.starts_with("statistics.thermo.temperature.mean,"))
        .expect("temperature mean CSV line");
    assert!(
            temp_csv_line.ends_with(
                ",0.05000000,12.000000,blocked_single_run,blocked_single_run,blocked_single_run,,,,equilibrated_mean"
            ),
            "unexpected temperature mean CSV row: {temp_csv_line}"
        );

    // The sides can use different uncertainty estimators. Missing uncertainty on
    // one side must never turn the other side's SEM into a comparison z-score.
    let compare = |against: Vec<PathBuf>| {
        cmd_compare(CompareArgs {
            baseline: vec![run_a_path.clone()],
            against,
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(out_json.clone()),
            out_csv: None,
            out_md: None,
            strict: false,
        })
        .unwrap();
        let report: Value = serde_json::from_slice(&fs::read(&out_json).unwrap()).unwrap();
        report["observables"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["observable"] == "statistics.thermo.temperature.mean")
            .unwrap()
            .clone()
    };
    let change_sem = |sem: Value| {
        let mut run = run_b.clone();
        run["statistics"]["thermo"]["temperature"]["sem"] = sem;
        fs::write(&run_b_path, serde_json::to_vec(&run).unwrap()).unwrap();
    };
    change_sem(Value::Null);
    let missing = compare(vec![run_b_path.clone()]);
    assert_eq!(missing["baseline_sem_source"], "blocked_single_run");
    assert_eq!(missing["candidate_sem_source"], "unavailable");
    assert_eq!(missing["sem_source"], "mixed");
    assert!(missing["candidate"]["sem"].is_null());
    assert!(missing["combined_sem"].is_null());
    assert!(missing["z_score"].is_null());
    change_sem(json!(0.0));
    let zero = compare(vec![run_b_path.clone()]);
    assert_eq!(zero["candidate"]["sem"], 0.0);
    assert_eq!(zero["combined_sem"], 0.03);
    assert_eq!(zero["candidate_sem_source"], "blocked_single_run");
    let other = tmp_root.join("replicate.json");
    let mut replicate = run_b.clone();
    replicate["statistics"]["thermo"]["temperature"]["mean"] = json!(2.0);
    fs::write(&other, serde_json::to_vec(&replicate).unwrap()).unwrap();
    let mixed = compare(vec![run_b_path.clone(), other]);
    assert_eq!(mixed["candidate_sem_source"], "ensemble");
    assert_eq!(mixed["baseline_sem_source"], "blocked_single_run");
    assert_eq!(mixed["sem_source"], "mixed");
    assert!((mixed["candidate"]["sem"].as_f64().unwrap() - 0.2).abs() < 1e-10);

    // Requesting a condition index on an explicit file must error clearly.
    let file_cond_err = cmd_compare(CompareArgs {
        baseline: vec![run_a_path],
        against: vec![run_b_path],
        baseline_condition: Some(0),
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
    assert!(file_cond_err
        .to_string()
        .contains("requires a sweep directory"));

    let _ = fs::remove_dir_all(&tmp_root);
}
#[test]
fn sweep_manifest_is_authoritative_and_confined_to_its_directory() {
    let root = std::env::temp_dir().join(format!("hive_compare_manifest_{}", std::process::id()));
    let dir = root.join("sweep");
    fs::create_dir_all(&dir).unwrap();
    let manifest = dir.join(SWEEP_SUMMARY_FILENAME);
    let run = br#"{"thermodynamics":{"temperature":1.2}}"#;
    fs::write(dir.join("valid.json"), run).unwrap();
    fs::write(dir.join("stale.json"), run).unwrap();
    fs::write(dir.join("metadata.json"), b"{}").unwrap();
    fs::write(root.join("external.json"), run).unwrap();
    let load = |conditions: Value, selected: Option<usize>| {
        fs::write(
            &manifest,
            serde_json::to_vec(&json!({"conditions":conditions})).unwrap(),
        )
        .unwrap();
        let files =
            resolve_summary_json_files(std::slice::from_ref(&dir), "baseline", selected, true)?;
        load_ensemble_observables(files, "baseline")
    };
    let valid = json!({"condition_index":2,"run_files":["valid.json"]});
    assert_eq!(
        load(json!([valid]), None).unwrap().files,
        vec![dir.join("valid.json")]
    );
    let second = json!({"condition_index":4,"run_files":["stale.json"]});
    assert_eq!(
        load(json!([valid, second]), Some(4)).unwrap().files,
        vec![dir.join("stale.json")]
    );
    assert_eq!(load(json!([valid, second]), None).unwrap().files.len(), 2);
    for malformed in [
        Value::Null,
        json!([]),
        json!([valid, valid]),
        json!([{"condition_index":2}]),
        json!([{"condition_index":2,"run_files":[]}]),
        json!([{"condition_index":2,"run_files":["missing.json"]}]),
        json!([{"condition_index":2,"run_files":["metadata.json"]}]),
        json!([{"condition_index":2,"run_files":["valid.json","./valid.json"]}]),
        json!([{"condition_index":2,"run_files":["../external.json"]}]),
        json!([{"condition_index":2,"run_files":[root.join("external.json")]}]),
    ] {
        assert!(load(malformed, None).is_err());
    }
    #[cfg(unix)]
    {
        let link = dir.join("external-link.json");
        std::os::unix::fs::symlink(root.join("external.json"), &link).unwrap();
        assert!(load(
            json!([{"condition_index":2,"run_files":["external-link.json"]}]),
            None
        )
        .is_err());
    }
    fs::remove_dir_all(root).unwrap();
}

fn headless_gpu_available() -> bool {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    hive_gpu::engine::request_headless_adapter(&instance).is_ok()
}

fn observable_parity_tol(key: &str, expected: f64) -> f64 {
    // Spatial-grid scatter uses atomicAdd across workgroups, so f32 force/energy
    // summation order can vary by a few ULPs between GPU runs. Slope observables
    // (*.drift) divide energy deltas by short simulation times, amplifying that
    // ULP noise by ~1/T.
    if key.ends_with(".drift") {
        1e-3 + 1e-3 * expected.abs()
    } else {
        1e-4 + 1e-4 * expected.abs()
    }
}

#[test]
fn cmd_sweep_gpu_reused_matches_fresh_runs_across_conditions_and_seeds() {
    if !headless_gpu_available() {
        eprintln!("Skipping GPU sweep parity test: no headless GPU adapter available");
        return;
    }
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_gpu_sweep_parity_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");
    let fresh_dir = tmp_root.join("fresh");
    fs::create_dir_all(&fresh_dir).unwrap();

    let cfg_path = tmp_root.join("morse.yml");
    let yaml = r#"
name: "GPU Sweep Parity Test"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 2.0
  targetVelocityStrength: 4.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  initTemperature: 1.5
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 5.0, a: 1.2, re: 2.5 }
"#;
    fs::write(&cfg_path, yaml).unwrap();
    let base_cfg = parse_yaml_config(yaml).expect("valid yaml");

    let seeds = vec![10u64, 20, 30];
    let steps = 8u64;
    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: Some(cfg_path.clone()),
            preset: None,
        },
        out_bundles: false,
        include_curves: false,
        analytics: Default::default(),
        params: vec!["simulation.count=32,72".to_string()],
        linspace: vec![],
        set: vec!["simulation.target_velocity=3.0".to_string()],
        seeds: Some(seeds.clone()),
        seed_count: None,
        seed_start: 1,
        analysis: AnalysisWindowArgs::default(),
        steps,
        backend: BackendChoice::Gpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        materials: Default::default(),
    })
    .expect("GPU cmd_sweep should succeed");

    let materials_opts = resolve_materials_options(&base_cfg, &Default::default()).unwrap();
    let exec_ctx = SweepExecContext {
        analytics: &Default::default(),
        include_curves: false,
        base_cfg: &base_cfg,
        preset_id: None,
        config_path: cfg_path.to_str(),
        backend: BackendChoice::Gpu,
        steps,
        materials_opts,
        analysis: &AnalysisWindowArgs::default(),
    };

    for (cond_idx, count) in [32.0f32, 72.0].iter().enumerate() {
        let mut applied = BTreeMap::new();
        applied.insert("simulation.count".to_string(), *count);
        applied.insert("simulation.target_velocity".to_string(), 3.0);

        for &seed in &seeds {
            let fresh_out = fresh_dir.join(format!("fresh_c{cond_idx:03}_s{seed}.json"));
            let job = SweepJob {
                condition_index: cond_idx,
                seed,
                applied_overrides: applied.clone(),
                out_path: fresh_out.clone(),
                materials_csv_path: None,
                bundle_dir: None,
                thermo_csv_path: fresh_out.clone().with_extension("csv"),
            };
            // Passing None forces a fresh GpuSimulation::new_headless run via SimBackend::try_new.
            let fresh_outcome =
                execute_sweep_job(&exec_ctx, &job, None).expect("fresh GPU sweep job");

            let reused_json: Value = serde_json::from_str(
                &fs::read_to_string(sweep_dir.join(sweep_run_filename(cond_idx, seed))).unwrap(),
            )
            .unwrap();
            let fresh_json: Value =
                serde_json::from_str(&fs::read_to_string(&fresh_out).unwrap()).unwrap();

            assert_eq!(reused_json["particle_count"], fresh_json["particle_count"]);
            let reused_obs = extract_numeric_observables(&reused_json);
            assert_eq!(
                reused_obs.keys().collect::<Vec<_>>(),
                fresh_outcome.observables.keys().collect::<Vec<_>>(),
                "observable keys mismatch for cond={cond_idx} seed={seed}"
            );
            for (k, &expected) in &fresh_outcome.observables {
                let actual = reused_obs[k];
                let tol = observable_parity_tol(k, expected);
                assert!(
                        (actual - expected).abs() <= tol,
                        "observable `{k}` mismatch for cond={cond_idx} seed={seed}: reused={actual} vs fresh={expected}"
                    );
            }
        }
    }

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn execute_sweep_job_gpu_reuse_does_not_leak_overrides_between_conditions() {
    if !headless_gpu_available() {
        eprintln!("Skipping GPU override-leak test: no headless GPU adapter available");
        return;
    }
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_gpu_sweep_override_leak_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();

    let yaml = r#"
name: "GPU Override Leak Regression"
simulation:
  count: 40
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 1.0
  targetVelocityStrength: 5.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  initTemperature: 1.0
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 3.0, a: 1.2, re: 2.5 }
"#;
    let base_cfg = parse_yaml_config(yaml).expect("valid yaml");
    let exec_ctx = SweepExecContext {
        analytics: &Default::default(),
        include_curves: false,
        base_cfg: &base_cfg,
        preset_id: None,
        config_path: None,
        backend: BackendChoice::Gpu,
        steps: 10,
        materials_opts: None,
        analysis: &AnalysisWindowArgs::default(),
    };

    let mut gpu =
        GpuSimulation::new_headless_with_capacity(&base_cfg, 1, 40).expect("GPU headless init");

    // Condition 0 applies strong overrides.
    let mut cond0_overrides = BTreeMap::new();
    cond0_overrides.insert("simulation.target_velocity".to_string(), 7.0);
    cond0_overrides.insert("interactions.morse.A-A.De".to_string(), 20.0);
    let job0 = SweepJob {
        condition_index: 0,
        seed: 5,
        applied_overrides: cond0_overrides,
        out_path: tmp_root.join("reused_c000_s5.json"),
        materials_csv_path: None,
        bundle_dir: None,
        thermo_csv_path: tmp_root.join("reused_c000_s5.json").with_extension("csv"),
    };
    execute_sweep_job(&exec_ctx, &job0, Some(&mut gpu)).expect("reused cond0");

    // Condition 1 has no overrides; must match a fresh run with no overrides.
    let job1_reused = SweepJob {
        condition_index: 1,
        seed: 9,
        applied_overrides: BTreeMap::new(),
        out_path: tmp_root.join("reused_c001_s9.json"),
        materials_csv_path: None,
        bundle_dir: None,
        thermo_csv_path: tmp_root.join("reused_c001_s9.json").with_extension("csv"),
    };
    let reused_outcome =
        execute_sweep_job(&exec_ctx, &job1_reused, Some(&mut gpu)).expect("reused cond1");

    let job1_fresh = SweepJob {
        condition_index: 1,
        seed: 9,
        applied_overrides: BTreeMap::new(),
        out_path: tmp_root.join("fresh_c001_s9.json"),
        materials_csv_path: None,
        bundle_dir: None,
        thermo_csv_path: tmp_root.join("fresh_c001_s9.json").with_extension("csv"),
    };
    let fresh_outcome = execute_sweep_job(&exec_ctx, &job1_fresh, None).expect("fresh cond1");

    assert_eq!(
        reused_outcome.observables.keys().collect::<Vec<_>>(),
        fresh_outcome.observables.keys().collect::<Vec<_>>()
    );
    for (k, &expected) in &fresh_outcome.observables {
        let actual = reused_outcome.observables[k];
        let tol = observable_parity_tol(k, expected);
        assert!(
            (actual - expected).abs() <= tol,
            "observable `{k}` mismatch after cond0 overrides: reused={actual} vs fresh={expected}"
        );
    }

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn run_out_json_and_sweep_order_history_stats_parity() {
    use crate::cli::RunArgs;
    use crate::headless::cmd_run;

    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_order_stats_parity_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    fs::create_dir_all(&tmp_root).unwrap();
    let run_json = tmp_root.join("run_summary.json");
    let sweep_dir = tmp_root.join("sweep_out");

    let analysis = AnalysisWindowArgs {
        thermo_every: Some(2),
        order_every: Some(4),
        equilibration_discard: 0.25,
        msd_fit_skip: 0.35,
    };

    cmd_run(RunArgs {
        xyz_include_analytics: Default::default(),
        analytics: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        steps: 64,
        backend: BackendChoice::Cpu,
        seed: 42,
        out_xyz: None,
        out_csv: None,
        out_json: Some(run_json.clone()),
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
        set: vec!["simulation.count=48".to_string()],
        analysis: analysis.clone(),
        materials: Default::default(),
    })
    .expect("cmd_run --out-json");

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
        set: vec!["simulation.count=48".to_string()],
        seeds: Some(vec![42]),
        seed_count: None,
        seed_start: 1,
        steps: 64,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        materials: Default::default(),
        analysis,
    })
    .expect("cmd_sweep");

    let mut run_val: Value = serde_json::from_str(&fs::read_to_string(&run_json).unwrap()).unwrap();
    let mut sweep_run_val: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s42.json")).unwrap())
            .unwrap();

    // 64 steps with --order-every 4 -> 17 samples (0, 4, ..., 64).
    assert_eq!(run_val["order_history"]["samples_recorded"], 17);
    assert!(run_val["order_history"]["stats"].is_object());
    run_val["wall_seconds"] = Value::Null;
    sweep_run_val["wall_seconds"] = Value::Null;
    assert_eq!(run_val, sweep_run_val);

    // Verify order_history.stats.* observables propagate into sweep_summary.json and sweep_table.csv.
    let sweep_summary: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();
    let obs = &sweep_summary["conditions"][0]["observables"];
    for key in [
        "order_history.stats.mean",
        "order_history.stats.std",
        "order_history.stats.sem",
        "order_history.stats.inefficiency",
        "order_history.stats.drift",
    ] {
        assert!(
            obs[key]["mean"].as_f64().is_some_and(|v| v.is_finite()),
            "expected finite sweep observable {key}"
        );
    }
    let table_csv = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
    assert!(table_csv.contains("order_history.stats.mean_mean"));
    assert!(table_csv.contains("order_history.stats.sem_mean"));

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn write_compare_csv_encodes_untrusted_observable_keys_and_preserves_negative_numbers() {
    let dir = std::env::temp_dir().join(format!(
        "hive_compare_csv_injection_{}_{}",
        std::process::id(),
        line!()
    ));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("diff.csv");

    let make_row = |observable: &str, delta: f64| ObservableComparison {
        fdr_q_value: Default::default(),
        observable_tier: classify_observable_tier(observable),
        welch_df: None,
        p_value: Default::default(),
        observable: observable.to_string(),
        baseline: ComparisonStats {
            n: 2,
            mean: 1.0,
            std: Some(0.1),
            sem: Some(0.05),
            min: 0.9,
            max: 1.1,
        },
        candidate: ComparisonStats {
            n: 2,
            mean: 1.0 + delta,
            std: Some(0.1),
            sem: Some(0.05),
            min: 0.9 + delta,
            max: 1.1 + delta,
        },
        delta,
        rel_delta: Some(delta),
        combined_sem: Some(0.07),
        z_score: Some(delta / 0.07),
        baseline_sem_source: SemSource::Ensemble,
        candidate_sem_source: SemSource::Ensemble,
    };

    let rows = vec![
        make_row("thermodynamics.temperature", -1.25),
        make_row("thermodynamics.x,col2\n=2+2", -0.5),
        make_row("=1+1", 0.25),
        make_row("+1+1", 0.0),
        make_row("-1+1", 0.0),
        make_row("@SUM(A1)", 0.0),
        make_row("\t=cmd", 0.0),
        make_row("\r=evil,\"q\"", 0.0),
    ];

    write_compare_csv(&path, &rows).unwrap();
    let text = fs::read_to_string(&path).unwrap();

    // Normal alphanumeric observable and negative numeric values remain unquoted/unprefixed.
    assert!(text.contains("\nthermodynamics.temperature,2,1.00000000,0.10000000,0.05000000,2,-0.25000000,0.10000000,0.05000000,-1.25000000,-1.25000000,"));
    // Comma + newline payload is RFC 4180 quoted and does not split into a new row starting with "=2+2,".
    assert!(text.contains("\n\"thermodynamics.x,col2\n=2+2\",2,"));
    assert!(!text.lines().any(|line| line.starts_with("=2+2,")));
    // Formula prefixes are neutralized with leading single quote.
    assert!(text.contains("\n'=1+1,2,"));
    assert!(text.contains("\n'+1+1,2,"));
    assert!(text.contains("\n'-1+1,2,"));
    assert!(text.contains("\n'@SUM(A1),2,"));
    assert!(text.contains("\n'\t=cmd,2,"));
    assert!(text.contains("\n\"'\r=evil,\"\"q\"\"\",2,"));

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn write_sweep_table_csv_encodes_axis_and_observable_headers() {
    let dir = std::env::temp_dir().join(format!(
        "hive_sweep_csv_injection_{}_{}",
        std::process::id(),
        line!()
    ));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("sweep_table.csv");

    let axes = vec![
        SweepAxis {
            path: "particles.a,+1+1.radius".into(),
            values: vec![-1.5],
        },
        SweepAxis {
            path: "=evil\"axis\nline2".into(),
            values: vec![2.0],
        },
    ];
    let mut params = BTreeMap::new();
    params.insert("particles.a,+1+1.radius".into(), -1.5);
    params.insert("=evil\"axis\nline2".into(), 2.0);

    let mut stats = BTreeMap::new();
    stats.insert(
        "thermodynamics.temperature".into(),
        EnsembleStats {
            n: 1,
            mean: 1.0,
            std: None,
            sem: None,
            min: 1.0,
            max: 1.0,
        },
    );
    stats.insert(
        "=obs,1".into(),
        EnsembleStats {
            n: 1,
            mean: -2.5,
            std: None,
            sem: None,
            min: -2.5,
            max: -2.5,
        },
    );

    write_sweep_table_csv(
        &path,
        &axes,
        &[params],
        &[stats],
        &[summarize_caveats([None])],
        &[1],
    )
    .unwrap();
    let text = fs::read_to_string(&path).unwrap();

    // Untrusted axis paths and observable headers are quoted and formula-neutralized.
    assert!(!text.contains(",particles.a,+1+1.radius,"));
    assert!(text.contains(",\"particles.a,+1+1.radius\","));
    assert!(text.contains(",\"'=evil\"\"axis\nline2\","));
    assert!(text.contains(",\"'=obs,1_mean\",\"'=obs,1_std\",\"'=obs,1_sem\""));
    assert!(text.contains(",thermodynamics.temperature_mean,thermodynamics.temperature_std,thermodynamics.temperature_sem"));
    // Negative numeric cells remain unprefixed.
    assert!(text.contains("\n0,-1.5,2,1,-2.50000000,,,1.00000000,"));

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sweep_include_curves_and_out_bundles_work_and_compare_reads_sweep_dir() {
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_curves_bundles_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");

    // 3 conditions x 2 seeds with both --include-curves and --out-bundles
    cmd_sweep(SweepArgs {
        analytics: Default::default(),
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.targetVelocity=0.5,2.0,4.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 20,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        include_curves: true,
        out_bundles: true,
        materials: Default::default(),
        analysis: AnalysisWindowArgs::default(),
    })
    .expect("cmd_sweep with --include-curves and --out-bundles");

    // Verify per-run JSON embeds "curves" and passes finite validation
    let run0_val: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
            .unwrap();
    assert!(
        run0_val.get("curves").is_some_and(Value::is_object),
        "run_c000_s1.json should contain embedded `curves` object"
    );
    assert!(run0_val["curves"].get("rdf").is_some());
    assert!(run0_val["curves"].get("structure_factor").is_some());
    assert!(run0_val["curves"].get("msd").is_some());
    assert!(run0_val["curves"].get("velocity_histogram").is_some());
    assert!(run0_val["curves"].get("density_profile").is_some());

    // Verify per-run bundle directory contains all expected files
    let bundle_dir = sweep_dir.join("run_c000_s1");
    assert!(bundle_dir.is_dir(), "expected bundle directory run_c000_s1");
    for expected_file in [
        "manifest.json",
        "summary.json",
        "rdf.csv",
        "structure_factor.csv",
        "msd.csv",
        "velocity_histogram.csv",
        "density_profile.csv",
        "order_history.csv",
        "thermodynamics.csv",
    ] {
        assert!(
            bundle_dir.join(expected_file).is_file(),
            "bundle dir missing `{expected_file}`"
        );
    }

    // Verify sweep_summary.json records relative bundle_dir on every run
    let sweep_summary: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();
    let runs = sweep_summary["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 6);
    for run in runs {
        let bdir = run["bundle_dir"].as_str().expect("bundle_dir string");
        assert!(
            !bdir.contains('/') && !bdir.contains('\\'),
            "bundle_dir should be relative to sweep dir, got `{bdir}`"
        );
        assert!(sweep_dir.join(bdir).is_dir());
    }

    // Verify filtered, sorted, truncated pairwise compare + Markdown export
    let pair_json = tmp_root.join("pair.json");
    let pair_csv = tmp_root.join("pair.csv");
    let pair_md = tmp_root.join("pair.md");
    cmd_compare(CompareArgs {
        strict: Default::default(),
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir.clone()],
        baseline_condition: Some(0),
        against_condition: Some(2),
        pool_conditions: false,
        all_conditions: false,
        filter: vec!["order_parameters".to_string(), "*rdf*".to_string()],
        sort_by: CompareSortBy::AbsZ,
        top: Some(5),
        out_json: Some(pair_json.clone()),
        out_csv: Some(pair_csv.clone()),
        out_md: Some(pair_md.clone()),
    })
    .expect("filtered sorted pairwise compare");

    let pair_val: Value = serde_json::from_str(&fs::read_to_string(&pair_json).unwrap()).unwrap();
    let pair_obs = pair_val["observables"].as_array().unwrap();
    assert!(!pair_obs.is_empty() && pair_obs.len() <= 5);
    for row in pair_obs {
        let name = row["observable"].as_str().unwrap().to_ascii_lowercase();
        assert!(
            name.contains("order_parameters") || name.contains("rdf"),
            "unexpected filtered observable `{name}`"
        );
    }
    // Check descending |z_score| ordering (with nulls last)
    let mut prev_abs_z: Option<f64> = Some(f64::INFINITY);
    for row in pair_obs {
        match row["z_score"].as_f64() {
            Some(z) => {
                let prev = prev_abs_z.expect("non-null z_score after null");
                assert!(z.abs() <= prev + 1e-12);
                prev_abs_z = Some(z.abs());
            }
            None => {
                prev_abs_z = None;
            }
        }
    }

    let pair_md_text = fs::read_to_string(&pair_md).unwrap();
    assert!(pair_md_text.contains("| observable | baseline (mean ± SEM) |"));
    assert!(pair_md_text.contains("**Sort**: `abs-z`"));
    assert!(pair_md_text.contains("**Top**: `5`"));
    assert!(pair_md_text.contains("Showing "));

    // Verify empty filter returns actionable error listing top-level sections
    let empty_filter_err = cmd_compare(CompareArgs {
        strict: Default::default(),
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir.clone()],
        baseline_condition: Some(0),
        against_condition: Some(1),
        pool_conditions: false,
        all_conditions: false,
        filter: vec!["nonexistent_observable_xyz".to_string()],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: None,
        out_csv: None,
        out_md: None,
    })
    .unwrap_err();
    let err_msg = empty_filter_err.to_string();
    assert!(
        err_msg.contains("Available top-level observable sections")
            && err_msg.contains("thermodynamics")
            && err_msg.contains("order_parameters"),
        "unexpected empty-filter error: {err_msg}"
    );

    // Verify --all-conditions produces pairwise comparisons for every non-baseline condition
    let all_json = tmp_root.join("all.json");
    let all_csv = tmp_root.join("all.csv");
    let all_md = tmp_root.join("all.md");
    cmd_compare(CompareArgs {
        strict: Default::default(),
        baseline: vec![sweep_dir.clone()],
        against: vec![],
        baseline_condition: None, // defaults to 0
        against_condition: None,
        pool_conditions: false,
        all_conditions: true,
        filter: vec![],
        sort_by: CompareSortBy::AbsDelta,
        top: Some(8),
        out_json: Some(all_json.clone()),
        out_csv: Some(all_csv.clone()),
        out_md: Some(all_md.clone()),
    })
    .expect("compare --all-conditions");

    let all_val: Value = serde_json::from_str(&fs::read_to_string(&all_json).unwrap()).unwrap();
    assert_eq!(all_val["baseline_condition"], 0);
    assert_eq!(all_val["sort_by"], "abs-delta");
    assert_eq!(all_val["top"], 8);
    let comps = all_val["comparisons"].as_array().unwrap();
    assert_eq!(comps.len(), 2);
    assert_eq!(comps[0]["condition_index"], 1);
    assert_eq!(comps[1]["condition_index"], 2);
    for comp in comps {
        let obs = comp["observables"].as_array().unwrap();
        assert_eq!(obs.len(), 8);
        let mut prev_abs_d = f64::INFINITY;
        for row in obs {
            let d = row["delta"].as_f64().unwrap().abs();
            assert!(d <= prev_abs_d + 1e-12);
            prev_abs_d = d;
        }
    }

    let all_csv_text = fs::read_to_string(&all_csv).unwrap();
    let all_csv_lines: Vec<&str> = all_csv_text.lines().collect();
    assert!(all_csv_lines[0].starts_with("condition_index,condition_params,observable,"));
    assert_eq!(all_csv_lines.len(), 1 + 2 * 8);

    let all_md_text = fs::read_to_string(&all_md).unwrap();
    assert!(all_md_text.contains("# Multi-Condition Sweep Comparison"));
    assert!(all_md_text.contains("## Condition 1 "));
    assert!(all_md_text.contains("## Condition 2 "));

    let _ = fs::remove_dir_all(&tmp_root);
}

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
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_all_cond_single_seed_{}",
        std::process::id()
    ));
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
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_single_seed_caveats_{}",
        std::process::id()
    ));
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
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_manifest_roundtrip_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_root);
    let sweep_dir = tmp_root.join("sweep");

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

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn compare_detects_mismatched_electrolyte_settings_welch_stats_and_strict_mode() {
    use crate::cli::MaterialsCliArgs;

    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_electrolyte_mismatch_{}",
        std::process::id()
    ));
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
    let tmp_root = std::env::temp_dir().join(format!("hive_app_within_het_{}", std::process::id()));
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
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_analytics_flags_{}",
        std::process::id()
    ));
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
    let tmp_root = std::env::temp_dir().join(format!(
        "hive_app_sweep_order_gate_test_{}",
        std::process::id()
    ));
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
    let root =
        std::env::temp_dir().join(format!("hive_compare_bounded_json_{}", std::process::id()));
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
    let root = std::env::temp_dir().join(format!(
        "hive_app_sweep_structural_test_{}",
        std::process::id()
    ));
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
