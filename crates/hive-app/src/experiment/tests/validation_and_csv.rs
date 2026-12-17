#[allow(unused_imports)]
use super::super::*;
use super::super::{compare::*, sweep::*};
#[allow(unused_imports)]
use super::{headless_gpu_available, observable_parity_tol};
use hive_core::{find_preset, parse_yaml_config};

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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let out_dir = _tmp_dir.path().join("oversized_out");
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
            temp_csv_line.contains(
                ",0.05000000,12.000000,blocked_single_run,blocked_single_run,blocked_single_run,,,,equilibrated_mean,"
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let root = _tmp_dir.path().to_path_buf();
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
