use super::super::sweep::*;
#[allow(unused_imports)]
use super::super::*;
#[allow(unused_imports)]
use super::{headless_gpu_available, observable_parity_tol};
use hive_core::parse_yaml_config;

#[test]
fn cmd_sweep_gpu_reused_matches_fresh_runs_across_conditions_and_seeds() {
    if !headless_gpu_available() {
        eprintln!("Skipping GPU sweep parity test: no headless GPU adapter available");
        return;
    }
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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

    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
        out_mixing: None,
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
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

    write_compare_csv(&path, &rows, &ComparisonDiagnostics::empty()).unwrap();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let dir = _tmp_dir.path().to_path_buf();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
