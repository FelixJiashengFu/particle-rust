use super::super::sweep::*;
#[allow(unused_imports)]
use super::super::*;
#[allow(unused_imports)]
use super::{headless_gpu_available, observable_parity_tol};
use hive_core::{find_preset, parse_yaml_config};

#[test]
fn sweep_oled_populates_materials_columns_and_per_run_csv() {
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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

    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
        out_mixing: None,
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
    let _tmp_dir = tempfile::tempdir().unwrap();
    let tmp_root = _tmp_dir.path().to_path_buf();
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
