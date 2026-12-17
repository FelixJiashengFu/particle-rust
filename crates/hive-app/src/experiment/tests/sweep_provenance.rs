use super::super::sweep::*;
use super::super::*;
use hive_core::parse_yaml_config;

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
