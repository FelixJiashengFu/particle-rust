use super::*;

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn seal_bundle_writes_ro_crate_and_sha256sums() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("a.txt"), b"alpha\n").unwrap();
    fs::write(
        dir.join("manifest.json"),
        b"{\"schema\":\"hive-study/2\"}\n",
    )
    .unwrap();

    seal_bundle(dir, "Test Study", "Minimal test study.").unwrap();

    let crate_val: Value =
        serde_json::from_slice(&fs::read(dir.join("ro-crate-metadata.json")).unwrap()).unwrap();
    assert_eq!(crate_val["@context"], RO_CRATE_CONTEXT);
    let graph = crate_val["@graph"].as_array().unwrap();
    assert_eq!(graph[0]["@id"], "ro-crate-metadata.json");
    assert_eq!(graph[1]["@id"], "./");
    let parts: Vec<&str> = graph[1]["hasPart"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["@id"].as_str().unwrap())
        .collect();
    assert_eq!(parts, vec!["a.txt", "manifest.json"]);

    let sums = fs::read_to_string(dir.join("SHA256SUMS.txt")).unwrap();
    let lines: Vec<&str> = sums.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].ends_with("  a.txt"));
    assert!(lines[1].ends_with("  manifest.json"));
    assert!(lines[2].ends_with("  ro-crate-metadata.json"));
    assert_eq!(
        lines[0],
        format!("{}  a.txt", sha256_file(&dir.join("a.txt")).unwrap())
    );
}

#[test]
fn study_kind_zao_and_artifacts_serialize_as_hive_study_v2() {
    let artifacts = StudyArtifacts {
        molecule_json: Some("molecule.json".to_string()),
        energies_csv: Some("energies.csv".to_string()),
        ensemble_sdf: Some("ensemble.sdf".to_string()),
        embedding_csv: Some("embedding.csv".to_string()),
        diagnostics: None,
        ro_crate: "ro-crate-metadata.json".to_string(),
        ..Default::default()
    };
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Zao,
        name: "ZAO test".to_string(),
        preset: None,
        backend: "zao".to_string(),
        seeds: vec![42],
        steps: 0,
        units: "physical".to_string(),
        length_unit: Some("angstrom".to_string()),
        energy_unit: Some("kcal/mol".to_string()),
        binary_version: "0.12.0".to_string(),
        config_sha256: None,
        parameter_axes: Vec::new(),
        conditions: Vec::new(),
        artifacts,
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
        failed_runs: Vec::new(),
        execution: None,
    };
    let val = serde_json::to_value(&manifest).unwrap();
    assert_eq!(val["schema"], STUDY_SCHEMA_V2);
    assert_eq!(val["study_kind"], "zao");
    assert_eq!(val["units"], "physical");
    assert_eq!(val["length_unit"], "angstrom");
    assert_eq!(val["energy_unit"], "kcal/mol");
    assert_eq!(val["artifacts"]["molecule_json"], "molecule.json");
    assert_eq!(val["artifacts"]["energies_csv"], "energies.csv");
    assert_eq!(val["artifacts"]["ensemble_sdf"], "ensemble.sdf");
    assert_eq!(val["artifacts"]["embedding_csv"], "embedding.csv");
    assert!(val["artifacts"].get("sweep_summary").is_none());
}

#[test]
fn native_diagnostics_computes_stats_and_rhat_for_multi_seed_condition() {
    let steps: Vec<u64> = (0..32).map(|i| i * 4).collect();
    let times: Vec<f64> = (0..32).map(|i| i as f64 * 0.01).collect();
    let s1: Vec<f64> = (0..32)
        .map(|i| -1.0 + 0.05 * ((i as f64 * 0.7).sin()))
        .collect();
    let s2: Vec<f64> = (0..32)
        .map(|i| -1.0 + 0.05 * ((i as f64 * 0.7 + 1.1).sin()))
        .collect();

    let cond = ConditionDiagnosticInput {
        condition_index: 0,
        params: BTreeMap::from([("simulation.targetVelocity".to_string(), 1.5)]),
        series: vec![
            DiagnosticSeriesInput {
                seed: 17,
                file: "run_c000_s17_thermo.csv".to_string(),
                steps: steps.clone(),
                times: times.clone(),
                values: s1,
                discard: 0.25,
            },
            DiagnosticSeriesInput {
                seed: 42,
                file: "run_c000_s42_thermo.csv".to_string(),
                steps,
                times,
                values: s2,
                discard: 0.25,
            },
        ],
        observables: BTreeMap::new(),
    };

    let doc = build_native_diagnostics(StudyKind::Sweep, "potential_energy", &[cond]);
    assert_eq!(doc.schema, DIAGNOSTICS_SCHEMA_V2);
    assert_eq!(doc.study_kind, StudyKind::Sweep);
    assert_eq!(doc.column, "potential_energy");
    assert!(!doc.detect);
    assert_eq!(doc.engine, DIAGNOSTICS_ENGINE_NATIVE);
    assert_eq!(doc.pymbar_version, None);
    assert_eq!(doc.conditions.len(), 1);

    let c0 = &doc.conditions[0];
    assert_eq!(c0.runs.len(), 2);
    for run in &c0.runs {
        assert_eq!(run.n, 32);
        assert_eq!(run.t0_index, 8);
        assert_eq!(run.t0_step, Some(32));
        assert_eq!(run.retained, 24);
        assert!(run.mean.is_some());
        assert!(run.g.is_some_and(|g| g >= 1.0));
        assert!(run.n_eff.is_some_and(|ne| ne > 0.0));
        assert!(run.sem.is_some_and(|s| s > 0.0));
        assert!(run.naive_sem.is_some_and(|s| s > 0.0));
    }

    let rep = c0.replicas.as_ref().expect("multi-seed replicas");
    assert_eq!(rep.count, 2);
    assert_eq!(rep.common_start_step, Some(32));
    assert_eq!(rep.common_n, 24);
    assert!(rep.rhat_bulk.is_some());
    assert!(rep.rhat_folded.is_some());
    assert!(rep.rhat.is_some());

    let m0 = c0.runs[0].mean.unwrap();
    let m1 = c0.runs[1].mean.unwrap();
    let s0 = c0.runs[0].sem.unwrap();
    let s1 = c0.runs[1].sem.unwrap();
    let expected_mean = (m0 + m1) / 2.0;
    let expected_ens_sem = (m0 - m1).abs() / 2.0;
    let expected_within_sem = s0.hypot(s1) / 2.0;
    assert!((c0.ensemble_mean.unwrap() - expected_mean).abs() < 1e-12);
    assert!((c0.ensemble_sem.unwrap() - expected_ens_sem).abs() < 1e-12);
    assert!((c0.within_chain_sem.unwrap() - expected_within_sem).abs() < 1e-12);

    let tmp = tempfile::tempdir().unwrap();
    write_diagnostics_json(tmp.path(), &doc).unwrap();
    let raw_json: Value =
        serde_json::from_slice(&fs::read(tmp.path().join(DIAGNOSTICS_FILENAME)).unwrap()).unwrap();
    assert!(raw_json["conditions"][0]["ensemble_mean"].is_number());
    assert!(raw_json["conditions"][0]["ensemble_sem"].is_number());
    assert!(raw_json["conditions"][0]["within_chain_sem"].is_number());
    let parsed: DiagnosticsDocumentV2 =
        serde_json::from_slice(&fs::read(tmp.path().join(DIAGNOSTICS_FILENAME)).unwrap()).unwrap();
    assert_eq!(parsed.engine, DIAGNOSTICS_ENGINE_NATIVE);
    assert_eq!(parsed.conditions.len(), 1);
    assert!(
        (parsed.conditions[0].ensemble_mean.unwrap() - c0.ensemble_mean.unwrap()).abs() < 1e-12
    );
    assert!((parsed.conditions[0].ensemble_sem.unwrap() - c0.ensemble_sem.unwrap()).abs() < 1e-12);
    assert!(
        (parsed.conditions[0].within_chain_sem.unwrap() - c0.within_chain_sem.unwrap()).abs()
            < 1e-12
    );
}

#[test]
fn native_diagnostics_ensemble_summary_handles_single_seed_trapped_and_missing_sem() {
    let steps: Vec<u64> = (0..40).map(|i| i * 2).collect();
    let times: Vec<f64> = (0..40).map(|i| i as f64 * 0.01).collect();
    let osc_a: Vec<f64> = (0..40)
        .map(|i| -1.0 + 0.02 * ((i as f64 * 0.9).sin()))
        .collect();
    let osc_b: Vec<f64> = (0..40)
        .map(|i| 1.0 + 0.02 * ((i as f64 * 0.9).sin()))
        .collect();
    let constant_vals = vec![1.0; 40];

    let single_seed = ConditionDiagnosticInput {
        condition_index: 0,
        params: BTreeMap::new(),
        series: vec![DiagnosticSeriesInput {
            seed: 1,
            file: "s1.csv".to_string(),
            steps: steps.clone(),
            times: times.clone(),
            values: osc_a.clone(),
            discard: 0.0,
        }],
        observables: BTreeMap::new(),
    };
    let trapped_pair = ConditionDiagnosticInput {
        condition_index: 1,
        params: BTreeMap::new(),
        series: vec![
            DiagnosticSeriesInput {
                seed: 1,
                file: "s1.csv".to_string(),
                steps: steps.clone(),
                times: times.clone(),
                values: osc_a.clone(),
                discard: 0.0,
            },
            DiagnosticSeriesInput {
                seed: 2,
                file: "s2.csv".to_string(),
                steps: steps.clone(),
                times: times.clone(),
                values: osc_b,
                discard: 0.0,
            },
        ],
        observables: BTreeMap::new(),
    };
    let missing_sem_pair = ConditionDiagnosticInput {
        condition_index: 2,
        params: BTreeMap::new(),
        series: vec![
            DiagnosticSeriesInput {
                seed: 1,
                file: "s1.csv".to_string(),
                steps: steps.clone(),
                times: times.clone(),
                values: osc_a,
                discard: 0.0,
            },
            DiagnosticSeriesInput {
                seed: 2,
                file: "s2.csv".to_string(),
                steps,
                times,
                values: constant_vals,
                discard: 0.0,
            },
        ],
        observables: BTreeMap::new(),
    };

    let doc = build_native_diagnostics(
        StudyKind::Sweep,
        "potential_energy",
        &[single_seed, trapped_pair, missing_sem_pair],
    );

    // Single seed: ensemble_mean == run.mean, ensemble_sem == None, within_chain_sem == run.sem
    let c0 = &doc.conditions[0];
    assert_eq!(c0.ensemble_mean, c0.runs[0].mean);
    assert_eq!(c0.ensemble_sem, None);
    assert!((c0.within_chain_sem.unwrap() - c0.runs[0].sem.unwrap()).abs() < 1e-12);

    // Trapped pair: means separated by 2.0 -> ensemble_sem == 1.0 >> within_chain_sem
    let c1 = &doc.conditions[1];
    let expected_c1_mean = (c1.runs[0].mean.unwrap() + c1.runs[1].mean.unwrap()) / 2.0;
    let expected_c1_within = c1.runs[0].sem.unwrap().hypot(c1.runs[1].sem.unwrap()) / 2.0;
    assert!((c1.ensemble_mean.unwrap() - expected_c1_mean).abs() < 1e-12);
    assert!((c1.ensemble_sem.unwrap() - 1.0).abs() < 1e-12);
    assert!((c1.within_chain_sem.unwrap() - expected_c1_within).abs() < 1e-12);
    assert!(c1.ensemble_sem.unwrap() > 10.0 * c1.within_chain_sem.unwrap());

    // Missing sem (one constant run): ensemble_mean and ensemble_sem still defined, within_chain_sem is None
    let c2 = &doc.conditions[2];
    assert!(c2.runs[0].sem.is_some());
    assert!(c2.runs[1].sem.is_none());
    let expected_c2_mean = (c2.runs[0].mean.unwrap() + 1.0) / 2.0;
    let expected_c2_sem = (1.0 - c2.runs[0].mean.unwrap()).abs() / 2.0;
    assert!((c2.ensemble_mean.unwrap() - expected_c2_mean).abs() < 1e-12);
    assert!((c2.ensemble_sem.unwrap() - expected_c2_sem).abs() < 1e-12);
    assert_eq!(c2.within_chain_sem, None);
}

#[test]
fn native_diagnostics_emits_short_tail_and_constant_warnings_without_failing() {
    let short_cond = ConditionDiagnosticInput {
        condition_index: 0,
        params: BTreeMap::new(),
        series: vec![
            DiagnosticSeriesInput {
                seed: 17,
                file: "samples.csv".to_string(),
                steps: vec![10, 20, 30, 40],
                times: vec![0.1, 0.2, 0.3, 0.4],
                values: vec![-1.0, -1.1, -0.9, -1.05],
                discard: 0.0,
            },
            DiagnosticSeriesInput {
                seed: 42,
                file: "samples.csv".to_string(),
                steps: vec![10, 20, 30, 40],
                times: vec![0.1, 0.2, 0.3, 0.4],
                values: vec![-2.0, -2.0, -2.0, -2.0],
                discard: 0.0,
            },
        ],
        observables: BTreeMap::new(),
    };
    let single_const = ConditionDiagnosticInput {
        condition_index: 1,
        params: BTreeMap::new(),
        series: vec![DiagnosticSeriesInput {
            seed: 17,
            file: "samples.csv".to_string(),
            steps: (0..10).map(|i| i * 10).collect(),
            times: (0..10).map(|i| i as f64 * 0.1).collect(),
            values: vec![5.0; 10],
            discard: 0.0,
        }],
        observables: BTreeMap::new(),
    };

    let doc = build_native_diagnostics(
        StudyKind::Lab,
        "potential_per_site",
        &[short_cond, single_const],
    );
    let c0 = &doc.conditions[0];
    assert!(c0.runs[0].warnings.contains(&"short_tail".to_string()));
    assert!(c0.runs[0].g.is_none());
    assert!(c0.runs[1].warnings.contains(&"short_tail".to_string()));
    assert!(c0.runs[1].warnings.contains(&"constant".to_string()));
    let rep = c0.replicas.as_ref().unwrap();
    assert!(rep.warnings.contains(&"short_tail".to_string()));
    assert!(rep.rhat.is_none());

    let c1 = &doc.conditions[1];
    assert!(c1.replicas.is_none());
    assert!(c1.runs[0].warnings.contains(&"constant".to_string()));
    assert_eq!(c1.runs[0].mean, Some(5.0));
    assert!(c1.runs[0].g.is_none());
}

#[test]
fn seal_bundle_allows_one_level_run_c_subdirs_and_rejects_unsafe_entries() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("manifest.json"),
        b"{\"schema\":\"hive-study/2\"}\n",
    )
    .unwrap();
    let run_dir = dir.join("run_c000_s42");
    fs::create_dir(&run_dir).unwrap();
    fs::write(run_dir.join("summary.json"), b"{}\n").unwrap();

    seal_bundle(dir, "Sweep", "Bundle with run_c subdir.").unwrap();
    let sums = fs::read_to_string(dir.join("SHA256SUMS.txt")).unwrap();
    assert!(sums.contains("  run_c000_s42/summary.json"));

    // Reject nested subdirectory inside run_c*
    fs::create_dir(run_dir.join("nested")).unwrap();
    assert!(seal_bundle(dir, "Sweep", "Nested dir must fail.").is_err());
    fs::remove_dir(run_dir.join("nested")).unwrap();

    // Reject unexpected subdirectory at root
    fs::create_dir(dir.join("other_dir")).unwrap();
    assert!(seal_bundle(dir, "Sweep", "Unexpected dir must fail.").is_err());
    fs::remove_dir(dir.join("other_dir")).unwrap();

    // Reject hard link on Unix
    #[cfg(unix)]
    {
        let external = tempfile::NamedTempFile::new().unwrap();
        fs::hard_link(external.path(), dir.join("linked.txt")).unwrap();
        assert!(seal_bundle(dir, "Sweep", "Hard link must fail.").is_err());
        fs::remove_file(dir.join("linked.txt")).unwrap();

        std::os::unix::fs::symlink(external.path(), dir.join("sym.txt")).unwrap();
        assert!(seal_bundle(dir, "Sweep", "Symlink must fail.").is_err());
        fs::remove_file(dir.join("sym.txt")).unwrap();
    }
}

#[test]
fn native_diagnostics_emits_per_condition_observables_and_optional_warnings() {
    let steps: Vec<u64> = (0..24).map(|i| i * 2).collect();
    let times: Vec<f64> = (0..24).map(|i| i as f64 * 0.01).collect();
    let make_series = |seed: u64, offset: f64| DiagnosticSeriesInput {
        seed,
        file: format!("run_c000_s{seed}_thermo.csv"),
        steps: steps.clone(),
        times: times.clone(),
        values: (0..24)
            .map(|i| offset + 0.05 * ((i as f64 * 0.6 + seed as f64 * 0.1).sin()))
            .collect(),
        discard: 0.25,
    };
    let make_cond = |idx: usize, base: f64| {
        let pe = vec![make_series(17, base), make_series(42, base + 0.01)];
        let temp = vec![
            make_series(17, 1.0 + base * 0.1),
            make_series(42, 1.01 + base * 0.1),
        ];
        let mut observables = BTreeMap::new();
        observables.insert("potential_energy".to_string(), pe.clone());
        observables.insert("temperature".to_string(), temp);
        ConditionDiagnosticInput {
            condition_index: idx,
            params: BTreeMap::from([("simulation.targetVelocity".to_string(), 1.0 + idx as f64)]),
            series: pe,
            observables,
        }
    };

    let doc = build_native_diagnostics_with_warnings(
        StudyKind::Sweep,
        "potential_energy",
        &[make_cond(0, -1.0), make_cond(1, -2.0)],
        vec!["skipped_incomplete_metric".to_string()],
    );
    assert_eq!(doc.conditions.len(), 2);
    for cond in &doc.conditions {
        let obs = cond
            .observables
            .as_ref()
            .expect("per-condition observables");
        assert!(obs.contains_key("potential_energy"));
        assert!(obs.contains_key("temperature"));
        assert_eq!(obs["temperature"].runs.len(), 2);
        assert!(obs["temperature"].replicas.is_some());
    }
    let val = serde_json::to_value(&doc).unwrap();
    assert_eq!(val["warnings"], json!(["skipped_incomplete_metric"]));
    assert!(val["conditions"][1]["observables"]["temperature"]["runs"][0]["mean"].is_f64());

    let no_warn =
        build_native_diagnostics(StudyKind::Sweep, "potential_energy", &[make_cond(0, -1.0)]);
    let no_warn_val = serde_json::to_value(&no_warn).unwrap();
    assert!(no_warn_val.get("warnings").is_none());
}
