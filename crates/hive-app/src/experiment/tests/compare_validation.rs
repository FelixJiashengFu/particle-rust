use super::super::compare::*;
use super::super::*;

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
