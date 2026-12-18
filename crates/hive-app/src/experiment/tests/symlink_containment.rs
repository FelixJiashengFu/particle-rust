#[cfg(unix)]
mod unix_tests {
    use super::super::super::*;

    fn summary_json(temp: f64) -> String {
        serde_json::to_string(&json!({
            "thermodynamics": {
                "temperature": { "mean": temp }
            }
        }))
        .unwrap()
    }

    fn base_compare_args(
        baseline: Vec<PathBuf>,
        against: Vec<PathBuf>,
        all_conditions: bool,
        out_json: Option<PathBuf>,
    ) -> CompareArgs {
        CompareArgs {
            baseline,
            against,
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            all_conditions,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json,
            out_csv: None,
            out_md: None,
            strict: false,
        }
    }

    #[test]
    fn compare_directory_scan_rejects_symlinked_and_dangling_json() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let external_canary = root.join("external_canary.json");
        fs::write(&external_canary, summary_json(42.123)).unwrap();

        let valid_against = root.join("valid_against");
        fs::create_dir_all(&valid_against).unwrap();
        fs::write(valid_against.join("run_0.json"), summary_json(1.0)).unwrap();

        // 1. Directory without sweep_summary.json containing a symlinked *.json file.
        let untrusted_scan = root.join("untrusted_scan");
        fs::create_dir_all(&untrusted_scan).unwrap();
        std::os::unix::fs::symlink(&external_canary, untrusted_scan.join("linked_run.json"))
            .unwrap();

        let out_a = root.join("out_a.json");
        let err = cmd_compare(base_compare_args(
            vec![untrusted_scan.clone()],
            vec![valid_against.clone()],
            false,
            Some(out_a.clone()),
        ))
        .expect_err("symlinked *.json in directory scan must be rejected");
        assert!(
            err.to_string().contains("symlink"),
            "unexpected directory scan symlink error: {err:#}"
        );
        assert!(
            !out_a.exists(),
            "compare must not write output JSON when symlinked scan entry is rejected"
        );

        // 2. Directory scan with both a valid regular file and a symlinked *.json must still reject.
        fs::write(untrusted_scan.join("legit_run.json"), summary_json(1.5)).unwrap();
        let mixed_err = resolve_summary_json_files(
            std::slice::from_ref(&untrusted_scan),
            "baseline",
            None,
            false,
        )
        .expect_err("mixed directory with symlinked *.json must be rejected");
        assert!(
            mixed_err.to_string().contains("symlink"),
            "unexpected mixed directory scan error: {mixed_err:#}"
        );

        // 3. Dangling *.json symlink in a scanned directory fails cleanly without panicking.
        let dangling_scan = root.join("dangling_scan");
        fs::create_dir_all(&dangling_scan).unwrap();
        std::os::unix::fs::symlink(
            root.join("does_not_exist.json"),
            dangling_scan.join("broken.json"),
        )
        .unwrap();
        let dangling_err = resolve_summary_json_files(
            std::slice::from_ref(&dangling_scan),
            "baseline",
            None,
            false,
        )
        .expect_err("dangling *.json symlink must be rejected");
        assert!(
            dangling_err.to_string().contains("symlink"),
            "unexpected dangling symlink error: {dangling_err:#}"
        );
    }

    #[test]
    fn compare_and_all_conditions_reject_symlinked_and_dangling_sweep_manifest() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let valid_against = root.join("valid_against");
        fs::create_dir_all(&valid_against).unwrap();
        fs::write(valid_against.join("run_0.json"), summary_json(1.0)).unwrap();

        let untrusted_sweep = root.join("untrusted_sweep");
        fs::create_dir_all(&untrusted_sweep).unwrap();
        fs::write(untrusted_sweep.join("run_c0.json"), summary_json(2.0)).unwrap();
        fs::write(untrusted_sweep.join("run_c1.json"), summary_json(3.0)).unwrap();

        let external_manifest = root.join("external_manifest.json");
        fs::write(
            &external_manifest,
            serde_json::to_vec(&json!({
                "conditions": [
                    {
                        "condition_index": 0,
                        "params": { "canary_param": 99.0 },
                        "run_files": ["run_c0.json"]
                    },
                    {
                        "condition_index": 1,
                        "params": { "canary_param": 100.0 },
                        "run_files": ["run_c1.json"]
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();

        let manifest_link = untrusted_sweep.join(SWEEP_SUMMARY_FILENAME);
        std::os::unix::fs::symlink(&external_manifest, &manifest_link).unwrap();

        // 1. Standard `compare` rejects symlinked sweep_summary.json.
        let compare_err = cmd_compare(base_compare_args(
            vec![untrusted_sweep.clone()],
            vec![valid_against.clone()],
            false,
            None,
        ))
        .expect_err("compare must reject symlinked sweep_summary.json");
        assert!(
            compare_err.to_string().contains("symlink"),
            "unexpected compare manifest symlink error: {compare_err:#}"
        );

        // 2. `compare --all-conditions` rejects symlinked sweep_summary.json and writes no output.
        let out_b = root.join("out_b.json");
        let all_cond_err = cmd_compare(base_compare_args(
            vec![untrusted_sweep.clone()],
            vec![],
            true,
            Some(out_b.clone()),
        ))
        .expect_err("compare --all-conditions must reject symlinked sweep_summary.json");
        assert!(
            all_cond_err.to_string().contains("symlink"),
            "unexpected --all-conditions manifest symlink error: {all_cond_err:#}"
        );
        assert!(
            !out_b.exists(),
            "compare --all-conditions must not write output JSON when manifest is a symlink"
        );

        // 3. Dangling sweep_summary.json symlink is rejected rather than misclassified as absent.
        fs::remove_file(&manifest_link).unwrap();
        std::os::unix::fs::symlink(root.join("missing_manifest.json"), &manifest_link).unwrap();

        let dangling_compare_err = resolve_summary_json_files(
            std::slice::from_ref(&untrusted_sweep),
            "baseline",
            None,
            false,
        )
        .expect_err("dangling sweep_summary.json symlink must be rejected");
        assert!(
            dangling_compare_err.to_string().contains("symlink"),
            "unexpected dangling manifest error: {dangling_compare_err:#}"
        );

        let dangling_all_err =
            cmd_compare(base_compare_args(vec![untrusted_sweep], vec![], true, None))
                .expect_err("dangling sweep_summary.json symlink must fail --all-conditions");
        assert!(
            dangling_all_err.to_string().contains("symlink"),
            "unexpected dangling --all-conditions manifest error: {dangling_all_err:#}"
        );
    }

    #[test]
    fn no_follow_reader_rejects_symlink_while_direct_file_arg_symlink_still_works() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let target = root.join("target.json");
        fs::write(&target, summary_json(2.5)).unwrap();
        let link = root.join("link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let no_follow_err = read_json_file_bounded_no_follow(&link, "baseline")
            .expect_err("read_json_file_bounded_no_follow must reject symlinks");
        assert!(
            no_follow_err.to_string().contains("symlink"),
            "unexpected no_follow error: {no_follow_err:#}"
        );

        // Direct file CLI argument symlink remains supported.
        let against = root.join("against.json");
        fs::write(&against, summary_json(1.5)).unwrap();
        cmd_compare(base_compare_args(vec![link], vec![against], false, None))
            .expect("explicit direct file-argument symlink should still work");
    }
}
