use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use hive_analytics::pipeline::{DriftSignificance, ExportCaveats};
use hive_analytics::sweep::MAX_JSON_BYTES;
use hive_analytics::{benjamini_hochberg_fdr, holm_bonferroni, sign_test};
use serde_json::{json, Value};
use tempfile::TempDir;

use super::compare::compare;
use super::{run, Args, PAdjustMethod};

fn write_valid_sweep(dir: &Path) {
    let seeds = [1u64, 2u64];
    let mut conditions = Vec::new();
    let mut runs = Vec::new();
    for (idx, vals) in [(0usize, [10.0, 20.0]), (1usize, [11.0, 23.0])] {
        conditions.push(json!({
            "condition_index": idx,
            "params": { "b": idx }
        }));
        for (seed, val) in seeds.into_iter().zip(vals) {
            let filename = format!("run_c{idx:03}_s{seed}.json");
            runs.push(json!({
                "condition_index": idx,
                "seed": seed,
                "file": filename
            }));
            let run_data = json!({
                "step": 10,
                "provenance": {
                    "seed": seed,
                    "overrides": {
                        "params": { "a": 1, "b": idx }
                    }
                },
                "thermodynamics": {
                    "temperature": val
                }
            });
            fs::write(dir.join(&filename), serde_json::to_vec(&run_data).unwrap()).unwrap();
        }
    }
    let manifest = json!({
        "steps": 10,
        "seeds": seeds,
        "fixed_overrides": { "a": 1 },
        "conditions": conditions,
        "runs": runs
    });
    fs::write(
        dir.join("sweep_summary.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
}

fn make_args(folder: &Path) -> Args {
    Args {
        folder: folder.to_path_buf(),
        baseline: 0,
        candidate: vec![1],
        all_conditions: false,
        metric: vec!["thermodynamics.temperature".to_string()],
        out: None,
        fail_on_caveats: false,
        p_adjust: PAdjustMethod::Holm,
    }
}

fn write_fixture_sweep(
    dir: &std::path::Path,
    caveat_overrides: &BTreeMap<(usize, u64), Value>,
    analytics_overrides: &BTreeMap<(usize, u64), Value>,
) {
    let seeds = [17u64, 42, 73];
    let conditions = [
        (0usize, json!({"b": 0}), [10.0, 20.0, 30.0], [1.0, 2.0, 3.0]),
        (1usize, json!({"b": 1}), [11.0, 22.0, 33.0], [1.5, 2.5, 3.5]),
        (2usize, json!({"b": 2}), [15.0, 25.0, 35.0], [1.0, 2.0, 3.0]),
    ];
    let mut cond_entries = Vec::new();
    let mut run_entries = Vec::new();
    let default_caveats = json!({
        "canonical_fluctuations": true,
        "non_canonical_reason": null,
        "drift_significant": {
            "temperature": false,
            "kinetic": false,
            "potential": false,
            "total": false,
            "pressure": false
        },
        "omitted_reason": null,
        "omitted_observables": []
    });
    let default_analytics = json!({
        "stats_discard": 0.2,
        "msd_fit_skip": 0.1
    });
    for (idx, params, m1, m2) in conditions {
        cond_entries.push(json!({
            "condition_index": idx,
            "params": params,
        }));
        for ((seed, v1), v2) in seeds.into_iter().zip(m1).zip(m2) {
            let file = format!("run_c{idx:03}_s{seed}.json");
            run_entries.push(json!({
                "condition_index": idx,
                "seed": seed,
                "file": file,
            }));
            let mut merged_params = serde_json::Map::new();
            merged_params.insert("a".into(), json!(1));
            for (k, v) in params.as_object().unwrap() {
                merged_params.insert(k.clone(), v.clone());
            }
            let caveats = caveat_overrides
                .get(&(idx, seed))
                .cloned()
                .unwrap_or_else(|| default_caveats.clone());
            let analytics = analytics_overrides
                .get(&(idx, seed))
                .cloned()
                .unwrap_or_else(|| default_analytics.clone());
            let run_json = json!({
                "step": 30,
                "provenance": {
                    "seed": seed,
                    "overrides": { "params": merged_params },
                    "analytics_params": analytics
                },
                "caveats": caveats,
                "metrics": {
                    "m1": v1,
                    "m2": v2
                }
            });
            fs::write(dir.join(&file), serde_json::to_string(&run_json).unwrap()).unwrap();
        }
    }
    let manifest = json!({
        "steps": 30,
        "seeds": seeds,
        "fixed_overrides": { "a": 1 },
        "conditions": cond_entries,
        "runs": run_entries,
    });
    fs::write(
        dir.join("sweep_summary.json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn two_sided_binomial_tails() {
    assert_eq!(sign_test(0, 0), None);
    assert!((sign_test(4, 1).unwrap() - 0.375).abs() < 1e-15);
    assert_eq!(sign_test(0, 3), Some(0.25));
    assert_eq!(sign_test(5000, 5000), Some(1.0));
    assert_eq!(sign_test(0, 1100), Some(0.0));
    assert!((sign_test(600, 400).unwrap() - 2.728464156065976e-10).abs() < 1e-22);
}

#[test]
fn valid_sweep_directory_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    write_valid_sweep(dir.path());
    let (report, _) = compare(&make_args(dir.path())).expect("valid sweep should succeed");
    assert_eq!(report["summary"]["n"], 2);
    assert_eq!(report["summary"]["mean_delta"], 2.0);
}

#[test]
fn rejects_non_regular_manifest_directory() {
    let dir = tempfile::tempdir().unwrap();
    write_valid_sweep(dir.path());
    let manifest_path = dir.path().join("sweep_summary.json");
    fs::remove_file(&manifest_path).unwrap();
    fs::create_dir(&manifest_path).unwrap();
    let err = compare(&make_args(dir.path())).expect_err("directory manifest must fail");
    assert!(format!("{err:#}").contains("regular file"));
}

#[test]
fn rejects_oversized_manifest_and_run_json() {
    let dir = tempfile::tempdir().unwrap();
    write_valid_sweep(dir.path());

    let pad = "A".repeat(MAX_JSON_BYTES + 1);
    let oversized_run = json!({
        "step": 10,
        "provenance": {
            "seed": 1,
            "overrides": { "params": { "a": 1, "b": 0 } }
        },
        "thermodynamics": { "temperature": 10.0 },
        "padding": pad
    });
    fs::write(
        dir.path().join("run_c000_s1.json"),
        serde_json::to_vec(&oversized_run).unwrap(),
    )
    .unwrap();
    let run_err = compare(&make_args(dir.path())).expect_err("oversized run must fail");
    assert!(format!("{run_err:#}").contains("exceeds maximum allowed size"));

    let dir2 = tempfile::tempdir().unwrap();
    write_valid_sweep(dir2.path());
    let mut oversized_manifest = fs::read(dir2.path().join("sweep_summary.json")).unwrap();
    oversized_manifest.resize(MAX_JSON_BYTES + 1, b' ');
    fs::write(dir2.path().join("sweep_summary.json"), oversized_manifest).unwrap();
    let manifest_err = compare(&make_args(dir2.path())).expect_err("oversized manifest must fail");
    assert!(format!("{manifest_err:#}").contains("exceeds maximum allowed size"));
}

#[cfg(unix)]
#[test]
fn rejects_symlinked_manifest_and_run_files() {
    use std::os::unix::fs::symlink;

    let ext = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_valid_sweep(dir.path());

    // Symlinked sweep_summary.json must be rejected.
    let ext_manifest = ext.path().join("ext_summary.json");
    fs::rename(dir.path().join("sweep_summary.json"), &ext_manifest).unwrap();
    symlink(&ext_manifest, dir.path().join("sweep_summary.json")).unwrap();
    assert!(compare(&make_args(dir.path())).is_err());

    // Restore regular manifest and symlink a run file instead.
    fs::remove_file(dir.path().join("sweep_summary.json")).unwrap();
    fs::rename(&ext_manifest, dir.path().join("sweep_summary.json")).unwrap();
    let ext_run = ext.path().join("ext_run.json");
    fs::rename(dir.path().join("run_c000_s1.json"), &ext_run).unwrap();
    symlink(&ext_run, dir.path().join("run_c000_s1.json")).unwrap();
    assert!(compare(&make_args(dir.path())).is_err());
}

#[test]
fn holm_and_bh_adjustments() {
    let ps = [Some(0.01), Some(0.04), None, Some(0.03), Some(0.20)];
    let holm = holm_bonferroni(&ps);
    assert!((holm[0].unwrap() - 0.04).abs() < 1e-12);
    assert!((holm[3].unwrap() - 0.09).abs() < 1e-12);
    assert!((holm[1].unwrap() - 0.09).abs() < 1e-12);
    assert_eq!(holm[2], None);
    assert!((holm[4].unwrap() - 0.20).abs() < 1e-12);

    let bh = benjamini_hochberg_fdr(&ps);
    assert!((bh[0].unwrap() - 0.04).abs() < 1e-12);
    assert!((bh[3].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
    assert!((bh[1].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
    assert_eq!(bh[2], None);
    assert!((bh[4].unwrap() - 0.20).abs() < 1e-12);

    // Non-finite and out-of-range p-values must return None without inflating family size m.
    let with_invalid = [
        Some(0.01),
        Some(f64::NAN),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
        Some(-0.05),
        Some(1.05),
        Some(0.04),
        None,
        Some(0.03),
        Some(0.20),
    ];
    let bh_guarded = benjamini_hochberg_fdr(&with_invalid);
    assert!((bh_guarded[0].unwrap() - 0.04).abs() < 1e-12);
    assert_eq!(bh_guarded[1], None);
    assert_eq!(bh_guarded[2], None);
    assert_eq!(bh_guarded[3], None);
    assert_eq!(bh_guarded[4], None);
    assert_eq!(bh_guarded[5], None);
    assert!((bh_guarded[6].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
    assert_eq!(bh_guarded[7], None);
    assert!((bh_guarded[8].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
    assert!((bh_guarded[9].unwrap() - 0.20).abs() < 1e-12);
}

#[test]
fn caveats_aggregation_and_fail_on_caveats() {
    let dir = TempDir::new().unwrap();
    let mut caveat_overrides = BTreeMap::new();
    caveat_overrides.insert(
        (1, 42),
        serde_json::to_value(ExportCaveats {
            canonical_fluctuations: false,
            non_canonical_reason: Some("Berendsen thermostat".into()),
            drift_significant: Some(DriftSignificance {
                temperature: true,
                kinetic: false,
                potential: true,
                total: false,
                pressure: false,
            }),
            omitted_reason: Some("short window".into()),
            omitted_observables: vec!["heat_capacity".into()],
        })
        .unwrap(),
    );
    let mut analytics_overrides = BTreeMap::new();
    analytics_overrides.insert(
        (0, 73),
        json!({ "stats_discard": 0.5, "msd_fit_skip": 0.1 }),
    );
    write_fixture_sweep(dir.path(), &caveat_overrides, &analytics_overrides);

    let out_file = dir.path().join("report.json");
    let args = Args {
        folder: dir.path().to_path_buf(),
        baseline: 0,
        candidate: vec![1],
        all_conditions: false,
        metric: vec!["metrics.m1".into()],
        out: Some(out_file.clone()),
        fail_on_caveats: true,
        p_adjust: PAdjustMethod::Holm,
    };
    let err = run(args).unwrap_err();
    assert!(err.to_string().contains("caveats detected"));

    // Report was still written before exiting non-zero.
    let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
    let caveats = &report["caveats"];
    assert_eq!(caveats["has_caveats"], json!(true));
    assert_eq!(caveats["total_runs"], json!(6));
    assert_eq!(caveats["canonical_fluctuations"], json!(false));
    assert_eq!(caveats["non_canonical_runs"], json!(1));
    assert_eq!(caveats["non_canonical_seeds"], json!([42]));
    assert_eq!(
        caveats["non_canonical_reasons"],
        json!(["Berendsen thermostat"])
    );
    assert_eq!(caveats["any_drift_significant"], json!(true));
    assert_eq!(caveats["runs_with_drift"], json!(1));
    assert_eq!(caveats["drift_significant_series_count"], json!(2));
    assert_eq!(caveats["drift_significant_counts"]["temperature"], json!(1));
    assert_eq!(caveats["drift_significant_counts"]["potential"], json!(1));
    assert_eq!(caveats["drift_significant_seeds"], json!([42]));
    assert_eq!(
        caveats["drift_significant_by_observable"]["temperature"],
        json!([42])
    );
    assert_eq!(
        caveats["drift_significant_by_observable"]["potential"],
        json!([42])
    );
    assert_eq!(caveats["omitted_observables_count"], json!(1));
    assert_eq!(caveats["omitted_observables_seeds"], json!([42]));
    assert_eq!(caveats["omitted_observables"], json!(["heat_capacity"]));
    assert_eq!(caveats["missing_caveats_runs"], json!(0));
    assert_eq!(caveats["missing_caveats_seeds"], json!([]));
    assert_eq!(caveats["analytics_params_mismatch"], json!(true));
    assert_eq!(caveats["analytics_params_mismatch_seeds"], json!([73]));
    assert_eq!(caveats["flagged_runs"].as_array().unwrap().len(), 2);
}

#[test]
fn missing_caveats_flagged_and_caught_by_fail_on_caveats() {
    let dir = TempDir::new().unwrap();
    let mut caveat_overrides = BTreeMap::new();
    caveat_overrides.insert((1, 42), Value::Null);
    write_fixture_sweep(dir.path(), &caveat_overrides, &BTreeMap::new());

    let out_file = dir.path().join("missing_caveats_report.json");
    let args = Args {
        folder: dir.path().to_path_buf(),
        baseline: 0,
        candidate: vec![1],
        all_conditions: false,
        metric: vec!["metrics.m1".into()],
        out: Some(out_file.clone()),
        fail_on_caveats: true,
        p_adjust: PAdjustMethod::Holm,
    };
    let err = run(args).unwrap_err();
    assert!(err.to_string().contains("caveats detected"));

    let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
    let caveats = &report["caveats"];
    assert_eq!(caveats["has_caveats"], json!(true));
    assert_eq!(caveats["canonical_fluctuations"], json!(false));
    assert_eq!(caveats["missing_caveats_runs"], json!(1));
    assert_eq!(caveats["missing_caveats_seeds"], json!([42]));
    let flagged = caveats["flagged_runs"].as_array().unwrap();
    assert_eq!(flagged.len(), 1);
    assert_eq!(flagged[0]["condition_index"], json!(1));
    assert_eq!(flagged[0]["seed"], json!(42));
    assert_eq!(flagged[0]["reasons"], json!(["missing_caveats"]));
}

#[test]
fn clean_sweep_passes_fail_on_caveats_and_supports_batch_all_conditions() {
    let dir = TempDir::new().unwrap();
    write_fixture_sweep(dir.path(), &BTreeMap::new(), &BTreeMap::new());
    let out_file = dir.path().join("batch.json");
    let args = Args {
        folder: dir.path().to_path_buf(),
        baseline: 0,
        candidate: vec![],
        all_conditions: true,
        metric: vec!["metrics.m1".into(), "metrics.m2".into()],
        out: Some(out_file.clone()),
        fail_on_caveats: true,
        p_adjust: PAdjustMethod::Bh,
    };
    run(args).unwrap();

    let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
    assert_eq!(report["comparison_count"], json!(4));
    assert_eq!(report["p_adjust_method"], json!("bh"));
    assert_eq!(report["caveats"]["has_caveats"], json!(false));
    let comps = report["comparisons"].as_array().unwrap();
    assert_eq!(comps.len(), 4);
    // Condition 2 metric m2 has all ties (0 deltas), so sign_test_p and adjusted are null.
    let tie_comp = comps
        .iter()
        .find(|c| c["candidate_condition"] == 2 && c["metric"] == "metrics.m2")
        .unwrap();
    assert!(tie_comp["summary"]["sign_test_p"].is_null());
    assert!(tie_comp["summary"]["sign_test_p_adjusted"].is_null());
    // The other 3 comparisons each have 3 positive deltas (raw p = 0.25), BH adjusted = 0.25.
    let non_tie = comps
        .iter()
        .find(|c| c["candidate_condition"] == 1 && c["metric"] == "metrics.m1")
        .unwrap();
    assert!((non_tie["summary"]["sign_test_p"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    assert!((non_tie["summary"]["sign_test_p_adjusted"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    assert!((non_tie["summary"]["sign_test_p_holm"].as_f64().unwrap() - 0.75).abs() < 1e-12);
}
