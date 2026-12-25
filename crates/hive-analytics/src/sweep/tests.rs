use std::path::PathBuf;

use serde_json::json;

use super::*;

struct TempSweepDir {
    _dir: tempfile::TempDir,
    path: PathBuf,
    manifest: Value,
}

impl TempSweepDir {
    fn new(tag: &str) -> Self {
        let _dir = tempfile::Builder::new()
            .prefix(&format!("hive_paired_sweep_{tag}_"))
            .tempdir()
            .unwrap();
        let path = _dir.path().to_path_buf();
        let seeds = [17u64, 42, 73];
        let mut conditions = Vec::new();
        let mut runs = Vec::new();
        for (index, values) in [[100.0, 5.0, 60.0], [101.0, 7.0, 63.0]]
            .into_iter()
            .enumerate()
        {
            conditions.push(json!({
                "condition_index": index,
                "params": { "b": index },
            }));
            let mut entries = Vec::new();
            for (seed, value) in seeds.into_iter().zip(values) {
                let filename = sweep_run_filename(index, seed);
                entries.push(json!({
                    "condition_index": index,
                    "seed": seed,
                    "file": filename,
                }));
                let data = json!({
                    "step": 30,
                    "provenance": {
                        "seed": seed,
                        "overrides": { "params": { "a": 1, "b": index } },
                    },
                    "materials": { "pair_count": value },
                });
                std::fs::write(path.join(&filename), serde_json::to_vec(&data).unwrap()).unwrap();
            }
            if index == 1 {
                entries.reverse();
            }
            runs.extend(entries);
        }
        let manifest = json!({
            "steps": 30,
            "seeds": seeds,
            "fixed_overrides": { "a": 1 },
            "conditions": conditions,
            "runs": runs,
        });
        Self {
            _dir,
            path,
            manifest,
        }
    }

    fn compare(&self, metric: &str) -> Result<PairedSweepReport> {
        std::fs::write(
            self.path.join(SWEEP_SUMMARY_FILENAME),
            serde_json::to_vec(&self.manifest).unwrap(),
        )
        .unwrap();
        compare_paired_sweep(&self.path, 0, 1, metric)
    }
}

#[test]
fn two_sided_binomial_tails() {
    assert_eq!(sign_test(0, 0), None);
    assert!((sign_test(4, 1).unwrap() - 0.375).abs() < 1e-15);
    assert_eq!(sign_test(0, 3), Some(0.25));
    assert_eq!(sign_test(2, 2), Some(1.0));
    assert_eq!(sign_test(5000, 5000), Some(1.0));
    assert_eq!(sign_test(0, 1100), Some(0.0));
    assert!((sign_test(600, 400).unwrap() - 2.728464156065976e-10).abs() < 1e-22);
}

#[test]
fn summary_handles_ties_and_underflow() {
    let ties = paired_summary(&[
        PairedObservation {
            seed: 1,
            baseline: 5.0,
            candidate: 5.0,
            delta: 0.0,
        },
        PairedObservation {
            seed: 2,
            baseline: 7.0,
            candidate: 7.0,
            delta: 0.0,
        },
    ])
    .unwrap();
    assert_eq!(ties.sign_test_p, None);
    assert_eq!(ties.ties, 2);
    assert!(!ties.p_underflow);
    assert_eq!(ties.t_df, 1);
    assert_eq!(ties.t_stat, None);
    assert_eq!(ties.t_test_p, None);
    assert_eq!(ties.ci95, Some([0.0, 0.0]));

    let many: Vec<_> = (0..1100)
        .map(|seed| PairedObservation {
            seed,
            baseline: 0.0,
            candidate: 1.0,
            delta: 1.0,
        })
        .collect();
    let underflow = paired_summary(&many).unwrap();
    assert_eq!(underflow.sign_test_p, None);
    assert!(underflow.p_underflow);
    assert_eq!(underflow.t_df, 1099);
    assert_eq!(underflow.t_stat, None);
    assert_eq!(underflow.t_test_p, None);
    assert_eq!(underflow.ci95, Some([1.0, 1.0]));
}

#[test]
fn paired_summary_computes_exact_parametric_inference_and_n2_edge_case() {
    // n = 3, deltas = [1.0, 2.0, 3.0]: mean = 2.0, sd = 1.0, sem = 1/sqrt(3), df = 2
    // t = 2 * sqrt(3), exact two-sided p for df=2 is 1 - |t|/sqrt(t^2 + 2) = 1 - sqrt(12/14).
    let s3 = paired_summary(&[
        PairedObservation {
            seed: 1,
            baseline: 10.0,
            candidate: 11.0,
            delta: 1.0,
        },
        PairedObservation {
            seed: 2,
            baseline: 20.0,
            candidate: 22.0,
            delta: 2.0,
        },
        PairedObservation {
            seed: 3,
            baseline: 30.0,
            candidate: 33.0,
            delta: 3.0,
        },
    ])
    .unwrap();
    assert_eq!(s3.t_df, 2);
    let expected_t3 = 2.0 * 3.0_f64.sqrt();
    assert!((s3.t_stat.unwrap() - expected_t3).abs() < 1e-12);
    let expected_p3 = 1.0 - (12.0_f64 / 14.0).sqrt();
    assert!((s3.t_test_p.unwrap() - expected_p3).abs() < 1e-10);
    let expected_ci3 = crate::stats::paired_t_ci95(2.0, 1.0 / 3.0_f64.sqrt(), 3).unwrap();
    let ci3 = s3.ci95.unwrap();
    assert!((ci3[0] - expected_ci3[0]).abs() < 1e-12);
    assert!((ci3[1] - expected_ci3[1]).abs() < 1e-12);

    // n = 2 edge case: deltas = [1.0, 3.0] -> mean = 2.0, sd = sqrt(2), sem = 1.0, df = 1, t = 2.0.
    // For df = 1 (Cauchy), two-sided p = 1 - (2/pi) * atan(|t|).
    let s2 = paired_summary(&[
        PairedObservation {
            seed: 1,
            baseline: 10.0,
            candidate: 11.0,
            delta: 1.0,
        },
        PairedObservation {
            seed: 2,
            baseline: 20.0,
            candidate: 23.0,
            delta: 3.0,
        },
    ])
    .unwrap();
    assert_eq!(s2.t_df, 1);
    assert!((s2.t_stat.unwrap() - 2.0).abs() < 1e-12);
    let expected_p2 = 1.0 - (2.0 / std::f64::consts::PI) * 2.0_f64.atan();
    assert!((s2.t_test_p.unwrap() - expected_p2).abs() < 1e-10);
    let expected_ci2 = crate::stats::paired_t_ci95(2.0, 1.0, 2).unwrap();
    let ci2 = s2.ci95.unwrap();
    assert!((ci2[0] - expected_ci2[0]).abs() < 1e-12);
    assert!((ci2[1] - expected_ci2[1]).abs() < 1e-12);
}

#[test]
fn power_diagnostics_flags_low_seed_power_and_multiple_testing() {
    use crate::PowerDiagnostics;

    let p3 = PowerDiagnostics::from_counts(3, 1);
    assert_eq!(p3.seed_count, 3);
    assert_eq!(p3.min_sign_test_p, Some(0.25));
    assert!(p3.low_seed_power);
    assert_eq!(p3.comparisons_tested, 1);
    assert!(!p3.multiple_testing);
    assert_eq!(p3.warnings, vec!["low_seed_power"]);

    let p6 = PowerDiagnostics::from_counts(6, 4);
    assert_eq!(p6.seed_count, 6);
    assert!((p6.min_sign_test_p.unwrap() - 0.03125).abs() < 1e-12);
    assert!(!p6.low_seed_power);
    assert_eq!(p6.comparisons_tested, 4);
    assert!(p6.multiple_testing);
    assert_eq!(p6.warnings, vec!["multiple_testing"]);
}

#[test]
fn match_by_seed_and_use_within_pair_differences() {
    let fixture = TempSweepDir::new("match_seed");
    let report = fixture.compare("materials.pair_count").unwrap();
    assert_eq!(
        report.pairs.iter().map(|p| p.delta).collect::<Vec<_>>(),
        vec![1.0, 2.0, 3.0]
    );
    assert_eq!(report.summary.mean_delta, 2.0);
    assert!((report.summary.sem_delta - 1.0 / 3.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(report.summary.sign_test_p, Some(0.25));
}

#[test]
fn rejects_missing_duplicate_or_mismatched_runs() {
    let mut fixture = TempSweepDir::new("invalid_runs");
    let last = fixture.manifest["runs"]
        .as_array_mut()
        .unwrap()
        .pop()
        .unwrap();
    let err = fixture.compare("materials.pair_count").unwrap_err();
    assert!(err.to_string().contains("seed set"), "{err}");

    fixture.manifest["runs"]
        .as_array_mut()
        .unwrap()
        .extend([last.clone(), last]);
    let err = fixture.compare("materials.pair_count").unwrap_err();
    assert!(err.to_string().contains("duplicate"), "{err}");

    fixture.manifest["runs"].as_array_mut().unwrap().pop();
    fixture.manifest["fixed_overrides"]["a"] = json!(2);
    let err = fixture.compare("materials.pair_count").unwrap_err();
    assert!(err.to_string().contains("metadata"), "{err}");
}

#[test]
fn rejects_missing_or_invalid_observable() {
    let fixture = TempSweepDir::new("invalid_metric");
    assert!(fixture
        .compare("statistics.thermo.temperature.mean")
        .is_err());
    assert!(fixture.compare("materials").is_err());

    let first_file = fixture.manifest["runs"][0]["file"]
        .as_str()
        .unwrap()
        .to_owned();
    let path = fixture.path.join(first_file);
    let mut data: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for bad in [json!(true), Value::Null, json!("not-a-number")] {
        data["materials"]["pair_count"] = bad;
        std::fs::write(&path, serde_json::to_vec(&data).unwrap()).unwrap();
        let err = fixture.compare("materials.pair_count").unwrap_err();
        assert!(err.to_string().contains("finite"), "{err}");
    }
}

#[test]
fn rejects_oversized_run_file() {
    let fixture = TempSweepDir::new("run_size");
    let run = fixture.manifest["runs"][0]["file"].as_str().unwrap();
    let file = File::options()
        .write(true)
        .open(fixture.path.join(run))
        .unwrap();
    file.set_len(MAX_JSON_BYTES as u64 + 1).unwrap();
    let err = fixture.compare("materials.pair_count").unwrap_err();
    assert!(format!("{err:#}").contains("exceeds maximum allowed size"));
}

#[test]
fn missing_condition_error_lists_available_indices() {
    let fixture = TempSweepDir::new("missing_cond");
    std::fs::write(
        fixture.path.join(SWEEP_SUMMARY_FILENAME),
        serde_json::to_vec(&fixture.manifest).unwrap(),
    )
    .unwrap();
    let err = compare_paired_sweep(&fixture.path, 0, 99, "materials.pair_count").unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("missing sweep condition 99"), "{msg}");
    assert!(msg.contains("0, 1"), "{msg}");
}

#[test]
fn full_sweep_manifest_round_trips_all_optional_fields() {
    use crate::caveats::summarize_caveats;
    use crate::pipeline::{DriftSignificance, ExportCaveats};
    use hive_core::SimulationConfig;

    let caveat = ExportCaveats {
        canonical_fluctuations: false,
        non_canonical_reason: Some("Berendsen thermostat".to_string()),
        drift_significant: Some(DriftSignificance {
            temperature: true,
            kinetic: false,
            potential: false,
            total: false,
            pressure: false,
            density: false,
        }),
        omitted_reason: Some("too many particles".to_string()),
        omitted_observables: vec!["rdf".to_string()],
        health: Default::default(),
    };
    let cond_caveats = summarize_caveats([Some(&caveat)]);
    let analytics_params = AnalyticsParams::for_config(&SimulationConfig::default());
    let provenance_summary = json!({
        "schema_version": "2.0.0",
        "preset_id": "01_morse_liquids",
        "canonical_fluctuations": false,
        "non_canonical_runs": 1,
    });

    let manifest = SweepManifest {
        name: "roundtrip_test".to_string(),
        preset: Some("01_morse_liquids".to_string()),
        config: None,
        backend: "cpu".to_string(),
        steps: 50,
        seeds: vec![17],
        fixed_overrides: BTreeMap::from([("simulation.dt".to_string(), json!(0.005))]),
        axes: vec![SweepAxis {
            path: "simulation.target_temp".to_string(),
            values: vec![json!(1.0)],
        }],
        total_runs: 1,
        wall_seconds: 1.25,
        provenance_summary: Some(provenance_summary.clone()),
        analytics_params: Some(analytics_params.clone()),
        conditions: vec![SweepCondition {
            condition_index: 0,
            steps: None,
            params: BTreeMap::from([("simulation.target_temp".to_string(), json!(1.0))]),
            n_seeds: 1,
            run_files: vec!["run_c000_s17.json".to_string()],
            xyz_files: Some(vec!["run_c000_s17.xyz.gz".to_string()]),
            caveats: Some(cond_caveats.clone()),
            observables: BTreeMap::new(),
        }],
        runs: vec![SweepRun {
            condition_index: 0,
            seed: 17,
            file: "run_c000_s17.json".to_string(),
            thermo_file: Some("run_c000_s17_thermo.csv".to_string()),
            xyz_file: Some("run_c000_s17.xyz.gz".to_string()),
            bundle_dir: Some("run_c000_s17_bundle".to_string()),
            wall_seconds: 1.25,
        }],
        failed_runs: vec![FailedRun {
            condition_index: 1,
            seed: 17,
            error: "particles overlap".to_string(),
        }],
        execution: Some(ExecutionRecord {
            target_platform: "aarch64-macos".to_string(),
            timestamp_utc: "2026-12-25T00:00:00Z".to_string(),
            gpu_adapter: Some("Apple M2".to_string()),
        }),
    };

    let encoded = serde_json::to_string_pretty(&manifest).unwrap();
    let decoded: SweepManifest = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, manifest);
    assert_eq!(decoded.provenance_summary, Some(provenance_summary));
    assert_eq!(decoded.analytics_params, Some(analytics_params));
    assert_eq!(decoded.conditions[0].caveats, Some(cond_caveats));
    assert_eq!(
        decoded.runs[0].thermo_file.as_deref(),
        Some("run_c000_s17_thermo.csv")
    );
    assert_eq!(
        decoded.runs[0].bundle_dir.as_deref(),
        Some("run_c000_s17_bundle")
    );
}

#[test]
fn a_missing_condition_names_its_failed_runs() {
    let mut fixture = TempSweepDir::new("failed_runs");
    fixture.manifest["failed_runs"] = json!([
        { "condition_index": 2, "seed": 42, "error": "particles overlap" },
        { "condition_index": 7, "seed": 17, "error": "disk full" },
        { "condition_index": 7, "seed": 73, "error": "disk full" },
    ]);
    let manifest: SweepManifest = serde_json::from_value(fixture.manifest).unwrap();

    let error = manifest.condition(7).unwrap_err().to_string();
    assert_eq!(
        error,
        "sweep condition 7 was left out because 2 of its runs failed \
         (seed 17: disk full, seed 73: disk full)"
    );
    assert_eq!(manifest.condition(1).unwrap().condition_index, 1);
    assert_eq!(manifest.failure_note(1), None);
    assert_eq!(
        manifest.left_out_note().unwrap(),
        "2 sweep condition(s) left out because of failed runs: 2, 7"
    );
}

#[test]
fn a_healthy_manifest_gains_no_fields() {
    let fixture = TempSweepDir::new("healthy");
    let manifest: SweepManifest = serde_json::from_value(fixture.manifest).unwrap();
    assert_eq!(manifest.left_out_note(), None);
    let encoded = serde_json::to_value(&manifest).unwrap();
    assert!(encoded.get("failed_runs").is_none());
    assert!(encoded.get("execution").is_none());
}

#[test]
fn long_lists_are_shortened() {
    assert_eq!(list_some([3, 5]), "3, 5");
    let twenty = list_some(0..20);
    assert!(twenty.ends_with("18, 19"), "{twenty}");
    assert_eq!(list_some(0..10_000), format!("{twenty}, ... (9980 more)"));
}

#[test]
fn study_files_have_their_own_size_limit() {
    let fixture = TempSweepDir::new("study_size");
    let summary = fixture.path.join(SWEEP_SUMMARY_FILENAME);
    let mut text = serde_json::to_vec(&fixture.manifest).unwrap();
    text.resize(MAX_JSON_BYTES + 1, b' ');
    std::fs::write(&summary, text).unwrap();

    let report = compare_paired_sweep(&fixture.path, 0, 1, "materials.pair_count").unwrap();
    assert_eq!(report.summary.mean_delta, 2.0);
    let as_run = read_json_file::<Value>(&summary).unwrap_err();
    assert!(as_run.to_string().contains("exceeds maximum allowed size"));

    let file = File::options().write(true).open(&summary).unwrap();
    file.set_len(MAX_STUDY_JSON_BYTES as u64 + 1).unwrap();
    let error = compare_paired_sweep(&fixture.path, 0, 1, "materials.pair_count").unwrap_err();
    assert!(error.to_string().contains("exceeds maximum allowed size"));
}

#[test]
fn study_files_are_compact_and_finite() {
    let fixture = TempSweepDir::new("study_write");
    let path = fixture.path.join(SWEEP_SUMMARY_FILENAME);
    write_study_json_file(&path, &fixture.manifest).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text.lines().count(), 1);
    assert_eq!(
        read_study_json_file::<Value>(&path).unwrap(),
        fixture.manifest
    );

    let error = write_study_json_file(&path, &f64::NAN).unwrap_err();
    assert!(error.to_string().contains("cannot export"), "{error}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}
