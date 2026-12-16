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
