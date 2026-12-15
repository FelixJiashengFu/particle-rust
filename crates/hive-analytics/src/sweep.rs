//! Shared sweep manifest schema, canonical filename helpers, and matched-seed paired comparison.
use serde::de::DeserializeOwned;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::caveats::CaveatsSummary;
use crate::pipeline::AnalyticsParams;
use crate::stats::EnsembleStats;

/// Canonical filename for a sweep manifest inside a sweep output directory.
pub const SWEEP_SUMMARY_FILENAME: &str = "sweep_summary.json";

/// Canonical filename for an individual sweep run JSON summary.
pub fn sweep_run_filename(condition_index: usize, seed: u64) -> String {
    format!("run_c{condition_index:03}_s{seed}.json")
}

/// Canonical filename for an individual sweep run materials CSV.
pub fn sweep_run_materials_filename(condition_index: usize, seed: u64) -> String {
    format!("run_c{condition_index:03}_s{seed}_materials.csv")
}

pub type SweepParams = BTreeMap<String, Value>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepAxis {
    pub path: String,
    pub values: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepCondition {
    pub condition_index: usize,
    #[serde(default)]
    pub params: SweepParams,
    #[serde(default)]
    pub n_seeds: usize,
    #[serde(default)]
    pub run_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caveats: Option<CaveatsSummary>,
    #[serde(default)]
    pub observables: BTreeMap<String, EnsembleStats>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepRun {
    pub condition_index: usize,
    pub seed: u64,
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermo_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_dir: Option<String>,
    #[serde(default)]
    pub wall_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SweepManifest {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub config: Option<String>,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub steps: u64,
    #[serde(default)]
    pub seeds: Vec<u64>,
    #[serde(default)]
    pub fixed_overrides: SweepParams,
    #[serde(default)]
    pub axes: Vec<SweepAxis>,
    #[serde(default)]
    pub total_runs: usize,
    #[serde(default)]
    pub wall_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance_summary: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analytics_params: Option<AnalyticsParams>,
    pub conditions: Vec<SweepCondition>,
    #[serde(default)]
    pub runs: Vec<SweepRun>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedObservation {
    pub seed: u64,
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedSummary {
    pub n: usize,
    pub mean_delta: f64,
    pub median_delta: f64,
    pub sd_delta: f64,
    pub sem_delta: f64,
    pub positive: usize,
    pub negative: usize,
    pub ties: usize,
    pub sign_test_p: Option<f64>,
    pub p_underflow: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedSweepReport {
    pub metric: String,
    pub steps: u64,
    pub baseline_condition: usize,
    pub candidate_condition: usize,
    pub baseline_params: SweepParams,
    pub candidate_params: SweepParams,
    pub summary: PairedSummary,
    pub pairs: Vec<PairedObservation>,
}

pub use crate::stats::sign_test;

pub const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

fn open_regular_file(path: &Path) -> Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    #[cfg(not(unix))]
    {
        let meta = std::fs::symlink_metadata(path)
            .with_context(|| format!("failed to inspect `{}`", path.display()))?;
        ensure!(
            meta.file_type().is_file(),
            "expected regular file `{}`",
            path.display()
        );
    }
    let file = options
        .open(path)
        .with_context(|| format!("failed to open `{}`", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to inspect `{}`", path.display()))?;
    ensure!(
        meta.file_type().is_file(),
        "expected regular file `{}`",
        path.display()
    );
    Ok(file)
}

pub fn read_json_file<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let file = open_regular_file(path)?;
    let mut buf = Vec::new();
    let limit = (MAX_JSON_BYTES as u64).saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read `{}`", path.display()))?;
    ensure!(
        buf.len() <= MAX_JSON_BYTES,
        "JSON file `{}` exceeds maximum allowed size of {MAX_JSON_BYTES} bytes",
        path.display()
    );
    serde_json::from_slice(&buf).with_context(|| format!("invalid JSON in `{}`", path.display()))
}

/// Summarizes paired within-seed differences (`candidate - baseline`).
pub fn paired_summary(pairs: &[PairedObservation]) -> Result<PairedSummary> {
    ensure!(pairs.len() >= 2, "need at least two paired observations");
    let mut deltas: Vec<_> = pairs.iter().map(|p| p.delta).collect();
    deltas.sort_unstable_by(f64::total_cmp);
    let n = deltas.len();
    let positive = deltas.iter().filter(|&&x| x > 0.0).count();
    let negative = deltas.iter().filter(|&&x| x < 0.0).count();
    let median = deltas[(n - 1) / 2].midpoint(deltas[n / 2]);
    let mean = deltas.iter().sum::<f64>() / n as f64;
    let sd = (deltas.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
    ensure!(sd.is_finite(), "non-finite paired statistics");
    let p = sign_test(positive, negative);
    Ok(PairedSummary {
        n,
        mean_delta: mean,
        median_delta: median,
        sd_delta: sd,
        sem_delta: sd / (n as f64).sqrt(),
        positive,
        negative,
        ties: n - positive - negative,
        sign_test_p: p.filter(|&p| p > 0.0),
        p_underflow: p == Some(0.0),
    })
}

fn read_condition<'a>(
    folder: &Path,
    metric: &str,
    manifest: &'a SweepManifest,
    index: usize,
) -> Result<(&'a SweepParams, BTreeMap<u64, f64>)> {
    let mut matches = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index == index);
    let condition = matches.next().with_context(|| {
        let available: Vec<String> = manifest
            .conditions
            .iter()
            .map(|c| c.condition_index.to_string())
            .collect();
        if available.is_empty() {
            format!("missing sweep condition {index} (sweep manifest contains no conditions)")
        } else {
            format!(
                "missing sweep condition {index} (available condition indices: {})",
                available.join(", ")
            )
        }
    })?;
    ensure!(matches.next().is_none(), "duplicate condition {index}");
    let mut expected = manifest.fixed_overrides.clone();
    expected.extend(condition.params.clone());
    let expected = serde_json::to_value(expected)?;
    let mut values = BTreeMap::new();
    for run in manifest.runs.iter().filter(|r| r.condition_index == index) {
        let name = sweep_run_filename(index, run.seed);
        let path = folder.join(&name);
        ensure!(
            run.file == name && !path.is_symlink(),
            "expected local run {name}"
        );
        let data: Value = read_json_file(&path).with_context(|| format!("invalid run {name}"))?;
        let origin = &data["provenance"];
        ensure!(
            origin["seed"].as_u64() == Some(run.seed)
                && data["step"].as_u64() == Some(manifest.steps)
                && origin["overrides"]["params"] == expected,
            "run metadata mismatch in {name}"
        );
        let value = metric
            .split('.')
            .try_fold(&data, |v, key| v.get(key))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .with_context(|| format!("expected finite numeric {metric} in {name}"))?;
        ensure!(
            values.insert(run.seed, value).is_none(),
            "duplicate seed in {name}"
        );
    }
    ensure!(
        values.len() == manifest.seeds.len()
            && manifest.seeds.iter().all(|s| values.contains_key(s)),
        "incomplete or unexpected seed set for condition {index}"
    );
    Ok((&condition.params, values))
}

/// Compares two conditions from one sweep directory using matched seeds.
pub fn compare_paired_sweep(
    folder: &Path,
    baseline: usize,
    candidate: usize,
    metric: &str,
) -> Result<PairedSweepReport> {
    ensure!(baseline != candidate, "select two different conditions");
    let manifest: SweepManifest = read_json_file(&folder.join(SWEEP_SUMMARY_FILENAME))?;
    let seeds: BTreeSet<_> = manifest.seeds.iter().copied().collect();
    ensure!(
        seeds.len() >= 2 && seeds.len() == manifest.seeds.len(),
        "need at least two distinct seeds and no duplicates"
    );
    let (baseline_params, a) = read_condition(folder, metric, &manifest, baseline)?;
    let (candidate_params, b) = read_condition(folder, metric, &manifest, candidate)?;
    let pairs: Vec<_> = seeds
        .into_iter()
        .map(|seed| PairedObservation {
            seed,
            baseline: a[&seed],
            candidate: b[&seed],
            delta: b[&seed] - a[&seed],
        })
        .collect();
    Ok(PairedSweepReport {
        metric: metric.to_owned(),
        steps: manifest.steps,
        baseline_condition: baseline,
        candidate_condition: candidate,
        baseline_params: baseline_params.clone(),
        candidate_params: candidate_params.clone(),
        summary: paired_summary(&pairs)?,
        pairs,
    })
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;

    struct TempSweepDir {
        path: PathBuf,
        manifest: Value,
    }

    impl TempSweepDir {
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "hive_paired_sweep_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&path).unwrap();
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
                    std::fs::write(path.join(&filename), serde_json::to_vec(&data).unwrap())
                        .unwrap();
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
            Self { path, manifest }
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

    impl Drop for TempSweepDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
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
            }),
            omitted_reason: Some("too many particles".to_string()),
            omitted_observables: vec!["rdf".to_string()],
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
                params: BTreeMap::from([("simulation.target_temp".to_string(), json!(1.0))]),
                n_seeds: 1,
                run_files: vec!["run_c000_s17.json".to_string()],
                caveats: Some(cond_caveats.clone()),
                observables: BTreeMap::new(),
            }],
            runs: vec![SweepRun {
                condition_index: 0,
                seed: 17,
                file: "run_c000_s17.json".to_string(),
                thermo_file: Some("run_c000_s17_thermo.csv".to_string()),
                bundle_dir: Some("run_c000_s17_bundle".to_string()),
                wall_seconds: 1.25,
            }],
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
}
