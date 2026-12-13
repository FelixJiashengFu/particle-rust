use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const MAX_JSON_BYTES: usize = 1024 * 1024;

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

fn read_json_file<T: DeserializeOwned>(path: &Path) -> Result<T> {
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

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Sweep output directory containing sweep_summary.json
    folder: PathBuf,
    #[arg(long)]
    baseline: usize,
    #[arg(long)]
    candidate: usize,
    /// Dot-separated scalar path in each run's JSON summary
    #[arg(long)]
    metric: String,
}

type Params = BTreeMap<String, Value>;

#[derive(Deserialize)]
struct Manifest {
    steps: u64,
    seeds: Vec<u64>,
    fixed_overrides: Params,
    conditions: Vec<Condition>,
    runs: Vec<Run>,
}

#[derive(Deserialize)]
struct Condition {
    condition_index: usize,
    params: Params,
}

#[derive(Deserialize)]
struct Run {
    condition_index: usize,
    seed: u64,
    file: String,
}

#[derive(Serialize)]
struct Pair {
    seed: u64,
    baseline: f64,
    candidate: f64,
    delta: f64,
}

fn read_condition<'a>(
    args: &Args,
    manifest: &'a Manifest,
    index: usize,
) -> Result<(&'a Params, BTreeMap<u64, f64>)> {
    let mut matches = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index == index);
    let condition = matches.next().context("missing sweep condition")?;
    ensure!(matches.next().is_none(), "duplicate condition {index}");
    let mut expected = manifest.fixed_overrides.clone();
    expected.extend(condition.params.clone());
    let expected = serde_json::to_value(expected)?;
    let mut values = BTreeMap::new();
    for run in manifest.runs.iter().filter(|r| r.condition_index == index) {
        let name = format!("run_c{index:03}_s{}.json", run.seed);
        let path = args.folder.join(&name);
        ensure!(run.file == name, "expected local run {name}");
        let data: Value = read_json_file(&path).with_context(|| format!("invalid run {name}"))?;
        let origin = &data["provenance"];
        ensure!(
            origin["seed"].as_u64() == Some(run.seed)
                && data["step"].as_u64() == Some(manifest.steps)
                && origin["overrides"]["params"] == expected,
            "run metadata mismatch in {name}"
        );
        let value = args
            .metric
            .split('.')
            .try_fold(&data, |v, key| v.get(key))
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .with_context(|| format!("expected finite numeric {} in {name}", args.metric))?;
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

/// Sum exact binomial tails relative to the modal term. All weights stay at
/// most one, even when the central binomial coefficient overflows f64.
fn sign_test(positive: usize, negative: usize) -> Option<f64> {
    let n = positive + negative;
    if n == 0 {
        return None;
    }
    let cutoff = positive.min(negative);
    let mode = n / 2;
    if cutoff == mode {
        return Some(1.0);
    }
    let mut weight = 1.0;
    let mut total = if n.is_multiple_of(2) { 1.0 } else { 2.0 };
    let mut tail = 0.0;
    for k in (0..mode).rev() {
        weight *= (k + 1) as f64 / (n - k) as f64;
        total += 2.0 * weight;
        if k <= cutoff {
            tail += 2.0 * weight;
        }
    }
    Some(tail / total)
}

fn summary(pairs: &[Pair]) -> Result<Value> {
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
    Ok(json!({
        "n": n, "mean_delta": mean, "median_delta": median, "sd_delta": sd,
        "sem_delta": sd / (n as f64).sqrt(), "positive": positive, "negative": negative,
        "ties": n - positive - negative, "sign_test_p": p.filter(|&p| p > 0.0),
        "p_underflow": p == Some(0.0)
    }))
}

fn compare(args: &Args) -> Result<Value> {
    ensure!(
        args.baseline != args.candidate,
        "select two different conditions"
    );
    let manifest: Manifest = read_json_file(&args.folder.join("sweep_summary.json"))?;
    let seeds: BTreeSet<_> = manifest.seeds.iter().copied().collect();
    ensure!(
        seeds.len() >= 2 && seeds.len() == manifest.seeds.len(),
        "need at least two distinct seeds and no duplicates"
    );
    let (baseline_params, a) = read_condition(args, &manifest, args.baseline)?;
    let (candidate_params, b) = read_condition(args, &manifest, args.candidate)?;
    let pairs: Vec<_> = seeds
        .into_iter()
        .map(|seed| Pair {
            seed,
            baseline: a[&seed],
            candidate: b[&seed],
            delta: b[&seed] - a[&seed],
        })
        .collect();
    Ok(json!({
        "metric": args.metric, "steps": manifest.steps, "baseline_condition": args.baseline,
        "candidate_condition": args.candidate, "baseline_params": baseline_params,
        "candidate_params": candidate_params, "summary": summary(&pairs)?, "pairs": pairs
    }))
}

pub fn run(args: Args) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(&compare(&args)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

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
            candidate: 1,
            metric: "thermodynamics.temperature".to_string(),
        }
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
        let report = compare(&make_args(dir.path())).expect("valid sweep should succeed");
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
        let manifest_err =
            compare(&make_args(dir2.path())).expect_err("oversized manifest must fail");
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
}
