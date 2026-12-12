use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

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
        ensure!(
            run.file == name && !path.is_symlink(),
            "expected local run {name}"
        );
        let data: Value = serde_json::from_reader(BufReader::new(File::open(&path)?))
            .with_context(|| format!("invalid run {name}"))?;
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

use hive_analytics::sign_test;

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
    let file = File::open(args.folder.join("sweep_summary.json"))?;
    let manifest: Manifest = serde_json::from_reader(BufReader::new(file))?;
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

    #[test]
    fn two_sided_binomial_tails() {
        assert_eq!(sign_test(0, 0), None);
        assert!((sign_test(4, 1).unwrap() - 0.375).abs() < 1e-15);
        assert_eq!(sign_test(0, 3), Some(0.25));
        assert_eq!(sign_test(5000, 5000), Some(1.0));
        assert_eq!(sign_test(0, 1100), Some(0.0));
        assert!((sign_test(600, 400).unwrap() - 2.728464156065976e-10).abs() < 1e-22);
    }
}
