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
use crate::stats::{paired_t_ci95, student_t_two_sided_p_value, EnsembleStats};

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

/// Canonical filename for an individual sweep run Extended XYZ trajectory (gzipped).
pub fn sweep_run_xyz_filename(condition_index: usize, seed: u64) -> String {
    format!("run_c{condition_index:03}_s{seed}.xyz.gz")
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
    pub xyz_files: Option<Vec<String>>,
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
    pub xyz_file: Option<String>,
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
    pub ci95: Option<[f64; 2]>,
    pub t_stat: Option<f64>,
    pub t_df: usize,
    pub t_test_p: Option<f64>,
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
    let sem = sd / (n as f64).sqrt();
    let t_df = n - 1;
    let ci95 = paired_t_ci95(mean, sem, n);
    let t_stat = if sem > 0.0 {
        let t = mean / sem;
        t.is_finite().then_some(t)
    } else {
        None
    };
    let t_test_p = t_stat.and_then(|t| student_t_two_sided_p_value(t, t_df as f64));
    let p = sign_test(positive, negative);
    Ok(PairedSummary {
        n,
        mean_delta: mean,
        median_delta: median,
        sd_delta: sd,
        sem_delta: sem,
        ci95,
        t_stat,
        t_df,
        t_test_p,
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
mod tests;
