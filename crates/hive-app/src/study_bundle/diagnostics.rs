//! Native `hive-diagnostics/2` computation and serialization using `hive-analytics`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use hive_analytics::{
    rhat_limit, series_stats, split_rhat, typical_effective_samples, MIN_EFFECTIVE_SAMPLES,
};
use serde::{Deserialize, Serialize};

use super::StudyKind;

pub const DIAGNOSTICS_SCHEMA_V2: &str = "hive-diagnostics/2";
pub const DIAGNOSTICS_FILENAME: &str = "diagnostics.json";
pub const DIAGNOSTICS_ENGINE_NATIVE: &str = "native";
pub const MIN_DIAGNOSTIC_SAMPLES: usize = 8;

#[derive(Debug, Clone)]
pub struct DiagnosticSeriesInput {
    pub seed: u64,
    pub file: String,
    pub steps: Vec<u64>,
    pub times: Vec<f64>,
    pub values: Vec<f64>,
    pub discard: f64,
}

#[derive(Debug, Clone)]
pub struct ConditionDiagnosticInput {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    pub series: Vec<DiagnosticSeriesInput>,
    pub observables: BTreeMap<String, Vec<DiagnosticSeriesInput>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunDiagnosticsV2 {
    pub seed: u64,
    pub file: String,
    pub n: usize,
    pub first_step: Option<u64>,
    pub last_step: Option<u64>,
    pub step_stride: Option<u64>,
    pub time_stride: Option<f64>,
    pub t0_index: usize,
    pub t0_step: Option<u64>,
    pub retained: usize,
    pub mean: Option<f64>,
    pub g: Option<f64>,
    pub n_eff: Option<f64>,
    pub sem: Option<f64>,
    pub naive_sem: Option<f64>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplicaDiagnosticsV2 {
    pub count: usize,
    pub common_start_step: Option<u64>,
    pub common_n: usize,
    pub rhat_bulk: Option<f64>,
    pub rhat_folded: Option<f64>,
    pub rhat: Option<f64>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservableDiagnosticsV2 {
    pub runs: Vec<RunDiagnosticsV2>,
    pub replicas: Option<ReplicaDiagnosticsV2>,
    #[serde(default)]
    pub ensemble_mean: Option<f64>,
    #[serde(default)]
    pub ensemble_sem: Option<f64>,
    #[serde(default)]
    pub within_chain_sem: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionDiagnosticsV2 {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    pub runs: Vec<RunDiagnosticsV2>,
    pub replicas: Option<ReplicaDiagnosticsV2>,
    #[serde(default)]
    pub ensemble_mean: Option<f64>,
    #[serde(default)]
    pub ensemble_sem: Option<f64>,
    #[serde(default)]
    pub within_chain_sem: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observables: Option<BTreeMap<String, ObservableDiagnosticsV2>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsDocumentV2 {
    pub schema: String,
    pub study_kind: StudyKind,
    pub column: String,
    pub detect: bool,
    pub engine: String,
    pub pymbar_version: Option<String>,
    pub conditions: Vec<ConditionDiagnosticsV2>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn finite_opt(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// Computes `(ensemble_mean, ensemble_sem, within_chain_sem)` matching
/// `tools/sampling.py::_ensemble_summary`.
fn ensemble_summary(runs: &[RunDiagnosticsV2]) -> (Option<f64>, Option<f64>, Option<f64>) {
    let valid_means: Vec<f64> = runs
        .iter()
        .filter_map(|r| r.mean.filter(|v| v.is_finite()))
        .collect();
    let ensemble_mean = (!valid_means.is_empty())
        .then(|| valid_means.iter().sum::<f64>() / valid_means.len() as f64)
        .and_then(finite_opt);
    let ensemble_sem = if valid_means.len() >= 2 {
        ensemble_mean.and_then(|mean| {
            let k = valid_means.len() as f64;
            let var = valid_means.iter().map(|&m| (m - mean).powi(2)).sum::<f64>() / (k - 1.0);
            finite_opt(var.sqrt() / k.sqrt())
        })
    } else {
        None
    };
    let within_chain_sem =
        if !runs.is_empty() && runs.iter().all(|r| r.sem.is_some_and(f64::is_finite)) {
            let sems: Vec<f64> = runs.iter().filter_map(|r| r.sem).collect();
            let max_abs = sems.iter().map(|s| s.abs()).fold(0.0_f64, f64::max);
            let norm = if max_abs == 0.0 {
                0.0
            } else {
                max_abs
                    * sems
                        .iter()
                        .map(|&s| (s / max_abs).powi(2))
                        .sum::<f64>()
                        .sqrt()
            };
            finite_opt(norm / runs.len() as f64)
        } else {
            None
        };
    (ensemble_mean, ensemble_sem, within_chain_sem)
}

fn diagnose_series(input: &DiagnosticSeriesInput) -> (RunDiagnosticsV2, Vec<f64>) {
    let n = input
        .steps
        .len()
        .min(input.times.len())
        .min(input.values.len());
    let steps = &input.steps[..n];
    let times = &input.times[..n];
    let values = &input.values[..n];

    let first_step = steps.first().copied();
    let last_step = steps.last().copied();
    let step_stride = (n >= 2).then(|| steps[1].saturating_sub(steps[0]));
    let time_stride = (n >= 2)
        .then(|| (times[n - 1] - times[0]) / (n - 1) as f64)
        .and_then(finite_opt);

    let discard = if input.discard.is_finite() {
        input.discard.clamp(0.0, 0.9)
    } else {
        0.0
    };
    let t0_index = (((n as f64) * discard).floor() as usize).min(n);
    let tail_t = &times[t0_index..];
    let tail_y = &values[t0_index..];
    let retained = tail_y.len();
    let t0_step = steps.get(t0_index).copied().or(first_step);

    let mut warnings = Vec::new();
    let all_finite = tail_t.iter().all(|v| v.is_finite()) && tail_y.iter().all(|v| v.is_finite());
    if !all_finite {
        warnings.push("non_finite".to_string());
    }
    if retained < MIN_DIAGNOSTIC_SAMPLES {
        warnings.push("short_tail".to_string());
    }

    let finite_vals: Vec<f64> = tail_y.iter().copied().filter(|v| v.is_finite()).collect();
    let mean = (!finite_vals.is_empty())
        .then(|| finite_vals.iter().sum::<f64>() / finite_vals.len() as f64)
        .and_then(finite_opt);

    if !finite_vals.is_empty() {
        let (lo, hi) = finite_vals
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        if lo == hi {
            warnings.push("constant".to_string());
        } else if all_finite
            && retained >= 2 * MIN_DIAGNOSTIC_SAMPLES
            && tail_y[retained / 2..]
                .iter()
                .all(|&v| v == tail_y[retained - 1])
        {
            warnings.push("flat_second_half".to_string());
        }
    }

    let (mut g, mut n_eff, mut sem, mut naive_sem, mut final_mean) = (None, None, None, None, mean);
    if warnings.is_empty() {
        if let Some(stats) = series_stats(tail_t, tail_y, 0.0) {
            final_mean = finite_opt(stats.mean);
            let g_val = finite_opt(stats.inefficiency).filter(|&v| v >= 1.0);
            let n_eff_val = g_val.and(finite_opt(stats.effective_samples()));
            let sem_val = finite_opt(stats.sem);
            let naive_val = finite_opt(stats.std / (stats.n as f64).sqrt());
            g = g_val;
            n_eff = n_eff_val;
            sem = sem_val;
            naive_sem = naive_val;
            if let Some(ne) = n_eff {
                if ne < MIN_EFFECTIVE_SAMPLES {
                    warnings.push("low_effective_count".to_string());
                }
            }
        }
    }

    let run = RunDiagnosticsV2 {
        seed: input.seed,
        file: input.file.clone(),
        n,
        first_step,
        last_step,
        step_stride,
        time_stride,
        t0_index,
        t0_step,
        retained,
        mean: final_mean,
        g,
        n_eff,
        sem,
        naive_sem,
        warnings,
    };
    (run, tail_y.to_vec())
}

fn diagnose_condition_series(
    series_list: &[DiagnosticSeriesInput],
) -> (Vec<RunDiagnosticsV2>, Option<ReplicaDiagnosticsV2>) {
    let mut runs = Vec::with_capacity(series_list.len());
    let mut tails = Vec::with_capacity(series_list.len());
    for series in series_list {
        let (run, tail) = diagnose_series(series);
        runs.push(run);
        tails.push(tail);
    }
    let tail_slices: Vec<&[f64]> = tails.iter().map(Vec::as_slice).collect();
    let replicas = split_rhat(&tail_slices).map(|sr| ReplicaDiagnosticsV2 {
        count: sr.count,
        common_start_step: runs.iter().filter_map(|r| r.t0_step).max(),
        common_n: sr.common_n,
        rhat_bulk: sr.rhat_bulk.and_then(finite_opt),
        rhat_folded: sr.rhat_folded.and_then(finite_opt),
        rhat: sr.rhat.and_then(finite_opt),
        warnings: sr.warnings,
    });
    (runs, replicas)
}

/// Builds a native `hive-diagnostics/2` document from per-condition scalar time series.
pub fn build_native_diagnostics(
    study_kind: StudyKind,
    column: impl Into<String>,
    conditions: &[ConditionDiagnosticInput],
) -> DiagnosticsDocumentV2 {
    build_native_diagnostics_with_warnings(study_kind, column, conditions, Vec::new())
}

/// Builds a native `hive-diagnostics/2` document with optional document-level warnings.
pub fn build_native_diagnostics_with_warnings(
    study_kind: StudyKind,
    column: impl Into<String>,
    conditions: &[ConditionDiagnosticInput],
    warnings: Vec<String>,
) -> DiagnosticsDocumentV2 {
    let primary_column = column.into();
    let mut cond_reports = Vec::with_capacity(conditions.len());
    for cond in conditions {
        let (runs, replicas, (ensemble_mean, ensemble_sem, within_chain_sem), observables) =
            if cond.observables.is_empty() {
                let (runs, replicas) = diagnose_condition_series(&cond.series);
                let summary = ensemble_summary(&runs);
                (runs, replicas, summary, None)
            } else {
                let mut obs_map = BTreeMap::new();
                for (name, obs_series) in &cond.observables {
                    let (obs_runs, obs_replicas) = diagnose_condition_series(obs_series);
                    let (obs_mean, obs_sem, obs_within) = ensemble_summary(&obs_runs);
                    obs_map.insert(
                        name.clone(),
                        ObservableDiagnosticsV2 {
                            runs: obs_runs,
                            replicas: obs_replicas,
                            ensemble_mean: obs_mean,
                            ensemble_sem: obs_sem,
                            within_chain_sem: obs_within,
                        },
                    );
                }
                let (runs, replicas, summary) = if let Some(primary) = obs_map.get(&primary_column)
                {
                    (
                        primary.runs.clone(),
                        primary.replicas.clone(),
                        (
                            primary.ensemble_mean,
                            primary.ensemble_sem,
                            primary.within_chain_sem,
                        ),
                    )
                } else {
                    let (runs, replicas) = diagnose_condition_series(&cond.series);
                    let summary = ensemble_summary(&runs);
                    (runs, replicas, summary)
                };
                (runs, replicas, summary, Some(obs_map))
            };
        cond_reports.push(ConditionDiagnosticsV2 {
            condition_index: cond.condition_index,
            params: cond.params.clone(),
            runs,
            replicas,
            ensemble_mean,
            ensemble_sem,
            within_chain_sem,
            observables,
        });
    }
    DiagnosticsDocumentV2 {
        schema: DIAGNOSTICS_SCHEMA_V2.to_string(),
        study_kind,
        column: primary_column,
        detect: false,
        engine: DIAGNOSTICS_ENGINE_NATIVE.to_string(),
        pymbar_version: None,
        conditions: cond_reports,
        warnings,
    }
}

/// Whether the runs hold too few independent samples or differ by more than chance explains.
fn unconverged(runs: &[RunDiagnosticsV2], replicas: Option<&ReplicaDiagnosticsV2>) -> bool {
    if runs.iter().all(|run| run.warnings == ["constant"]) {
        return replicas.is_some() && runs.windows(2).any(|pair| pair[0].mean != pair[1].mean);
    }
    // Short, broken or frozen series have no estimate.
    let Some(effective) = runs.iter().map(|run| run.n_eff).collect::<Option<Vec<_>>>() else {
        return true;
    };
    typical_effective_samples(effective).is_none_or(|n_eff| {
        // A requested replica check can fail to yield a number (e.g. two identical
        // fluctuating traces). This differs from a single run, with no check to do.
        n_eff < MIN_EFFECTIVE_SAMPLES
            || replicas.is_some_and(|r| {
                r.rhat
                    .is_none_or(|v| !v.is_finite() || v > rhat_limit(n_eff))
            })
    })
}

/// Observables of a condition whose replicas disagree or hold too few independent samples, in
/// alphabetical order. Only conditions that list their observables are checked. Replicas at
/// constant energy keep the different energies they start with, so they need not agree.
pub fn unconverged_observables(
    condition: &ConditionDiagnosticsV2,
    constant_energy: bool,
) -> Vec<String> {
    let observables = condition.observables.iter().flatten();
    observables
        .filter(|(_, o)| {
            let replicas = o.replicas.as_ref().filter(|_| !constant_energy);
            unconverged(&o.runs, replicas)
        })
        .map(|(name, _)| name.clone())
        .collect()
}

/// Writes `diagnostics.json` without indentation, because a large sweep takes 4 kB per run with it.
pub fn write_diagnostics_json(dir: &Path, doc: &DiagnosticsDocumentV2) -> Result<()> {
    let path = dir.join(DIAGNOSTICS_FILENAME);
    let mut bytes = serde_json::to_vec(doc).context("serialize hive-diagnostics/2 document")?;
    bytes.push(b'\n');
    fs::write(&path, bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests;
