//! Bounded loading and precomputed summaries for `sweep_summary.json` and
//! multi-observable `diagnostics.json` attached to [`super::BundleRunContext`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use hive_analytics::sweep::{SweepCondition, SweepManifest};
use hive_analytics::EnsembleStats;

use crate::study_bundle::{
    ConditionDiagnosticsV2, DiagnosticsDocumentV2, ObservableDiagnosticsV2, ReplicaDiagnosticsV2,
    RunDiagnosticsV2, StudyManifestV2, DIAGNOSTICS_FILENAME, DIAGNOSTICS_SCHEMA_V2,
};

use super::{
    read_text_bounded, resolve_bundle_relative_path, BundleConditionOption,
    MAX_DIAGNOSTICS_JSON_BYTES,
};

/// Maximum allowed byte size of `sweep_summary.json` (16 MiB).
pub const MAX_SWEEP_SUMMARY_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Canonical thermodynamic observables recorded by `particle-hive-rs sweep`.
pub const CANONICAL_SWEEP_OBSERVABLES: &[&str] = &[
    "potential_energy",
    "temperature",
    "pressure",
    "kinetic_energy",
];

/// Diagnostics summary for one observable on the active condition and run.
#[derive(Debug, Clone)]
pub struct ObservableDiagnosticSummary {
    pub name: String,
    pub rhat: Option<f64>,
    pub active_run: Option<RunDiagnosticsV2>,
    pub warnings: Vec<String>,
}

/// Precomputed sweep-table cell metrics for one `(condition, observable)` pair.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SweepConditionMetric {
    pub mean: Option<f64>,
    pub sem: Option<f64>,
    pub rhat: Option<f64>,
    pub min_n_eff: Option<f64>,
    pub warning_count: usize,
}

/// Precomputed sweep overview row for one condition (avoids per-frame JSON/CSV parsing).
#[derive(Debug, Clone, PartialEq)]
pub struct SweepConditionSummaryRow {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    pub metrics: BTreeMap<String, SweepConditionMetric>,
}

/// Reads and validates `sweep_summary.json` when declared in `manifest.artifacts.sweep_summary`,
/// strictly through [`resolve_bundle_relative_path`] and [`read_text_bounded`].
pub(super) fn read_sweep_summary_bounded(
    bundle_root: &Path,
    manifest: &StudyManifestV2,
) -> Result<Option<SweepManifest>> {
    let Some(rel) = manifest.artifacts.sweep_summary.as_deref() else {
        return Ok(None);
    };
    let path = resolve_bundle_relative_path(bundle_root, rel)?;
    let text = read_text_bounded(&path, MAX_SWEEP_SUMMARY_JSON_BYTES, "sweep_summary.json")?;
    let summary: SweepManifest = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in `{}`", path.display()))?;
    Ok(Some(summary))
}

/// Reads and validates the full `diagnostics.json` document when available.
pub(super) fn read_all_diagnostics(
    bundle_root: &Path,
    manifest: &StudyManifestV2,
) -> Result<Option<DiagnosticsDocumentV2>> {
    if manifest.diagnostics.status != "available" {
        return Ok(None);
    }
    let diag_rel = manifest
        .diagnostics
        .file
        .as_deref()
        .or(manifest.artifacts.diagnostics.as_deref())
        .unwrap_or(DIAGNOSTICS_FILENAME);
    let diag_path = resolve_bundle_relative_path(bundle_root, diag_rel)?;
    let text = read_text_bounded(&diag_path, MAX_DIAGNOSTICS_JSON_BYTES, "diagnostics.json")?;
    let doc: DiagnosticsDocumentV2 = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in `{}`", diag_path.display()))?;
    ensure!(
        doc.schema == DIAGNOSTICS_SCHEMA_V2,
        "Unsupported diagnostics schema `{}` (expected `{DIAGNOSTICS_SCHEMA_V2}`)",
        doc.schema
    );
    Ok(Some(doc))
}

fn find_run_diag(
    runs: &[RunDiagnosticsV2],
    run_index: usize,
    seed: u64,
    thermo_file: Option<&str>,
) -> Option<RunDiagnosticsV2> {
    runs.iter()
        .find(|r| r.seed == seed)
        .or_else(|| thermo_file.and_then(|tf| runs.iter().find(|r| r.file == tf)))
        .or_else(|| runs.get(run_index))
        .cloned()
}

fn min_finite_n_eff(runs: &[RunDiagnosticsV2]) -> Option<f64> {
    runs.iter()
        .filter_map(|r| r.n_eff.filter(|v| v.is_finite()))
        .reduce(f64::min)
}

fn collect_observable_warnings(
    runs: &[RunDiagnosticsV2],
    replicas: Option<&ReplicaDiagnosticsV2>,
    active_run: Option<&RunDiagnosticsV2>,
) -> (usize, Vec<String>) {
    let mut total = 0usize;
    for r in runs {
        total += r.warnings.len();
    }
    if let Some(rep) = replicas {
        total += rep.warnings.len();
    }
    let mut active = Vec::new();
    let mut seen = BTreeSet::new();
    if let Some(run) = active_run {
        for w in &run.warnings {
            if seen.insert(w.as_str()) {
                active.push(w.clone());
            }
        }
    }
    if let Some(rep) = replicas {
        for w in &rep.warnings {
            if seen.insert(w.as_str()) {
                active.push(w.clone());
            }
        }
    }
    (total, active)
}

fn summarize_observable(
    name: &str,
    obs: &ObservableDiagnosticsV2,
    run_index: usize,
    seed: u64,
    thermo_file: Option<&str>,
) -> ObservableDiagnosticSummary {
    let active_run = find_run_diag(&obs.runs, run_index, seed, thermo_file);
    let (_, warnings) =
        collect_observable_warnings(&obs.runs, obs.replicas.as_ref(), active_run.as_ref());
    ObservableDiagnosticSummary {
        name: name.to_string(),
        rhat: obs.replicas.as_ref().and_then(|r| r.rhat),
        active_run,
        warnings,
    }
}

/// Extracts primary-column diagnostics and multi-observable summaries for the active run.
pub(super) fn extract_active_diagnostics(
    doc: Option<&DiagnosticsDocumentV2>,
    condition_index: usize,
    run_index: usize,
    seed: u64,
    thermo_file: Option<&str>,
) -> (
    Option<String>,
    Option<RunDiagnosticsV2>,
    Option<ReplicaDiagnosticsV2>,
    Vec<ObservableDiagnosticSummary>,
) {
    let Some(doc) = doc else {
        return (None, None, None, Vec::new());
    };
    let column = Some(doc.column.clone());
    let Some(cond) = doc
        .conditions
        .iter()
        .find(|c| c.condition_index == condition_index)
    else {
        return (column, None, None, Vec::new());
    };
    let run_diag = find_run_diag(&cond.runs, run_index, seed, thermo_file);
    let rep_diag = cond.replicas.clone();

    let mut active_obs = Vec::new();
    if let Some(obs_map) = &cond.observables {
        let mut emitted = BTreeSet::new();
        for &canon in CANONICAL_SWEEP_OBSERVABLES {
            if let Some(obs) = obs_map.get(canon) {
                emitted.insert(canon);
                active_obs.push(summarize_observable(
                    canon,
                    obs,
                    run_index,
                    seed,
                    thermo_file,
                ));
            }
        }
        for (name, obs) in obs_map {
            if !emitted.contains(name.as_str()) {
                active_obs.push(summarize_observable(
                    name,
                    obs,
                    run_index,
                    seed,
                    thermo_file,
                ));
            }
        }
    } else if run_diag.is_some() || rep_diag.is_some() {
        let (_, warnings) =
            collect_observable_warnings(&cond.runs, rep_diag.as_ref(), run_diag.as_ref());
        active_obs.push(ObservableDiagnosticSummary {
            name: doc.column.clone(),
            rhat: rep_diag.as_ref().and_then(|r| r.rhat),
            active_run: run_diag.clone(),
            warnings,
        });
    }

    (column, run_diag, rep_diag, active_obs)
}

fn is_canonical_sweep_alias(key: &str) -> bool {
    CANONICAL_SWEEP_OBSERVABLES.iter().any(|&obs| {
        key == format!("thermodynamics.{obs}.mean")
            || key == format!("thermo.{obs}.mean")
            || key == format!("{obs}_mean")
    })
}

fn lookup_sweep_stats<'a>(
    obs_map: &'a BTreeMap<String, EnsembleStats>,
    observable: &str,
) -> Option<&'a EnsembleStats> {
    obs_map
        .get(observable)
        .or_else(|| obs_map.get(&format!("thermodynamics.{observable}.mean")))
        .or_else(|| obs_map.get(&format!("thermo.{observable}.mean")))
        .or_else(|| obs_map.get(&format!("{observable}_mean")))
}

fn collect_observable_names(
    sweep_summary: Option<&SweepManifest>,
    diag_doc: Option<&DiagnosticsDocumentV2>,
) -> Vec<String> {
    let mut raw_diag = BTreeSet::new();
    if let Some(doc) = diag_doc {
        raw_diag.insert(doc.column.clone());
        for cond in &doc.conditions {
            if let Some(obs_map) = &cond.observables {
                for key in obs_map.keys() {
                    raw_diag.insert(key.clone());
                }
            }
        }
    }
    let mut raw_sweep = BTreeSet::new();
    if let Some(summary) = sweep_summary {
        for cond in &summary.conditions {
            for key in cond.observables.keys() {
                raw_sweep.insert(key.clone());
            }
        }
    }

    let mut ordered = Vec::new();
    let mut seen = BTreeSet::new();
    for &canon in CANONICAL_SWEEP_OBSERVABLES {
        let in_diag = raw_diag.contains(canon);
        let in_sweep = sweep_summary.is_some_and(|s| {
            s.conditions
                .iter()
                .any(|c| lookup_sweep_stats(&c.observables, canon).is_some())
        });
        if (in_diag || in_sweep) && seen.insert(canon.to_string()) {
            ordered.push(canon.to_string());
        }
    }
    for key in raw_diag {
        if seen.insert(key.clone()) {
            ordered.push(key);
        }
    }
    for key in raw_sweep {
        if !is_canonical_sweep_alias(&key) && seen.insert(key.clone()) {
            ordered.push(key);
        }
    }
    ordered
}

fn build_metric_for_observable(
    obs_name: &str,
    sweep_cond: Option<&SweepCondition>,
    cond_diag: Option<&ConditionDiagnosticsV2>,
    primary_column: Option<&str>,
) -> SweepConditionMetric {
    let sweep_stats = sweep_cond.and_then(|c| lookup_sweep_stats(&c.observables, obs_name));
    let mut metric = SweepConditionMetric {
        mean: sweep_stats.map(|s| s.mean),
        sem: sweep_stats.and_then(|s| s.sem),
        ..Default::default()
    };

    if let Some(cd) = cond_diag {
        if let Some(obs_diag) = cd.observables.as_ref().and_then(|m| m.get(obs_name)) {
            if metric.mean.is_none() {
                metric.mean = obs_diag.ensemble_mean;
            }
            if metric.sem.is_none() {
                metric.sem = obs_diag.ensemble_sem.or(obs_diag.within_chain_sem);
            }
            metric.rhat = obs_diag.replicas.as_ref().and_then(|r| r.rhat);
            metric.min_n_eff = min_finite_n_eff(&obs_diag.runs);
            let (warn_count, _) =
                collect_observable_warnings(&obs_diag.runs, obs_diag.replicas.as_ref(), None);
            metric.warning_count = warn_count;
        } else if primary_column == Some(obs_name) {
            if metric.mean.is_none() {
                metric.mean = cd.ensemble_mean;
            }
            if metric.sem.is_none() {
                metric.sem = cd.ensemble_sem.or(cd.within_chain_sem);
            }
            metric.rhat = cd.replicas.as_ref().and_then(|r| r.rhat);
            metric.min_n_eff = min_finite_n_eff(&cd.runs);
            let (warn_count, _) = collect_observable_warnings(&cd.runs, cd.replicas.as_ref(), None);
            metric.warning_count = warn_count;
        }
    }
    metric
}

/// Precomputes the sweep overview table rows and ordered observable selector list.
pub(super) fn build_sweep_summary_rows(
    conditions: &[BundleConditionOption],
    sweep_summary: Option<&SweepManifest>,
    diag_doc: Option<&DiagnosticsDocumentV2>,
) -> (Vec<String>, Vec<SweepConditionSummaryRow>) {
    let obs_names = collect_observable_names(sweep_summary, diag_doc);
    let primary_column = diag_doc.map(|d| d.column.as_str());
    let rows = conditions
        .iter()
        .map(|cond| {
            let sweep_cond = sweep_summary.and_then(|s| {
                s.conditions
                    .iter()
                    .find(|c| c.condition_index == cond.condition_index)
            });
            let cond_diag = diag_doc.and_then(|d| {
                d.conditions
                    .iter()
                    .find(|c| c.condition_index == cond.condition_index)
            });
            let mut metrics = BTreeMap::new();
            for obs in &obs_names {
                metrics.insert(
                    obs.clone(),
                    build_metric_for_observable(obs, sweep_cond, cond_diag, primary_column),
                );
            }
            SweepConditionSummaryRow {
                condition_index: cond.condition_index,
                params: cond.params.clone(),
                metrics,
            }
        })
        .collect();
    (obs_names, rows)
}
