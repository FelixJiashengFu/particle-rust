use std::collections::BTreeSet;

use serde_json::{json, Value};

use super::caveats::{CompatibilityWarning, RunMetadata};

/// Combines `analytics_params` and non-empty `trajectory_analyses` from a run's `provenance`
/// JSON object into a single comparable JSON value for parameter-mismatch checks.
pub(crate) fn combined_analysis_params(origin: &Value) -> Option<Value> {
    let ap = origin.get("analytics_params").filter(|v| !v.is_null());
    let ta = origin
        .get("trajectory_analyses")
        .filter(|v| !v.is_null() && !v.as_object().is_some_and(serde_json::Map::is_empty));
    match (ap, ta) {
        (Some(a), Some(t)) => Some(json!({ "analytics_params": a, "trajectory_analyses": t })),
        (Some(a), None) => Some(a.clone()),
        (None, Some(t)) => Some(json!({ "trajectory_analyses": t })),
        (None, None) => None,
    }
}

fn canonical_json_str(val: &serde_json::Value) -> String {
    serde_json::to_string(val).unwrap_or_default()
}

pub(super) fn check_within_ensemble(
    runs: &[RunMetadata],
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    if runs.len() < 2 {
        return;
    }
    let all_analyses: BTreeSet<String> = runs
        .iter()
        .filter_map(|r| r.provenance.as_ref())
        .flat_map(|p| p.trajectory_analyses.keys().cloned())
        .collect();

    for analysis in all_analyses {
        let present = runs
            .iter()
            .filter(|r| {
                r.provenance
                    .as_ref()
                    .is_some_and(|p| p.trajectory_analyses.contains_key(&analysis))
            })
            .count();
        if present > 0 && present < runs.len() {
            warnings.push(CompatibilityWarning {
                code: "within_ensemble_heterogeneity".to_string(),
                scope: label.to_string(),
                field: format!("trajectory.{analysis}"),
                message: format!(
                    "{label} runs disagree on `trajectory.{analysis}`: present in {present}/{} runs",
                    runs.len()
                ),
            });
        }
        let param_variants: BTreeSet<String> = runs
            .iter()
            .filter_map(|r| {
                r.provenance
                    .as_ref()
                    .and_then(|p| p.trajectory_analyses.get(&analysis))
                    .map(canonical_json_str)
            })
            .collect();
        if param_variants.len() > 1 {
            warnings.push(CompatibilityWarning {
                code: "within_ensemble_heterogeneity".to_string(),
                scope: label.to_string(),
                field: format!("trajectory.{analysis}.params"),
                message: format!(
                    "{label} runs disagree on `trajectory.{analysis}.params`: {} distinct parameter sets",
                    param_variants.len()
                ),
            });
        }
    }
}

pub(super) fn check_cross_ensemble(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let all_analyses: BTreeSet<String> = base_runs
        .iter()
        .chain(cand_runs.iter())
        .filter_map(|r| r.provenance.as_ref())
        .flat_map(|p| p.trajectory_analyses.keys().cloned())
        .collect();

    for analysis in all_analyses {
        let base_params: BTreeSet<String> = base_runs
            .iter()
            .filter_map(|r| {
                r.provenance
                    .as_ref()
                    .and_then(|p| p.trajectory_analyses.get(&analysis))
                    .map(canonical_json_str)
            })
            .collect();
        let cand_params: BTreeSet<String> = cand_runs
            .iter()
            .filter_map(|r| {
                r.provenance
                    .as_ref()
                    .and_then(|p| p.trajectory_analyses.get(&analysis))
                    .map(canonical_json_str)
            })
            .collect();
        if base_params != cand_params {
            warnings.push(CompatibilityWarning {
                code: "trajectory_analysis_params_mismatch".to_string(),
                scope: "cross_ensemble".to_string(),
                field: format!("trajectory.{analysis}.params"),
                message: format!(
                    "trajectory.{analysis} post-analysis parameters mismatch: baseline [{}] vs candidate [{}]",
                    base_params.into_iter().collect::<Vec<_>>().join("; "),
                    cand_params.into_iter().collect::<Vec<_>>().join("; ")
                ),
            });
        }
    }
}
