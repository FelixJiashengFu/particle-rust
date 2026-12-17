//! Numeric observable extraction and ensemble comparisons.
use crate::stats::{
    benjamini_hochberg_fdr, ensemble_stats, student_t_two_sided_p_value, welch_satterthwaite_df,
    EnsembleStats,
};
use anyhow::{bail, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
fn collect_numeric_leaves(prefix: &str, val: &Value, out: &mut BTreeMap<String, f64>) {
    match val {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if f.is_finite() {
                    out.insert(prefix.to_string(), f);
                }
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                // Skip non-observable metadata keys across summary sections
                if matches!(
                    k.as_str(),
                    "equilibration_discard"
                        | "msd_fit_skip"
                        | "samples_recorded"
                        | "n"
                        | "per_species_msqv"
                        | "size_histogram"
                        | "species_a"
                        | "species_b"
                        | "axis_min"
                        | "axis_length"
                        | "species_a_id"
                        | "species_b_id"
                        | "cutoff"
                        | "axis"
                        | "bins"
                        | "species_count"
                        | "time"
                ) {
                    continue;
                }
                let child = format!("{prefix}.{k}");
                collect_numeric_leaves(&child, v, out);
            }
        }
        _ => {}
    }
}

fn unique_pair_label(base: String, used: &mut BTreeSet<String>) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 2usize;
    loop {
        let candidate = format!("{base}#{suffix}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        suffix += 1;
    }
}

fn species_label_from_entry(
    entry: &Value,
    name_key: &str,
    id_key: &str,
    legacy_key: &str,
) -> Option<String> {
    if let Some(name) = entry
        .get(name_key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(name.to_string());
    }
    for key in [id_key, legacy_key] {
        if let Some(v) = entry.get(key) {
            if let Some(id) = v.as_u64() {
                return Some(id.to_string());
            }
            if let Some(id) = v.as_i64() {
                return Some(id.to_string());
            }
            if let Some(s) = v.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn extract_bonds_per_pair(summary: &Value, out: &mut BTreeMap<String, f64>) {
    let Some(entries) = summary
        .get("bonds")
        .and_then(|b| b.get("per_pair"))
        .and_then(Value::as_array)
    else {
        return;
    };
    let mut used_labels = BTreeSet::new();
    for (idx, entry) in entries.iter().enumerate() {
        if !entry.is_object() {
            continue;
        }
        let base = entry
            .get("pair")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("pair_{idx}"));
        let label = unique_pair_label(base, &mut used_labels);
        collect_numeric_leaves(&format!("bonds.per_pair.{label}"), entry, out);
    }
}

fn extract_materials_pairs(summary: &Value, out: &mut BTreeMap<String, f64>) {
    let Some(entries) = summary.get("materials_pairs").and_then(Value::as_array) else {
        return;
    };
    let mut used_labels = BTreeSet::new();
    for (idx, entry) in entries.iter().enumerate() {
        if !entry.is_object() {
            continue;
        }
        let a = species_label_from_entry(entry, "species_a_name", "species_a_id", "species_a");
        let b = species_label_from_entry(entry, "species_b_name", "species_b_id", "species_b");
        let base = match (a, b) {
            (Some(sa), Some(sb)) => format!("{sa}-{sb}"),
            (Some(sa), None) => format!("{sa}-unknown"),
            (None, Some(sb)) => format!("unknown-{sb}"),
            (None, None) => format!("pair_{idx}"),
        };
        let label = unique_pair_label(base, &mut used_labels);
        collect_numeric_leaves(&format!("materials_pairs.{label}"), entry, out);
    }
}

/// Extracts flat numeric observables from `thermodynamics`, `order_parameters`, `statistics`,
/// `clusters`, `bonds` (including pair-keyed `bonds.per_pair`), `materials`, pair-keyed
/// `materials_pairs`, `density_profile`, `velocity_histogram`, `order_history`, and
/// `trajectory` sections of a summary JSON (supporting both schema v2.0.0 and legacy pre-v2.0.0
/// summaries).
pub fn extract_numeric_observables(summary: &Value) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for section in [
        "thermodynamics",
        "order_parameters",
        "statistics",
        "clusters",
        "bonds",
        "materials",
        "density_profile",
        "velocity_histogram",
        "order_history",
        "trajectory",
    ] {
        if let Some(val) = summary.get(section) {
            collect_numeric_leaves(section, val, &mut out);
        }
    }
    extract_bonds_per_pair(summary, &mut out);
    extract_materials_pairs(summary, &mut out);
    out
}

/// Extracts finite, non-negative blocked SEMs from `statistics.thermo.<metric>.sem`
/// keyed by the corresponding thermodynamic mean observable `statistics.thermo.<metric>.mean`.
pub fn extract_blocked_thermo_sems(summary: &Value) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    let Some(thermo) = summary
        .get("statistics")
        .and_then(|s| s.get("thermo"))
        .and_then(Value::as_object)
    else {
        return out;
    };
    for (metric, stats) in thermo {
        let Some(obj) = stats.as_object() else {
            continue;
        };
        let has_finite_mean = obj
            .get("mean")
            .and_then(Value::as_f64)
            .is_some_and(f64::is_finite);
        if !has_finite_mean {
            continue;
        }
        if let Some(sem) = obj.get("sem").and_then(Value::as_f64) {
            if sem.is_finite() && sem >= 0.0 {
                out.insert(format!("statistics.thermo.{metric}.mean"), sem);
            }
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SemSource {
    Ensemble,
    BlockedSingleRun,
    Unavailable,
}

impl SemSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ensemble => "ensemble",
            Self::BlockedSingleRun => "blocked_single_run",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservableTier {
    EquilibratedMean,
    InstantaneousFinalFrame,
    Diagnostic,
}

impl ObservableTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EquilibratedMean => "equilibrated_mean",
            Self::InstantaneousFinalFrame => "instantaneous_final_frame",
            Self::Diagnostic => "diagnostic",
        }
    }
}

pub fn classify_observable_tier(key: &str) -> ObservableTier {
    if key.starts_with("statistics.thermo.") {
        if key.ends_with(".mean") || key == "statistics.thermo.cv_per_particle" {
            ObservableTier::EquilibratedMean
        } else {
            ObservableTier::Diagnostic
        }
    } else if key.starts_with("statistics.diffusion.") {
        if matches!(
            key,
            "statistics.diffusion.d" | "statistics.diffusion.alpha" | "statistics.diffusion.slope"
        ) {
            ObservableTier::EquilibratedMean
        } else {
            ObservableTier::Diagnostic
        }
    } else if key.starts_with("trajectory.") {
        if key.starts_with("trajectory.mixing.final_") {
            ObservableTier::InstantaneousFinalFrame
        } else {
            ObservableTier::EquilibratedMean
        }
    } else if let Some(rest) = key.strip_prefix("statistics.per_species_diffusion.") {
        if rest.rsplit_once('.').is_some_and(|(species, field)| {
            !species.is_empty() && matches!(field, "d" | "alpha" | "slope")
        }) {
            ObservableTier::EquilibratedMean
        } else {
            ObservableTier::Diagnostic
        }
    } else if key.starts_with("order_history.stats.") {
        if key == "order_history.stats.mean" {
            ObservableTier::EquilibratedMean
        } else {
            ObservableTier::Diagnostic
        }
    } else if key == "statistics.number_density"
        || matches!(
            key,
            "order_parameters.cutoff_used" | "order_parameters.qualified_fraction"
        )
    {
        ObservableTier::Diagnostic
    } else if key.starts_with("thermodynamics.")
        || key.starts_with("order_parameters.")
        || key.starts_with("density_profile.")
        || key.starts_with("velocity_histogram.")
        || key.starts_with("clusters.")
        || key.starts_with("bonds.")
        || key.starts_with("materials.")
        || key.starts_with("materials_pairs.")
        || key.starts_with("order_history.latest.")
        || key.starts_with("statistics.rdf_shells.")
        || key.starts_with("statistics.pair_rdf_shells.")
        || key.starts_with("statistics.structure_factor_peak.")
    {
        ObservableTier::InstantaneousFinalFrame
    } else {
        ObservableTier::Diagnostic
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ComparisonStats {
    pub n: usize,
    pub mean: f64,
    pub std: Option<f64>,
    pub sem: Option<f64>,
    pub min: f64,
    pub max: f64,
}

impl ComparisonStats {
    pub fn from_runs(stats: EnsembleStats, blocked: Option<&[f64]>) -> (Self, SemSource) {
        let (sem, source) = if stats.n > 1 {
            (stats.sem, SemSource::Ensemble)
        } else if let Some([sem]) = blocked {
            (Some(*sem), SemSource::BlockedSingleRun)
        } else {
            (None, SemSource::Unavailable)
        };
        (
            Self {
                n: stats.n,
                mean: stats.mean,
                std: stats.std,
                min: stats.min,
                max: stats.max,
                sem,
            },
            source,
        )
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ObservableComparison {
    pub observable: String,
    pub baseline: ComparisonStats,
    pub candidate: ComparisonStats,
    pub delta: f64,
    pub rel_delta: Option<f64>,
    pub combined_sem: Option<f64>,
    pub z_score: Option<f64>,
    pub welch_df: Option<f64>,
    pub p_value: Option<f64>,
    pub fdr_q_value: Option<f64>,
    pub observable_tier: ObservableTier,
    pub baseline_sem_source: SemSource,
    pub candidate_sem_source: SemSource,
}

impl ObservableComparison {
    pub fn sem_source(&self) -> &'static str {
        if self.baseline_sem_source == self.candidate_sem_source {
            self.baseline_sem_source.as_str()
        } else {
            "mixed"
        }
    }
}

/// Computes deltas, relative deltas, combined SEMs, and z-scores across shared observables
/// between baseline and candidate ensembles.
pub fn compare_ensembles(
    baseline_obs: &BTreeMap<String, Vec<f64>>,
    baseline_blocked_sems: &BTreeMap<String, Vec<f64>>,
    candidate_obs: &BTreeMap<String, Vec<f64>>,
    candidate_blocked_sems: &BTreeMap<String, Vec<f64>>,
) -> Result<Vec<ObservableComparison>> {
    let mut rows = Vec::new();
    for (key, b_vals) in baseline_obs {
        let Some(c_vals) = candidate_obs.get(key) else {
            continue;
        };
        let (Some(b_st), Some(c_st)) = (ensemble_stats(b_vals), ensemble_stats(c_vals)) else {
            continue;
        };
        if ![b_st.mean, c_st.mean]
            .into_iter()
            .chain(b_st.std)
            .chain(b_st.sem)
            .chain(c_st.std)
            .chain(c_st.sem)
            .all(f64::is_finite)
        {
            bail!("Comparison statistics overflow for observable `{key}`.");
        }
        let (b_st, baseline_sem_source) =
            ComparisonStats::from_runs(b_st, baseline_blocked_sems.get(key).map(Vec::as_slice));
        let (c_st, candidate_sem_source) =
            ComparisonStats::from_runs(c_st, candidate_blocked_sems.get(key).map(Vec::as_slice));
        let delta = c_st.mean - b_st.mean;
        let rel_delta = if b_st.mean.abs() > 1e-12 {
            Some(delta / b_st.mean.abs())
        } else {
            None
        };
        let combined_sem = b_st.sem.zip(c_st.sem).map(|(a, b)| a.hypot(b));
        let z_score = combined_sem.filter(|&v| v > 0.0).map(|v| delta / v);
        let (welch_df, p_value) = if baseline_sem_source == SemSource::Ensemble
            && candidate_sem_source == SemSource::Ensemble
        {
            let df = b_st
                .std
                .zip(c_st.std)
                .and_then(|(sb, sc)| welch_satterthwaite_df(sb, b_st.n, sc, c_st.n));
            let p = z_score
                .zip(df)
                .and_then(|(t, nu)| student_t_two_sided_p_value(t, nu));
            (df, p)
        } else {
            (None, None)
        };
        if !delta.is_finite()
            || [rel_delta, combined_sem, z_score, welch_df, p_value]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            bail!("Comparison statistics overflow for observable `{key}`.");
        }
        rows.push(ObservableComparison {
            observable: key.clone(),
            baseline: b_st,
            candidate: c_st,
            delta,
            rel_delta,
            combined_sem,
            z_score,
            welch_df,
            p_value,
            fdr_q_value: None,
            observable_tier: classify_observable_tier(key),
            baseline_sem_source,
            candidate_sem_source,
        });
    }
    if rows.is_empty() {
        bail!("No shared numeric observables found between baseline and candidate summaries.");
    }
    let p_values: Vec<Option<f64>> = rows.iter().map(|r| r.p_value).collect();
    let q_values = benjamini_hochberg_fdr(&p_values);
    for (row, q) in rows.iter_mut().zip(q_values) {
        row.fdr_q_value = q;
    }

    Ok(rows)
}

#[cfg(test)]
mod tests;
