//! Numeric observable extraction and ensemble comparisons.
use crate::stats::{
    benjamini_hochberg_fdr, ensemble_stats, student_t_two_sided_p_value, welch_satterthwaite_df,
    EnsembleStats,
};
use anyhow::{bail, Result};
use serde_json::Value;
use std::collections::BTreeMap;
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

/// Extracts flat numeric observables from `thermodynamics`, `order_parameters`, `statistics`,
/// `clusters`, `materials`, `density_profile`, `velocity_histogram`, `order_history`, and
/// `trajectory` sections of a summary JSON (supporting both schema v2.0.0 and legacy pre-v2.0.0
/// summaries).
pub fn extract_numeric_observables(summary: &Value) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for section in [
        "thermodynamics",
        "order_parameters",
        "statistics",
        "clusters",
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
        || key.starts_with("materials.")
        || key.starts_with("order_history.")
        || key.starts_with("statistics.rdf_shells.")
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
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn extract_numeric_observables_skips_metadata_and_non_finite() {
        let summary = json!({
            "thermodynamics": { "temperature": 1.25, "pressure": 0.5 },
            "density_profile": { "axis": 0, "bins": 32, "species_count": 2, "segregation": 0.4 },
            "order_history": { "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.65 } },
            "statistics": { "equilibration_discard": 0.2, "msd_fit_skip": 0.3, "number_density": 0.8 },
            "ignored_section": { "value": 99.0 }
        });
        let obs = extract_numeric_observables(&summary);
        assert_eq!(obs.get("thermodynamics.temperature"), Some(&1.25));
        assert_eq!(obs.get("density_profile.segregation"), Some(&0.4));
        assert_eq!(obs.get("order_history.latest.value"), Some(&0.65));
        assert_eq!(obs.get("statistics.number_density"), Some(&0.8));
        assert!(!obs.contains_key("density_profile.axis"));
        assert!(!obs.contains_key("density_profile.bins"));
        assert!(!obs.contains_key("order_history.latest.time"));
        assert!(!obs.contains_key("statistics.equilibration_discard"));
        assert!(!obs.contains_key("ignored_section.value"));
    }

    #[test]
    fn extract_blocked_thermo_sems_filters_negative_and_missing_means() {
        let summary = json!({
            "statistics": {
                "thermo": {
                    "temperature": { "mean": 1.0, "sem": 0.03 },
                    "pressure": { "mean": 0.5, "sem": -0.01 },
                    "energy": { "mean": 2.0, "sem": 0.0 },
                    "missing_mean": { "sem": 0.05 }
                }
            }
        });
        let sems = extract_blocked_thermo_sems(&summary);
        assert_eq!(sems.get("statistics.thermo.temperature.mean"), Some(&0.03));
        assert_eq!(sems.get("statistics.thermo.energy.mean"), Some(&0.0));
        assert!(!sems.contains_key("statistics.thermo.pressure.mean"));
        assert!(!sems.contains_key("statistics.thermo.missing_mean.mean"));
    }

    #[test]
    fn compare_ensembles_handles_ensemble_blocked_mixed_and_zero_baseline() {
        let mut base_obs = BTreeMap::new();
        base_obs.insert("temp".to_string(), vec![1.0]);
        base_obs.insert("zero".to_string(), vec![0.0, 0.0]);
        base_obs.insert("only_base".to_string(), vec![5.0]);

        let mut cand_obs = BTreeMap::new();
        cand_obs.insert("temp".to_string(), vec![1.4, 1.8]);
        cand_obs.insert("zero".to_string(), vec![1.0, 1.0]);

        let mut base_blocked = BTreeMap::new();
        base_blocked.insert("temp".to_string(), vec![0.03]);
        let cand_blocked = BTreeMap::new();

        let rows =
            compare_ensembles(&base_obs, &base_blocked, &cand_obs, &cand_blocked).expect("compare");
        assert_eq!(rows.len(), 2);

        let temp = rows.iter().find(|r| r.observable == "temp").unwrap();
        assert_eq!(temp.baseline_sem_source, SemSource::BlockedSingleRun);
        assert_eq!(temp.candidate_sem_source, SemSource::Ensemble);
        assert_eq!(temp.sem_source(), "mixed");
        assert!((temp.delta - 0.6).abs() < 1e-12);
        assert!((temp.rel_delta.unwrap() - 0.6).abs() < 1e-12);
        let expected_comb = 0.03_f64.hypot(0.2);
        assert!((temp.combined_sem.unwrap() - expected_comb).abs() < 1e-12);
        assert!((temp.z_score.unwrap() - 0.6 / expected_comb).abs() < 1e-12);

        let zero = rows.iter().find(|r| r.observable == "zero").unwrap();
        assert_eq!(zero.sem_source(), "ensemble");
        assert!(zero.rel_delta.is_none());
        assert_eq!(zero.combined_sem, Some(0.0));
        assert!(zero.z_score.is_none());
    }

    #[test]
    fn compare_ensembles_rejects_overflowing_statistics() {
        let mut base_obs = BTreeMap::new();
        base_obs.insert("huge".to_string(), vec![-f64::MAX]);
        let mut cand_obs = BTreeMap::new();
        cand_obs.insert("huge".to_string(), vec![f64::MAX]);

        let err = compare_ensembles(&base_obs, &BTreeMap::new(), &cand_obs, &BTreeMap::new())
            .unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }

    #[test]
    fn extract_and_classify_trajectory_observables() {
        let summary = json!({
            "thermodynamics": { "temperature": 1.0 },
            "trajectory": {
                "structure_factor": { "k_peak": 2.4, "s_k_peak": 3.1 },
                "mixing": {
                    "mean_mixing_ratio": 0.85,
                    "final_mixing_ratio": 0.80,
                    "final_largest_domain": 12.0
                }
            }
        });
        let obs = extract_numeric_observables(&summary);
        assert_eq!(obs.get("trajectory.structure_factor.s_k_peak"), Some(&3.1));
        assert_eq!(obs.get("trajectory.structure_factor.k_peak"), Some(&2.4));
        assert_eq!(obs.get("trajectory.mixing.mean_mixing_ratio"), Some(&0.85));
        assert_eq!(obs.get("trajectory.mixing.final_mixing_ratio"), Some(&0.80));
        assert_eq!(
            classify_observable_tier("trajectory.structure_factor.s_k_peak"),
            ObservableTier::EquilibratedMean
        );
        assert_eq!(
            classify_observable_tier("trajectory.mixing.mean_mixing_ratio"),
            ObservableTier::EquilibratedMean
        );
        assert_eq!(
            classify_observable_tier("trajectory.mixing.final_mixing_ratio"),
            ObservableTier::InstantaneousFinalFrame
        );
    }
}
