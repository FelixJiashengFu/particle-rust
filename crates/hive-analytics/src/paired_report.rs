//! Shared power diagnostics, versioned paired-sweep report schema, and table formatters.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::audit::format_reliability_warnings;
use crate::caveats::{summarize_caveats, CaveatsSummary};
use crate::comparison::ObservableTier;
use crate::export::format_csv_field;
use crate::pipeline::ExportCaveats;
use crate::stats::sign_test;
use crate::sweep::{FailedRun, PairedObservation, PairedSummary, SweepParams};

/// Current JSON schema version for unified `paired-sweep` reports.
pub const PAIRED_SWEEP_SCHEMA_VERSION: u32 = 2;

/// Minimum seed count required for a two-sided exact sign test to reach `p < 0.05` (`2^(1-6) = 0.03125`).
pub const MIN_SEEDS_FOR_SIGN_TEST_POWER: usize = 6;

/// Sample-size and multiple-testing power diagnostics shared across `lab` and `paired-sweep`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerDiagnostics {
    pub seed_count: usize,
    pub min_sign_test_p: Option<f64>,
    pub low_seed_power: bool,
    pub comparisons_tested: usize,
    pub multiple_testing: bool,
    pub warnings: Vec<String>,
}

impl PowerDiagnostics {
    /// Builds power diagnostics from the replicate seed count and number of tested comparisons.
    pub fn from_counts(seed_count: usize, comparisons_tested: usize) -> Self {
        let low_seed_power = seed_count < MIN_SEEDS_FOR_SIGN_TEST_POWER;
        let multiple_testing = comparisons_tested > 1;
        let mut warnings = Vec::new();
        if low_seed_power {
            warnings.push("low_seed_power".to_owned());
        }
        if multiple_testing {
            warnings.push("multiple_testing".to_owned());
        }
        Self {
            seed_count,
            min_sign_test_p: sign_test(seed_count, 0),
            low_seed_power,
            comparisons_tested,
            multiple_testing,
            warnings,
        }
    }
}

/// Individual run caveat metadata collected while loading a sweep condition.
#[derive(Debug, Clone)]
pub struct RunCaveatRecord {
    pub condition_index: usize,
    pub seed: u64,
    pub file: String,
    pub caveats: Option<ExportCaveats>,
    pub analytics_params: Option<Value>,
}

/// One individual sweep run flagged during caveat auditing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlaggedRun {
    pub condition_index: usize,
    pub seed: u64,
    pub file: String,
    pub reasons: Vec<String>,
}

/// Detailed caveat audit for a paired-sweep comparison or overall batch report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairedCaveatsReport {
    #[serde(flatten)]
    pub summary: CaveatsSummary,
    pub has_caveats: bool,
    pub non_canonical_seeds: Vec<u64>,
    pub drift_significant_seeds: Vec<u64>,
    pub drift_significant_by_observable: BTreeMap<String, Vec<u64>>,
    pub omitted_observables_count: usize,
    pub omitted_observables_seeds: Vec<u64>,
    pub missing_caveats_count: usize,
    pub missing_caveats_seeds: Vec<u64>,
    pub analytics_params_mismatch: bool,
    pub analytics_params_mismatch_count: usize,
    pub analytics_params_mismatch_seeds: Vec<u64>,
    pub flagged_runs: Vec<FlaggedRun>,
}

/// Aggregates per-run caveat records into a [`PairedCaveatsReport`], flagging runs that omit
/// `caveats` metadata with `"missing_caveats"`. `unconverged` names the observables that are not
/// converged across the replicas of a compared condition.
pub fn aggregate_paired_caveats(
    runs: &[&RunCaveatRecord],
    unconverged: BTreeSet<String>,
) -> PairedCaveatsReport {
    let mut summary = summarize_caveats(runs.iter().map(|r| r.caveats.as_ref()));
    summary.unconverged_observables = unconverged.into_iter().collect();

    let mut non_canonical_seeds = BTreeSet::new();
    let mut drift_significant_seeds = BTreeSet::new();
    let mut drift_by_obs: BTreeMap<String, BTreeSet<u64>> =
        ["temperature", "kinetic", "potential", "total", "pressure"]
            .into_iter()
            .map(|k| (k.to_string(), BTreeSet::new()))
            .collect();

    let mut omitted_observables_count = 0usize;
    let mut omitted_observables_seeds = BTreeSet::new();
    let mut missing_caveats_seeds = BTreeSet::new();

    let reference_analytics_params = runs.first().map(|r| &r.analytics_params);
    let mut analytics_params_mismatch_count = 0usize;
    let mut analytics_params_mismatch_seeds = BTreeSet::new();
    let mut flagged_runs = Vec::new();

    for run in runs {
        let mut reasons = Vec::new();
        match &run.caveats {
            Some(c) => {
                if c.health.instability.is_some() {
                    reasons.push("unstable".to_string());
                }
                if c.health.temperature_off_target {
                    reasons.push("temperature_off_target".to_string());
                }
                if !c.canonical_fluctuations {
                    non_canonical_seeds.insert(run.seed);
                    if let Some(ref reason) = c.non_canonical_reason {
                        reasons.push(format!("non_canonical_fluctuations: {reason}"));
                    } else {
                        reasons.push("non_canonical_fluctuations".to_string());
                    }
                }
                if let Some(drift) = c.drift_significant {
                    let flagged_obs: Vec<&str> = drift.flagged().collect();
                    for name in &flagged_obs {
                        let seeds = drift_by_obs.entry((*name).to_string()).or_default();
                        seeds.insert(run.seed);
                    }
                    if !flagged_obs.is_empty() {
                        drift_significant_seeds.insert(run.seed);
                        reasons.push(format!("drift_significant: {}", flagged_obs.join(", ")));
                    }
                } else {
                    reasons.push("drift_not_tested".to_string());
                }
                if !c.omitted_observables.is_empty() {
                    omitted_observables_count += 1;
                    omitted_observables_seeds.insert(run.seed);
                    reasons.push(format!(
                        "omitted_observables: {}",
                        c.omitted_observables.join(", ")
                    ));
                }
            }
            None => {
                missing_caveats_seeds.insert(run.seed);
                reasons.push("missing_caveats".to_string());
            }
        }
        if let Some(reference) = reference_analytics_params {
            if &run.analytics_params != reference {
                analytics_params_mismatch_count += 1;
                analytics_params_mismatch_seeds.insert(run.seed);
                reasons.push("analytics_params_mismatch".to_string());
            }
        }
        if !reasons.is_empty() {
            flagged_runs.push(FlaggedRun {
                condition_index: run.condition_index,
                seed: run.seed,
                file: run.file.clone(),
                reasons,
            });
        }
    }

    let missing_caveats_count = summary.missing_caveats_runs;
    let analytics_params_mismatch = analytics_params_mismatch_count > 0;
    let has_caveats = !flagged_runs.is_empty() || !summary.unconverged_observables.is_empty();

    PairedCaveatsReport {
        summary,
        has_caveats,
        non_canonical_seeds: non_canonical_seeds.into_iter().collect(),
        drift_significant_seeds: drift_significant_seeds.into_iter().collect(),
        drift_significant_by_observable: drift_by_obs
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        omitted_observables_count,
        omitted_observables_seeds: omitted_observables_seeds.into_iter().collect(),
        missing_caveats_count,
        missing_caveats_seeds: missing_caveats_seeds.into_iter().collect(),
        analytics_params_mismatch,
        analytics_params_mismatch_count,
        analytics_params_mismatch_seeds: analytics_params_mismatch_seeds.into_iter().collect(),
        flagged_runs,
    }
}

/// Paired summary statistics enriched with Holm-Bonferroni and Benjamini-Hochberg adjusted p-values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedComparisonSummary {
    #[serde(flatten)]
    pub stats: PairedSummary,
    pub sign_test_p_adjusted: Option<f64>,
    pub sign_test_p_holm: Option<f64>,
    pub sign_test_p_bh: Option<f64>,
    pub t_test_p_adjusted: Option<f64>,
    pub t_test_p_holm: Option<f64>,
    pub t_test_p_bh: Option<f64>,
}

/// One condition-metric comparison entry inside a v2 paired-sweep report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedComparisonEntry {
    pub metric: String,
    pub observable_tier: ObservableTier,
    /// Length of the runs of the candidate.
    pub steps: u64,
    /// Length of the runs of the baseline, if it is another one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_steps: Option<u64>,
    pub baseline_condition: usize,
    pub candidate_condition: usize,
    pub baseline_params: SweepParams,
    pub candidate_params: SweepParams,
    pub summary: PairedComparisonSummary,
    pub pairs: Vec<PairedObservation>,
    pub caveats: PairedCaveatsReport,
}

/// Unified versioned (v2) JSON report emitted by both single and batch `paired-sweep` runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedSweepV2Report {
    pub schema_version: u32,
    /// Length of the runs of the baseline.
    pub steps: u64,
    pub baseline_condition: usize,
    pub baseline_params: SweepParams,
    pub metrics: Vec<String>,
    pub candidate_conditions: Vec<usize>,
    pub comparison_count: usize,
    pub p_adjust_method: String,
    pub power: PowerDiagnostics,
    pub caveats: PairedCaveatsReport,
    pub skipped_metrics: Vec<String>,
    /// Runs that kept a condition out of a comparison of all conditions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_runs: Vec<FailedRun>,
    pub comparisons: Vec<PairedComparisonEntry>,
}

fn format_params_inline(params: &SweepParams) -> String {
    params
        .iter()
        .map(|(k, v)| match v {
            Value::String(s) => format!("{k}={s}"),
            other => format!("{k}={other}"),
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn format_opt_f64(val: Option<f64>, precision: usize) -> String {
    val.filter(|v| v.is_finite())
        .map(|v| format!("{v:.precision$}"))
        .unwrap_or_default()
}

fn format_opt_p_md(val: Option<f64>) -> String {
    match val.filter(|v| v.is_finite()) {
        Some(v) if v < 1e-4 && v > 0.0 => format!("{v:.2e}"),
        Some(v) => format!("{v:.4}"),
        None => "—".to_owned(),
    }
}

fn summarize_caveat_reasons(caveats: &PairedCaveatsReport) -> String {
    if !caveats.has_caveats {
        return String::new();
    }
    let mut unique = BTreeSet::new();
    for flagged in &caveats.flagged_runs {
        for reason in &flagged.reasons {
            unique.insert(reason.as_str());
        }
    }
    let unconverged = &caveats.summary.unconverged_observables;
    let disagreement = format!("unconverged_observables: {}", unconverged.join(", "));
    if !unconverged.is_empty() {
        unique.insert(&disagreement);
    }
    unique.into_iter().collect::<Vec<_>>().join("; ")
}

fn escape_md_cell(raw: &str) -> String {
    raw.replace('\\', "\\\\")
        .replace('|', "\\|")
        .replace(['\n', '\r'], " ")
}

/// Renders a v2 paired-sweep report as an RFC 4180 CSV table with formula neutralization.
pub fn format_paired_sweep_csv(report: &PairedSweepV2Report) -> String {
    let mut out = String::new();
    out.push_str(
        "baseline_condition,candidate_condition,candidate_params,metric,observable_tier,n,mean_delta,median_delta,sd_delta,sem_delta,ci95_low,ci95_high,t_stat,t_df,t_test_p,t_test_p_adjusted,t_test_p_holm,t_test_p_bh,positive,negative,ties,sign_test_p,sign_test_p_adjusted,sign_test_p_holm,sign_test_p_bh,has_caveats,caveat_reasons\n",
    );
    for comp in &report.comparisons {
        let s = &comp.summary;
        let st = &s.stats;
        let params_cell = format_csv_field(&format_params_inline(&comp.candidate_params));
        let metric_cell = format_csv_field(&comp.metric);
        let caveat_reasons = format_csv_field(&summarize_caveat_reasons(&comp.caveats));
        let ci_low = format_opt_f64(st.ci95.map(|c| c[0]), 8);
        let ci_high = format_opt_f64(st.ci95.map(|c| c[1]), 8);
        out.push_str(&format!(
            "{},{},{},{},{},{},{:.8},{:.8},{:.8},{:.8},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            comp.baseline_condition,
            comp.candidate_condition,
            params_cell,
            metric_cell,
            comp.observable_tier.as_str(),
            st.n,
            st.mean_delta,
            st.median_delta,
            st.sd_delta,
            st.sem_delta,
            ci_low,
            ci_high,
            format_opt_f64(st.t_stat, 6),
            st.t_df,
            format_opt_f64(st.t_test_p, 8),
            format_opt_f64(s.t_test_p_adjusted, 8),
            format_opt_f64(s.t_test_p_holm, 8),
            format_opt_f64(s.t_test_p_bh, 8),
            st.positive,
            st.negative,
            st.ties,
            format_opt_f64(st.sign_test_p, 8),
            format_opt_f64(s.sign_test_p_adjusted, 8),
            format_opt_f64(s.sign_test_p_holm, 8),
            format_opt_f64(s.sign_test_p_bh, 8),
            comp.caveats.has_caveats,
            caveat_reasons,
        ));
    }
    out
}

/// Names the candidates whose runs are not as long as those of the baseline.
fn candidate_steps_line(report: &PairedSweepV2Report) -> String {
    let others: BTreeMap<usize, u64> = (report.comparisons.iter())
        .filter(|comp| comp.baseline_steps.is_some())
        .map(|comp| (comp.candidate_condition, comp.steps))
        .collect();
    if others.is_empty() {
        return String::new();
    }
    let list = others
        .iter()
        .map(|(index, steps)| format!("`{index}`: `{steps}`"));
    let list = Vec::from_iter(list).join(", ");
    format!("- **Steps of the candidates**: {list}\n")
}

/// Renders a v2 paired-sweep report as a GitHub-flavored Markdown report with an escaped summary table.
pub fn format_paired_sweep_markdown(report: &PairedSweepV2Report) -> String {
    let mut md = String::new();
    md.push_str("# Paired Sweep Comparison\n\n");
    md.push_str(&format!(
        "- **Schema version**: `{}`\n",
        report.schema_version
    ));
    md.push_str(&format!("- **Steps**: `{}`\n", report.steps));
    md.push_str(&candidate_steps_line(report));
    let base_params = format_params_inline(&report.baseline_params);
    if base_params.is_empty() {
        md.push_str(&format!(
            "- **Baseline condition**: `{}`\n",
            report.baseline_condition
        ));
    } else {
        md.push_str(&format!(
            "- **Baseline condition**: `{}` ({})\n",
            report.baseline_condition,
            escape_md_cell(&base_params)
        ));
    }
    md.push_str(&format!(
        "- **Comparisons**: `{}` (`p_adjust={}`)\n",
        report.comparison_count, report.p_adjust_method
    ));
    let min_p = format_opt_p_md(report.power.min_sign_test_p);
    let warnings = if report.power.warnings.is_empty() {
        "none".to_owned()
    } else {
        report.power.warnings.join(", ")
    };
    md.push_str(&format!(
        "- **Power**: `seed_count={}`, `min_sign_test_p={min_p}`, `low_seed_power={}`, `warnings=[{warnings}]`\n",
        report.power.seed_count, report.power.low_seed_power
    ));
    md.push_str(&format!(
        "- **Caveats**: `has_caveats={}`, `flagged_runs={}`\n",
        report.caveats.has_caveats,
        report.caveats.flagged_runs.len()
    ));
    for line in format_reliability_warnings("compared runs", &report.caveats.summary) {
        md.push_str(&format!("- **Warning**: {}\n", escape_md_cell(&line)));
    }
    if !report.skipped_metrics.is_empty() {
        md.push_str(&format!(
            "- **Skipped metrics** (partial availability): {}\n",
            report
                .skipped_metrics
                .iter()
                .map(|m| format!("`{}`", escape_md_cell(m)))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    md.push('\n');
    md.push_str("| Candidate | Metric | Tier | n | Mean Δ | SEM | 95% CI | t (df) | t p | t p (adj) | Sign p | Sign p (adj) | Caveats |\n");
    md.push_str(
        "| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n",
    );
    for comp in &report.comparisons {
        let s = &comp.summary;
        let st = &s.stats;
        let ci_str = match st.ci95 {
            Some([lo, hi]) => format!("[{lo:+.4}, {hi:+.4}]"),
            None => "—".to_owned(),
        };
        let t_str = match st.t_stat {
            Some(t) => format!("{t:+.3} ({})", st.t_df),
            None => format!("— ({})", st.t_df),
        };
        let caveat_cell = if comp.caveats.has_caveats {
            let reasons = summarize_caveat_reasons(&comp.caveats);
            if reasons.is_empty() {
                "flagged".to_owned()
            } else {
                escape_md_cell(&reasons)
            }
        } else {
            "clean".to_owned()
        };
        md.push_str(&format!(
            "| `{}` | `{}` | `{}` | {} | {:+.4} | {:.4} | {} | {} | {} | {} | {} | {} | {} |\n",
            comp.candidate_condition,
            escape_md_cell(&comp.metric),
            comp.observable_tier.as_str(),
            st.n,
            st.mean_delta,
            st.sem_delta,
            ci_str,
            t_str,
            format_opt_p_md(st.t_test_p),
            format_opt_p_md(s.t_test_p_adjusted),
            format_opt_p_md(st.sign_test_p),
            format_opt_p_md(s.sign_test_p_adjusted),
            caveat_cell,
        ));
    }
    md
}
