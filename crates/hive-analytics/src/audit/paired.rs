//! Shared caveat and provenance auditing for paired-sweep comparisons.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::caveats::{summarize_caveats, CaveatsSummary};

use super::metadata::{raw_analytics_params_differ, RunMetadata};

/// Per-run audit input for [`audit_paired_runs`].
#[derive(Debug, Clone)]
pub struct PairedRunAuditInput {
    pub condition_index: usize,
    pub seed: u64,
    pub file: String,
    pub metadata: RunMetadata,
}

/// A single run flagged with one or more caveat or provenance issues.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlaggedRun {
    pub condition_index: usize,
    pub seed: u64,
    pub file: String,
    pub reasons: Vec<String>,
}

/// Aggregated caveat and provenance audit report for paired-sweep comparisons.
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
    #[serde(default)]
    pub kinetic_only_pressure_runs: usize,
    #[serde(default)]
    pub kinetic_only_pressure_seeds: Vec<u64>,
    pub analytics_params_mismatch: bool,
    pub analytics_params_mismatch_count: usize,
    pub analytics_params_mismatch_seeds: Vec<u64>,
    pub flagged_runs: Vec<FlaggedRun>,
}

struct PairedAuditState {
    non_canonical_seeds: BTreeSet<u64>,
    drift_significant_seeds: BTreeSet<u64>,
    drift_by_obs: BTreeMap<String, BTreeSet<u64>>,
    omitted_observables_count: usize,
    omitted_observables_seeds: BTreeSet<u64>,
    missing_caveats_seeds: BTreeSet<u64>,
    kinetic_only_pressure_runs: usize,
    kinetic_only_pressure_seeds: BTreeSet<u64>,
    analytics_params_mismatch_count: usize,
    analytics_params_mismatch_seeds: BTreeSet<u64>,
    flagged_runs: Vec<FlaggedRun>,
}

impl PairedAuditState {
    fn new() -> Self {
        let drift_by_obs = ["temperature", "kinetic", "potential", "total", "pressure"]
            .into_iter()
            .map(|k| (k.to_string(), BTreeSet::new()))
            .collect();
        Self {
            non_canonical_seeds: BTreeSet::new(),
            drift_significant_seeds: BTreeSet::new(),
            drift_by_obs,
            omitted_observables_count: 0,
            omitted_observables_seeds: BTreeSet::new(),
            missing_caveats_seeds: BTreeSet::new(),
            kinetic_only_pressure_runs: 0,
            kinetic_only_pressure_seeds: BTreeSet::new(),
            analytics_params_mismatch_count: 0,
            analytics_params_mismatch_seeds: BTreeSet::new(),
            flagged_runs: Vec::new(),
        }
    }

    fn audit_run(
        &mut self,
        run: &PairedRunAuditInput,
        reference_analytics: Option<Option<&Value>>,
    ) {
        let mut reasons = Vec::new();
        match &run.metadata.caveats {
            Some(c) => {
                if !c.canonical_fluctuations {
                    self.non_canonical_seeds.insert(run.seed);
                    if let Some(ref reason) = c.non_canonical_reason {
                        reasons.push(format!("non_canonical_fluctuations: {reason}"));
                    } else {
                        reasons.push("non_canonical_fluctuations".to_string());
                    }
                }
                if let Some(drift) = c.drift_significant {
                    let mut flagged_obs = Vec::new();
                    for (name, flag) in [
                        ("temperature", drift.temperature),
                        ("kinetic", drift.kinetic),
                        ("potential", drift.potential),
                        ("total", drift.total),
                        ("pressure", drift.pressure),
                    ] {
                        if flag {
                            self.drift_by_obs
                                .get_mut(name)
                                .expect("observable key exists")
                                .insert(run.seed);
                            flagged_obs.push(name);
                        }
                    }
                    if !flagged_obs.is_empty() {
                        self.drift_significant_seeds.insert(run.seed);
                        reasons.push(format!("drift_significant: {}", flagged_obs.join(", ")));
                    }
                }
                if !c.omitted_observables.is_empty() {
                    self.omitted_observables_count += 1;
                    self.omitted_observables_seeds.insert(run.seed);
                    reasons.push(format!(
                        "omitted_observables: {}",
                        c.omitted_observables.join(", ")
                    ));
                }
            }
            None => {
                self.missing_caveats_seeds.insert(run.seed);
                reasons.push("missing_caveats".to_string());
            }
        }
        if let Some(step) = run.metadata.kinetic_only_pressure_through_step {
            self.kinetic_only_pressure_runs += 1;
            self.kinetic_only_pressure_seeds.insert(run.seed);
            reasons.push(format!("kinetic_only_pressure: through step {step}"));
        }
        if let Some(reference) = reference_analytics {
            if raw_analytics_params_differ(run.metadata.analytics_params_raw.as_ref(), reference) {
                self.analytics_params_mismatch_count += 1;
                self.analytics_params_mismatch_seeds.insert(run.seed);
                reasons.push("analytics_params_mismatch".to_string());
            }
        }
        if !reasons.is_empty() {
            self.flagged_runs.push(FlaggedRun {
                condition_index: run.condition_index,
                seed: run.seed,
                file: run.file.clone(),
                reasons,
            });
        }
    }
}

/// Audits a set of paired-sweep runs using the same caveat, kinetic-only pressure, and 14-field
/// `AnalyticsParams` rules enforced by `compare`.
pub fn audit_paired_runs(runs: &[&PairedRunAuditInput]) -> PairedCaveatsReport {
    let summary = summarize_caveats(runs.iter().map(|r| r.metadata.caveats.as_ref()));
    let reference_analytics = runs
        .first()
        .map(|r| r.metadata.analytics_params_raw.as_ref());

    let mut state = PairedAuditState::new();
    for run in runs {
        state.audit_run(run, reference_analytics);
    }

    let missing_caveats_count = summary.missing_caveats_runs;
    let analytics_params_mismatch = state.analytics_params_mismatch_count > 0;
    let has_caveats = !state.flagged_runs.is_empty();

    PairedCaveatsReport {
        summary,
        has_caveats,
        non_canonical_seeds: state.non_canonical_seeds.into_iter().collect(),
        drift_significant_seeds: state.drift_significant_seeds.into_iter().collect(),
        drift_significant_by_observable: state
            .drift_by_obs
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        omitted_observables_count: state.omitted_observables_count,
        omitted_observables_seeds: state.omitted_observables_seeds.into_iter().collect(),
        missing_caveats_count,
        missing_caveats_seeds: state.missing_caveats_seeds.into_iter().collect(),
        kinetic_only_pressure_runs: state.kinetic_only_pressure_runs,
        kinetic_only_pressure_seeds: state.kinetic_only_pressure_seeds.into_iter().collect(),
        analytics_params_mismatch,
        analytics_params_mismatch_count: state.analytics_params_mismatch_count,
        analytics_params_mismatch_seeds: state
            .analytics_params_mismatch_seeds
            .into_iter()
            .collect(),
        flagged_runs: state.flagged_runs,
    }
}
