//! Ensemble compatibility validation and caveat warning formatting.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::caveats::{summarize_caveats, CaveatsSummary};

use super::metadata::{format_float_list, unique_floats, RunMetadata};
use super::params_checks::{
    check_cross_analytics_params, check_cross_float_param, check_cross_materials,
    check_within_analytics_params, check_within_materials,
};
use super::protocol::check_within_protocol;

/// Structured compatibility warning emitted during ensemble comparison auditing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompatibilityWarning {
    pub code: String,
    pub scope: String,
    pub field: String,
    pub message: String,
}

/// Complete audit diagnostics for a baseline-vs-candidate ensemble comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComparisonDiagnostics {
    pub compatibility_warnings: Vec<CompatibilityWarning>,
    pub baseline_caveats: CaveatsSummary,
    pub candidate_caveats: CaveatsSummary,
    #[serde(skip)]
    pub caveat_warnings: Vec<String>,
}

impl ComparisonDiagnostics {
    /// Returns an empty, warning-free diagnostics record (useful for tests or clean defaults).
    pub fn empty() -> Self {
        Self {
            compatibility_warnings: Vec::new(),
            baseline_caveats: summarize_caveats([]),
            candidate_caveats: summarize_caveats([]),
            caveat_warnings: Vec::new(),
        }
    }

    pub fn has_issues(&self) -> bool {
        !self.compatibility_warnings.is_empty() || !self.caveat_warnings.is_empty()
    }

    /// Formats all compatibility and caveat issues into concise `[code] message` strings.
    pub fn strict_failure_reasons(&self) -> Vec<String> {
        let mut reasons: Vec<String> = self
            .compatibility_warnings
            .iter()
            .map(|w| format!("[{}] {}", w.code, w.message))
            .collect();
        reasons.extend(self.caveat_warnings.iter().map(|m| format!("[caveat] {m}")));
        reasons
    }

    /// Returns a single-line semicolon-joined summary of all active diagnostics (empty when clean).
    pub fn diagnostics_summary(&self) -> String {
        self.strict_failure_reasons().join("; ")
    }
}

pub(super) fn push_het(
    warnings: &mut Vec<CompatibilityWarning>,
    label: &str,
    field: &str,
    detail: String,
) {
    warnings.push(CompatibilityWarning {
        code: "within_ensemble_heterogeneity".to_string(),
        scope: label.to_string(),
        field: field.to_string(),
        message: format!("{label} runs disagree on `{field}`: {detail}"),
    });
}

pub(super) fn push_cross(
    warnings: &mut Vec<CompatibilityWarning>,
    code: &str,
    field: &str,
    message: String,
) {
    warnings.push(CompatibilityWarning {
        code: code.to_string(),
        scope: "cross_ensemble".to_string(),
        field: field.to_string(),
        message,
    });
}

/// Checks within-ensemble provenance completeness and parameter homogeneity across runs.
/// `pool_conditions` says that the runs belong to different conditions on purpose.
pub fn check_within_ensemble_heterogeneity(
    runs: &[RunMetadata],
    label: &str,
    pool_conditions: bool,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let missing_prov = runs.iter().filter(|r| r.provenance.is_none()).count();
    if missing_prov > 0 {
        warnings.push(CompatibilityWarning {
            code: "unverified_provenance".to_string(),
            scope: label.to_string(),
            field: "provenance".to_string(),
            message: format!(
                "{label}: {missing_prov}/{} run(s) omit `provenance` metadata (legacy pre-v2.0.0 summary); compatibility cannot be fully verified",
                runs.len()
            ),
        });
    }

    if runs.len() < 2 {
        return;
    }

    let kinetic_only_count = runs
        .iter()
        .filter(|r| r.kinetic_only_pressure_through_step.is_some())
        .count();
    if kinetic_only_count > 0 && kinetic_only_count < runs.len() {
        push_het(
            warnings,
            label,
            "kinetic_only_pressure_through_step",
            format!(
                "{kinetic_only_count}/{} run(s) use kinetic-only pressure (trajectory hydration) while {}/{} use full virial pressure",
                runs.len(),
                runs.len() - kinetic_only_count,
                runs.len()
            ),
        );
    }

    let schemas: BTreeSet<String> = runs
        .iter()
        .map(|r| {
            r.schema_version
                .clone()
                .unwrap_or_else(|| "<legacy>".to_string())
        })
        .collect();
    if schemas.len() > 1 {
        push_het(
            warnings,
            label,
            "schema_version",
            schemas.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let presets: BTreeSet<String> = runs
        .iter()
        .filter(|r| r.provenance.is_some())
        .map(|r| r.preset_id().unwrap_or("<custom>").to_string())
        .collect();
    if presets.len() > 1 {
        push_het(
            warnings,
            label,
            "preset_id",
            presets.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let dts = unique_floats(runs.iter().filter_map(RunMetadata::dt));
    if dts.len() > 1 {
        push_het(warnings, label, "dt", format_float_list(&dts));
    }

    check_within_protocol(runs, label, pool_conditions, warnings);
    check_within_analytics_params(runs, label, warnings);
    check_within_materials(runs, label, warnings);
}

/// Validates within-ensemble and cross-ensemble compatibility across baseline and candidate runs.
pub fn check_compatibility(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    pool_conditions: bool,
) -> Vec<CompatibilityWarning> {
    let mut warnings = Vec::new();
    for (runs, label) in [(base_runs, "baseline"), (cand_runs, "candidate")] {
        check_within_ensemble_heterogeneity(runs, label, pool_conditions, &mut warnings);
    }

    let base_schemas: BTreeSet<String> = base_runs
        .iter()
        .map(|r| {
            r.schema_version
                .clone()
                .unwrap_or_else(|| "<legacy>".to_string())
        })
        .collect();
    let cand_schemas: BTreeSet<String> = cand_runs
        .iter()
        .map(|r| {
            r.schema_version
                .clone()
                .unwrap_or_else(|| "<legacy>".to_string())
        })
        .collect();
    if base_schemas != cand_schemas {
        push_cross(
            &mut warnings,
            "schema_version_mismatch",
            "schema_version",
            format!(
                "schema_version mismatch: baseline [{}] vs candidate [{}]",
                base_schemas.into_iter().collect::<Vec<_>>().join(", "),
                cand_schemas.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    let base_presets: BTreeSet<String> = base_runs
        .iter()
        .filter(|r| r.provenance.is_some())
        .map(|r| r.preset_id().unwrap_or("<custom>").to_string())
        .collect();
    let cand_presets: BTreeSet<String> = cand_runs
        .iter()
        .filter(|r| r.provenance.is_some())
        .map(|r| r.preset_id().unwrap_or("<custom>").to_string())
        .collect();
    if !base_presets.is_empty() && !cand_presets.is_empty() && base_presets != cand_presets {
        push_cross(
            &mut warnings,
            "preset_id_mismatch",
            "preset_id",
            format!(
                "preset_id mismatch: baseline [{}] vs candidate [{}]",
                base_presets.into_iter().collect::<Vec<_>>().join(", "),
                cand_presets.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    check_cross_float_param(
        &unique_floats(base_runs.iter().filter_map(RunMetadata::dt)),
        &unique_floats(cand_runs.iter().filter_map(RunMetadata::dt)),
        "dt_mismatch",
        "dt",
        "timestep dt",
        &mut warnings,
    );

    let base_kinetic = base_runs
        .iter()
        .filter(|r| r.kinetic_only_pressure_through_step.is_some())
        .count();
    let cand_kinetic = cand_runs
        .iter()
        .filter(|r| r.kinetic_only_pressure_through_step.is_some())
        .count();
    if (base_kinetic > 0) != (cand_kinetic > 0) {
        push_cross(
            &mut warnings,
            "kinetic_only_pressure_mismatch",
            "kinetic_only_pressure_through_step",
            format!(
                "pressure provenance mismatch: baseline has {base_kinetic}/{} kinetic-only run(s) vs candidate {cand_kinetic}/{} kinetic-only run(s) (trajectory hydration excludes interaction virial)",
                base_runs.len(),
                cand_runs.len()
            ),
        );
    }

    check_cross_analytics_params(base_runs, cand_runs, &mut warnings);
    check_cross_materials(base_runs, cand_runs, &mut warnings);

    warnings
}

/// Warning lines for runs whose numbers cannot be trusted as they stand: unstable, away from the
/// thermostat target, too short for the drift test, or not converged across the replicas.
pub fn format_reliability_warnings(label: &str, caveats: &CaveatsSummary) -> Vec<String> {
    let total = caveats.total_runs;
    let mut out = Vec::new();
    if caveats.unstable_runs > 0 {
        out.push(format!(
            "{label}: {}/{total} run(s) are unstable (values that are not finite, or particles held at maxVelocity or maxForce)",
            caveats.unstable_runs
        ));
    }
    if caveats.temperature_off_target_runs > 0 {
        out.push(format!(
            "{label}: the mean temperature misses the thermostat target in {}/{total} run(s) (still relaxing, driven, or a time step that is too large)",
            caveats.temperature_off_target_runs
        ));
    }
    if caveats.drift_untested_runs > 0 {
        out.push(format!(
            "{label}: drift was not tested in {}/{total} run(s) (too few samples; lower --thermo-every or raise --steps)",
            caveats.drift_untested_runs
        ));
    }
    if !caveats.unconverged_observables.is_empty() {
        out.push(format!(
            "{label}: too few independent samples, or replicas that disagree, for [{}] (raise --steps or --equilibration-discard)",
            caveats.unconverged_observables.join(", ")
        ));
    }
    out
}

/// Formats human-readable caveat warning lines from a [`CaveatsSummary`].
pub fn format_caveat_warnings(label: &str, caveats: &CaveatsSummary) -> Vec<String> {
    let mut out = format_reliability_warnings(label, caveats);
    if caveats.non_canonical_runs > 0 {
        let reason = caveats
            .non_canonical_reason
            .as_deref()
            .unwrap_or("non-canonical thermostat/integrator");
        out.push(format!(
            "{label}: {}/{} run(s) have non-canonical energy fluctuations ({reason})",
            caveats.non_canonical_runs, caveats.total_runs
        ));
    }
    if caveats.any_drift_significant {
        let counts = &caveats.drift_significant_counts;
        let (series, density) = match counts.density {
            0 => (5, String::new()),
            runs => (6, format!(", rho={runs}")),
        };
        out.push(format!(
            "{label}: significant thermodynamic drift in {}/{} run(s) ({}/{series} series flagged: T={}, K={}, U={}, E={}, P={}{density})",
            caveats.runs_with_drift,
            caveats.total_runs,
            caveats.drift_significant_series_count,
            counts.temperature,
            counts.kinetic,
            counts.potential,
            counts.total,
            counts.pressure
        ));
    }
    if !caveats.omitted_observables.is_empty() {
        let obs_list = caveats.omitted_observables.join(", ");
        if caveats.omitted_reasons.is_empty() {
            out.push(format!("{label}: omitted observables [{obs_list}]"));
        } else {
            out.push(format!(
                "{label}: omitted observables [{obs_list}] ({})",
                caveats.omitted_reasons.join("; ")
            ));
        }
    }
    if caveats.missing_caveats_runs > 0 {
        out.push(format!(
            "{label}: {}/{} run(s) omit `caveats` metadata (legacy or incomplete summary); statistical caveats cannot be verified",
            caveats.missing_caveats_runs, caveats.total_runs
        ));
    }
    out
}

/// Formats caveat warning lines for an ensemble, including trajectory-hydration kinetic-only pressure.
pub fn format_ensemble_caveat_warnings(
    label: &str,
    runs: &[RunMetadata],
    caveats: &CaveatsSummary,
) -> Vec<String> {
    let mut out = format_caveat_warnings(label, caveats);
    let kinetic_steps: Vec<u64> = runs
        .iter()
        .filter_map(|r| r.kinetic_only_pressure_through_step)
        .collect();
    if !kinetic_steps.is_empty() {
        let unique_steps: BTreeSet<u64> = kinetic_steps.iter().copied().collect();
        let steps_desc = unique_steps
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        out.push(format!(
            "{label}: {}/{} run(s) use kinetic-only pressure (trajectory hydration excludes interaction virial through step {steps_desc})",
            kinetic_steps.len(),
            runs.len()
        ));
    }
    out
}

/// Runs full compatibility and caveat auditing for a baseline-vs-candidate comparison.
/// `unconverged` names the observables that are not converged across the replicas of either side.
pub fn audit_comparison(
    base_meta: &[RunMetadata],
    cand_meta: &[RunMetadata],
    pool_conditions: bool,
    unconverged: [Vec<String>; 2],
) -> ComparisonDiagnostics {
    let compatibility_warnings = check_compatibility(base_meta, cand_meta, pool_conditions);
    let mut baseline_caveats = summarize_caveats(base_meta.iter().map(|m| m.caveats.as_ref()));
    let mut candidate_caveats = summarize_caveats(cand_meta.iter().map(|m| m.caveats.as_ref()));
    [
        baseline_caveats.unconverged_observables,
        candidate_caveats.unconverged_observables,
    ] = unconverged;

    let mut caveat_warnings =
        format_ensemble_caveat_warnings("baseline", base_meta, &baseline_caveats);
    caveat_warnings.extend(format_ensemble_caveat_warnings(
        "candidate",
        cand_meta,
        &candidate_caveats,
    ));

    ComparisonDiagnostics {
        compatibility_warnings,
        baseline_caveats,
        candidate_caveats,
        caveat_warnings,
    }
}
