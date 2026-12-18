use super::*;

pub(super) use hive_analytics::audit::{
    audit_comparison, ComparisonDiagnostics, CompatibilityWarning, RunMetadata,
};

pub(super) fn comparison_diagnostics(
    base_meta: &[RunMetadata],
    cand_meta: &[RunMetadata],
    strict: bool,
) -> Result<ComparisonDiagnostics> {
    let mut diagnostics = audit_comparison(base_meta, cand_meta);
    let warnings = &mut diagnostics.compatibility_warnings;
    trajectory_compat::check_within_ensemble(base_meta, "baseline", warnings);
    trajectory_compat::check_within_ensemble(cand_meta, "candidate", warnings);
    trajectory_compat::check_cross_ensemble(base_meta, cand_meta, warnings);

    for w in &diagnostics.compatibility_warnings {
        eprintln!("Warning [{}]: {}", w.code, w.message);
    }
    for msg in &diagnostics.caveat_warnings {
        eprintln!("Warning [caveat]: {msg}");
    }

    if strict && diagnostics.has_issues() {
        let reasons = diagnostics.strict_failure_reasons();
        bail!(
            "Strict comparison failed due to {} compatibility/caveat issue(s):\n  - {}",
            reasons.len(),
            reasons.join("\n  - ")
        );
    }

    Ok(diagnostics)
}
