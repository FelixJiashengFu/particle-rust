use super::compare::EnsembleInput;
use super::*;

pub(super) use hive_analytics::audit::{
    audit_comparison, ComparisonDiagnostics, CompatibilityWarning, RunMetadata,
};

/// Observables that a sweep in `inputs` lists as unconverged for `condition`, or for any
/// condition when none is selected. The run files say nothing about each other.
pub(super) fn recorded_unconverged(
    inputs: &[PathBuf],
    condition: Option<usize>,
) -> Result<BTreeSet<String>> {
    let mut found = BTreeSet::new();
    for dir in inputs.iter().filter(|path| path.is_dir()) {
        let manifest = load_contained_sweep_manifest(dir, &dir.canonicalize()?, "sweep manifest")?;
        if let Some((_, manifest)) = manifest {
            found.extend(
                manifest.unconverged_observables(|index| condition.is_none_or(|id| id == index)),
            );
        }
    }
    Ok(found)
}

pub(super) fn comparison_diagnostics(
    base: &EnsembleInput,
    cand: &EnsembleInput,
    pool_conditions: bool,
    strict: bool,
) -> Result<ComparisonDiagnostics> {
    let (base_meta, cand_meta) = (base.metadata.as_slice(), cand.metadata.as_slice());
    let unconverged = [base, cand].map(|side| side.unconverged.iter().cloned().collect());
    let mut diagnostics = audit_comparison(base_meta, cand_meta, pool_conditions, unconverged);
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
