//! Checks that the runs pooled into one ensemble differ in nothing but the seed.

use std::collections::{BTreeMap, BTreeSet};

use super::compatibility::{push_het, CompatibilityWarning};
use super::metadata::RunMetadata;

/// Seeds named in one warning.
const LISTED_SEEDS: usize = 8;

/// Every override of a run by its path, as text.
fn overrides(run: &RunMetadata) -> Option<BTreeMap<String, String>> {
    let overrides = &run.provenance.as_ref()?.overrides;
    let mut out: BTreeMap<String, String> = overrides
        .params
        .iter()
        .map(|(path, value)| (path.clone(), value.to_string()))
        .collect();
    if let Ok(serde_json::Value::Object(session)) = serde_json::to_value(&overrides.sim) {
        for (name, value) in session.into_iter().filter(|(_, value)| !value.is_null()) {
            let text = match value.as_f64() {
                Some(number) => (number as f32).to_string(),
                None => value.to_string(),
            };
            out.insert(format!("session.{name}"), text);
        }
    }
    Some(out)
}

fn check_overrides(runs: &[RunMetadata], label: &str, warnings: &mut Vec<CompatibilityWarning>) {
    let runs: Vec<_> = runs.iter().filter_map(overrides).collect();
    let paths: BTreeSet<&String> = runs.iter().flat_map(BTreeMap::keys).collect();
    let differing: Vec<String> = paths
        .into_iter()
        .filter_map(|path| {
            let values: BTreeSet<&str> = runs
                .iter()
                .map(|run| run.get(path).map_or("not set", String::as_str))
                .collect();
            (values.len() > 1).then(|| {
                let values: Vec<&str> = values.into_iter().collect();
                format!("{path} is {}", values.join(" or "))
            })
        })
        .collect();
    if !differing.is_empty() {
        push_het(warnings, label, "overrides", differing.join("; "));
    }
}

fn check_repeated_seeds(
    runs: &[RunMetadata],
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let mut seen = BTreeSet::new();
    let mut repeated = BTreeSet::new();
    for run in runs {
        let (Some(provenance), Some(steps)) = (&run.provenance, run.steps) else {
            continue;
        };
        // `analyze` writes seed 0 when it is not told the seed of the trajectory.
        if provenance.backend == "trajectory" && provenance.seed == 0 {
            continue;
        }
        let start = provenance.start_frame.as_ref();
        let start = start.map(|start| (&start.sha256, start.frame));
        if !seen.insert((provenance.seed, steps, overrides(run), start)) {
            repeated.insert(provenance.seed);
        }
    }
    if repeated.is_empty() {
        return;
    }
    let mut seeds: Vec<String> = repeated
        .iter()
        .take(LISTED_SEEDS)
        .map(u64::to_string)
        .collect();
    if repeated.len() > LISTED_SEEDS {
        seeds.push(format!("and {} more", repeated.len() - LISTED_SEEDS));
    }
    warnings.push(CompatibilityWarning {
        code: "duplicate_seed".to_string(),
        scope: label.to_string(),
        field: "seed".to_string(),
        message: format!(
            "{label} counts a seed more than once with the same overrides and steps: {}; repeated runs are not independent",
            seeds.join(", ")
        ),
    });
}

/// Compares steps, backend, overrides and seeds of runs that are averaged together.
/// `pool_conditions` says that different overrides are intended.
pub(super) fn check_within_protocol(
    runs: &[RunMetadata],
    label: &str,
    pool_conditions: bool,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let steps: BTreeSet<u64> = runs.iter().filter_map(|run| run.steps).collect();
    if steps.len() > 1 {
        let steps: Vec<String> = steps.iter().map(u64::to_string).collect();
        push_het(warnings, label, "steps", steps.join(", "));
    }
    let backends: BTreeSet<&str> = runs
        .iter()
        .filter_map(|run| run.provenance.as_ref())
        .map(|provenance| provenance.backend.as_str())
        .collect();
    if backends.len() > 1 {
        let backends: Vec<&str> = backends.into_iter().collect();
        push_het(warnings, label, "backend", backends.join(", "));
    }
    if !pool_conditions {
        check_overrides(runs, label, warnings);
    }
    check_repeated_seeds(runs, label, warnings);
}
