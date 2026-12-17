use super::*;

mod compatibility;

pub(in crate::experiment) use compatibility::{check_compatibility, CompatibilityWarning};

/// Canonical thermodynamic series names checked for drift significance.
pub(crate) const DRIFT_OBSERVABLE_NAMES: [&str; 5] =
    ["temperature", "kinetic", "potential", "total", "pressure"];

#[derive(Debug, Clone, PartialEq)]
pub(in crate::experiment) struct MaterialsMetadata {
    pub(in crate::experiment) species_a: Option<String>,
    pub(in crate::experiment) species_b: Option<String>,
    pub(in crate::experiment) cutoff: Option<f64>,
    pub(in crate::experiment) axis: Option<usize>,
    pub(in crate::experiment) bins: Option<usize>,
}

impl MaterialsMetadata {
    pub(super) fn species_pair(&self) -> Option<String> {
        match (&self.species_a, &self.species_b) {
            (Some(a), Some(b)) => Some(format!("{a}-{b}")),
            (Some(a), None) => Some(format!("{a}-?")),
            (None, Some(b)) => Some(format!("?-{b}")),
            (None, None) => None,
        }
    }
}

pub(in crate::experiment) fn extract_species_label(
    mat: &serde_json::Map<String, Value>,
    name_key: &str,
    id_key: &str,
) -> Option<String> {
    if let Some(s) = mat.get(name_key).and_then(Value::as_str) {
        return Some(s.to_string());
    }
    match mat.get(id_key) {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

pub(in crate::experiment) fn extract_materials_metadata(
    summary: &Value,
) -> Option<MaterialsMetadata> {
    let mat = summary.get("materials")?.as_object()?;
    Some(MaterialsMetadata {
        species_a: extract_species_label(mat, "species_a_name", "species_a"),
        species_b: extract_species_label(mat, "species_b_name", "species_b"),
        cutoff: mat
            .get("cutoff")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite()),
        axis: mat.get("axis").and_then(Value::as_u64).map(|v| v as usize),
        bins: mat.get("bins").and_then(Value::as_u64).map(|v| v as usize),
    })
}

#[derive(Debug, Clone)]
pub(in crate::experiment) struct RunMetadata {
    pub(in crate::experiment) schema_version: Option<String>,
    pub(in crate::experiment) provenance: Option<RunProvenance>,
    pub(in crate::experiment) caveats: Option<ExportCaveats>,
    pub(in crate::experiment) materials: Option<MaterialsMetadata>,
    pub(in crate::experiment) stats_discard: Option<f64>,
    pub(in crate::experiment) msd_fit_skip: Option<f64>,
}

impl RunMetadata {
    pub(in crate::experiment) fn from_summary(val: &Value) -> Self {
        let provenance = val
            .get("provenance")
            .and_then(|v| serde_json::from_value::<RunProvenance>(v.clone()).ok());
        let caveats = val
            .get("caveats")
            .and_then(|v| serde_json::from_value::<ExportCaveats>(v.clone()).ok());
        let schema_version = val
            .get("schema_version")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| provenance.as_ref().map(|p| p.schema_version.clone()));
        let stats_discard = provenance
            .as_ref()
            .map(|p| p.analytics_params.stats_discard)
            .or_else(|| {
                val.get("statistics")
                    .and_then(|s| s.get("equilibration_discard"))
                    .and_then(Value::as_f64)
            })
            .filter(|v| v.is_finite());
        let msd_fit_skip = provenance
            .as_ref()
            .map(|p| p.analytics_params.msd_fit_skip)
            .or_else(|| {
                val.get("statistics")
                    .and_then(|s| s.get("msd_fit_skip"))
                    .and_then(Value::as_f64)
            })
            .filter(|v| v.is_finite());
        Self {
            schema_version,
            provenance,
            caveats,
            materials: extract_materials_metadata(val),
            stats_discard,
            msd_fit_skip,
        }
    }

    pub(super) fn preset_id(&self) -> Option<&str> {
        self.provenance.as_ref()?.preset_id.as_deref()
    }

    pub(super) fn dt(&self) -> Option<f64> {
        self.provenance
            .as_ref()
            .map(|p| p.dt as f64)
            .filter(|v| v.is_finite())
    }
}

/// Per-run caveat inspection result shared across ensemble and paired-sweep workflows.
#[derive(Debug, Default)]
pub(crate) struct RunCaveatInspection {
    pub(crate) non_canonical: bool,
    pub(crate) drift_observables: Vec<&'static str>,
    pub(crate) has_omitted_observables: bool,
    pub(crate) missing_caveats: bool,
    pub(crate) analytics_params_mismatch: bool,
    pub(crate) reasons: Vec<String>,
}

/// Inspects a single run's `ExportCaveats` and compares its `analytics_params` against a reference.
pub(crate) fn inspect_run_caveats(
    caveats: Option<&ExportCaveats>,
    analytics_params: Option<&Value>,
    reference_analytics_params: Option<Option<&Value>>,
) -> RunCaveatInspection {
    let mut out = RunCaveatInspection::default();
    match caveats {
        Some(c) => {
            if !c.canonical_fluctuations {
                out.non_canonical = true;
                match c.non_canonical_reason.as_deref() {
                    Some(reason) => out
                        .reasons
                        .push(format!("non_canonical_fluctuations: {reason}")),
                    None => out.reasons.push("non_canonical_fluctuations".to_string()),
                }
            }
            if let Some(drift) = c.drift_significant {
                let flags = [
                    drift.temperature,
                    drift.kinetic,
                    drift.potential,
                    drift.total,
                    drift.pressure,
                ];
                for (name, flag) in DRIFT_OBSERVABLE_NAMES.into_iter().zip(flags) {
                    if flag {
                        out.drift_observables.push(name);
                    }
                }
                if !out.drift_observables.is_empty() {
                    out.reasons.push(format!(
                        "drift_significant: {}",
                        out.drift_observables.join(", ")
                    ));
                }
            }
            if !c.omitted_observables.is_empty() {
                out.has_omitted_observables = true;
                out.reasons.push(format!(
                    "omitted_observables: {}",
                    c.omitted_observables.join(", ")
                ));
            }
        }
        None => {
            out.missing_caveats = true;
            out.reasons.push("missing_caveats".to_string());
        }
    }
    if let Some(reference) = reference_analytics_params {
        if analytics_params != reference {
            out.analytics_params_mismatch = true;
            out.reasons.push("analytics_params_mismatch".to_string());
        }
    }
    out
}

pub(in crate::experiment) fn format_caveat_warnings(
    label: &str,
    caveats: &CaveatsSummary,
) -> Vec<String> {
    let mut out = Vec::new();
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
        out.push(format!(
            "{label}: significant thermodynamic drift in {}/{} run(s) ({}/5 series flagged: T={}, K={}, U={}, E={}, P={})",
            caveats.runs_with_drift,
            caveats.total_runs,
            caveats.drift_significant_series_count,
            caveats.drift_significant_counts.temperature,
            caveats.drift_significant_counts.kinetic,
            caveats.drift_significant_counts.potential,
            caveats.drift_significant_counts.total,
            caveats.drift_significant_counts.pressure
        ));
    }
    out
}

#[derive(Debug, serde::Serialize)]
pub(in crate::experiment) struct ComparisonDiagnostics {
    pub(in crate::experiment) compatibility_warnings: Vec<CompatibilityWarning>,
    pub(in crate::experiment) baseline_caveats: CaveatsSummary,
    pub(in crate::experiment) candidate_caveats: CaveatsSummary,
}

pub(in crate::experiment) fn comparison_diagnostics(
    base_meta: &[RunMetadata],
    cand_meta: &[RunMetadata],
    strict: bool,
) -> Result<ComparisonDiagnostics> {
    let compatibility_warnings = check_compatibility(base_meta, cand_meta);
    let baseline_caveats = summarize_caveats(base_meta.iter().map(|m| m.caveats.as_ref()));
    let candidate_caveats = summarize_caveats(cand_meta.iter().map(|m| m.caveats.as_ref()));

    let mut caveat_warning_lines = format_caveat_warnings("baseline", &baseline_caveats);
    caveat_warning_lines.extend(format_caveat_warnings("candidate", &candidate_caveats));

    for w in &compatibility_warnings {
        eprintln!("Warning [{}]: {}", w.code, w.message);
    }
    for msg in &caveat_warning_lines {
        eprintln!("Warning [caveat]: {msg}");
    }

    if strict && (!compatibility_warnings.is_empty() || !caveat_warning_lines.is_empty()) {
        let mut reasons: Vec<String> = compatibility_warnings
            .iter()
            .map(|w| format!("[{}] {}", w.code, w.message))
            .collect();
        reasons.extend(
            caveat_warning_lines
                .into_iter()
                .map(|m| format!("[caveat] {m}")),
        );
        bail!(
            "Strict comparison failed due to {} compatibility/caveat issue(s):\n  - {}",
            reasons.len(),
            reasons.join("\n  - ")
        );
    }

    Ok(ComparisonDiagnostics {
        compatibility_warnings,
        baseline_caveats,
        candidate_caveats,
    })
}
