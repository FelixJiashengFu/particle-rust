use super::*;
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub(super) struct DriftCounts {
    pub(super) temperature: usize,
    pub(super) kinetic: usize,
    pub(super) potential: usize,
    pub(super) total: usize,
    pub(super) pressure: usize,
}

impl DriftCounts {
    fn series_with_drift(&self) -> usize {
        usize::from(self.temperature > 0)
            + usize::from(self.kinetic > 0)
            + usize::from(self.potential > 0)
            + usize::from(self.total > 0)
            + usize::from(self.pressure > 0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(super) struct CaveatsSummary {
    pub(super) total_runs: usize,
    pub(super) canonical_fluctuations: bool,
    pub(super) non_canonical_runs: usize,
    pub(super) non_canonical_reason: Option<String>,
    pub(super) non_canonical_reasons: Vec<String>,
    pub(super) any_drift_significant: bool,
    pub(super) runs_with_drift: usize,
    pub(super) drift_significant_counts: DriftCounts,
    pub(super) drift_significant_series_count: usize,
    pub(super) omitted_observables: Vec<String>,
    pub(super) omitted_reasons: Vec<String>,
    pub(super) missing_caveats_runs: usize,
}

pub(super) fn summarize_caveats<'a>(
    caveats: impl IntoIterator<Item = Option<&'a ExportCaveats>>,
) -> CaveatsSummary {
    let mut total_runs = 0usize;
    let mut non_canonical_runs = 0usize;
    let mut runs_with_drift = 0usize;
    let mut missing_caveats_runs = 0usize;
    let mut drift_counts = DriftCounts::default();
    let mut non_canonical_reasons_set = BTreeSet::new();
    let mut omitted_observables_set = BTreeSet::new();
    let mut omitted_reasons_set = BTreeSet::new();

    for opt_c in caveats {
        total_runs += 1;
        let Some(c) = opt_c else {
            missing_caveats_runs += 1;
            continue;
        };
        if !c.canonical_fluctuations {
            non_canonical_runs += 1;
            if let Some(ref reason) = c.non_canonical_reason {
                non_canonical_reasons_set.insert(reason.clone());
            }
        }
        if let Some(d) = c.drift_significant {
            if d.temperature {
                drift_counts.temperature += 1;
            }
            if d.kinetic {
                drift_counts.kinetic += 1;
            }
            if d.potential {
                drift_counts.potential += 1;
            }
            if d.total {
                drift_counts.total += 1;
            }
            if d.pressure {
                drift_counts.pressure += 1;
            }
            if d.temperature || d.kinetic || d.potential || d.total || d.pressure {
                runs_with_drift += 1;
            }
        }
        for obs in &c.omitted_observables {
            omitted_observables_set.insert(obs.clone());
        }
        if let Some(ref reason) = c.omitted_reason {
            omitted_reasons_set.insert(reason.clone());
        }
    }

    let non_canonical_reasons: Vec<String> = non_canonical_reasons_set.into_iter().collect();
    let non_canonical_reason = if non_canonical_reasons.is_empty() {
        None
    } else {
        Some(non_canonical_reasons.join("; "))
    };
    let drift_significant_series_count = drift_counts.series_with_drift();
    CaveatsSummary {
        total_runs,
        canonical_fluctuations: total_runs > 0
            && non_canonical_runs == 0
            && missing_caveats_runs == 0,
        non_canonical_runs,
        non_canonical_reason,
        non_canonical_reasons,
        any_drift_significant: runs_with_drift > 0,
        runs_with_drift,
        drift_significant_counts: drift_counts,
        drift_significant_series_count,
        omitted_observables: omitted_observables_set.into_iter().collect(),
        omitted_reasons: omitted_reasons_set.into_iter().collect(),
        missing_caveats_runs,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct MaterialsMetadata {
    pub(super) species_a: Option<String>,
    pub(super) species_b: Option<String>,
    pub(super) cutoff: Option<f64>,
    pub(super) axis: Option<usize>,
    pub(super) bins: Option<usize>,
}

impl MaterialsMetadata {
    fn species_pair(&self) -> Option<String> {
        match (&self.species_a, &self.species_b) {
            (Some(a), Some(b)) => Some(format!("{a}-{b}")),
            (Some(a), None) => Some(format!("{a}-?")),
            (None, Some(b)) => Some(format!("?-{b}")),
            (None, None) => None,
        }
    }
}

pub(super) fn extract_species_label(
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

pub(super) fn extract_materials_metadata(summary: &Value) -> Option<MaterialsMetadata> {
    let mat = summary.get("materials")?.as_object()?;
    let species_a = extract_species_label(mat, "species_a_name", "species_a");
    let species_b = extract_species_label(mat, "species_b_name", "species_b");
    let cutoff = mat
        .get("cutoff")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite());
    let axis = mat.get("axis").and_then(Value::as_u64).map(|v| v as usize);
    let bins = mat.get("bins").and_then(Value::as_u64).map(|v| v as usize);
    Some(MaterialsMetadata {
        species_a,
        species_b,
        cutoff,
        axis,
        bins,
    })
}

#[derive(Debug, Clone)]
pub(super) struct RunMetadata {
    pub(super) schema_version: Option<String>,
    pub(super) provenance: Option<RunProvenance>,
    pub(super) caveats: Option<ExportCaveats>,
    pub(super) materials: Option<MaterialsMetadata>,
    pub(super) stats_discard: Option<f64>,
    pub(super) msd_fit_skip: Option<f64>,
}

impl RunMetadata {
    pub(super) fn from_summary(val: &Value) -> Self {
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
        let materials = extract_materials_metadata(val);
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
            materials,
            stats_discard,
            msd_fit_skip,
        }
    }

    fn preset_id(&self) -> Option<&str> {
        self.provenance.as_ref()?.preset_id.as_deref()
    }

    fn dt(&self) -> Option<f64> {
        self.provenance
            .as_ref()
            .map(|p| p.dt as f64)
            .filter(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(super) struct CompatibilityWarning {
    pub(super) code: String,
    pub(super) scope: String,
    pub(super) field: String,
    pub(super) message: String,
}

pub(super) fn floats_differ(a: f64, b: f64) -> bool {
    (a - b).abs() > 1e-6 * (1.0 + a.abs().max(b.abs()))
}

pub(super) fn unique_floats(values: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for v in values {
        if !out.iter().any(|&existing| !floats_differ(existing, v)) {
            out.push(v);
        }
    }
    out
}

pub(super) fn format_float_list(vals: &[f64]) -> String {
    vals.iter()
        .map(|v| {
            format!("{v:.6}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn check_within_ensemble_heterogeneity(
    runs: &[RunMetadata],
    label: &str,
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

    let push_het = |warnings: &mut Vec<CompatibilityWarning>, field: &str, detail: String| {
        warnings.push(CompatibilityWarning {
            code: "within_ensemble_heterogeneity".to_string(),
            scope: label.to_string(),
            field: field.to_string(),
            message: format!("{label} runs disagree on `{field}`: {detail}"),
        });
    };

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
            "preset_id",
            presets.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let dts = unique_floats(runs.iter().filter_map(RunMetadata::dt));
    if dts.len() > 1 {
        push_het(warnings, "dt", format_float_list(&dts));
    }

    let discards = unique_floats(runs.iter().filter_map(|r| r.stats_discard));
    if discards.len() > 1 {
        push_het(warnings, "stats_discard", format_float_list(&discards));
    }

    let msd_skips = unique_floats(runs.iter().filter_map(|r| r.msd_fit_skip));
    if msd_skips.len() > 1 {
        push_het(warnings, "msd_fit_skip", format_float_list(&msd_skips));
    }

    let mat_present = runs.iter().filter(|r| r.materials.is_some()).count();
    if mat_present > 0 && mat_present < runs.len() {
        push_het(
            warnings,
            "materials",
            format!("present in {mat_present}/{} runs", runs.len()),
        );
    }

    let species_pairs: BTreeSet<String> = runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    if species_pairs.len() > 1 {
        push_het(
            warnings,
            "materials.species",
            species_pairs.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let cutoffs = unique_floats(
        runs.iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    if cutoffs.len() > 1 {
        push_het(warnings, "materials.cutoff", format_float_list(&cutoffs));
    }

    let axes: BTreeSet<usize> = runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    if axes.len() > 1 {
        push_het(
            warnings,
            "materials.axis",
            axes.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        );
    }

    let bins: BTreeSet<usize> = runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    if bins.len() > 1 {
        push_het(
            warnings,
            "materials.bins",
            bins.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn check_compatibility(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
) -> Vec<CompatibilityWarning> {
    let mut warnings = Vec::new();
    check_within_ensemble_heterogeneity(base_runs, "baseline", &mut warnings);
    check_within_ensemble_heterogeneity(cand_runs, "candidate", &mut warnings);

    let push_cross =
        |warnings: &mut Vec<CompatibilityWarning>, code: &str, field: &str, message: String| {
            warnings.push(CompatibilityWarning {
                code: code.to_string(),
                scope: "cross_ensemble".to_string(),
                field: field.to_string(),
                message,
            });
        };

    // schema_version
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

    // preset_id (when both sides have provenance)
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

    // dt
    let base_dts = unique_floats(base_runs.iter().filter_map(RunMetadata::dt));
    let cand_dts = unique_floats(cand_runs.iter().filter_map(RunMetadata::dt));
    if !base_dts.is_empty()
        && !cand_dts.is_empty()
        && (base_dts.len() != cand_dts.len()
            || base_dts
                .iter()
                .any(|&a| !cand_dts.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "dt_mismatch",
            "dt",
            format!(
                "timestep dt mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_dts),
                format_float_list(&cand_dts)
            ),
        );
    }

    // stats_discard
    let base_disc = unique_floats(base_runs.iter().filter_map(|r| r.stats_discard));
    let cand_disc = unique_floats(cand_runs.iter().filter_map(|r| r.stats_discard));
    if !base_disc.is_empty()
        && !cand_disc.is_empty()
        && (base_disc.len() != cand_disc.len()
            || base_disc
                .iter()
                .any(|&a| !cand_disc.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "stats_discard_mismatch",
            "stats_discard",
            format!(
                "stats_discard mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_disc),
                format_float_list(&cand_disc)
            ),
        );
    }

    // msd_fit_skip
    let base_skip = unique_floats(base_runs.iter().filter_map(|r| r.msd_fit_skip));
    let cand_skip = unique_floats(cand_runs.iter().filter_map(|r| r.msd_fit_skip));
    if !base_skip.is_empty()
        && !cand_skip.is_empty()
        && (base_skip.len() != cand_skip.len()
            || base_skip
                .iter()
                .any(|&a| !cand_skip.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "msd_fit_skip_mismatch",
            "msd_fit_skip",
            format!(
                "msd_fit_skip mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_skip),
                format_float_list(&cand_skip)
            ),
        );
    }

    // materials metadata
    let base_species: BTreeSet<String> = base_runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    let cand_species: BTreeSet<String> = cand_runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    if (!base_species.is_empty() || !cand_species.is_empty()) && base_species != cand_species {
        push_cross(
            &mut warnings,
            "materials_species_mismatch",
            "materials.species",
            format!(
                "materials species pair mismatch: baseline [{}] vs candidate [{}]",
                base_species.into_iter().collect::<Vec<_>>().join(", "),
                cand_species.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    let base_cutoffs = unique_floats(
        base_runs
            .iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    let cand_cutoffs = unique_floats(
        cand_runs
            .iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    if !base_cutoffs.is_empty()
        && !cand_cutoffs.is_empty()
        && (base_cutoffs.len() != cand_cutoffs.len()
            || base_cutoffs
                .iter()
                .any(|&a| !cand_cutoffs.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "materials_cutoff_mismatch",
            "materials.cutoff",
            format!(
                "materials.cutoff mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_cutoffs),
                format_float_list(&cand_cutoffs)
            ),
        );
    }

    let base_axes: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    let cand_axes: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    if !base_axes.is_empty() && !cand_axes.is_empty() && base_axes != cand_axes {
        push_cross(
            &mut warnings,
            "materials_axis_mismatch",
            "materials.axis",
            format!(
                "materials.axis mismatch: baseline [{}] vs candidate [{}]",
                base_axes
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                cand_axes
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    let base_bins: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    let cand_bins: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    if !base_bins.is_empty() && !cand_bins.is_empty() && base_bins != cand_bins {
        push_cross(
            &mut warnings,
            "materials_bins_mismatch",
            "materials.bins",
            format!(
                "materials.bins mismatch: baseline [{}] vs candidate [{}]",
                base_bins
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                cand_bins
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    warnings
}

pub(super) fn format_caveat_warnings(label: &str, caveats: &CaveatsSummary) -> Vec<String> {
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
pub(super) struct ComparisonDiagnostics {
    pub(super) compatibility_warnings: Vec<CompatibilityWarning>,
    pub(super) baseline_caveats: CaveatsSummary,
    pub(super) candidate_caveats: CaveatsSummary,
}

pub(super) fn comparison_diagnostics(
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
