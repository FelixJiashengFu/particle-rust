use super::super::*;
use super::{MaterialsMetadata, RunMetadata};

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(in crate::experiment) struct CompatibilityWarning {
    pub(in crate::experiment) code: String,
    pub(in crate::experiment) scope: String,
    pub(in crate::experiment) field: String,
    pub(in crate::experiment) message: String,
}

pub(in crate::experiment) fn floats_differ(a: f64, b: f64) -> bool {
    (a - b).abs() > 1e-6 * (1.0 + a.abs().max(b.abs()))
}

pub(in crate::experiment) fn unique_floats(values: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for v in values {
        if !out.iter().any(|&existing| !floats_differ(existing, v)) {
            out.push(v);
        }
    }
    out
}

fn float_sets_differ(a: &[f64], b: &[f64]) -> bool {
    a.len() != b.len() || a.iter().any(|&x| !b.iter().any(|&y| !floats_differ(x, y)))
}

pub(in crate::experiment) fn format_float_list(vals: &[f64]) -> String {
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

#[derive(Clone, Copy)]
enum MetadataExtractor {
    String(fn(&RunMetadata) -> Option<String>),
    Float(fn(&RunMetadata) -> Option<f64>),
    Usize(fn(&RunMetadata) -> Option<usize>),
}

#[derive(Clone, Copy)]
enum CrossCompareMode {
    Always,
    BothPresent,
    EitherPresent,
}

impl CrossCompareMode {
    fn should_compare(self, base_empty: bool, cand_empty: bool) -> bool {
        match self {
            Self::Always => true,
            Self::BothPresent => !base_empty && !cand_empty,
            Self::EitherPresent => !base_empty || !cand_empty,
        }
    }
}

struct MetadataFieldCheck {
    field: &'static str,
    mismatch_code: &'static str,
    mismatch_label: &'static str,
    cross_mode: CrossCompareMode,
    extractor: MetadataExtractor,
}

fn extract_schema_version(r: &RunMetadata) -> Option<String> {
    Some(
        r.schema_version
            .clone()
            .unwrap_or_else(|| "<legacy>".into()),
    )
}

fn extract_preset_id(r: &RunMetadata) -> Option<String> {
    r.provenance
        .is_some()
        .then(|| r.preset_id().unwrap_or("<custom>").to_string())
}

const CORE_METADATA_CHECKS: &[MetadataFieldCheck] = &[
    MetadataFieldCheck {
        field: "schema_version",
        mismatch_code: "schema_version_mismatch",
        mismatch_label: "schema_version mismatch",
        cross_mode: CrossCompareMode::Always,
        extractor: MetadataExtractor::String(extract_schema_version),
    },
    MetadataFieldCheck {
        field: "preset_id",
        mismatch_code: "preset_id_mismatch",
        mismatch_label: "preset_id mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::String(extract_preset_id),
    },
    MetadataFieldCheck {
        field: "dt",
        mismatch_code: "dt_mismatch",
        mismatch_label: "timestep dt mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::Float(RunMetadata::dt),
    },
    MetadataFieldCheck {
        field: "stats_discard",
        mismatch_code: "stats_discard_mismatch",
        mismatch_label: "stats_discard mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::Float(|r| r.stats_discard),
    },
    MetadataFieldCheck {
        field: "msd_fit_skip",
        mismatch_code: "msd_fit_skip_mismatch",
        mismatch_label: "msd_fit_skip mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::Float(|r| r.msd_fit_skip),
    },
];

const MATERIALS_METADATA_CHECKS: &[MetadataFieldCheck] = &[
    MetadataFieldCheck {
        field: "materials.species",
        mismatch_code: "materials_species_mismatch",
        mismatch_label: "materials species pair mismatch",
        cross_mode: CrossCompareMode::EitherPresent,
        extractor: MetadataExtractor::String(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        }),
    },
    MetadataFieldCheck {
        field: "materials.cutoff",
        mismatch_code: "materials_cutoff_mismatch",
        mismatch_label: "materials.cutoff mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::Float(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    },
    MetadataFieldCheck {
        field: "materials.axis",
        mismatch_code: "materials_axis_mismatch",
        mismatch_label: "materials.axis mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::Usize(|r| r.materials.as_ref().and_then(|m| m.axis)),
    },
    MetadataFieldCheck {
        field: "materials.bins",
        mismatch_code: "materials_bins_mismatch",
        mismatch_label: "materials.bins mismatch",
        cross_mode: CrossCompareMode::BothPresent,
        extractor: MetadataExtractor::Usize(|r| r.materials.as_ref().and_then(|m| m.bins)),
    },
];

fn join_set<T: ToString>(set: &BTreeSet<T>) -> String {
    set.iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_field_heterogeneity(
    check: &MetadataFieldCheck,
    runs: &[RunMetadata],
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let detail = match check.extractor {
        MetadataExtractor::String(extract) => {
            let values: BTreeSet<String> = runs.iter().filter_map(extract).collect();
            (values.len() > 1).then(|| join_set(&values))
        }
        MetadataExtractor::Float(extract) => {
            let values = unique_floats(runs.iter().filter_map(extract));
            (values.len() > 1).then(|| format_float_list(&values))
        }
        MetadataExtractor::Usize(extract) => {
            let values: BTreeSet<usize> = runs.iter().filter_map(extract).collect();
            (values.len() > 1).then(|| join_set(&values))
        }
    };
    if let Some(detail) = detail {
        warnings.push(CompatibilityWarning {
            code: "within_ensemble_heterogeneity".to_string(),
            scope: label.to_string(),
            field: check.field.to_string(),
            message: format!("{label} runs disagree on `{}`: {detail}", check.field),
        });
    }
}

fn check_field_cross_ensemble(
    check: &MetadataFieldCheck,
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let mismatch = match check.extractor {
        MetadataExtractor::String(extract) => {
            let base: BTreeSet<String> = base_runs.iter().filter_map(extract).collect();
            let cand: BTreeSet<String> = cand_runs.iter().filter_map(extract).collect();
            (check
                .cross_mode
                .should_compare(base.is_empty(), cand.is_empty())
                && base != cand)
                .then(|| (join_set(&base), join_set(&cand)))
        }
        MetadataExtractor::Float(extract) => {
            let base = unique_floats(base_runs.iter().filter_map(extract));
            let cand = unique_floats(cand_runs.iter().filter_map(extract));
            (check
                .cross_mode
                .should_compare(base.is_empty(), cand.is_empty())
                && float_sets_differ(&base, &cand))
            .then(|| (format_float_list(&base), format_float_list(&cand)))
        }
        MetadataExtractor::Usize(extract) => {
            let base: BTreeSet<usize> = base_runs.iter().filter_map(extract).collect();
            let cand: BTreeSet<usize> = cand_runs.iter().filter_map(extract).collect();
            (check
                .cross_mode
                .should_compare(base.is_empty(), cand.is_empty())
                && base != cand)
                .then(|| (join_set(&base), join_set(&cand)))
        }
    };
    if let Some((base_desc, cand_desc)) = mismatch {
        warnings.push(CompatibilityWarning {
            code: check.mismatch_code.to_string(),
            scope: "cross_ensemble".to_string(),
            field: check.field.to_string(),
            message: format!(
                "{}: baseline [{base_desc}] vs candidate [{cand_desc}]",
                check.mismatch_label
            ),
        });
    }
}

pub(in crate::experiment) fn check_within_ensemble_heterogeneity(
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
    for check in CORE_METADATA_CHECKS {
        check_field_heterogeneity(check, runs, label, warnings);
    }
    let mat_present = runs.iter().filter(|r| r.materials.is_some()).count();
    if mat_present > 0 && mat_present < runs.len() {
        warnings.push(CompatibilityWarning {
            code: "within_ensemble_heterogeneity".to_string(),
            scope: label.to_string(),
            field: "materials".to_string(),
            message: format!(
                "{label} runs disagree on `materials`: present in {mat_present}/{} runs",
                runs.len()
            ),
        });
    }
    for check in MATERIALS_METADATA_CHECKS {
        check_field_heterogeneity(check, runs, label, warnings);
    }
}

pub(in crate::experiment) fn check_compatibility(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
) -> Vec<CompatibilityWarning> {
    let mut warnings = Vec::new();
    check_within_ensemble_heterogeneity(base_runs, "baseline", &mut warnings);
    check_within_ensemble_heterogeneity(cand_runs, "candidate", &mut warnings);
    for check in CORE_METADATA_CHECKS.iter().chain(MATERIALS_METADATA_CHECKS) {
        check_field_cross_ensemble(check, base_runs, cand_runs, &mut warnings);
    }
    warnings
}
