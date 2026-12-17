//! Run summary metadata extraction and `AnalyticsParams` comparison helpers.

use serde_json::Value;

use crate::materials::MaterialsOptions;
use crate::pipeline::{AnalyticsParams, ExportCaveats, RunProvenance};

/// Extracted materials morphology parameters from a run summary or provenance block.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialsMetadata {
    pub species_a: Option<String>,
    pub species_b: Option<String>,
    pub cutoff: Option<f64>,
    pub axis: Option<usize>,
    pub bins: Option<usize>,
}

impl MaterialsMetadata {
    pub fn species_pair(&self) -> Option<String> {
        match (&self.species_a, &self.species_b) {
            (Some(a), Some(b)) => Some(format!("{a}-{b}")),
            (Some(a), None) => Some(format!("{a}-?")),
            (None, Some(b)) => Some(format!("?-{b}")),
            (None, None) => None,
        }
    }

    pub fn from_options(opts: &MaterialsOptions) -> Self {
        Self {
            species_a: Some(opts.species_a.to_string()),
            species_b: Some(opts.species_b.to_string()),
            cutoff: f64::from(opts.cutoff)
                .is_finite()
                .then_some(f64::from(opts.cutoff)),
            axis: Some(opts.axis),
            bins: Some(opts.bins),
        }
    }
}

pub fn extract_species_label(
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

pub fn extract_materials_metadata(summary: &Value) -> Option<MaterialsMetadata> {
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

/// Extracted provenance, caveat, and analysis-parameter metadata for a single simulation run.
#[derive(Debug, Clone)]
pub struct RunMetadata {
    pub schema_version: Option<String>,
    pub provenance: Option<RunProvenance>,
    pub caveats: Option<ExportCaveats>,
    pub materials: Option<MaterialsMetadata>,
    pub stats_discard: Option<f64>,
    pub msd_fit_skip: Option<f64>,
    pub kinetic_only_pressure_through_step: Option<u64>,
    pub analytics_params_raw: Option<Value>,
}

impl RunMetadata {
    /// Extracts audit metadata from a parsed `summary.json` value without panicking on legacy
    /// pre-v2.0.0 or partial summaries.
    pub fn from_summary(val: &Value) -> Self {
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
        let materials = extract_materials_metadata(val).or_else(|| {
            provenance
                .as_ref()
                .and_then(|p| p.analytics_params.materials.as_ref())
                .map(MaterialsMetadata::from_options)
        });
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
        let kinetic_only_pressure_through_step = provenance
            .as_ref()
            .and_then(|p| p.kinetic_only_pressure_through_step)
            .or_else(|| {
                val.get("provenance")
                    .and_then(|p| p.get("kinetic_only_pressure_through_step"))
                    .and_then(Value::as_u64)
            });
        let analytics_params_raw = val
            .get("provenance")
            .and_then(|p| p.get("analytics_params"))
            .filter(|v| !v.is_null())
            .cloned();
        Self {
            schema_version,
            provenance,
            caveats,
            materials,
            stats_discard,
            msd_fit_skip,
            kinetic_only_pressure_through_step,
            analytics_params_raw,
        }
    }

    pub fn preset_id(&self) -> Option<&str> {
        self.provenance.as_ref()?.preset_id.as_deref()
    }

    pub fn dt(&self) -> Option<f64> {
        self.provenance
            .as_ref()
            .map(|p| f64::from(p.dt))
            .filter(|v| v.is_finite())
    }

    pub fn analytics_params(&self) -> Option<&AnalyticsParams> {
        self.provenance.as_ref().map(|p| &p.analytics_params)
    }
}

/// Relative float difference check (`1e-6` relative tolerance).
pub fn floats_differ(a: f64, b: f64) -> bool {
    (a - b).abs() > 1e-6 * (1.0 + a.abs().max(b.abs()))
}

/// Deduplicates finite float values using [`floats_differ`].
pub fn unique_floats(values: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for v in values {
        if v.is_finite() && !out.iter().any(|&existing| !floats_differ(existing, v)) {
            out.push(v);
        }
    }
    out
}

/// Formats a list of floats with up to 6 decimal places, trimming trailing zeroes.
pub fn format_float_list(vals: &[f64]) -> String {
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

fn materials_options_differ(a: Option<&MaterialsOptions>, b: Option<&MaterialsOptions>) -> bool {
    match (a, b) {
        (None, None) => false,
        (Some(x), Some(y)) => {
            x.species_a != y.species_a
                || x.species_b != y.species_b
                || floats_differ(f64::from(x.cutoff), f64::from(y.cutoff))
                || x.axis != y.axis
                || x.bins != y.bins
        }
        _ => true,
    }
}

/// Compares all 14 fields of [`AnalyticsParams`], using relative float tolerance for
/// `stats_discard`, `msd_fit_skip`, `rdf_r_max`, `dbscan_radius`, and `materials.cutoff`,
/// and exact comparison for integer, filter, and `materials_pairs` fields.
pub fn analytics_params_differ(a: &AnalyticsParams, b: &AnalyticsParams) -> bool {
    floats_differ(a.stats_discard, b.stats_discard)
        || floats_differ(a.msd_fit_skip, b.msd_fit_skip)
        || floats_differ(f64::from(a.rdf_r_max), f64::from(b.rdf_r_max))
        || a.rdf_bins != b.rdf_bins
        || a.sq_q_points != b.sq_q_points
        || a.density_axis != b.density_axis
        || a.density_bins != b.density_bins
        || a.velocity_bins != b.velocity_bins
        || floats_differ(f64::from(a.dbscan_radius), f64::from(b.dbscan_radius))
        || a.dbscan_min_points != b.dbscan_min_points
        || a.dbscan_species_filter != b.dbscan_species_filter
        || a.max_heavy_particles != b.max_heavy_particles
        || materials_options_differ(a.materials.as_ref(), b.materials.as_ref())
        || a.materials_pairs != b.materials_pairs
}

/// Compares two optional raw JSON `analytics_params` values, preferring typed 14-field
/// [`analytics_params_differ`] when both deserialize as [`AnalyticsParams`] and falling back
/// to tolerance-aware JSON comparison for partial fixture objects.
pub(crate) fn raw_analytics_params_differ(a: Option<&Value>, b: Option<&Value>) -> bool {
    match (a, b) {
        (None, None) => false,
        (Some(va), Some(vb)) => {
            if let (Ok(pa), Ok(pb)) = (
                serde_json::from_value::<AnalyticsParams>(va.clone()),
                serde_json::from_value::<AnalyticsParams>(vb.clone()),
            ) {
                return analytics_params_differ(&pa, &pb);
            }
            json_analytics_differ(va, vb)
        }
        _ => true,
    }
}

fn json_analytics_differ(a: &Value, b: &Value) -> bool {
    let (Some(ma), Some(mb)) = (a.as_object(), b.as_object()) else {
        return a != b;
    };
    if ma.len() != mb.len() {
        return true;
    }
    for (k, va) in ma {
        let Some(vb) = mb.get(k) else {
            return true;
        };
        let is_float_field = matches!(
            k.as_str(),
            "stats_discard" | "msd_fit_skip" | "rdf_r_max" | "dbscan_radius"
        );
        if is_float_field {
            if let (Some(fa), Some(fb)) = (va.as_f64(), vb.as_f64()) {
                if floats_differ(fa, fb) {
                    return true;
                }
                continue;
            }
        }
        if k == "materials" {
            if let (Ok(oa), Ok(ob)) = (
                serde_json::from_value::<Option<MaterialsOptions>>(va.clone()),
                serde_json::from_value::<Option<MaterialsOptions>>(vb.clone()),
            ) {
                if materials_options_differ(oa.as_ref(), ob.as_ref()) {
                    return true;
                }
                continue;
            }
        }
        if va != vb {
            return true;
        }
    }
    false
}
