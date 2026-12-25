//! Shared comparison metadata extraction, caveat aggregation, and compatibility auditing.

mod compatibility;
mod metadata;
mod params_checks;
mod protocol;

#[cfg(test)]
mod tests;

pub use compatibility::{
    audit_comparison, check_compatibility, check_within_ensemble_heterogeneity,
    format_caveat_warnings, format_ensemble_caveat_warnings, format_reliability_warnings,
    ComparisonDiagnostics, CompatibilityWarning,
};
pub use metadata::{
    analytics_params_differ, extract_materials_metadata, extract_species_label, floats_differ,
    format_float_list, unique_floats, MaterialsMetadata, RunMetadata,
};
