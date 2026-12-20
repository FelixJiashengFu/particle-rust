//! Build-time i18n catalog parsing, validation, and Rust code generation for `hive-app`.

pub mod json;
pub mod report;
pub mod studio;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

pub use json::{
    parse_unique_json_file, parse_unique_json_str, parse_unique_string_map_file,
    parse_unique_string_map_str,
};
pub use report::{
    extract_placeholders, generate_report_catalog, load_and_validate_report_catalog,
    load_report_tokens_css, render_report_catalog_rs, report_shared_terms, resolve_report_entry,
    resolve_section, validate_report_catalog_value, ResolvedReportCatalog, REPORT_LOCALES,
    REPORT_SECTIONS, REQUIRED_WARNING_ALIASES,
};
pub use studio::{
    generate_studio_catalog, load_studio_catalogs, render_studio_catalog_rs, shared_terms,
    to_pascal_case, validate_studio_catalogs, StudioCatalogs, PASS_THROUGH_KEYS, STUDIO_LOCALES,
};

/// Returns all paths under `locales_dir` that Cargo should watch via `cargo:rerun-if-changed`.
pub fn rerun_paths(locales_dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::with_capacity(STUDIO_LOCALES.len() + 3);
    paths.push(locales_dir.to_path_buf());
    for &(_, _, filename) in STUDIO_LOCALES {
        paths.push(locales_dir.join(filename));
    }
    paths.push(locales_dir.join("reports.json"));
    paths.push(locales_dir.join("report_tokens.css"));
    paths
}

/// Generates both `i18n_generated.rs` and `report_catalog_generated.rs` into `out_dir`.
pub fn generate_all(locales_dir: &Path, out_dir: &Path) -> Result<(), String> {
    let studio_catalogs = generate_studio_catalog(locales_dir, out_dir)?;
    let _report_catalog = generate_report_catalog(locales_dir, out_dir, &studio_catalogs)?;
    Ok(())
}
