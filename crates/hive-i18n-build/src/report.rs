//! Report i18n catalog loading, structural validation, and Rust code generation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde_json::{Map, Value};

use crate::json::parse_unique_json_file;
use crate::studio::StudioCatalogs;

/// Ordered list of locales required in `reports.json`.
pub const REPORT_LOCALES: &[&str] = &["en", "zh", "uk", "fr", "de"];

/// Canonical warning aliases required in `reports.json`.
pub const REQUIRED_WARNING_ALIASES: &[(&str, &str)] = &[
    ("low_effective_count", "low_effective_samples"),
    ("high_rhat", "check_replica_agreement"),
];

/// Section names validated uniformly in `reports.json`.
pub const REPORT_SECTIONS: &[&str] = &["warnings", "lab", "mixing", "research", "sweep"];

/// Validated and resolved report catalog data ready for Rust codegen or contract testing.
#[derive(Debug, Clone)]
pub struct ResolvedReportCatalog {
    pub warnings: BTreeMap<String, Value>,
    pub warning_aliases: BTreeMap<String, String>,
    pub lab: BTreeMap<String, Value>,
    pub mixing: BTreeMap<String, Value>,
    pub research: BTreeMap<String, Value>,
    pub sweep: BTreeMap<String, Value>,
}

/// Report entry IDs allowed to keep the English string verbatim in a given locale.
pub fn report_shared_terms(locale: &str) -> &'static [&'static str] {
    match locale {
        "zh" => &["lab.holmP"],
        "uk" => &["lab.paint[3]", "sweep.colSem"],
        "fr" => &[
            "lab.condition",
            "lab.paint[3]",
            "lab.siteLabel",
            "lab.source",
            "mixing.count",
            "mixing.species",
            "research.col_notes",
            "research.sk_auto",
            "sweep.colCondition",
            "sweep.colSem",
            "sweep.conditions",
            "sweep.thermoFile",
        ],
        "de" => &[
            "lab.paint[3]",
            "lab.scaleLinear",
            "lab.schema",
            "mixing.frame",
            "research.col_start_t0",
            "research.sk_auto",
            "sweep.colSem",
            "sweep.schema",
        ],
        _ => &[],
    }
}

/// Extracts `{placeholder}` tokens from a message template.
pub fn extract_placeholders(s: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start && j < bytes.len() && bytes[j] == b'}' {
                out.insert(s[start..j].to_owned());
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Resolves and validates a single report catalog entry (`@studio:<key>` or locale map).
pub fn resolve_report_entry(
    entry_id: &str,
    value: &Value,
    studio_catalogs: &StudioCatalogs,
) -> Result<Vec<String>, String> {
    if let Some(s) = value.as_str() {
        let studio_key = s.strip_prefix("@studio:").ok_or_else(|| {
            format!(
                "report catalog entry `{entry_id}` string value must be a `@studio:<key>` reference, got {s:?}"
            )
        })?;
        let mut row = Vec::with_capacity(REPORT_LOCALES.len());
        for &locale in REPORT_LOCALES {
            let catalog = studio_catalogs
                .get(locale)
                .ok_or_else(|| format!("missing Studio catalog for locale `{locale}`"))?;
            let resolved = catalog.get(studio_key).ok_or_else(|| {
                format!(
                    "report catalog entry `{entry_id}` references unknown Studio key `{studio_key}` in `{locale}.json`"
                )
            })?;
            row.push(resolved.clone());
        }
        return Ok(row);
    }

    let obj = value.as_object().ok_or_else(|| {
        format!(
            "report catalog entry `{entry_id}` must be a `@studio:<key>` reference or locale object"
        )
    })?;
    let expected: BTreeSet<&str> = REPORT_LOCALES.iter().copied().collect();
    let actual: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    if actual != expected {
        return Err(format!(
            "report catalog entry `{entry_id}` must define exact locales {REPORT_LOCALES:?}, found {actual:?}"
        ));
    }

    let en_val = obj["en"]
        .as_str()
        .ok_or_else(|| format!("report catalog entry `{entry_id}.en` must be a string"))?;
    if en_val.trim().is_empty() {
        return Err(format!(
            "report catalog entry `{entry_id}.en` must not be empty"
        ));
    }
    let en_placeholders = extract_placeholders(en_val);

    let mut row = Vec::with_capacity(REPORT_LOCALES.len());
    for &locale in REPORT_LOCALES {
        let translated = obj[locale].as_str().ok_or_else(|| {
            format!("report catalog entry `{entry_id}.{locale}` must be a string")
        })?;
        if translated.trim().is_empty() {
            return Err(format!(
                "report catalog entry `{entry_id}.{locale}` must not be empty"
            ));
        }
        let placeholders = extract_placeholders(translated);
        if placeholders != en_placeholders {
            return Err(format!(
                "report catalog entry `{entry_id}.{locale}` placeholders {placeholders:?} do not match English {en_placeholders:?}"
            ));
        }
        if locale != "en"
            && translated == en_val
            && !report_shared_terms(locale).contains(&entry_id)
        {
            return Err(format!(
                "report catalog entry `{entry_id}.{locale}` leaves string untranslated (identical to English: {translated:?}); translate it or document the shared term"
            ));
        }
        row.push(translated.to_owned());
    }
    Ok(row)
}

/// Validates and resolves all entries in a single report catalog section.
pub fn resolve_section(
    section_name: &str,
    section: &Map<String, Value>,
    studio_catalogs: &StudioCatalogs,
) -> Result<BTreeMap<String, Value>, String> {
    if section.is_empty() {
        return Err(format!(
            "report catalog section `{section_name}` must not be empty"
        ));
    }

    let mut resolved = BTreeMap::new();
    for (key, value) in section {
        let entry_id = format!("{section_name}.{key}");
        if let Some(items) = value.as_array() {
            if items.is_empty() {
                return Err(format!(
                    "report catalog array `{entry_id}` must not be empty"
                ));
            }
            let mut per_locale: Vec<Vec<Value>> =
                vec![Vec::with_capacity(items.len()); REPORT_LOCALES.len()];
            for (idx, item) in items.iter().enumerate() {
                let item_id = format!("{entry_id}[{idx}]");
                let row = resolve_report_entry(&item_id, item, studio_catalogs)?;
                for (lang_idx, text) in row.into_iter().enumerate() {
                    per_locale[lang_idx].push(Value::String(text));
                }
            }
            resolved.insert(
                key.clone(),
                Value::Array(per_locale.into_iter().map(Value::Array).collect()),
            );
        } else {
            let row = resolve_report_entry(&entry_id, value, studio_catalogs)?;
            resolved.insert(
                key.clone(),
                Value::Array(row.into_iter().map(Value::String).collect()),
            );
        }
    }
    Ok(resolved)
}

fn require_object<'a>(
    root: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a Map<String, Value>, String> {
    root.get(key)
        .and_then(Value::as_object)
        .ok_or_else(|| format!("reports.json must declare a `{key}` object"))
}

fn validate_warning_aliases(
    aliases_obj: &Map<String, Value>,
    warnings: &BTreeMap<String, Value>,
) -> Result<BTreeMap<String, String>, String> {
    for &(alias, expected_target) in REQUIRED_WARNING_ALIASES {
        let actual_target = aliases_obj
            .get(alias)
            .and_then(Value::as_str)
            .ok_or_else(|| {
                format!("reports.json `warning_aliases` is missing required alias `{alias}`")
            })?;
        if actual_target != expected_target {
            return Err(format!(
                "reports.json warning alias `{alias}` must map to `{expected_target}`, got `{actual_target}`"
            ));
        }
    }

    let mut warning_aliases = BTreeMap::new();
    for (alias, target_val) in aliases_obj {
        let target = target_val.as_str().ok_or_else(|| {
            format!("reports.json warning alias `{alias}` must map to a string target")
        })?;
        if !warnings.contains_key(target) {
            return Err(format!(
                "reports.json warning alias `{alias}` points to unknown canonical warning `{target}`"
            ));
        }
        warning_aliases.insert(alias.clone(), target.to_owned());
    }
    Ok(warning_aliases)
}

/// Validates a parsed `reports.json` root value against `studio_catalogs`.
pub fn validate_report_catalog_value(
    root: &Value,
    studio_catalogs: &StudioCatalogs,
) -> Result<ResolvedReportCatalog, String> {
    let root_obj = root
        .as_object()
        .ok_or_else(|| "reports.json root must be a JSON object".to_owned())?;

    let locales_arr = root_obj
        .get("locales")
        .and_then(Value::as_array)
        .ok_or_else(|| "reports.json must declare a `locales` array".to_owned())?;
    let mut locales = Vec::with_capacity(locales_arr.len());
    for entry in locales_arr {
        let code = entry
            .as_str()
            .ok_or_else(|| "reports.json `locales` entries must be strings".to_owned())?;
        locales.push(code);
    }
    if locales != REPORT_LOCALES {
        return Err(format!(
            "reports.json `locales` must match {REPORT_LOCALES:?}, found {locales:?}"
        ));
    }

    let warnings = resolve_section(
        "warnings",
        require_object(root_obj, "warnings")?,
        studio_catalogs,
    )?;
    let warning_aliases =
        validate_warning_aliases(require_object(root_obj, "warning_aliases")?, &warnings)?;

    let mut lab = resolve_section("lab", require_object(root_obj, "lab")?, studio_catalogs)?;
    for (code, row) in &warnings {
        if lab.insert(code.clone(), row.clone()).is_some() {
            return Err(format!("lab section duplicates warning key `{code}`"));
        }
    }
    for (alias, target) in &warning_aliases {
        if lab
            .insert(alias.clone(), warnings[target].clone())
            .is_some()
        {
            return Err(format!("lab section duplicates warning alias `{alias}`"));
        }
    }

    let mixing = resolve_section(
        "mixing",
        require_object(root_obj, "mixing")?,
        studio_catalogs,
    )?;
    let research = resolve_section(
        "research",
        require_object(root_obj, "research")?,
        studio_catalogs,
    )?;
    let sweep = resolve_section("sweep", require_object(root_obj, "sweep")?, studio_catalogs)?;

    Ok(ResolvedReportCatalog {
        warnings,
        warning_aliases,
        lab,
        mixing,
        research,
        sweep,
    })
}

/// Loads and validates `locales/reports.json` against `studio_catalogs`.
pub fn load_and_validate_report_catalog(
    locales_dir: &Path,
    studio_catalogs: &StudioCatalogs,
) -> Result<ResolvedReportCatalog, String> {
    let report_catalog_path = locales_dir.join("reports.json");
    let root = parse_unique_json_file(&report_catalog_path, "reports.json")?;
    validate_report_catalog_value(&root, studio_catalogs)
}

/// Reads and validates `locales/report_tokens.css`.
pub fn load_report_tokens_css(locales_dir: &Path) -> Result<String, String> {
    let tokens_path = locales_dir.join("report_tokens.css");
    let tokens_css = fs::read_to_string(&tokens_path).map_err(|e| {
        format!(
            "failed to read report CSS tokens `{}`: {e}",
            tokens_path.display()
        )
    })?;
    if !(tokens_css.contains("--hive-bg:") && tokens_css.contains("[data-theme=\"dark\"]")) {
        return Err(
            "report_tokens.css must define light and dark --hive-* CSS custom properties"
                .to_owned(),
        );
    }
    Ok(tokens_css)
}

/// Renders the contents of `report_catalog_generated.rs`.
pub fn render_report_catalog_rs(
    catalog: &ResolvedReportCatalog,
    tokens_css: &str,
) -> Result<String, String> {
    let lab_json = serde_json::to_string(&catalog.lab)
        .map_err(|e| format!("serialize lab report translations: {e}"))?;
    let mixing_json = serde_json::to_string(&catalog.mixing)
        .map_err(|e| format!("serialize mixing report translations: {e}"))?;
    let sweep_json = serde_json::to_string(&catalog.sweep)
        .map_err(|e| format!("serialize sweep report translations: {e}"))?;

    let mut code = String::with_capacity(
        lab_json.len() + mixing_json.len() + sweep_json.len() + tokens_css.len() + 512,
    );
    let _ = writeln!(
        code,
        "// @generated by hive-i18n-build from crates/hive-app/locales/reports.json and report_tokens.css. Do not edit."
    );
    let _ = writeln!(code, "pub const REPORT_TOKENS_CSS: &str = {tokens_css:?};");
    let _ = writeln!(
        code,
        "pub const LAB_TRANSLATIONS_JSON: &str = {lab_json:?};"
    );
    let _ = writeln!(
        code,
        "pub const MIXING_TRANSLATIONS_JSON: &str = {mixing_json:?};"
    );
    let _ = writeln!(
        code,
        "pub const SWEEP_TRANSLATIONS_JSON: &str = {sweep_json:?};"
    );
    Ok(code)
}

/// Loads, validates, and writes `report_catalog_generated.rs` into `out_dir`.
pub fn generate_report_catalog(
    locales_dir: &Path,
    out_dir: &Path,
    studio_catalogs: &StudioCatalogs,
) -> Result<ResolvedReportCatalog, String> {
    let catalog = load_and_validate_report_catalog(locales_dir, studio_catalogs)?;
    let tokens_css = load_report_tokens_css(locales_dir)?;
    let code = render_report_catalog_rs(&catalog, &tokens_css)?;
    let out_path = out_dir.join("report_catalog_generated.rs");
    fs::write(&out_path, code)
        .map_err(|e| format!("failed to write `{}`: {e}", out_path.display()))?;
    Ok(catalog)
}
