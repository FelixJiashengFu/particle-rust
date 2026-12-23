//! Studio UI i18n catalog loading, validation, and Rust code generation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::json::parse_unique_string_map_file;

/// Registered Studio locales: `(generated_const_name, locale_code, catalog_filename)`.
/// Adding a new locale requires adding its JSON file under `locales/`, one entry here,
/// and one variant in `UiLang`.
pub const STUDIO_LOCALES: &[(&str, &str, &str)] = &[
    ("EN", "en", "en.json"),
    ("ZH", "zh", "zh.json"),
    ("UK", "uk", "uk.json"),
    ("FR", "fr", "fr.json"),
    ("DE", "de", "de.json"),
];

/// Semantic keys allowed to keep the English string verbatim in non-English locales
/// (typeface names, scientific colormap identifiers, etc.).
pub const PASS_THROUGH_KEYS: &[&str] = &[
    "colormap_coolwarm",
    "colormap_inferno",
    "colormap_magma",
    "colormap_plasma",
    "colormap_turbo",
    "colormap_viridis",
    "interface_font_noto_sans",
    "interface_font_noto_serif",
    "interface_font_wenkai",
    "interface_font_xiaowei",
    "rdf",
];

/// Map from lowercase locale code (`"en"`, `"zh"`, `"uk"`, `"fr"`, `"de"`) to Studio message catalog.
pub type StudioCatalogs = BTreeMap<&'static str, BTreeMap<String, String>>;

/// Cognates, proper names and standard notation allowed to match English in a particular locale.
pub fn shared_terms(locale_const: &str) -> &'static [&'static str] {
    match locale_const {
        "FR" => &[
            "action",
            "auto",
            "barostat",
            "berendsen",
            "brush_max",
            "brush_min",
            "extended_xyz",
            "force",
            "h",
            "iso",
            "jade",
            "lab_conditions",
            "lab_coord",
            "lab_map",
            "langevin",
            "langevin_baoab",
            "local",
            "maxwell_boltzmann",
            "mixing_contacts",
            "msd",
            "notifications",
            "ortho",
            "particle_position",
            "passes",
            "pause",
            "position",
            "press",
            "range_max",
            "range_min",
            "rose",
            "spoken_fx",
            "spoken_fy",
            "spoken_fz",
            "stat_max",
            "stat_min",
            "stats",
            "studio",
            "temp",
            "texture_strength",
            "theme_graphite_name",
            "theme_group_texture",
            "theme_terrazzo_name",
            "thermo",
            "thermostat",
            "tool_vortex",
            "violet",
            "zao_dimensions",
            "zao_port",
            "zoom_plus",
        ],
        "DE" => &[
            "barostat",
            "berendsen",
            "cluster",
            "cluster_radius",
            "extended_xyz",
            "h",
            "integrator",
            "langevin",
            "langevin_baoab",
            "msd",
            "radius",
            "studio",
            "temp",
            "thermostat",
            "zao_port",
        ],
        _ => &[],
    }
}

/// Converts a lowercase ASCII `snake_case` message key to a Rust `PascalCase` enum variant name.
pub fn to_pascal_case(key: &str) -> Result<String, String> {
    if key.is_empty() {
        return Err("locale catalog contains an empty message key".to_owned());
    }
    let mut out = String::with_capacity(key.len());
    for part in key.split('_') {
        if part.is_empty() {
            return Err(format!(
                "locale key `{key}` must use single underscores without leading/trailing underscores"
            ));
        }
        let mut chars = part.chars();
        let Some(first) = chars.next() else {
            return Err(format!("locale key `{key}` contains an empty segment"));
        };
        if !(first.is_ascii_lowercase() || first.is_ascii_digit()) {
            return Err(format!(
                "locale key `{key}` must be lowercase ASCII snake_case (found `{first}`)"
            ));
        }
        out.push(first.to_ascii_uppercase());
        for ch in chars {
            if !(ch.is_ascii_lowercase() || ch.is_ascii_digit()) {
                return Err(format!(
                    "locale key `{key}` must be lowercase ASCII snake_case (found `{ch}`)"
                ));
            }
            out.push(ch);
        }
    }
    if !out.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return Err(format!(
            "locale key `{key}` must start with an ASCII letter"
        ));
    }
    Ok(out)
}

/// Loads all registered Studio locale JSON files from `locales_dir` with duplicate-key rejection.
pub fn load_studio_catalogs(locales_dir: &Path) -> Result<StudioCatalogs, String> {
    let mut catalogs = BTreeMap::new();
    for &(_, locale_code, filename) in STUDIO_LOCALES {
        let map = parse_unique_string_map_file(&locales_dir.join(filename), filename)?;
        catalogs.insert(locale_code, map);
    }
    Ok(catalogs)
}

fn validate_locale_entries(
    const_name: &str,
    filename: &str,
    map: &BTreeMap<String, String>,
    base_file: &str,
    base_map: &BTreeMap<String, String>,
    pass_through: &BTreeSet<&str>,
) -> Result<(), String> {
    let base_keys: BTreeSet<&String> = base_map.keys().collect();
    let keys: BTreeSet<&String> = map.keys().collect();

    let missing: Vec<&str> = base_keys.difference(&keys).map(|k| k.as_str()).collect();
    if !missing.is_empty() {
        return Err(format!(
            "locale catalog `{filename}` is missing {} key(s) present in `{base_file}`: {missing:?}",
            missing.len()
        ));
    }
    let extra: Vec<&str> = keys.difference(&base_keys).map(|k| k.as_str()).collect();
    if !extra.is_empty() {
        return Err(format!(
            "locale catalog `{filename}` has {} extra key(s) not present in `{base_file}`: {extra:?}",
            extra.len()
        ));
    }

    for (key, value) in map {
        if value.trim().is_empty() {
            return Err(format!(
                "locale catalog `{filename}` has empty translation for key `{key}`"
            ));
        }
        if const_name != "EN"
            && value == &base_map[key]
            && !pass_through.contains(key.as_str())
            && !shared_terms(const_name).contains(&key.as_str())
        {
            return Err(format!(
                "locale catalog `{filename}` leaves key `{key}` untranslated (identical to `{base_file}`: {value:?}); translate it or document the shared term for this locale"
            ));
        }
    }
    Ok(())
}

/// Validates Studio catalogs for key parity, non-empty values, pass-through/shared-term rules,
/// and collision-free PascalCase variant names.
pub fn validate_studio_catalogs(
    catalogs: &StudioCatalogs,
    pass_through_keys: &[&str],
) -> Result<Vec<(String, String)>, String> {
    let (_, base_code, base_file) = STUDIO_LOCALES[0];
    let base_map = catalogs
        .get(base_code)
        .ok_or_else(|| format!("missing base locale catalog `{base_file}`"))?;

    let pass_through: BTreeSet<&str> = pass_through_keys.iter().copied().collect();
    for &pt in &pass_through {
        if !base_map.contains_key(pt) {
            return Err(format!(
                "PASS_THROUGH_KEYS entry `{pt}` does not exist in `{base_file}`"
            ));
        }
    }

    for &(const_name, locale_code, filename) in STUDIO_LOCALES {
        let map = catalogs
            .get(locale_code)
            .ok_or_else(|| format!("missing locale catalog `{filename}`"))?;
        validate_locale_entries(
            const_name,
            filename,
            map,
            base_file,
            base_map,
            &pass_through,
        )?;
    }

    let mut variants: Vec<(String, String)> = Vec::with_capacity(base_map.len());
    let mut seen_variants: BTreeMap<String, &String> = BTreeMap::new();
    for key in base_map.keys() {
        let variant = to_pascal_case(key)?;
        if let Some(prev) = seen_variants.insert(variant.clone(), key) {
            return Err(format!(
                "locale keys `{prev}` and `{key}` collide on Msg variant `{variant}`"
            ));
        }
        variants.push((key.clone(), variant));
    }

    if variants.len() > u16::MAX as usize {
        return Err("message catalog exceeds u16::MAX variants".to_owned());
    }

    Ok(variants)
}

/// Renders the contents of `i18n_generated.rs` from validated Studio catalogs and variants.
pub fn render_studio_catalog_rs(
    catalogs: &StudioCatalogs,
    variants: &[(String, String)],
) -> Result<String, String> {
    let mut code = String::with_capacity(128 * 1024);
    let _ = writeln!(
        code,
        "// @generated by hive-i18n-build from crates/hive-app/locales/*.json. Do not edit."
    );
    let _ = writeln!(code, "#[cfg_attr(not(test), deny(dead_code))]");
    let _ = writeln!(code, "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]");
    let _ = writeln!(code, "#[repr(u16)]");
    let _ = writeln!(code, "pub enum Msg {{");
    for (_, variant) in variants {
        let _ = writeln!(code, "    {variant},");
    }
    let _ = writeln!(code, "}}\n");

    let _ = writeln!(code, "#[cfg(test)]");
    let _ = writeln!(code, "pub const ALL_MSGS: &[Msg] = &[");
    for (_, variant) in variants {
        let _ = writeln!(code, "    Msg::{variant},");
    }
    let _ = writeln!(code, "];\n");

    for &(const_name, locale_code, filename) in STUDIO_LOCALES {
        let map = catalogs
            .get(locale_code)
            .ok_or_else(|| format!("missing locale catalog `{filename}`"))?;
        let _ = writeln!(code, "const {const_name}: &[&str] = &[");
        for (key, _) in variants {
            let value = map
                .get(key)
                .ok_or_else(|| format!("missing key `{key}` in `{filename}`"))?;
            let _ = writeln!(code, "    {value:?},");
        }
        let _ = writeln!(code, "];\n");
    }
    Ok(code)
}

/// Loads, validates, and writes `i18n_generated.rs` into `out_dir`, returning the loaded catalogs.
pub fn generate_studio_catalog(
    locales_dir: &Path,
    out_dir: &Path,
) -> Result<StudioCatalogs, String> {
    let catalogs = load_studio_catalogs(locales_dir)?;
    let variants = validate_studio_catalogs(&catalogs, PASS_THROUGH_KEYS)?;
    let code = render_studio_catalog_rs(&catalogs, &variants)?;
    let out_path = out_dir.join("i18n_generated.rs");
    fs::write(&out_path, code)
        .map_err(|e| format!("failed to write `{}`: {e}", out_path.display()))?;
    Ok(catalogs)
}
