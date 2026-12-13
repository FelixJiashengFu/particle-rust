use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;

use serde::de::{DeserializeSeed, MapAccess, Visitor};
use serde::Deserializer;

/// Registered Studio locales: `(generated_const_name, catalog_filename)`.
/// Adding a new locale requires adding its JSON file under `locales/`, one entry here,
/// and one variant in `UiLang`.
const LOCALES: &[(&str, &str)] = &[
    ("EN", "en.json"),
    ("ZH", "zh.json"),
    ("UK", "uk.json"),
    ("FR", "fr.json"),
    ("DE", "de.json"),
];

/// Semantic keys allowed to keep the English string verbatim in non-English locales
/// (typeface names, scientific colormap identifiers, etc.).
const PASS_THROUGH_KEYS: &[&str] = &[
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

// Cognates, proper names and standard notation may match English in a particular
// locale. Keep these exceptions scoped so other catalogs still reject copied text.
fn shared_terms(locale: &str) -> &'static [&'static str] {
    match locale {
        "FR" => &[
            "action",
            "auto",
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

fn main() {
    generate_i18n_catalog();

    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(target_os = "windows")]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico");
        res.set("ProductName", "Particle/Dance");
        res.set(
            "FileDescription",
            "GPU Force-Field & Molecular Dynamics Studio",
        );
        res.compile()
            .expect("Failed to compile Windows icon resource");
    }
}

/// Deserializes a JSON object of string->string while rejecting duplicate keys.
struct UniqueStringMapSeed<'a> {
    file: &'a str,
}

impl<'de> DeserializeSeed<'de> for UniqueStringMapSeed<'_> {
    type Value = BTreeMap<String, String>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueStringMapVisitor<'a> {
            file: &'a str,
        }

        impl<'de> Visitor<'de> for UniqueStringMapVisitor<'_> {
            type Value = BTreeMap<String, String>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "a JSON object mapping message keys to strings")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = access.next_entry::<String, String>()? {
                    if map.insert(key.clone(), value).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate key `{key}` in locale catalog `{}`",
                            self.file
                        )));
                    }
                }
                Ok(map)
            }
        }

        deserializer.deserialize_map(UniqueStringMapVisitor { file: self.file })
    }
}

fn parse_catalog(locales_dir: &Path, filename: &str) -> BTreeMap<String, String> {
    let path = locales_dir.join(filename);
    println!("cargo:rerun-if-changed={}", path.display());
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read locale catalog `{}`: {e}", path.display()));
    let mut de = serde_json::Deserializer::from_str(&raw);
    let map = UniqueStringMapSeed { file: filename }
        .deserialize(&mut de)
        .unwrap_or_else(|e| panic!("invalid locale catalog `{filename}`: {e}"));
    de.end()
        .unwrap_or_else(|e| panic!("trailing data in locale catalog `{filename}`: {e}"));
    map
}

fn to_pascal_case(key: &str) -> String {
    assert!(
        !key.is_empty(),
        "locale catalog contains an empty message key"
    );
    let mut out = String::with_capacity(key.len());
    for part in key.split('_') {
        assert!(
            !part.is_empty(),
            "locale key `{key}` must use single underscores without leading/trailing underscores"
        );
        let mut chars = part.chars();
        let first = chars.next().unwrap();
        assert!(
            first.is_ascii_lowercase() || first.is_ascii_digit(),
            "locale key `{key}` must be lowercase ASCII snake_case (found `{first}`)"
        );
        out.push(first.to_ascii_uppercase());
        for ch in chars {
            assert!(
                ch.is_ascii_lowercase() || ch.is_ascii_digit(),
                "locale key `{key}` must be lowercase ASCII snake_case (found `{ch}`)"
            );
            out.push(ch);
        }
    }
    assert!(
        out.chars().next().is_some_and(|c| c.is_ascii_alphabetic()),
        "locale key `{key}` must start with an ASCII letter"
    );
    out
}

fn generate_i18n_catalog() {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set");
    let locales_dir = Path::new(&manifest_dir).join("locales");
    println!("cargo:rerun-if-changed={}", locales_dir.display());

    let pass_through: BTreeSet<&str> = PASS_THROUGH_KEYS.iter().copied().collect();

    let mut catalogs: Vec<(&str, &str, BTreeMap<String, String>)> =
        Vec::with_capacity(LOCALES.len());
    for &(const_name, filename) in LOCALES {
        let map = parse_catalog(&locales_dir, filename);
        catalogs.push((const_name, filename, map));
    }

    let (_, base_file, base_map) = &catalogs[0];
    let base_keys: BTreeSet<&String> = base_map.keys().collect();

    // Ensure every pass-through entry actually exists in the base catalog.
    for &pt in &pass_through {
        assert!(
            base_map.contains_key(pt),
            "PASS_THROUGH_KEYS entry `{pt}` does not exist in `{base_file}`"
        );
    }

    // Validate exact key parity, non-empty values, and pass-through rules across all locales.
    for &(const_name, filename, ref map) in &catalogs {
        let keys: BTreeSet<&String> = map.keys().collect();
        let missing: Vec<&str> = base_keys.difference(&keys).map(|k| k.as_str()).collect();
        if !missing.is_empty() {
            panic!(
                "locale catalog `{filename}` is missing {} key(s) present in `{base_file}`: {missing:?}",
                missing.len()
            );
        }
        let extra: Vec<&str> = keys.difference(&base_keys).map(|k| k.as_str()).collect();
        if !extra.is_empty() {
            panic!(
                "locale catalog `{filename}` has {} extra key(s) not present in `{base_file}`: {extra:?}",
                extra.len()
            );
        }
        for (key, value) in map {
            assert!(
                !value.trim().is_empty(),
                "locale catalog `{filename}` has empty translation for key `{key}`"
            );
            if const_name != "EN"
                && value == &base_map[key]
                && !pass_through.contains(key.as_str())
                && !shared_terms(const_name).contains(&key.as_str())
            {
                panic!(
                    "locale catalog `{filename}` leaves key `{key}` untranslated (identical to `{base_file}`: {value:?}); translate it or document the shared term for this locale"
                );
            }
        }
    }

    // Build variant list and ensure no PascalCase collisions.
    let mut variants: Vec<(&String, String)> = Vec::with_capacity(base_map.len());
    let mut seen_variants: BTreeMap<String, &String> = BTreeMap::new();
    for key in base_map.keys() {
        let variant = to_pascal_case(key);
        if let Some(prev) = seen_variants.insert(variant.clone(), key) {
            panic!("locale keys `{prev}` and `{key}` collide on Msg variant `{variant}`");
        }
        variants.push((key, variant));
    }

    assert!(
        variants.len() <= u16::MAX as usize,
        "message catalog exceeds u16::MAX variants"
    );

    let mut code = String::with_capacity(128 * 1024);
    writeln!(
        code,
        "// @generated by crates/hive-app/build.rs from crates/hive-app/locales/*.json. Do not edit."
    )
    .unwrap();
    writeln!(code, "#[cfg_attr(not(test), deny(dead_code))]").unwrap();
    writeln!(code, "#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]").unwrap();
    writeln!(code, "#[repr(u16)]").unwrap();
    writeln!(code, "pub enum Msg {{").unwrap();
    for (_, variant) in &variants {
        writeln!(code, "    {variant},").unwrap();
    }
    writeln!(code, "}}\n").unwrap();

    writeln!(code, "#[cfg(test)]").unwrap();
    writeln!(code, "pub const ALL_MSGS: &[Msg] = &[").unwrap();
    for (_, variant) in &variants {
        writeln!(code, "    Msg::{variant},").unwrap();
    }
    writeln!(code, "];\n").unwrap();

    for &(const_name, _, ref map) in &catalogs {
        writeln!(code, "const {const_name}: &[&str] = &[").unwrap();
        for (key, _) in &variants {
            let value = &map[*key];
            writeln!(code, "    {value:?},").unwrap();
        }
        writeln!(code, "];\n").unwrap();
    }

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR is set");
    let out_path = Path::new(&out_dir).join("i18n_generated.rs");
    fs::write(&out_path, code)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}
