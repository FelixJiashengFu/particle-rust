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
    let studio_catalogs = generate_i18n_catalog();
    generate_report_catalog(&studio_catalogs);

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

#[expect(
    clippy::too_many_lines,
    reason = "legacy build catalog generator predating workspace too_many_lines gate"
)]
fn generate_i18n_catalog() -> BTreeMap<&'static str, BTreeMap<String, String>> {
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

    let mut by_locale = BTreeMap::new();
    for (const_name, _, map) in catalogs {
        let code = match const_name {
            "EN" => "en",
            "ZH" => "zh",
            "UK" => "uk",
            "FR" => "fr",
            "DE" => "de",
            other => panic!("unexpected locale const `{other}`"),
        };
        by_locale.insert(code, map);
    }
    by_locale
}

const REPORT_LOCALES: &[&str] = &["en", "zh", "uk", "fr", "de"];

const REQUIRED_WARNING_KEYS: &[&str] = &[
    "insufficient_samples",
    "single_seed",
    "significant_drift",
    "low_effective_samples",
    "check_replica_agreement",
    "non_finite",
    "short_tail",
    "constant",
    "identical_series",
    "zero_within_variance",
    "extreme_excursion",
    "flat_second_half",
    "short_sk_window",
    "missing_values",
];

const REQUIRED_WARNING_ALIASES: &[(&str, &str)] = &[
    ("low_effective_count", "low_effective_samples"),
    ("high_rhat", "check_replica_agreement"),
];

const REQUIRED_LAB_KEYS: &[&str] = &[
    "lab",
    "protocol",
    "metrics",
    "paint",
    "seed",
    "baseline",
    "step",
    "change",
    "equilibrated",
    "inconclusive",
    "notEquilibrated",
    "drift",
    "perSeed",
    "lowPower",
    "multipleTests",
    "mismatch",
    "no_target_coordination",
    "no_reference_angle",
    "no_valid_fits",
    "partial_missing_fits",
    "validCoverage",
    "coverage",
    "rings",
    "colorRange",
    "allSpecies",
    "provenance",
    "current",
    "condition",
    "mean",
    "ci",
    "signP",
    "holmP",
    "valid",
    "equilibration",
    "check",
    "noObservations",
    "select",
    "noValues",
    "periodic",
    "noPeaks",
    "checkEquilibration",
    "outlier",
    "inEnsemble",
    "schema",
    "binary",
    "utc",
    "platform",
    "origin",
    "source",
    "inMemory",
    "hash",
    "args",
    "save",
    "response",
    "observable",
    "single",
    "paired",
    "errors",
    "real",
    "reciprocal",
    "hover",
    "navLabel",
    "switchLang",
    "summaryCaption",
    "colorBy",
    "siteLabel",
    "peakLabel",
    "siteControls",
    "peakControls",
    "none",
    "prev",
    "next",
    "spaceHelp",
    "selectPeak",
    "scalarCues",
    "plotSummary",
    "spaceSummary",
    "fourierSummary",
    "scaleLog",
    "scaleLinear",
    "interpret",
    "about",
];

const REQUIRED_MIXING_KEYS: &[&str] = &[
    "title",
    "frame",
    "step",
    "time",
    "unlike",
    "random",
    "ratio",
    "largest",
    "domains",
    "observed",
    "pairs",
    "pair",
    "count",
    "enrichment",
    "pairEnrichment",
    "speciesDomains",
    "species",
    "name",
    "particles",
    "prev",
    "next",
    "back",
    "more",
    "cutoff",
    "domainNote",
    "reference",
    "warning",
];

const REQUIRED_RESEARCH_KEYS: &[&str] = &[
    "page_title",
    "eyebrow",
    "heading",
    "particles_label",
    "runs_label",
    "frames_per_run",
    "model_units",
    "seed",
    "start",
    "frames",
    "step",
    "potential_energy",
    "sampling_diagnostics",
    "multi_observable_diagnostics",
    "multi_observable_summary",
    "common_start",
    "one_run",
    "window_auto",
    "window_manual",
    "sk_auto",
    "sk_manual",
    "sk_caption_full",
    "col_observable",
    "col_start_t0",
    "col_retained",
    "col_mean",
    "col_between_sem",
    "col_within_sem",
    "col_notes",
    "diagnostics_note",
    "observables_aria",
    "fig_full_run",
    "fig_potential_energy_half_title",
    "fig_independent_scale",
    "fig_sk_title",
    "fig_local_order_title",
    "neighbors",
    "eligible_fraction",
    "no_qualifying_sites",
    "openmm_title",
    "openmm_note",
    "openmm_pass",
    "openmm_fail",
    "openmm_not_run",
    "openmm_inconclusive",
    "provenance_title",
    "provenance_note",
    "experiment_files_aria",
];

const REQUIRED_SWEEP_KEYS: &[&str] = &[
    "title",
    "protocol",
    "conditions",
    "runs",
    "selectedMean",
    "observableRange",
    "caveats",
    "canonicalOk",
    "nonCanonical",
    "noDrift",
    "driftDetected",
    "omitted",
    "chartTitle",
    "observable",
    "viewMode",
    "mode1d",
    "mode2d",
    "xAxis",
    "yAxis",
    "sliceLabel",
    "singleCondition",
    "noObservables",
    "noSliceMatch",
    "errorsNote",
    "heatmapNote",
    "tableTitle",
    "sortHint",
    "colCondition",
    "colSeeds",
    "colMean",
    "colStd",
    "colSem",
    "colMin",
    "colMax",
    "colCaveats",
    "statusOk",
    "statusDrift",
    "statusNonCanonical",
    "detailTitle",
    "conditionLabel",
    "runFiles",
    "seed",
    "summaryFile",
    "thermoFile",
    "bundleDir",
    "wallTime",
    "bundleFiles",
    "provenance",
    "schema",
    "binary",
    "backend",
    "source",
    "dt",
    "dtVaries",
    "annealing",
    "yes",
    "no",
    "fixedOverrides",
    "none",
    "seedsList",
    "about",
];

fn report_shared_terms(locale: &str) -> &'static [&'static str] {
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

fn extract_placeholders(s: &str) -> BTreeSet<String> {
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

/// Deserializes an arbitrary JSON value while rejecting duplicate keys in every nested object.
struct UniqueJsonValueSeed<'a> {
    file: &'a str,
}

impl<'de> DeserializeSeed<'de> for UniqueJsonValueSeed<'_> {
    type Value = serde_json::Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueJsonVisitor<'a> {
            file: &'a str,
        }

        impl<'de> Visitor<'de> for UniqueJsonVisitor<'_> {
            type Value = serde_json::Value;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "any valid JSON value with unique object keys")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(serde_json::Value::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(serde_json::Value::Number(v.into()))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(serde_json::Value::Number(v.into()))
            }

            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                serde_json::Number::from_f64(v)
                    .map(serde_json::Value::Number)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(serde_json::Value::String(v.to_owned()))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(serde_json::Value::Null)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut vec = Vec::new();
                while let Some(el) =
                    seq.next_element_seed(UniqueJsonValueSeed { file: self.file })?
                {
                    vec.push(el);
                }
                Ok(serde_json::Value::Array(vec))
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut map = serde_json::Map::new();
                while let Some(key) = access.next_key::<String>()? {
                    let val = access.next_value_seed(UniqueJsonValueSeed { file: self.file })?;
                    if map.insert(key.clone(), val).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate key `{key}` in `{}`",
                            self.file
                        )));
                    }
                }
                Ok(serde_json::Value::Object(map))
            }
        }

        deserializer.deserialize_any(UniqueJsonVisitor { file: self.file })
    }
}

fn resolve_report_entry(
    entry_id: &str,
    value: &serde_json::Value,
    studio_catalogs: &BTreeMap<&'static str, BTreeMap<String, String>>,
) -> Vec<String> {
    if let Some(s) = value.as_str() {
        let studio_key = s.strip_prefix("@studio:").unwrap_or_else(|| {
            panic!("report catalog entry `{entry_id}` string value must be a `@studio:<key>` reference, got {s:?}")
        });
        return REPORT_LOCALES
            .iter()
            .map(|&locale| {
                studio_catalogs[locale]
                    .get(studio_key)
                    .unwrap_or_else(|| {
                        panic!("report catalog entry `{entry_id}` references unknown Studio key `{studio_key}` in `{locale}.json`")
                    })
                    .clone()
            })
            .collect();
    }

    let obj = value.as_object().unwrap_or_else(|| {
        panic!("report catalog entry `{entry_id}` must be a `@studio:<key>` reference or locale object")
    });
    let expected: BTreeSet<&str> = REPORT_LOCALES.iter().copied().collect();
    let actual: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
    assert_eq!(
        actual, expected,
        "report catalog entry `{entry_id}` must define exact locales {REPORT_LOCALES:?}, found {actual:?}"
    );

    let en_val = obj["en"]
        .as_str()
        .unwrap_or_else(|| panic!("report catalog entry `{entry_id}.en` must be a string"));
    assert!(
        !en_val.trim().is_empty(),
        "report catalog entry `{entry_id}.en` must not be empty"
    );
    let en_placeholders = extract_placeholders(en_val);

    let mut row = Vec::with_capacity(REPORT_LOCALES.len());
    for &locale in REPORT_LOCALES {
        let translated = obj[locale].as_str().unwrap_or_else(|| {
            panic!("report catalog entry `{entry_id}.{locale}` must be a string")
        });
        assert!(
            !translated.trim().is_empty(),
            "report catalog entry `{entry_id}.{locale}` must not be empty"
        );
        let placeholders = extract_placeholders(translated);
        assert_eq!(
            placeholders, en_placeholders,
            "report catalog entry `{entry_id}.{locale}` placeholders {placeholders:?} do not match English {en_placeholders:?}"
        );
        if locale != "en"
            && translated == en_val
            && !report_shared_terms(locale).contains(&entry_id)
        {
            panic!(
                "report catalog entry `{entry_id}.{locale}` leaves string untranslated (identical to English: {translated:?}); translate it or document the shared term"
            );
        }
        row.push(translated.to_owned());
    }
    row
}

fn resolve_section(
    section_name: &str,
    section: &serde_json::Map<String, serde_json::Value>,
    required_keys: &[&str],
    studio_catalogs: &BTreeMap<&'static str, BTreeMap<String, String>>,
) -> BTreeMap<String, serde_json::Value> {
    for &req in required_keys {
        assert!(
            section.contains_key(req),
            "report catalog section `{section_name}` is missing required key `{req}`"
        );
    }

    let mut resolved = BTreeMap::new();
    for (key, value) in section {
        let entry_id = format!("{section_name}.{key}");
        if let Some(items) = value.as_array() {
            assert!(
                !items.is_empty(),
                "report catalog array `{entry_id}` must not be empty"
            );
            let mut per_locale: Vec<Vec<serde_json::Value>> =
                vec![Vec::with_capacity(items.len()); REPORT_LOCALES.len()];
            for (idx, item) in items.iter().enumerate() {
                let item_id = format!("{entry_id}[{idx}]");
                let row = resolve_report_entry(&item_id, item, studio_catalogs);
                for (lang_idx, text) in row.into_iter().enumerate() {
                    per_locale[lang_idx].push(serde_json::Value::String(text));
                }
            }
            resolved.insert(
                key.clone(),
                serde_json::Value::Array(
                    per_locale
                        .into_iter()
                        .map(serde_json::Value::Array)
                        .collect(),
                ),
            );
        } else {
            let row = resolve_report_entry(&entry_id, value, studio_catalogs);
            resolved.insert(
                key.clone(),
                serde_json::Value::Array(row.into_iter().map(serde_json::Value::String).collect()),
            );
        }
    }
    resolved
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy build catalog generator predating workspace too_many_lines gate"
)]
fn generate_report_catalog(studio_catalogs: &BTreeMap<&'static str, BTreeMap<String, String>>) {
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set");
    let locales_dir = Path::new(&manifest_dir).join("locales");

    let report_catalog_path = locales_dir.join("reports.json");
    println!("cargo:rerun-if-changed={}", report_catalog_path.display());
    let raw = fs::read_to_string(&report_catalog_path).unwrap_or_else(|e| {
        panic!(
            "failed to read report catalog `{}`: {e}",
            report_catalog_path.display()
        )
    });
    let mut de = serde_json::Deserializer::from_str(&raw);
    let root = UniqueJsonValueSeed {
        file: "reports.json",
    }
    .deserialize(&mut de)
    .unwrap_or_else(|e| panic!("invalid report catalog `reports.json`: {e}"));
    de.end()
        .unwrap_or_else(|e| panic!("trailing data in report catalog `reports.json`: {e}"));

    let root_obj = root
        .as_object()
        .expect("reports.json root must be a JSON object");

    let locales: Vec<&str> = root_obj
        .get("locales")
        .and_then(|v| v.as_array())
        .expect("reports.json must declare a `locales` array")
        .iter()
        .map(|v| {
            v.as_str()
                .expect("reports.json `locales` entries must be strings")
        })
        .collect();
    assert_eq!(
        locales, REPORT_LOCALES,
        "reports.json `locales` must match {REPORT_LOCALES:?}"
    );

    let warnings_obj = root_obj
        .get("warnings")
        .and_then(|v| v.as_object())
        .expect("reports.json must declare a `warnings` object");
    let warnings = resolve_section(
        "warnings",
        warnings_obj,
        REQUIRED_WARNING_KEYS,
        studio_catalogs,
    );

    let aliases_obj = root_obj
        .get("warning_aliases")
        .and_then(|v| v.as_object())
        .expect("reports.json must declare a `warning_aliases` object");
    for &(alias, expected_target) in REQUIRED_WARNING_ALIASES {
        let actual_target = aliases_obj
            .get(alias)
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| {
                panic!("reports.json `warning_aliases` is missing required alias `{alias}`")
            });
        assert_eq!(
            actual_target, expected_target,
            "reports.json warning alias `{alias}` must map to `{expected_target}`, got `{actual_target}`"
        );
    }
    let mut warning_aliases = BTreeMap::new();
    for (alias, target_val) in aliases_obj {
        let target = target_val.as_str().unwrap_or_else(|| {
            panic!("reports.json warning alias `{alias}` must map to a string target")
        });
        assert!(
            warnings.contains_key(target),
            "reports.json warning alias `{alias}` points to unknown canonical warning `{target}`"
        );
        warning_aliases.insert(alias.clone(), target.to_owned());
    }

    let lab_obj = root_obj
        .get("lab")
        .and_then(|v| v.as_object())
        .expect("reports.json must declare a `lab` object");
    let mut lab = resolve_section("lab", lab_obj, REQUIRED_LAB_KEYS, studio_catalogs);
    for (code, row) in &warnings {
        assert!(
            lab.insert(code.clone(), row.clone()).is_none(),
            "lab section duplicates warning key `{code}`"
        );
    }
    for (alias, target) in &warning_aliases {
        assert!(
            lab.insert(alias.clone(), warnings[target].clone())
                .is_none(),
            "lab section duplicates warning alias `{alias}`"
        );
    }

    let mixing_obj = root_obj
        .get("mixing")
        .and_then(|v| v.as_object())
        .expect("reports.json must declare a `mixing` object");
    let mixing = resolve_section("mixing", mixing_obj, REQUIRED_MIXING_KEYS, studio_catalogs);

    let research_obj = root_obj
        .get("research")
        .and_then(|v| v.as_object())
        .expect("reports.json must declare a `research` object");
    let _research = resolve_section(
        "research",
        research_obj,
        REQUIRED_RESEARCH_KEYS,
        studio_catalogs,
    );

    let sweep_obj = root_obj
        .get("sweep")
        .and_then(|v| v.as_object())
        .expect("reports.json must declare a `sweep` object");
    let sweep = resolve_section("sweep", sweep_obj, REQUIRED_SWEEP_KEYS, studio_catalogs);

    let tokens_path = locales_dir.join("report_tokens.css");
    println!("cargo:rerun-if-changed={}", tokens_path.display());
    let tokens_css = fs::read_to_string(&tokens_path).unwrap_or_else(|e| {
        panic!(
            "failed to read report CSS tokens `{}`: {e}",
            tokens_path.display()
        )
    });
    assert!(
        tokens_css.contains("--hive-bg:") && tokens_css.contains("[data-theme=\"dark\"]"),
        "report_tokens.css must define light and dark --hive-* CSS custom properties"
    );

    let lab_json = serde_json::to_string(&lab).expect("serialize lab report translations");
    let mixing_json = serde_json::to_string(&mixing).expect("serialize mixing report translations");
    let sweep_json = serde_json::to_string(&sweep).expect("serialize sweep report translations");

    let mut code = String::with_capacity(
        lab_json.len() + mixing_json.len() + sweep_json.len() + tokens_css.len() + 512,
    );
    writeln!(
        code,
        "// @generated by crates/hive-app/build.rs from crates/hive-app/locales/reports.json and report_tokens.css. Do not edit."
    )
    .unwrap();
    writeln!(code, "pub const REPORT_TOKENS_CSS: &str = {tokens_css:?};").unwrap();
    writeln!(
        code,
        "pub const LAB_TRANSLATIONS_JSON: &str = {lab_json:?};"
    )
    .unwrap();
    writeln!(
        code,
        "pub const MIXING_TRANSLATIONS_JSON: &str = {mixing_json:?};"
    )
    .unwrap();
    writeln!(
        code,
        "pub const SWEEP_TRANSLATIONS_JSON: &str = {sweep_json:?};"
    )
    .unwrap();

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR is set");
    let out_path = Path::new(&out_dir).join("report_catalog_generated.rs");
    fs::write(&out_path, code)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}
