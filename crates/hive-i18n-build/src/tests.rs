use std::collections::BTreeMap;

use serde_json::json;

use crate::json::{parse_unique_json_str, parse_unique_string_map_str};
use crate::report::{
    extract_placeholders, resolve_report_entry, resolve_section, validate_report_catalog_value,
    REPORT_LOCALES,
};
use crate::studio::{
    render_studio_catalog_rs, to_pascal_case, validate_studio_catalogs, StudioCatalogs,
    STUDIO_LOCALES,
};

fn minimal_studio_catalogs() -> StudioCatalogs {
    let mut catalogs = BTreeMap::new();
    catalogs.insert(
        "en",
        BTreeMap::from([
            ("hello_world".to_owned(), "Hello".to_owned()),
            ("rdf".to_owned(), "RDF".to_owned()),
        ]),
    );
    catalogs.insert(
        "zh",
        BTreeMap::from([
            ("hello_world".to_owned(), "你好".to_owned()),
            ("rdf".to_owned(), "RDF".to_owned()),
        ]),
    );
    catalogs.insert(
        "uk",
        BTreeMap::from([
            ("hello_world".to_owned(), "Привіт".to_owned()),
            ("rdf".to_owned(), "RDF".to_owned()),
        ]),
    );
    catalogs.insert(
        "fr",
        BTreeMap::from([
            ("hello_world".to_owned(), "Bonjour".to_owned()),
            ("rdf".to_owned(), "RDF".to_owned()),
        ]),
    );
    catalogs.insert(
        "de",
        BTreeMap::from([
            ("hello_world".to_owned(), "Hallo".to_owned()),
            ("rdf".to_owned(), "RDF".to_owned()),
        ]),
    );
    catalogs
}

#[test]
fn rejects_duplicate_keys_in_flat_and_nested_json() {
    let dup_flat = r#"{"a": "1", "a": "2"}"#;
    let err = parse_unique_string_map_str(dup_flat, "en.json").unwrap_err();
    assert!(err.contains("duplicate key `a`"), "got: {err}");

    let dup_nested = r#"{"outer": {"inner": {"x": 1, "x": 2}}}"#;
    let err = parse_unique_json_str(dup_nested, "reports.json").unwrap_err();
    assert!(err.contains("duplicate key `x`"), "got: {err}");

    let trailing = r#"{"a": "1"} {"b": "2"}"#;
    let err = parse_unique_json_str(trailing, "en.json").unwrap_err();
    assert!(err.contains("trailing data"), "got: {err}");
}

#[test]
fn rejects_non_string_values_in_string_map() {
    let err = parse_unique_string_map_str(r#"{"a": 42}"#, "en.json").unwrap_err();
    assert!(err.contains("must be a string"), "got: {err}");

    let err = parse_unique_string_map_str(r#"["a"]"#, "en.json").unwrap_err();
    assert!(err.contains("expected a JSON object"), "got: {err}");
}

#[test]
fn pascal_case_conversion_and_collision_checks() {
    assert_eq!(to_pascal_case("hello_world_2").unwrap(), "HelloWorld2");
    assert!(to_pascal_case("").is_err());
    assert!(to_pascal_case("_leading").is_err());
    assert!(to_pascal_case("trailing_").is_err());
    assert!(to_pascal_case("double__under").is_err());
    assert!(to_pascal_case("Upper").is_err());
    assert!(to_pascal_case("1digit_first").is_err());

    let mut catalogs = minimal_studio_catalogs();
    for &(_, code, _) in STUDIO_LOCALES {
        let map = catalogs.get_mut(code).unwrap();
        map.insert("a_1".to_owned(), format!("val1-{code}"));
        map.insert("a1".to_owned(), format!("val2-{code}"));
    }
    let err = validate_studio_catalogs(&catalogs, &["rdf"]).unwrap_err();
    assert!(
        err.contains("collide on Msg variant `A1`"),
        "expected collision error, got: {err}"
    );
}

#[test]
fn studio_validation_rejects_untranslated_and_missing_keys() {
    let mut untranslated = minimal_studio_catalogs();
    untranslated
        .get_mut("de")
        .unwrap()
        .insert("hello_world".to_owned(), "Hello".to_owned());
    let err = validate_studio_catalogs(&untranslated, &["rdf"]).unwrap_err();
    assert!(err.contains("untranslated"), "got: {err}");

    let mut missing = minimal_studio_catalogs();
    missing.get_mut("fr").unwrap().remove("hello_world");
    let err = validate_studio_catalogs(&missing, &["rdf"]).unwrap_err();
    assert!(err.contains("missing 1 key(s)"), "got: {err}");

    let valid = minimal_studio_catalogs();
    let variants = validate_studio_catalogs(&valid, &["rdf"]).unwrap();
    let code = render_studio_catalog_rs(&valid, &variants).unwrap();
    assert!(code.contains("pub enum Msg"));
    assert!(code.contains("HelloWorld,"));
    assert!(code.contains("const EN: &[&str]"));
}

#[test]
fn report_entry_rejects_placeholder_mismatch_and_untranslated() {
    let studio = minimal_studio_catalogs();
    assert_eq!(
        extract_placeholders("Step {step} of {total}"),
        ["step", "total"].into_iter().map(str::to_owned).collect()
    );

    let bad_placeholders = json!({
        "en": "Step {step}",
        "zh": "步骤 {wrong}",
        "uk": "Крок {step}",
        "fr": "Étape {step}",
        "de": "Schritt {step}"
    });
    let err = resolve_report_entry("lab.step", &bad_placeholders, &studio).unwrap_err();
    assert!(err.contains("placeholders"), "got: {err}");

    let untranslated = json!({
        "en": "Equilibrated",
        "zh": "已平衡",
        "uk": "Рівновага",
        "fr": "Equilibrated",
        "de": "Äquilibriert"
    });
    let err = resolve_report_entry("lab.eq", &untranslated, &studio).unwrap_err();
    assert!(err.contains("untranslated"), "got: {err}");
}

#[test]
fn report_entry_resolves_and_validates_studio_references() {
    let studio = minimal_studio_catalogs();
    let ok = resolve_report_entry("lab.greeting", &json!("@studio:hello_world"), &studio).unwrap();
    assert_eq!(ok, vec!["Hello", "你好", "Привіт", "Bonjour", "Hallo"]);
    assert_eq!(ok.len(), REPORT_LOCALES.len());

    let bad_prefix = resolve_report_entry("lab.greeting", &json!("hello_world"), &studio);
    assert!(bad_prefix.unwrap_err().contains("@studio:<key>"));

    let unknown = resolve_report_entry("lab.greeting", &json!("@studio:missing_key"), &studio);
    assert!(unknown.unwrap_err().contains("unknown Studio key"));
}

#[test]
fn report_catalog_validates_empty_sections_and_warning_aliases() {
    let studio = minimal_studio_catalogs();
    let empty_map = serde_json::Map::new();
    let err = resolve_section("lab", &empty_map, &studio).unwrap_err();
    assert!(err.contains("must not be empty"), "got: {err}");

    let bad_alias_root = json!({
        "locales": ["en", "zh", "uk", "fr", "de"],
        "warnings": {
            "low_effective_samples": "@studio:hello_world",
            "check_replica_agreement": "@studio:hello_world"
        },
        "warning_aliases": {
            "low_effective_count": "low_effective_samples",
            "high_rhat": "check_replica_agreement",
            "dangling": "nonexistent_warning"
        },
        "lab": { "title": "@studio:hello_world" },
        "mixing": { "title": "@studio:hello_world" },
        "research": { "title": "@studio:hello_world" },
        "sweep": { "title": "@studio:hello_world" }
    });
    let err = validate_report_catalog_value(&bad_alias_root, &studio).unwrap_err();
    assert!(err.contains("unknown canonical warning"), "got: {err}");

    let valid_root = json!({
        "locales": ["en", "zh", "uk", "fr", "de"],
        "warnings": {
            "low_effective_samples": "@studio:hello_world",
            "check_replica_agreement": "@studio:hello_world"
        },
        "warning_aliases": {
            "low_effective_count": "low_effective_samples",
            "high_rhat": "check_replica_agreement"
        },
        "lab": { "title": "@studio:hello_world" },
        "mixing": { "title": "@studio:hello_world" },
        "research": { "title": "@studio:hello_world" },
        "sweep": { "title": "@studio:hello_world" }
    });
    let resolved = validate_report_catalog_value(&valid_root, &studio).unwrap();
    assert!(resolved.lab.contains_key("low_effective_samples"));
    assert!(resolved.lab.contains_key("low_effective_count"));
    assert!(resolved.research.contains_key("title"));
}
