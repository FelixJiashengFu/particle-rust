#![allow(clippy::too_many_lines)]

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const EXPECTED_LOCALES: [&str; 5] = ["en", "zh", "uk", "fr", "de"];

fn load_studio_catalogs() -> BTreeMap<&'static str, BTreeMap<String, String>> {
    let locales_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("locales");
    EXPECTED_LOCALES
        .into_iter()
        .map(|lang| {
            let raw = fs::read_to_string(locales_dir.join(format!("{lang}.json"))).unwrap();
            let map: BTreeMap<String, String> = serde_json::from_str(&raw).unwrap();
            (lang, map)
        })
        .collect()
}

fn resolve_entry(
    entry: &Value,
    studio: &BTreeMap<&'static str, BTreeMap<String, String>>,
) -> Vec<String> {
    if let Some(s) = entry.as_str() {
        let key = s
            .strip_prefix("@studio:")
            .expect("string catalog entries must use @studio:<key>");
        return EXPECTED_LOCALES
            .iter()
            .map(|lang| studio[lang][key].clone())
            .collect();
    }
    let obj = entry
        .as_object()
        .expect("entry must be a @studio ref or locale object");
    EXPECTED_LOCALES
        .iter()
        .map(|lang| {
            let val = obj[*lang].as_str().unwrap();
            assert!(!val.trim().is_empty(), "empty translation for {lang}");
            val.to_owned()
        })
        .collect()
}

#[test]
fn standalone_reports_start_in_english_enforce_strict_csp_and_use_shared_placeholders() {
    for html in [
        include_str!("../src/lab/report.html"),
        include_str!("../src/trajectory/mixing.html"),
        include_str!("../src/experiment/report.html"),
    ] {
        assert!(html.contains(r#"<html lang="en">"#));
        assert!(!html.contains("navigator.language"));
        assert!(html.contains("default-src 'none'"));
        assert!(html.contains("script-src 'unsafe-inline'"));
        assert!(html.contains("style-src 'unsafe-inline'"));
        assert!(html.contains("base-uri 'none'"));
        assert!(html.contains("form-action 'none'"));
        assert!(html.contains("__HIVE_CSS_TOKENS__"));
        assert!(html.contains("__HIVE_DATA__"));
        assert!(html.contains("__HIVE_TRANSLATIONS__"));
        assert!(!html.contains("<!--DATA-->"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));

        let languages: Vec<_> = html
            .split(r#"<option lang=""#)
            .skip(1)
            .map(|option| option.split_once('"').unwrap().0)
            .collect();
        assert_eq!(languages, EXPECTED_LOCALES);
    }
}

#[test]
fn shared_report_catalog_translates_all_five_locales_and_normalizes_warning_aliases() {
    let studio = load_studio_catalogs();
    let catalog_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("locales/reports.json");
    let catalog: Value = serde_json::from_str(&fs::read_to_string(catalog_path).unwrap()).unwrap();

    let locales: Vec<&str> = catalog["locales"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(locales, EXPECTED_LOCALES);

    for section in ["warnings", "lab", "mixing", "research", "sweep"] {
        let entries = catalog[section].as_object().unwrap();
        assert!(!entries.is_empty(), "section `{section}` must not be empty");
        for (key, value) in entries {
            if let Some(items) = value.as_array() {
                assert!(!items.is_empty(), "empty array for {section}.{key}");
                for item in items {
                    let row = resolve_entry(item, &studio);
                    assert_eq!(row.len(), EXPECTED_LOCALES.len());
                }
            } else {
                let row = resolve_entry(value, &studio);
                assert_eq!(row.len(), EXPECTED_LOCALES.len());
            }
        }
    }

    let aliases = catalog["warning_aliases"].as_object().unwrap();
    assert_eq!(aliases["low_effective_count"], "low_effective_samples");
    assert_eq!(aliases["high_rhat"], "check_replica_agreement");
    let warnings = catalog["warnings"].as_object().unwrap();
    for (alias, target) in aliases {
        let target_key = target.as_str().unwrap();
        assert!(
            warnings.contains_key(target_key),
            "warning alias `{alias}` points to missing warning `{target_key}`"
        );
    }
}
