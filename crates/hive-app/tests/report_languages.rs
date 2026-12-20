#![allow(clippy::too_many_lines)]

use std::collections::BTreeSet;
use std::path::Path;

use hive_i18n_build::{
    load_and_validate_report_catalog, load_studio_catalogs, REPORT_LOCALES,
    REQUIRED_WARNING_ALIASES,
};

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_ident_or_accessor_byte(b: u8) -> bool {
    is_ident_byte(b) || b == b'$' || b == b'.'
}

/// Extracts static `t('key')`, `t("key")`, `data-t="key"`, and `data-t='key'` references from HTML.
fn extract_template_i18n_keys(html: &str) -> BTreeSet<String> {
    let bytes = html.as_bytes();
    let mut keys = BTreeSet::new();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i..].starts_with(b"data-t=") {
            let q_idx = i + b"data-t=".len();
            if let Some((key, next)) = parse_quoted_ident(bytes, q_idx) {
                keys.insert(key);
                i = next;
                continue;
            }
        }
        if bytes[i] == b't'
            && i + 2 < bytes.len()
            && bytes[i + 1] == b'('
            && (i == 0 || !is_ident_or_accessor_byte(bytes[i - 1]))
        {
            if let Some((key, next)) = parse_quoted_ident(bytes, i + 2) {
                keys.insert(key);
                i = next;
                continue;
            }
        }
        i += 1;
    }

    keys
}

fn parse_quoted_ident(bytes: &[u8], quote_idx: usize) -> Option<(String, usize)> {
    let quote = *bytes.get(quote_idx)?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let start = quote_idx + 1;
    let mut end = start;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    if end > start && bytes.get(end) == Some(&quote) {
        let key = std::str::from_utf8(&bytes[start..end]).ok()?.to_owned();
        Some((key, end + 1))
    } else {
        None
    }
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
        assert_eq!(languages, REPORT_LOCALES);
    }
}

#[test]
fn shared_report_catalog_translates_all_five_locales_and_normalizes_warning_aliases() {
    let locales_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("locales");
    let studio = load_studio_catalogs(&locales_dir).expect("Studio catalogs load cleanly");
    let catalog = load_and_validate_report_catalog(&locales_dir, &studio)
        .expect("reports.json validates cleanly");

    assert!(!catalog.warnings.is_empty());
    assert!(!catalog.lab.is_empty());
    assert!(!catalog.mixing.is_empty());
    assert!(!catalog.research.is_empty());
    assert!(!catalog.sweep.is_empty());

    for &(alias, target) in REQUIRED_WARNING_ALIASES {
        assert_eq!(
            catalog.warning_aliases.get(alias).map(String::as_str),
            Some(target)
        );
        assert!(
            catalog.warnings.contains_key(target),
            "warning alias `{alias}` points to missing warning `{target}`"
        );
    }
}

#[test]
fn html_report_templates_reference_existing_keys_in_reports_json() {
    let locales_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("locales");
    let studio = load_studio_catalogs(&locales_dir).expect("Studio catalogs load cleanly");
    let catalog = load_and_validate_report_catalog(&locales_dir, &studio)
        .expect("reports.json validates cleanly");

    let templates = [
        ("lab", include_str!("../src/lab/report.html"), &catalog.lab),
        (
            "mixing",
            include_str!("../src/trajectory/mixing.html"),
            &catalog.mixing,
        ),
        (
            "sweep",
            include_str!("../src/experiment/report.html"),
            &catalog.sweep,
        ),
    ];

    for (section, html, entries) in templates {
        let referenced = extract_template_i18n_keys(html);
        assert!(
            !referenced.is_empty(),
            "expected static i18n references in `{section}` HTML template"
        );
        let missing: Vec<&str> = referenced
            .iter()
            .filter(|key| !entries.contains_key(key.as_str()))
            .map(String::as_str)
            .collect();
        assert!(
            missing.is_empty(),
            "HTML template for `{section}` references missing keys in reports.json: {missing:?}"
        );
    }
}
