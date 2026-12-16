//! Shared helpers for rendering self-contained offline HTML reports.
//!
//! User-supplied data and translations are always serialized as inert JSON with
//! all five HTML/JS-breaking characters escaped (`<`, `>`, `&`, `\u{2028}`,
//! `\u{2029}`) and injected into a single `__HIVE_DATA__` placeholder.

use anyhow::{Context, Result};
use serde::Serialize;

include!(concat!(env!("OUT_DIR"), "/report_catalog_generated.rs"));

/// Escapes serialized JSON for safe embedding inside an HTML `<script>` element.
pub fn escape_json_for_html(raw_json: &str) -> String {
    raw_json
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('&', "\\u0026")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Serializes `value` to compact JSON and escapes it for HTML embedding.
pub fn serialize_json_for_html<T: Serialize>(value: &T) -> Result<String> {
    let raw = serde_json::to_string(value)?;
    Ok(escape_json_for_html(&raw))
}

fn replace_once(html: &str, placeholder: &str, replacement: &str) -> Result<String> {
    let (before, after) = html
        .split_once(placeholder)
        .with_context(|| format!("missing report template placeholder `{placeholder}`"))?;
    let mut out = String::with_capacity(before.len() + replacement.len() + after.len());
    out.push_str(before);
    out.push_str(replacement);
    out.push_str(after);
    Ok(out)
}

/// Injects shared CSS tokens, build-validated translations, and escaped JSON data
/// into an offline HTML report template.
///
/// `__HIVE_DATA__` is injected last so untrusted user data can never interfere
/// with earlier template substitutions.
pub fn render_html<T: Serialize>(
    template: &str,
    data: &T,
    translations_json: &str,
) -> Result<String> {
    let with_tokens = replace_once(template, "__HIVE_CSS_TOKENS__", REPORT_TOKENS_CSS.trim())?;
    let safe_translations = escape_json_for_html(translations_json);
    let with_translations =
        replace_once(&with_tokens, "__HIVE_TRANSLATIONS__", &safe_translations)?;
    let safe_data = serialize_json_for_html(data)?;
    replace_once(&with_translations, "__HIVE_DATA__", &safe_data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn escapes_all_five_html_and_js_line_separator_characters() {
        let payload = json!({
            "text": "</script><script>alert(1)</script> & a\u{2028}b\u{2029}c"
        });
        let escaped = serialize_json_for_html(&payload).unwrap();
        assert!(!escaped.contains('<'));
        assert!(!escaped.contains('>'));
        assert!(!escaped.contains('&'));
        assert!(!escaped.contains('\u{2028}'));
        assert!(!escaped.contains('\u{2029}'));
        assert!(escaped.contains("\\u003c/script\\u003e"));
        assert!(escaped.contains("\\u0026"));
        assert!(escaped.contains("\\u2028"));
        assert!(escaped.contains("\\u2029"));
    }

    #[test]
    fn render_html_injects_tokens_translations_and_data_without_reexpanding_user_data() {
        let template = "<style>__HIVE_CSS_TOKENS__</style>\
            <script id=\"translations\">__HIVE_TRANSLATIONS__</script>\
            <script id=\"data\">__HIVE_DATA__</script>";
        let data = json!({
            "name": "__HIVE_TRANSLATIONS__ </script> & \u{2028}\u{2029}"
        });
        let html = render_html(template, &data, r#"{"k":["en"]}"#).unwrap();
        assert!(html.contains("--hive-bg:"));
        assert!(html.contains(r#"{"k":["en"]}"#));
        assert!(html.contains("__HIVE_TRANSLATIONS__ \\u003c/script\\u003e \\u0026 \\u2028\\u2029"));
        assert!(!html.contains("</script> </script>"));
    }

    #[test]
    fn render_html_errors_when_data_placeholder_is_missing() {
        let err = render_html(
            "<style>__HIVE_CSS_TOKENS__</style>__HIVE_TRANSLATIONS__",
            &json!({}),
            "{}",
        )
        .unwrap_err();
        assert!(err.to_string().contains("__HIVE_DATA__"));
    }
}
