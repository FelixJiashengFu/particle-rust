#![allow(clippy::too_many_lines)]

use serde_json::Value;
use std::collections::BTreeMap;

#[test]
fn standalone_reports_start_in_english_and_translate_every_selector_option() {
    for html in [
        include_str!("../src/lab/report.html"),
        include_str!("../src/trajectory/mixing.html"),
    ] {
        assert!(html.contains(r#"<html lang="en">"#));
        assert!(!html.contains("navigator.language"));
        let languages: Vec<_> = html
            .split(r#"<option lang=""#)
            .skip(1)
            .map(|option| option.split_once('"').unwrap().0)
            .collect();
        assert_eq!(languages, ["en", "zh", "uk", "fr", "de"]);

        let (_, block) = html
            .split_once(r#"<script id="translations" type="application/json">"#)
            .unwrap();
        let (json, _) = block.split_once("</script>").unwrap();
        let messages: BTreeMap<String, Vec<Value>> = serde_json::from_str(json).unwrap();
        assert!(!messages.is_empty());
        for (key, row) in messages {
            assert_eq!(row.len(), languages.len(), "incomplete row for {key}");
            for (lang, value) in languages.iter().zip(&row) {
                let filled = |v: &Value| v.as_str().is_some_and(|s| !s.trim().is_empty());
                let translated = match &row[0] {
                    Value::Array(options) => value.as_array().is_some_and(|items| {
                        items.len() == options.len() && items.iter().all(filled)
                    }),
                    _ => filled(value),
                };
                assert!(translated, "incomplete translation for {key} in {lang}");
            }
        }
    }
}
