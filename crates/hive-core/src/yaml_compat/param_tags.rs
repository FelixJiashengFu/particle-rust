use serde_yaml_ng::Value;

use crate::config::LiveParamSpec;

fn is_yaml_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

/// Escapes `;` and `=` inside unquoted `!param...` YAML tags so `serde_yaml_ng`
/// always parses them cleanly into `Value::Tagged` regardless of flow/block syntax.
pub(super) fn preprocess_param_tags(input: &str) -> String {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_double_escape = false;
    let mut in_comment = false;
    let mut prev_was_ws = true;

    while let Some(ch) = input[i..].chars().next() {
        let ch_len = ch.len_utf8();
        if is_yaml_line_break(ch) {
            in_comment = false;
            in_single = false;
            in_double = false;
            in_double_escape = false;
            prev_was_ws = true;
            out.push(ch);
            i += ch_len;
            continue;
        }
        if in_comment {
            prev_was_ws = ch.is_whitespace();
            out.push(ch);
            i += ch_len;
            continue;
        }
        if in_double {
            if in_double_escape {
                in_double_escape = false;
            } else if ch == '\\' {
                in_double_escape = true;
            } else if ch == '"' {
                in_double = false;
            }
            prev_was_ws = ch.is_whitespace();
            out.push(ch);
            i += ch_len;
            continue;
        }
        if ch == '\'' {
            in_single = !in_single;
            prev_was_ws = ch.is_whitespace();
            out.push(ch);
            i += ch_len;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = true;
            prev_was_ws = false;
            out.push(ch);
            i += ch_len;
            continue;
        }
        if !in_single {
            if ch == '#' && prev_was_ws {
                in_comment = true;
                prev_was_ws = false;
                out.push(ch);
                i += ch_len;
                continue;
            }
            if input[i..].starts_with("!param") {
                i = copy_escaped_param_tag(input, i, &mut out);
                prev_was_ws = false;
                continue;
            }
        }
        prev_was_ws = ch.is_whitespace();
        out.push(ch);
        i += ch_len;
    }
    out
}

fn copy_escaped_param_tag(input: &str, start: usize, out: &mut String) -> usize {
    out.push_str("!param");
    let mut i = start + "!param".len();
    while let Some(tc) = input[i..].chars().next() {
        if tc.is_whitespace() || tc == ',' || tc == '}' || tc == ']' {
            break;
        }
        match tc {
            ';' => out.push_str("__SC__"),
            '=' => out.push_str("__EQ__"),
            _ => out.push(tc),
        }
        i += tc.len_utf8();
    }
    i
}

pub(super) fn value_as_f32(v: &Value) -> Option<f32> {
    match v {
        Value::Number(n) => n.as_f64().map(|x| x as f32),
        Value::String(s) => s.trim().parse::<f32>().ok(),
        _ => None,
    }
}

pub(super) fn parse_param_tag(tag_str: &str, path: &str, default: f32) -> LiveParamSpec {
    let decoded = tag_str.replace("__SC__", ";").replace("__EQ__", "=");
    let parts: Vec<&str> = decoded.trim_start_matches('!').split(';').collect();
    let mut min: Option<f32> = None;
    let mut max: Option<f32> = None;
    let mut label: Option<String> = None;

    for part in parts.iter().skip(1) {
        if let Some(v) = part.strip_prefix("min=") {
            min = v.parse::<f32>().ok();
        } else if let Some(v) = part.strip_prefix("max=") {
            max = v.parse::<f32>().ok();
        } else if let Some(v) = part.strip_prefix("label=") {
            label = Some(v.to_string());
        }
    }

    let min_val = min.unwrap_or(0.0);
    let max_val = max.unwrap_or_else(|| (default.abs() * 2.0).max(100.0));
    let min_final = min_val.min(default);
    let max_final = max_val.max(default);

    let default_label = default_label_for_path(path);

    LiveParamSpec {
        path: path.to_string(),
        label: label.unwrap_or(default_label),
        min: min_final,
        max: max_final,
        default,
    }
}

pub(super) fn extract_tags_and_strip(val: &mut Value, path: &str, specs: &mut Vec<LiveParamSpec>) {
    match val {
        Value::Tagged(tagged) => {
            let tag_str = tagged.tag.to_string();
            extract_tags_and_strip(&mut tagged.value, path, specs);
            if tag_str.starts_with("!param") {
                if let Some(default) = value_as_f32(&tagged.value) {
                    specs.push(parse_param_tag(&tag_str, path, default));
                }
            }
            *val = tagged.value.clone();
        }
        Value::Mapping(map) => {
            for (k, v) in map.iter_mut() {
                let key_str = k.as_str().unwrap_or("?");
                let child_path = if path.is_empty() {
                    key_str.to_string()
                } else {
                    format!("{path}.{key_str}")
                };
                extract_tags_and_strip(v, &child_path, specs);
            }
        }
        Value::Sequence(seq) => {
            for (idx, item) in seq.iter_mut().enumerate() {
                let child_path = format!("{path}[{idx}]");
                extract_tags_and_strip(item, &child_path, specs);
            }
        }
        _ => {}
    }
}

pub(super) fn format_param_tag_encoded(spec: &LiveParamSpec) -> String {
    let mut tag = format!(
        "!param__SC__min__EQ__{}__SC__max__EQ__{}",
        spec.min, spec.max
    );
    let default_label = default_label_for_path(&spec.path);
    if !spec.label.is_empty()
        && spec.label != default_label
        && !spec.label.chars().any(char::is_whitespace)
    {
        tag.push_str("__SC__label__EQ__");
        tag.push_str(&spec.label);
    }
    tag
}

pub(super) fn decode_param_tags_in_yaml(yaml: &str) -> String {
    let mut out = String::with_capacity(yaml.len());
    let mut i = 0;
    while i < yaml.len() {
        if yaml[i..].starts_with("!param") {
            let start = i;
            i += "!param".len();
            while let Some(ch) = yaml[i..].chars().next() {
                if ch.is_whitespace() || ch == ',' || ch == '}' || ch == ']' {
                    break;
                }
                i += ch.len_utf8();
            }
            let decoded = yaml[start..i].replace("__SC__", ";").replace("__EQ__", "=");
            out.push_str(&decoded);
        } else if let Some(ch) = yaml[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn default_label_for_path(path: &str) -> String {
    path.split('.')
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_escapes_unquoted_tags_and_preserves_quotes_and_comments() {
        let raw = "\u{feff}name: \"!param;min=0;max=1\"\n\
                   note: '!param;min=0;max=1' # !param;min=0;max=1\n\
                   dt: !param;min=0.001;max=0.01;label=Step 0.002\n";
        let escaped = preprocess_param_tags(raw);
        assert!(escaped.contains("name: \"!param;min=0;max=1\""));
        assert!(escaped.contains("note: '!param;min=0;max=1' # !param;min=0;max=1"));
        assert!(escaped.contains(
            "dt: !param__SC__min__EQ__0.001__SC__max__EQ__0.01__SC__label__EQ__Step 0.002"
        ));
    }

    #[test]
    fn parse_and_roundtrip_encoded_param_tag() {
        let spec = parse_param_tag(
            "!param__SC__min__EQ__1.5__SC__max__EQ__10__SC__label__EQ__Depth",
            "interactions.morse.A-B.De",
            5.0,
        );
        assert_eq!(spec.label, "Depth");
        assert!((spec.min - 1.5).abs() < 1e-6);
        assert!((spec.max - 10.0).abs() < 1e-6);
        assert!((spec.default - 5.0).abs() < 1e-6);

        let encoded = format_param_tag_encoded(&spec);
        let decoded = decode_param_tags_in_yaml(&format!("De: {encoded} 5.0\n"));
        assert_eq!(decoded, "De: !param;min=1.5;max=10;label=Depth 5.0\n");
    }

    #[test]
    fn extract_tags_and_strip_collects_specs_and_unwraps_value() {
        let raw = preprocess_param_tags("simulation:\n  dT: !param;min=0.0005;max=0.01 0.002\n");
        let mut root: Value = serde_yaml_ng::from_str(&raw).expect("parse yaml");
        let mut specs = Vec::new();
        extract_tags_and_strip(&mut root, "", &mut specs);

        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].path, "simulation.dT");
        assert!((specs[0].default - 0.002).abs() < 1e-6);
        let dt_val = &root["simulation"]["dT"];
        assert!(!matches!(dt_val, Value::Tagged(_)));
        assert_eq!(value_as_f32(dt_val), Some(0.002));
    }

    #[test]
    fn preprocess_param_tags_resets_comment_state_across_all_libyaml_line_breaks() {
        for sep in ["\r", "\u{0085}", "\u{2028}", "\u{2029}"] {
            let input =
                format!("# comment{sep}simulation:{sep}  dT: !param;min=0.001;max=0.01 0.002{sep}");
            let processed = preprocess_param_tags(&input);
            assert!(
                processed.contains("!param__SC__min__EQ__0.001__SC__max__EQ__0.01 0.002"),
                "failed to preprocess !param tag after comment for sep {sep:?}: {processed:?}"
            );
        }
    }
}
