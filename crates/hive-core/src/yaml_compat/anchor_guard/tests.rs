use super::*;
use crate::yaml_compat::parse_yaml_config;

#[test]
fn rejects_anchor_and_alias_after_double_quoted_line_continuation() {
    let anchor_payload = "\
name: \"x\\
\"
a: &a [1, 1]
b: [*a, *a]
simulation:
  count: 1
particles:
  A:
mass: 1.0
";
    let err = parse_yaml_config(anchor_payload)
        .expect_err("anchor after double-quoted line-continuation escape must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );

    let alias_payload = "\
name: \"x\\
\"
b: *missing
simulation:
  count: 1
particles:
  A:
mass: 1.0
";
    let err = parse_yaml_config(alias_payload)
        .expect_err("alias after double-quoted line-continuation escape must fail");
    assert!(
        err.to_string().contains("YAML aliases"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn rejects_anchor_after_double_quoted_line_continuation_crlf_and_cr() {
    let crlf_payload = "name: \"x\\\r\n\"\r\na: &a [1, 1]\r\nb: [*a, *a]\r\n";
    let err = parse_yaml_config(crlf_payload)
        .expect_err("CRLF double-quoted line-continuation bypass must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );

    let cr_payload = "name: \"x\\\r\"\ra: &a [1, 1]\rb: [*a, *a]\r";
    let err = parse_yaml_config(cr_payload)
        .expect_err("bare CR double-quoted line-continuation bypass must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );

    let cr_comment_payload = "# comment\ra: &a [1, 1]\r";
    let err =
        parse_yaml_config(cr_comment_payload).expect_err("anchor after bare CR comment must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn rejects_anchor_after_double_quoted_line_continuation_with_blank_line() {
    let lf_blank_payload = "name: \"x\\\n\n\"\na: &a [1, 1]\nb: [*a, *a]\n";
    let err = parse_yaml_config(lf_blank_payload)
        .expect_err("LF blank line after line-continuation escape must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );

    let crlf_blank_payload = "name: \"x\\\r\n\r\n\"\r\na: &a [1, 1]\r\nb: [*a, *a]\r\n";
    let err = parse_yaml_config(crlf_blank_payload)
        .expect_err("CRLF blank line after line-continuation escape must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn rejects_anchor_after_trailing_spaces_following_backslash_before_newline() {
    let payload = "name: \"x\\   \n\"\na: &a [1, 1]\nb: [*a, *a]\n";
    let err = parse_yaml_config(payload)
        .expect_err("anchor after backslash + spaces + newline must fail");
    assert!(
        err.to_string().contains("YAML anchors"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn rejects_unclosed_double_quoted_string_before_deserialization() {
    let payload = "name: \"unclosed\na: &a [1, 1]\n";
    let err = parse_yaml_config(payload).expect_err("unclosed double-quoted string must fail");
    assert!(
        err.to_string()
            .contains("Unterminated double-quoted YAML string"),
        "unexpected error: {err:#}"
    );
}

#[test]
fn accepts_valid_multiline_double_quoted_scalar_with_line_continuation_and_escapes() {
    let valid_yaml = "\
name: \"hello \\
  world &not_anchor *not_alias \\\"quoted\\\" \\\\done\"
simulation:
  count: 4
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  size:
width: 32
height: 32
particles:
  A:
mass: 1.0
radius: 1.0
distribution: 1
";
    let cfg = parse_yaml_config(valid_yaml)
        .expect("valid multiline double-quoted scalar with line continuation should parse");
    assert_eq!(
        cfg.name,
        "hello world &not_anchor *not_alias \"quoted\" \\done"
    );
}

#[test]
fn ignores_anchors_in_block_scalars_comments_and_single_quotes() {
    let yaml = "\
description: |
  &not_anchor *not_alias
note: 'it''s &safe and *safe' # &comment_anchor *comment_alias
";
    reject_yaml_anchors_and_aliases(yaml).expect("quoted/block/comment tokens should pass");
}

#[test]
fn rejects_anchor_inside_flow_collection() {
    let err =
        reject_yaml_anchors_and_aliases("items: [&a 1, *a]\n").expect_err("flow anchor must fail");
    assert!(err.to_string().contains("YAML anchors"));
}

#[test]
fn rejects_anchors_and_aliases_after_comment_across_all_libyaml_line_breaks() {
    let separators = ["\n", "\r", "\r\n", "\u{0085}", "\u{2028}", "\u{2029}"];
    for sep in separators {
        let anchor_payload = format!(
            "# comment{sep}name: &a \"x\"{sep}description: *a{sep}simulation:{sep}  count: 1{sep}particles:{sep}  A:{sep}    mass: 1.0{sep}"
        );
        let err = parse_yaml_config(&anchor_payload)
            .expect_err("anchor after comment must be rejected for all libyaml line breaks");
        let msg = err.to_string();
        assert!(
            msg.contains("YAML anchors (`&...`) are not allowed (line 2)"),
            "unexpected anchor error for sep {sep:?}: {msg}"
        );

        let alias_payload = format!(
            "# comment{sep}description: *a{sep}simulation:{sep}  count: 1{sep}particles:{sep}  A:{sep}    mass: 1.0{sep}"
        );
        let err = parse_yaml_config(&alias_payload)
            .expect_err("alias after comment must be rejected for all libyaml line breaks");
        let msg = err.to_string();
        assert!(
            msg.contains("YAML aliases (`*...`) are not allowed (line 2)"),
            "unexpected alias error for sep {sep:?}: {msg}"
        );
    }
}

#[test]
fn rejects_anchor_after_double_quoted_line_continuation_unicode_line_breaks() {
    for sep in ["\u{0085}", "\u{2028}", "\u{2029}"] {
        let payload = format!("name: \"x\\{sep}\"{sep}a: &a [1, 1]{sep}b: [*a, *a]{sep}");
        let err = parse_yaml_config(&payload)
            .expect_err("anchor after unicode line-continuation escape must fail");
        let msg = err.to_string();
        assert!(
            msg.contains("YAML anchors (`&...`) are not allowed (line 3)"),
            "unexpected error for sep {sep:?}: {msg}"
        );
    }
}

#[test]
fn yaml_lines_preserves_nearby_multibyte_utf8_sequences() {
    let input = "a\u{00A0}b\u{0085}c\u{2014}d\u{2028}e\u{2029}f\r\ng\rh\ni";
    let lines: Vec<&str> = YamlLines::new(input).collect();
    assert_eq!(
        lines,
        vec!["a\u{00A0}b", "c\u{2014}d", "e", "f", "g", "h", "i"]
    );
}

#[test]
fn rejects_anchors_and_aliases_after_unspaced_flow_colon_quote_bypass() {
    let cases = [
        ("[a:\"]", "# \""),
        ("[a:']", "# '"),
        ("{a:\"}", "# \""),
        ("{a:'}", "# '"),
    ];

    for (flow_expr, closing_comment) in cases {
        let anchor_payload = format!(
            "\
x: {flow_expr}
a: &a [1, 1]
b: [*a, *a]
{closing_comment}
simulation:
  count: 1
particles:
  A:
    mass: 1.0
"
        );
        let err = parse_yaml_config(&anchor_payload)
            .expect_err("anchor after flow-colon quote bypass must be rejected");
        assert!(
            err.to_string().contains("YAML anchors"),
            "expected anchor error for {flow_expr}, got: {err:#}"
        );

        let alias_payload = format!(
            "\
x: {flow_expr}
b: *missing
{closing_comment}
simulation:
  count: 1
particles:
  A:
    mass: 1.0
"
        );
        let err = parse_yaml_config(&alias_payload)
            .expect_err("alias after flow-colon quote bypass must be rejected");
        assert!(
            err.to_string().contains("YAML aliases"),
            "expected alias error for {flow_expr}, got: {err:#}"
        );
    }
}

#[test]
fn accepts_valid_json_like_and_spaced_flow_pairs_with_ampersand_and_star() {
    let yaml = "\
name: \"flow test\"
extra_json_double: {\"note\":\"a & b * c\", \"k\":\"v\", \"arr\":[1, 2], \"obj\":{\"c\":3}}
extra_json_single: ['k':'a & b * c']
extra_nested_key: {[1]:\"a & b\"}
extra_spaced: {a: \"b & c\", d: 'e * f'}
extra_flow_empty_values: {a: [1, 2], b: {c: 3}, d: , e: }
simulation:
  count: 4
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  size:
    width: 32
    height: 32
particles:
  A:
    mass: 1.0
    radius: 1.0
    distribution: 1
";
    let cfg = parse_yaml_config(yaml)
        .expect("valid JSON-like and spaced flow pairs with &/* in quotes should parse");
    assert_eq!(cfg.name, "flow test");

    // Verify flow-indicator delimiters after `:` in flow context are handled cleanly by the scanner.
    reject_yaml_anchors_and_aliases("x: {a:[1, 2], b:{c: 3}, d:, e:}\n")
        .expect("flow indicators after `:` in flow context should be accepted");
}

#[test]
fn rejects_anchors_after_json_like_flow_keys() {
    let double_key_err = reject_yaml_anchors_and_aliases("x: {\"k\":&a 1}\n")
        .expect_err("anchor after double-quoted JSON-like flow key must fail");
    assert!(double_key_err.to_string().contains("YAML anchors"));

    let single_key_err = reject_yaml_anchors_and_aliases("x: ['k':&a 1]\n")
        .expect_err("anchor after single-quoted JSON-like flow key must fail");
    assert!(single_key_err.to_string().contains("YAML anchors"));
}

#[test]
fn accepts_valid_plain_scalars_with_colons_and_quotes_in_flow_collections() {
    let yaml = "\
name: \"plain flow scalars\"
plain_seq: [a:b, a:\"b\", a:'b', http://example.com]
plain_map: {a:b, c:\"d\", e:'f'}
simulation:
  count: 4
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  size:
    width: 32
    height: 32
particles:
  A:
    mass: 1.0
    radius: 1.0
    distribution: 1
";
    let cfg = parse_yaml_config(yaml).expect(
        "valid plain scalars containing colons and quotes in flow collections should parse",
    );
    assert_eq!(cfg.name, "plain flow scalars");
}
