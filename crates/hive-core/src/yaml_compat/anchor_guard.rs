use anyhow::Result;

fn is_yaml_anchor_char(ch: char) -> bool {
    !ch.is_whitespace() && !matches!(ch, ',' | '[' | ']' | '{' | '}')
}

/// Parses the remainder of a line after `|` or `>` to determine whether it is a valid
/// YAML block scalar header (optional chomp `-`/`+` and/or indent digit `1..=9`, followed
/// only by optional spaces/tabs and an optional `# comment`).
/// Returns `Some(explicit_indent_digit)` if valid, or `None` otherwise.
fn parse_block_scalar_header(rest: &str) -> Option<Option<usize>> {
    let mut chars = rest.chars().peekable();
    let mut chomp_seen = false;
    let mut indent_digit: Option<usize> = None;

    for _ in 0..2 {
        match chars.peek().copied() {
            Some('-' | '+') if !chomp_seen => {
                chomp_seen = true;
                chars.next();
            }
            Some(d @ '1'..='9') if indent_digit.is_none() => {
                indent_digit = Some((d as u8 - b'0') as usize);
                chars.next();
            }
            _ => break,
        }
    }

    let mut saw_ws = false;
    while let Some(ch) = chars.next() {
        match ch {
            ' ' | '\t' => saw_ws = true,
            '\r' => {
                if chars.peek().is_none() {
                    break;
                }
                return None;
            }
            '#' if saw_ws => break,
            _ => return None,
        }
    }

    Some(indent_digit)
}

#[derive(Debug, Clone, Copy)]
struct BlockScalarState {
    parent_indent: usize,
    content_indent: Option<usize>,
}

/// Zero-allocation iterator over YAML lines split by all libyaml line breaks:
/// `\r\n`, `\n`, bare `\r`, U+0085 (NEL), U+2028 (LS), and U+2029 (PS).
struct YamlLines<'a> {
    rest: Option<&'a str>,
}

impl<'a> YamlLines<'a> {
    fn new(input: &'a str) -> Self {
        Self { rest: Some(input) }
    }
}

impl<'a> Iterator for YamlLines<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let s = self.rest?;
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'\n' => {
                    let line = &s[..i];
                    self.rest = Some(&s[i + 1..]);
                    return Some(line);
                }
                b'\r' => {
                    let line = &s[..i];
                    let next_start = if bytes.get(i + 1) == Some(&b'\n') {
                        i + 2
                    } else {
                        i + 1
                    };
                    self.rest = Some(&s[next_start..]);
                    return Some(line);
                }
                // UTF-8 encoding of U+0085 (NEXT LINE): 0xC2 0x85.
                // 0xC2 is always a 2-byte UTF-8 lead byte, so `i` and `i + 2` are char boundaries.
                0xC2 if bytes.get(i + 1) == Some(&0x85) => {
                    let line = &s[..i];
                    self.rest = Some(&s[i + 2..]);
                    return Some(line);
                }
                // UTF-8 encodings of U+2028 (LINE SEPARATOR) and U+2029 (PARAGRAPH SEPARATOR):
                // 0xE2 0x80 0xA8 and 0xE2 0x80 0xA9.
                // 0xE2 is always a 3-byte UTF-8 lead byte, so `i` and `i + 3` are char boundaries.
                0xE2 if bytes.get(i + 1) == Some(&0x80)
                    && matches!(bytes.get(i + 2), Some(0xA8 | 0xA9)) =>
                {
                    let line = &s[..i];
                    self.rest = Some(&s[i + 3..]);
                    return Some(line);
                }
                _ => i += 1,
            }
        }
        self.rest = None;
        Some(s)
    }
}

#[derive(Debug, Default)]
struct AnchorScanner {
    in_single: bool,
    in_double: bool,
    flow_depth: usize,
    block_scalar: Option<BlockScalarState>,
    plain_scalar_indent: Option<usize>,
}

struct LineScanState {
    line_no: usize,
    in_double_escape: bool,
    can_start_quote: bool,
    block_scalar_allowed: bool,
    can_start_anchor: bool,
    prev_was_ws: bool,
    just_closed_quote: bool,
    struct_indent: usize,
    expecting_struct_token: bool,
}

impl LineScanState {
    fn new(line_no: usize, leading_spaces: usize, flow_depth: usize) -> Self {
        Self {
            line_no,
            in_double_escape: false,
            can_start_quote: true,
            block_scalar_allowed: flow_depth == 0,
            can_start_anchor: true,
            prev_was_ws: true,
            just_closed_quote: false,
            struct_indent: leading_spaces,
            expecting_struct_token: true,
        }
    }
}

enum ScanStep {
    Advance { next_i: usize, next_col: usize },
    BreakLine,
}

impl AnchorScanner {
    fn consume_block_scalar_line(&mut self, line: &str) -> bool {
        let Some(ref mut bs) = self.block_scalar else {
            return false;
        };
        let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
        if leading_spaces == line.len() {
            return true;
        }
        let min_indent = bs.content_indent.unwrap_or(bs.parent_indent + 1);
        if leading_spaces >= min_indent {
            if bs.content_indent.is_none() {
                bs.content_indent = Some(leading_spaces);
            }
            return true;
        }
        self.block_scalar = None;
        false
    }

    fn scan_quoted_char(
        &mut self,
        state: &mut LineScanState,
        ch: char,
        next_i: usize,
        next_ch: Option<char>,
        col: usize,
    ) -> Option<ScanStep> {
        if self.in_single {
            if ch == '\'' {
                if next_ch == Some('\'') {
                    return Some(ScanStep::Advance {
                        next_i: next_i + 1,
                        next_col: col + 2,
                    });
                }
                self.in_single = false;
                state.can_start_quote = false;
                state.block_scalar_allowed = false;
                state.can_start_anchor = false;
                state.prev_was_ws = false;
                state.just_closed_quote = true;
            }
            return Some(ScanStep::Advance {
                next_i,
                next_col: col + 1,
            });
        }
        if self.in_double {
            if state.in_double_escape {
                state.in_double_escape = false;
            } else if ch == '\\' {
                state.in_double_escape = true;
            } else if ch == '"' {
                self.in_double = false;
                state.can_start_quote = false;
                state.block_scalar_allowed = false;
                state.can_start_anchor = false;
                state.prev_was_ws = false;
                state.just_closed_quote = true;
            }
            return Some(ScanStep::Advance {
                next_i,
                next_col: col + 1,
            });
        }
        None
    }

    fn scan_structural_char(
        &mut self,
        state: &mut LineScanState,
        ch: char,
        next_ch: Option<char>,
        col: usize,
    ) -> bool {
        if matches!(ch, '[' | '{') {
            self.flow_depth += 1;
            state.can_start_quote = true;
            state.block_scalar_allowed = false;
            state.can_start_anchor = true;
            state.prev_was_ws = false;
            state.just_closed_quote = false;
            self.plain_scalar_indent = None;
            state.expecting_struct_token = false;
            return true;
        }
        if matches!(ch, ']' | '}') {
            self.flow_depth = self.flow_depth.saturating_sub(1);
            state.can_start_quote = false;
            state.block_scalar_allowed = false;
            state.can_start_anchor = false;
            state.prev_was_ws = false;
            state.just_closed_quote = true;
            self.plain_scalar_indent = None;
            state.expecting_struct_token = false;
            return true;
        }
        if ch == ',' && self.flow_depth > 0 {
            state.can_start_quote = true;
            state.block_scalar_allowed = false;
            state.can_start_anchor = true;
            state.prev_was_ws = false;
            state.just_closed_quote = false;
            state.expecting_struct_token = false;
            return true;
        }
        if ch == ':' {
            let next_is_ws_or_eol = matches!(next_ch, None | Some(' ' | '\t'));
            if self.flow_depth > 0 || state.just_closed_quote || next_is_ws_or_eol {
                state.can_start_quote = true;
                state.block_scalar_allowed = self.flow_depth == 0;
                state.can_start_anchor = true;
                state.prev_was_ws = false;
                state.just_closed_quote = false;
                self.plain_scalar_indent = None;
                state.expecting_struct_token = false;
                return true;
            }
        }
        if matches!(ch, '-' | '?')
            && self.flow_depth == 0
            && state.block_scalar_allowed
            && matches!(next_ch, None | Some(' ' | '\t'))
        {
            state.struct_indent = col;
            state.can_start_quote = true;
            state.block_scalar_allowed = true;
            state.can_start_anchor = true;
            state.prev_was_ws = false;
            state.just_closed_quote = false;
            self.plain_scalar_indent = None;
            state.expecting_struct_token = true;
            return true;
        }
        false
    }

    fn scan_unquoted_char(
        &mut self,
        state: &mut LineScanState,
        line: &str,
        ch: char,
        next_i: usize,
        next_ch: Option<char>,
        col: usize,
    ) -> Result<ScanStep> {
        let step_one = ScanStep::Advance {
            next_i,
            next_col: col + 1,
        };
        if ch == ' ' || ch == '\t' {
            state.prev_was_ws = true;
            state.can_start_anchor = true;
            return Ok(step_one);
        }
        if ch == '#' && state.prev_was_ws {
            return Ok(ScanStep::BreakLine);
        }
        if (ch == '&' || ch == '*')
            && state.can_start_anchor
            && next_ch.is_some_and(is_yaml_anchor_char)
        {
            let line_no = state.line_no;
            if ch == '&' {
                anyhow::bail!("YAML anchors (`&...`) are not allowed (line {line_no})");
            }
            anyhow::bail!("YAML aliases (`*...`) are not allowed (line {line_no})");
        }
        if ch == '\'' && state.can_start_quote {
            self.in_single = true;
            state.prev_was_ws = false;
            state.just_closed_quote = false;
            state.expecting_struct_token = false;
            return Ok(step_one);
        }
        if ch == '"' && state.can_start_quote {
            self.in_double = true;
            state.in_double_escape = false;
            state.prev_was_ws = false;
            state.just_closed_quote = false;
            state.expecting_struct_token = false;
            return Ok(step_one);
        }
        if (ch == '|' || ch == '>') && state.block_scalar_allowed && self.flow_depth == 0 {
            if let Some(explicit_indent) = parse_block_scalar_header(&line[next_i..]) {
                self.block_scalar = Some(BlockScalarState {
                    parent_indent: state.struct_indent,
                    content_indent: explicit_indent.map(|d| state.struct_indent + d),
                });
                self.plain_scalar_indent = None;
                return Ok(ScanStep::BreakLine);
            }
        }
        if ch == '!' && state.can_start_quote {
            let mut i = next_i;
            let mut next_col = col + 1;
            while let Some(tc) = line[i..].chars().next() {
                if tc.is_whitespace() || matches!(tc, ',' | '[' | ']' | '{' | '}') {
                    break;
                }
                i += tc.len_utf8();
                next_col += 1;
            }
            state.prev_was_ws = false;
            state.just_closed_quote = false;
            state.expecting_struct_token = false;
            return Ok(ScanStep::Advance {
                next_i: i,
                next_col,
            });
        }
        if self.scan_structural_char(state, ch, next_ch, col) {
            return Ok(step_one);
        }

        // Plain scalar character.
        if state.expecting_struct_token && self.flow_depth == 0 {
            state.struct_indent = col;
            state.expecting_struct_token = false;
        }
        if self.flow_depth == 0 && self.plain_scalar_indent.is_none() {
            self.plain_scalar_indent = Some(state.struct_indent);
        }
        state.can_start_quote = false;
        state.block_scalar_allowed = false;
        state.can_start_anchor = false;
        state.prev_was_ws = false;
        state.just_closed_quote = false;
        Ok(step_one)
    }

    fn scan_line(&mut self, line: &str, line_no: usize) -> Result<()> {
        if self.consume_block_scalar_line(line) {
            return Ok(());
        }
        let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
        if leading_spaces == line.len() {
            return Ok(());
        }

        let mut state = LineScanState::new(line_no, leading_spaces, self.flow_depth);
        if !self.in_single && !self.in_double {
            if let Some(parent) = self.plain_scalar_indent {
                if leading_spaces > parent {
                    state.can_start_quote = false;
                    state.block_scalar_allowed = false;
                    state.expecting_struct_token = false;
                } else {
                    self.plain_scalar_indent = None;
                }
            }
        }

        let mut i = 0;
        let mut col = 0;
        while let Some(ch) = line[i..].chars().next() {
            let next_i = i + ch.len_utf8();
            let next_ch = line[next_i..].chars().next();
            let step =
                if let Some(quoted) = self.scan_quoted_char(&mut state, ch, next_i, next_ch, col) {
                    quoted
                } else {
                    self.scan_unquoted_char(&mut state, line, ch, next_i, next_ch, col)?
                };
            match step {
                ScanStep::Advance { next_i, next_col } => {
                    i = next_i;
                    col = next_col;
                }
                ScanStep::BreakLine => break,
            }
        }
        Ok(())
    }

    fn scan_str(&mut self, input: &str) -> Result<()> {
        let input = input.strip_prefix('\u{feff}').unwrap_or(input);
        for (line_idx, line) in YamlLines::new(input).enumerate() {
            self.scan_line(line, line_idx + 1)?;
        }
        if self.in_double {
            anyhow::bail!("Unterminated double-quoted YAML string");
        }
        if self.in_single {
            anyhow::bail!("Unterminated single-quoted YAML string");
        }
        Ok(())
    }
}

/// Scans YAML input before deserialization and rejects any unquoted YAML anchor (`&name`)
/// or alias (`*name`) tokens while ignoring `&` and `*` inside single/double-quoted strings,
/// block scalars (`|` / `>`), and `#` comments.
pub(super) fn reject_yaml_anchors_and_aliases(input: &str) -> Result<()> {
    AnchorScanner::default().scan_str(input)
}

#[cfg(test)]
mod tests {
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
        let err = parse_yaml_config(cr_comment_payload)
            .expect_err("anchor after bare CR comment must fail");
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
        let err = reject_yaml_anchors_and_aliases("items: [&a 1, *a]\n")
            .expect_err("flow anchor must fail");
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
}
