use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::ops::Deref;

use anyhow::{Context, Result};
use serde_yaml_ng::value::{Tag, TaggedValue};
use serde_yaml_ng::{Mapping, Value};

use crate::config::{
    normalize_ident, parse_three_body_scope, split_pair_name, AnnealStage, BondRule, ForceKind,
    IndividualForceRule, LiveParamSpec, PairwiseForceRule, ParticleDef, ReactionDef,
    RuntimeOverrides, SimSettings, SimulationConfig, SpeciesSpec, ThreeBodyForceRule,
    ThreeBodyScopeMatch, MAX_GRID_CELLS, MAX_PARTICLE_COUNT, MAX_PASSES_PER_FRAME,
    MAX_SPECIES_COUNT,
};

/// Maximum allowed YAML input size (1 MiB) to prevent memory exhaustion on untrusted configs.
pub const MAX_YAML_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationLevel {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationMessage {
    pub level: ValidationLevel,
    pub message: String,
}

/// Error returned when a `SimulationConfig` fails `validate_config` with one or more `Error` diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    messages: Vec<ValidationMessage>,
}

impl std::error::Error for ValidationError {}

impl ValidationError {
    pub fn messages(&self) -> &[ValidationMessage] {
        &self.messages
    }

    pub fn errors(&self) -> impl Iterator<Item = &ValidationMessage> {
        self.messages
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let errs: Vec<&str> = self.errors().map(|m| m.message.as_str()).collect();
        write!(
            f,
            "Configuration validation failed with {} error(s): {}",
            errs.len(),
            errs.join("; ")
        )
    }
}

/// Typed error returned when applying [`RuntimeOverrides`] to a simulation engine fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OverrideUpdateError {
    /// The resulting effective configuration failed [`ValidatedConfig::try_new`].
    InvalidConfig(ValidationError),
    /// The override passed config validation but exceeded a GPU device or buffer limit.
    GpuLimitExceeded(String),
    /// Failed to prepare pair or three-body tables before accepting an override.
    InteractionTable(String),
}

impl fmt::Display for OverrideUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(err) => write!(f, "{err}"),
            Self::GpuLimitExceeded(msg) => write!(f, "GPU limit exceeded: {msg}"),
            Self::InteractionTable(msg) => write!(f, "Interaction table error: {msg}"),
        }
    }
}

impl std::error::Error for OverrideUpdateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidConfig(err) => Some(err),
            Self::GpuLimitExceeded(_) | Self::InteractionTable(_) => None,
        }
    }
}

impl From<ValidationError> for OverrideUpdateError {
    fn from(err: ValidationError) -> Self {
        Self::InvalidConfig(err)
    }
}

/// A `SimulationConfig` guaranteed to have passed `validate_config` with zero `ValidationLevel::Error` diagnostics.
///
/// The only way to construct a `ValidatedConfig` is through `ValidatedConfig::try_new` (or `TryFrom<SimulationConfig>`).
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedConfig {
    config: SimulationConfig,
    diagnostics: Vec<ValidationMessage>,
}

impl ValidatedConfig {
    /// Validates `config` and returns `Ok(ValidatedConfig)` if there are zero `ValidationLevel::Error` messages.
    /// Non-blocking `Warning` and `Info` messages are preserved in `diagnostics()`.
    pub fn try_new(config: SimulationConfig) -> std::result::Result<Self, ValidationError> {
        let diagnostics = validate_config(&config);
        if diagnostics
            .iter()
            .any(|m| m.level == ValidationLevel::Error)
        {
            return Err(ValidationError {
                messages: diagnostics,
            });
        }
        Ok(Self {
            config,
            diagnostics,
        })
    }

    pub fn inner(&self) -> &SimulationConfig {
        &self.config
    }

    pub fn into_inner(self) -> SimulationConfig {
        self.config
    }

    pub fn diagnostics(&self) -> &[ValidationMessage] {
        &self.diagnostics
    }

    /// Applies `overrides` to the inner config and re-validates the resulting configuration.
    pub fn apply_overrides(
        &self,
        overrides: &RuntimeOverrides,
    ) -> std::result::Result<Self, ValidationError> {
        Self::try_new(self.config.apply_overrides(overrides))
    }
}

impl TryFrom<SimulationConfig> for ValidatedConfig {
    type Error = ValidationError;

    fn try_from(config: SimulationConfig) -> std::result::Result<Self, Self::Error> {
        Self::try_new(config)
    }
}

impl Deref for ValidatedConfig {
    type Target = SimulationConfig;

    fn deref(&self) -> &Self::Target {
        &self.config
    }
}

impl AsRef<SimulationConfig> for ValidatedConfig {
    fn as_ref(&self) -> &SimulationConfig {
        &self.config
    }
}

fn is_yaml_line_break(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

/// Escapes `;` and `=` inside unquoted `!param...` YAML tags so `serde_yaml_ng`
/// always parses them cleanly into `Value::Tagged` regardless of flow/block syntax.
fn preprocess_param_tags(input: &str) -> String {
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
                out.push_str("!param");
                i += "!param".len();
                prev_was_ws = false;
                while let Some(tc) = input[i..].chars().next() {
                    if tc.is_whitespace() || tc == ',' || tc == '}' || tc == ']' {
                        break;
                    }
                    match tc {
                        ';' => out.push_str("__SC__"),
                        '=' => out.push_str("__EQ__"),
                        _ => out.push(tc),
                    }
                    prev_was_ws = tc.is_whitespace();
                    i += tc.len_utf8();
                }
                continue;
            }
        }
        prev_was_ws = ch.is_whitespace();
        out.push(ch);
        i += ch_len;
    }
    out
}

fn value_as_f32(v: &Value) -> Option<f32> {
    match v {
        Value::Number(n) => n.as_f64().map(|x| x as f32),
        Value::String(s) => s.trim().parse::<f32>().ok(),
        _ => None,
    }
}

fn parse_param_tag(tag_str: &str, path: &str, default: f32) -> LiveParamSpec {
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

    let default_label = path
        .split('.')
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(".");

    LiveParamSpec {
        path: path.to_string(),
        label: label.unwrap_or(default_label),
        min: min_final,
        max: max_final,
        default,
    }
}

fn extract_tags_and_strip(val: &mut Value, path: &str, specs: &mut Vec<LiveParamSpec>) {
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

fn mapping_to_ordered_particles(map: &Mapping) -> Result<Vec<(String, ParticleDef)>> {
    let mut out = Vec::with_capacity(map.len());
    for (k, v) in map {
        let name = k
            .as_str()
            .context("Particle key must be a string")?
            .to_string();
        let def: ParticleDef = serde_yaml_ng::from_value(v.clone())
            .with_context(|| format!("Invalid particle `{name}`"))?;
        out.push((name, def));
    }
    Ok(out)
}

fn extract_params_map(v: &Value) -> BTreeMap<String, f32> {
    let mut params = BTreeMap::new();
    if let Value::Mapping(map) = v {
        for (pk, pv) in map {
            if let Some(name) = pk.as_str() {
                if let Some(num) = value_as_f32(pv) {
                    params.insert(name.to_string(), num);
                } else if let Value::Sequence(seq) = pv {
                    // Support vector syntax like `vector: [0, -9.8, 0]` or `center: [50, 50, 0]`
                    let lower = name.to_lowercase();
                    let prefixes = if lower.contains("center") {
                        ["cx", "cy", "cz"]
                    } else if lower.contains("electric") {
                        ["ex", "ey", "ez"]
                    } else if lower.contains("magnetic") {
                        ["bx", "by", "bz"]
                    } else {
                        ["fx", "fy", "fz"]
                    };
                    for (idx, item) in seq.iter().take(3).enumerate() {
                        if let Some(num) = value_as_f32(item) {
                            params.insert(prefixes[idx].to_string(), num);
                        }
                    }
                }
            }
        }
    }
    params
}

fn parse_interactions(
    raw_interactions: &Value,
    species_names: &[String],
) -> (
    Vec<PairwiseForceRule>,
    Vec<ThreeBodyForceRule>,
    Vec<IndividualForceRule>,
) {
    let mut pairwise = Vec::new();
    let mut three_body = Vec::new();
    let mut individual = Vec::new();

    let Some(top_map) = raw_interactions.as_mapping() else {
        return (pairwise, three_body, individual);
    };

    let push_force = |kind: ForceKind,
                      scope: &str,
                      raw_name: &str,
                      val: &Value,
                      pairwise: &mut Vec<PairwiseForceRule>,
                      three_body: &mut Vec<ThreeBodyForceRule>,
                      individual: &mut Vec<IndividualForceRule>| {
        let mut params = extract_params_map(val);
        // An invalid explicit cutoff must fail validation, never select legacy LJ silently.
        if kind == ForceKind::LennardJones {
            if let Some(map) = val.as_mapping().filter(|map| {
                map.keys()
                    .filter_map(Value::as_str)
                    .any(|k| normalize_ident(k) == "shiftedforcecutoff")
            }) {
                for (key, v) in map {
                    if let Some(k) = key.as_str() {
                        if matches!(
                            normalize_ident(k).as_str(),
                            "sigma" | "epsilon" | "shiftedforcecutoff"
                        ) && value_as_f32(v).is_none()
                        {
                            params.insert(k.to_string(), f32::NAN);
                        }
                    }
                }
            }
        }
        // Handle `coulomb` alias -> Yukawa with default kappa=0.0
        if raw_name.eq_ignore_ascii_case("coulomb") {
            params.entry("kappa".to_string()).or_insert(0.0);
        }

        if kind.is_pairwise() {
            if let Some((a, b)) = split_pair_name(scope, species_names) {
                pairwise.push(PairwiseForceRule {
                    pair: [a, b],
                    kind,
                    params,
                });
            }
        } else if kind.is_three_body() {
            let trimmed = scope.trim();
            let parts: Vec<&str> = trimmed.split('-').map(str::trim).collect();
            let triplet = if matches!(trimmed, "global" | "all" | "*") {
                None
            } else if species_names.iter().any(|s| s == trimmed) {
                Some([
                    trimmed.to_string(),
                    trimmed.to_string(),
                    trimmed.to_string(),
                ])
            } else if parts.len() == 3 {
                Some([
                    parts[0].to_string(),
                    parts[1].to_string(),
                    parts[2].to_string(),
                ])
            } else if parts.len() == 2 {
                Some([
                    parts[0].to_string(),
                    parts[1].to_string(),
                    parts[1].to_string(),
                ])
            } else {
                Some([
                    trimmed.to_string(),
                    trimmed.to_string(),
                    trimmed.to_string(),
                ])
            };
            three_body.push(ThreeBodyForceRule {
                triplet,
                kind,
                params,
            });
        } else if kind.is_individual() {
            let target = if matches!(scope, "global" | "all" | "*") {
                None
            } else {
                Some(scope.to_string())
            };
            individual.push(IndividualForceRule {
                target,
                kind,
                params,
            });
        }
    };

    for (k_val, v_val) in top_map {
        let Some(top_key) = k_val.as_str() else {
            continue;
        };
        // Layout A: interactions -> force_name -> scope_name -> { params }
        // (Or for individual forces: interactions -> gravity -> { force: -0.05 } globally)
        if let Some(kind) = ForceKind::from_yaml_name(top_key) {
            if let Some(sub_map) = v_val.as_mapping() {
                let looks_like_direct_params = sub_map.values().all(|sv| {
                    matches!(sv, Value::Number(_) | Value::Sequence(_) | Value::String(_))
                });
                if kind.is_individual() && looks_like_direct_params && !sub_map.is_empty() {
                    push_force(
                        kind,
                        "global",
                        top_key,
                        v_val,
                        &mut pairwise,
                        &mut three_body,
                        &mut individual,
                    );
                } else {
                    for (sk, sv) in sub_map {
                        if let Some(scope) = sk.as_str() {
                            push_force(
                                kind,
                                scope,
                                top_key,
                                sv,
                                &mut pairwise,
                                &mut three_body,
                                &mut individual,
                            );
                        }
                    }
                }
            }
            continue;
        }

        // Layout B: interactions -> pair_or_species -> force_name -> { params }
        if let Some(sub_map) = v_val.as_mapping() {
            for (fk, fv) in sub_map {
                if let Some(force_name) = fk.as_str() {
                    if let Some(kind) = ForceKind::from_yaml_name(force_name) {
                        push_force(
                            kind,
                            top_key,
                            force_name,
                            fv,
                            &mut pairwise,
                            &mut three_body,
                            &mut individual,
                        );
                    }
                }
            }
        }
    }

    (pairwise, three_body, individual)
}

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

/// Scans YAML input before deserialization and rejects any unquoted YAML anchor (`&name`)
/// or alias (`*name`) tokens while ignoring `&` and `*` inside single/double-quoted strings,
/// block scalars (`|` / `>`), and `#` comments.
fn reject_yaml_anchors_and_aliases(input: &str) -> Result<()> {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut in_single = false;
    let mut in_double = false;
    let mut flow_depth: usize = 0;
    let mut block_scalar: Option<BlockScalarState> = None;
    let mut plain_scalar_indent: Option<usize> = None;

    for (line_idx, line) in YamlLines::new(input).enumerate() {
        let line_no = line_idx + 1;

        // Handle block scalar continuation lines before normal lexical scanning.
        if let Some(ref mut bs) = block_scalar {
            let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
            if leading_spaces == line.len() {
                // Blank / whitespace-only line stays inside the block scalar.
                continue;
            }
            let min_indent = bs.content_indent.unwrap_or(bs.parent_indent + 1);
            if leading_spaces >= min_indent {
                if bs.content_indent.is_none() {
                    bs.content_indent = Some(leading_spaces);
                }
                continue;
            }
            block_scalar = None;
        }

        let leading_spaces = line.bytes().take_while(|&b| b == b' ').count();
        if leading_spaces == line.len() {
            // Blank line: does not terminate multiline quoted strings, and does not
            // carry double-quoted backslash escape state across line breaks.
            continue;
        }

        // YAML 1.2 treats a trailing `\` before a line break inside a double-quoted
        // scalar as an escaped line break, so escape state is strictly per-line.
        let mut in_double_escape = false;
        let mut can_start_quote = true;
        let mut block_scalar_allowed = flow_depth == 0;
        let mut can_start_anchor = true;
        let mut prev_was_ws = true;
        let mut just_closed_quote = false;
        let mut struct_indent = leading_spaces;
        let mut expecting_struct_token = true;

        if !in_single && !in_double {
            if let Some(parent) = plain_scalar_indent {
                if leading_spaces > parent {
                    can_start_quote = false;
                    block_scalar_allowed = false;
                    expecting_struct_token = false;
                } else {
                    plain_scalar_indent = None;
                }
            }
        }

        let mut i = 0;
        let mut col = 0;
        while let Some(ch) = line[i..].chars().next() {
            let ch_len = ch.len_utf8();
            let next_i = i + ch_len;
            let next_ch = line[next_i..].chars().next();

            if in_single {
                if ch == '\'' {
                    if next_ch == Some('\'') {
                        // Escaped single quote `''` inside single-quoted scalar.
                        i = next_i + 1;
                        col += 2;
                        continue;
                    }
                    in_single = false;
                    can_start_quote = false;
                    block_scalar_allowed = false;
                    can_start_anchor = false;
                    prev_was_ws = false;
                    just_closed_quote = true;
                }
                i = next_i;
                col += 1;
                continue;
            }

            if in_double {
                if in_double_escape {
                    in_double_escape = false;
                } else if ch == '\\' {
                    in_double_escape = true;
                } else if ch == '"' {
                    in_double = false;
                    can_start_quote = false;
                    block_scalar_allowed = false;
                    can_start_anchor = false;
                    prev_was_ws = false;
                    just_closed_quote = true;
                }
                i = next_i;
                col += 1;
                continue;
            }

            if ch == ' ' || ch == '\t' {
                prev_was_ws = true;
                can_start_anchor = true;
                i = next_i;
                col += 1;
                continue;
            }

            if ch == '#' && prev_was_ws {
                // Comment consumes the rest of the line.
                break;
            }

            if (ch == '&' || ch == '*')
                && can_start_anchor
                && next_ch.is_some_and(is_yaml_anchor_char)
            {
                if ch == '&' {
                    anyhow::bail!("YAML anchors (`&...`) are not allowed (line {line_no})");
                }
                anyhow::bail!("YAML aliases (`*...`) are not allowed (line {line_no})");
            }

            if ch == '\'' && can_start_quote {
                in_single = true;
                prev_was_ws = false;
                just_closed_quote = false;
                expecting_struct_token = false;
                i = next_i;
                col += 1;
                continue;
            }

            if ch == '"' && can_start_quote {
                in_double = true;
                in_double_escape = false;
                prev_was_ws = false;
                just_closed_quote = false;
                expecting_struct_token = false;
                i = next_i;
                col += 1;
                continue;
            }

            if (ch == '|' || ch == '>') && block_scalar_allowed && flow_depth == 0 {
                if let Some(explicit_indent) = parse_block_scalar_header(&line[next_i..]) {
                    block_scalar = Some(BlockScalarState {
                        parent_indent: struct_indent,
                        content_indent: explicit_indent.map(|d| struct_indent + d),
                    });
                    plain_scalar_indent = None;
                    break;
                }
            }

            if ch == '!' && can_start_quote {
                // YAML tag (e.g. `!param;min=0;max=10` or `!!str`): skip tag token while
                // preserving node-start state for a following scalar, quote, or block scalar.
                i = next_i;
                col += 1;
                while let Some(tc) = line[i..].chars().next() {
                    if tc.is_whitespace() || matches!(tc, ',' | '[' | ']' | '{' | '}') {
                        break;
                    }
                    i += tc.len_utf8();
                    col += 1;
                }
                prev_was_ws = false;
                just_closed_quote = false;
                expecting_struct_token = false;
                continue;
            }

            if matches!(ch, '[' | '{') {
                flow_depth += 1;
                can_start_quote = true;
                block_scalar_allowed = false;
                can_start_anchor = true;
                prev_was_ws = false;
                just_closed_quote = false;
                plain_scalar_indent = None;
                expecting_struct_token = false;
                i = next_i;
                col += 1;
                continue;
            }

            if matches!(ch, ']' | '}') {
                flow_depth = flow_depth.saturating_sub(1);
                can_start_quote = false;
                block_scalar_allowed = false;
                can_start_anchor = false;
                prev_was_ws = false;
                just_closed_quote = true;
                plain_scalar_indent = None;
                expecting_struct_token = false;
                i = next_i;
                col += 1;
                continue;
            }

            if ch == ',' && flow_depth > 0 {
                can_start_quote = true;
                block_scalar_allowed = false;
                can_start_anchor = true;
                prev_was_ws = false;
                just_closed_quote = false;
                expecting_struct_token = false;
                i = next_i;
                col += 1;
                continue;
            }

            if ch == ':' {
                let next_is_ws_or_eol = matches!(next_ch, None | Some(' ' | '\t'));
                if flow_depth > 0 || just_closed_quote || next_is_ws_or_eol {
                    can_start_quote = true;
                    block_scalar_allowed = flow_depth == 0;
                    can_start_anchor = true;
                    prev_was_ws = false;
                    just_closed_quote = false;
                    plain_scalar_indent = None;
                    expecting_struct_token = false;
                    i = next_i;
                    col += 1;
                    continue;
                }
            }

            if matches!(ch, '-' | '?')
                && flow_depth == 0
                && block_scalar_allowed
                && matches!(next_ch, None | Some(' ' | '\t'))
            {
                struct_indent = col;
                can_start_quote = true;
                block_scalar_allowed = true;
                can_start_anchor = true;
                prev_was_ws = false;
                just_closed_quote = false;
                plain_scalar_indent = None;
                expecting_struct_token = true;
                i = next_i;
                col += 1;
                continue;
            }

            // Plain scalar character.
            if expecting_struct_token && flow_depth == 0 {
                struct_indent = col;
                expecting_struct_token = false;
            }
            if flow_depth == 0 && plain_scalar_indent.is_none() {
                plain_scalar_indent = Some(struct_indent);
            }
            can_start_quote = false;
            block_scalar_allowed = false;
            can_start_anchor = false;
            prev_was_ws = false;
            just_closed_quote = false;
            i = next_i;
            col += 1;
        }
    }

    if in_double {
        anyhow::bail!("Unterminated double-quoted YAML string");
    }
    if in_single {
        anyhow::bail!("Unterminated single-quoted YAML string");
    }

    Ok(())
}

/// Parses any `particle-hive` or `particle-hive-rs` YAML configuration string.
pub fn parse_yaml_config(yaml_str: &str) -> Result<SimulationConfig> {
    if yaml_str.len() > MAX_YAML_BYTES {
        anyhow::bail!(
            "YAML input exceeds maximum allowed size of {} bytes (got {} bytes)",
            MAX_YAML_BYTES,
            yaml_str.len()
        );
    }
    reject_yaml_anchors_and_aliases(yaml_str)?;
    let cleaned = preprocess_param_tags(yaml_str);
    let mut root: Value =
        serde_yaml_ng::from_str(&cleaned).context("Failed to parse YAML document")?;

    let mut live_params = Vec::new();
    extract_tags_and_strip(&mut root, "", &mut live_params);

    let root_map = root
        .as_mapping()
        .context("Top-level YAML value must be a mapping")?;

    let name = root_map
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let description = root_map
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let simulation: SimSettings = match root_map.get("simulation") {
        Some(v) => serde_yaml_ng::from_value(v.clone()).context("Invalid `simulation` section")?,
        None => SimSettings::default(),
    };

    let particles_ordered = match root_map.get("particles") {
        Some(Value::Mapping(m)) => mapping_to_ordered_particles(m)?,
        Some(_) => anyhow::bail!("`particles` must be a YAML mapping"),
        None => Vec::new(),
    };
    let particles: Vec<SpeciesSpec> = particles_ordered
        .into_iter()
        .map(|(name, def)| SpeciesSpec { name, def })
        .collect();
    let species_names: Vec<String> = particles.iter().map(|s| s.name.clone()).collect();

    let (pairwise, three_body, individual) = match root_map.get("interactions") {
        Some(v) => parse_interactions(v, &species_names),
        None => (Vec::new(), Vec::new(), Vec::new()),
    };

    let annealing: Vec<AnnealStage> = match root_map.get("annealing") {
        Some(v) => serde_yaml_ng::from_value(v.clone()).context("Invalid `annealing` section")?,
        None => Vec::new(),
    };

    let reactions: Vec<ReactionDef> = match root_map.get("reactions") {
        Some(v) => serde_yaml_ng::from_value(v.clone()).context("Invalid `reactions` section")?,
        None => Vec::new(),
    };

    let bond_val = root_map
        .get("bond_rules")
        .or_else(|| root_map.get("bondRules"));
    let bond_rules: Vec<BondRule> = match bond_val {
        Some(v) => serde_yaml_ng::from_value(v.clone()).context("Invalid `bond_rules` section")?,
        None => Vec::new(),
    };

    let cfg = SimulationConfig {
        name,
        description,
        simulation,
        particles,
        pairwise,
        three_body,
        individual,
        annealing,
        reactions,
        bond_rules,
        live_params: Vec::new(),
    };

    // Normalize live_params paths to canonical form so RuntimeOverrides match editable sliders.
    let mut normalized_live = Vec::with_capacity(live_params.len());
    for mut spec in live_params {
        if let Some(canon) = canonicalize_param_path(&spec.path, &cfg) {
            spec.path = canon;
        }
        normalized_live.push(spec);
    }

    let mut cfg = cfg;
    cfg.live_params = normalized_live;
    Ok(cfg)
}

pub fn canonicalize_param_path(raw_path: &str, cfg: &SimulationConfig) -> Option<String> {
    let parts: Vec<&str> = raw_path.split('.').collect();
    if parts.len() == 3 && parts[0] == "interactions" {
        let kind = ForceKind::from_yaml_name(parts[1])?;
        if kind.is_individual() {
            return Some(SimulationConfig::canonical_indiv_param_path(
                None, kind, parts[2],
            ));
        }
        return None;
    }
    if parts.len() == 4 && parts[0] == "interactions" {
        let (kind, scope_str) = if let Some(k) = ForceKind::from_yaml_name(parts[1]) {
            (k, parts[2])
        } else {
            let k = ForceKind::from_yaml_name(parts[2])?;
            (k, parts[1])
        };
        let param = parts[3];
        if kind.is_pairwise() {
            let names = cfg.species_names();
            if let Some((a, b)) = split_pair_name(scope_str, &names) {
                return Some(SimulationConfig::canonical_pair_param_path(
                    &[a, b],
                    kind,
                    param,
                ));
            }
        } else if kind.is_three_body() {
            let names = cfg.species_names();
            return match parse_three_body_scope(scope_str, &names)? {
                ThreeBodyScopeMatch::Global => {
                    Some(SimulationConfig::canonical_sw_param_path(None, param))
                }
                ThreeBodyScopeMatch::Triplet(triplet) => Some(
                    SimulationConfig::canonical_sw_param_path(Some(&triplet), param),
                ),
            };
        } else if kind.is_individual() {
            let tgt = if matches!(scope_str, "global" | "all" | "*") {
                None
            } else {
                Some(scope_str)
            };
            return Some(SimulationConfig::canonical_indiv_param_path(
                tgt, kind, param,
            ));
        }
    }
    None
}

fn format_param_tag_encoded(spec: &LiveParamSpec) -> String {
    let mut tag = format!(
        "!param__SC__min__EQ__{}__SC__max__EQ__{}",
        spec.min, spec.max
    );
    let default_label = spec
        .path
        .split('.')
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(".");
    if !spec.label.is_empty()
        && spec.label != default_label
        && !spec.label.chars().any(char::is_whitespace)
    {
        tag.push_str("__SC__label__EQ__");
        tag.push_str(&spec.label);
    }
    tag
}

fn find_mapping_value_mut<'a>(map: &'a mut Mapping, key: &str) -> Option<&'a mut Value> {
    let target_norm = normalize_ident(key);
    let found_key = map
        .keys()
        .find(|k| {
            k.as_str()
                .is_some_and(|s| normalize_ident(s) == target_norm)
        })
        .cloned()?;
    map.get_mut(&found_key)
}

fn resolve_param_value_mut<'a>(
    root: &'a mut Mapping,
    path: &str,
    config: &SimulationConfig,
) -> Option<&'a mut Value> {
    let canon = canonicalize_param_path(path, config);
    let effective = canon.as_deref().unwrap_or(path);
    let parts: Vec<&str> = effective.split('.').collect();

    if parts.len() == 2 && parts[0] == "simulation" {
        let sim_map = root
            .get_mut(Value::String("simulation".into()))?
            .as_mapping_mut()?;
        return find_mapping_value_mut(sim_map, parts[1]);
    }
    if parts.len() == 3 && parts[0] == "simulation" && normalize_ident(parts[1]) == "size" {
        let sim_map = root
            .get_mut(Value::String("simulation".into()))?
            .as_mapping_mut()?;
        let size_map = find_mapping_value_mut(sim_map, "size")?.as_mapping_mut()?;
        let norm_axis = normalize_ident(parts[2]);
        let axis_key = match norm_axis.as_str() {
            "x" | "width" => "width",
            "y" | "height" => "height",
            "z" | "depth" => "depth",
            other => other,
        };
        return find_mapping_value_mut(size_map, axis_key);
    }
    if parts.len() == 3 && parts[0] == "particles" {
        let pmap = root
            .get_mut(Value::String("particles".into()))?
            .as_mapping_mut()?;
        let sp_map = pmap
            .get_mut(Value::String(parts[1].into()))?
            .as_mapping_mut()?;
        return find_mapping_value_mut(sp_map, parts[2]);
    }
    if parts.len() == 4 && parts[0] == "interactions" {
        let kind = ForceKind::from_yaml_name(parts[1])?;
        let scope_str = parts[2];
        let param_key = parts[3];
        let imap = root
            .get_mut(Value::String("interactions".into()))?
            .as_mapping_mut()?;
        let kind_map = imap
            .get_mut(Value::String(kind.canonical_name().into()))?
            .as_mapping_mut()?;

        let scope_val = if kind.is_pairwise() {
            let names = config.species_names();
            let (a, b) = split_pair_name(scope_str, &names)?;
            let ab = format!("{a}-{b}");
            let ba = format!("{b}-{a}");
            if kind_map.contains_key(Value::String(ab.clone())) {
                kind_map.get_mut(Value::String(ab))
            } else {
                kind_map.get_mut(Value::String(ba))
            }
        } else {
            kind_map.get_mut(Value::String(scope_str.into()))
        }?;

        let params_map = scope_val.as_mapping_mut()?;
        return find_mapping_value_mut(params_map, param_key);
    }
    None
}

fn decode_param_tags_in_yaml(yaml: &str) -> String {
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

/// Serializes a `SimulationConfig` back to clean YAML (used when saving configs or presets).
pub fn serialize_yaml_config(config: &SimulationConfig) -> Result<String> {
    let mut root = Mapping::new();
    if !config.name.is_empty() {
        root.insert(
            Value::String("name".into()),
            Value::String(config.name.clone()),
        );
    }
    if !config.description.is_empty() {
        root.insert(
            Value::String("description".into()),
            Value::String(config.description.clone()),
        );
    }
    root.insert(
        Value::String("simulation".into()),
        serde_yaml_ng::to_value(&config.simulation)?,
    );

    let mut pmap = Mapping::new();
    for sp in &config.particles {
        pmap.insert(
            Value::String(sp.name.clone()),
            serde_yaml_ng::to_value(&sp.def)?,
        );
    }
    root.insert(Value::String("particles".into()), Value::Mapping(pmap));

    let mut imap = Mapping::new();
    for rule in &config.pairwise {
        let fkey = Value::String(rule.kind.canonical_name().into());
        let entry = imap
            .entry(fkey)
            .or_insert_with(|| Value::Mapping(Mapping::new()));
        if let Value::Mapping(ref mut m) = entry {
            let pkey = Value::String(format!("{}-{}", rule.pair[0], rule.pair[1]));
            m.insert(pkey, serde_yaml_ng::to_value(&rule.params)?);
        }
    }
    for rule in &config.three_body {
        let fkey = Value::String(rule.kind.canonical_name().into());
        let entry = imap
            .entry(fkey)
            .or_insert_with(|| Value::Mapping(Mapping::new()));
        if let Value::Mapping(ref mut m) = entry {
            let tkey = match &rule.triplet {
                Some([a, b, c]) => format!("{a}-{b}-{c}"),
                None => "global".to_string(),
            };
            m.insert(Value::String(tkey), serde_yaml_ng::to_value(&rule.params)?);
        }
    }
    for rule in &config.individual {
        let fkey = Value::String(rule.kind.canonical_name().into());
        let entry = imap
            .entry(fkey)
            .or_insert_with(|| Value::Mapping(Mapping::new()));
        if let Value::Mapping(ref mut m) = entry {
            let tkey = rule.target.clone().unwrap_or_else(|| "global".to_string());
            m.insert(Value::String(tkey), serde_yaml_ng::to_value(&rule.params)?);
        }
    }
    root.insert(Value::String("interactions".into()), Value::Mapping(imap));

    if !config.annealing.is_empty() {
        root.insert(
            Value::String("annealing".into()),
            serde_yaml_ng::to_value(&config.annealing)?,
        );
    }
    if !config.reactions.is_empty() {
        root.insert(
            Value::String("reactions".into()),
            serde_yaml_ng::to_value(&config.reactions)?,
        );
    }
    if !config.bond_rules.is_empty() {
        root.insert(
            Value::String("bond_rules".into()),
            serde_yaml_ng::to_value(&config.bond_rules)?,
        );
    }

    for spec in &config.live_params {
        if let Some(slot) = resolve_param_value_mut(&mut root, &spec.path, config) {
            if !matches!(slot, Value::Tagged(_)) {
                let inner = slot.clone();
                let tag = Tag::new(format_param_tag_encoded(spec));
                *slot = Value::Tagged(Box::new(TaggedValue { tag, value: inner }));
            }
        }
    }

    let raw_yaml = serde_yaml_ng::to_string(&Value::Mapping(root))?;
    Ok(decode_param_tags_in_yaml(&raw_yaml))
}

/// Pushes a `ValidationLevel::Error` if `value` is NaN or infinite.
fn check_finite(msgs: &mut Vec<ValidationMessage>, field: &str, value: f32) -> bool {
    if !value.is_finite() {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!("`{field}` must be a finite number (got {value})."),
        });
        false
    } else {
        true
    }
}

/// Validates a `SimulationConfig` for structural errors and physics/numerical stability warnings.
pub fn validate_config(cfg: &SimulationConfig) -> Vec<ValidationMessage> {
    let mut msgs = Vec::new();
    let names: HashSet<&str> = cfg.particles.iter().map(|s| s.name.as_str()).collect();

    if cfg.particles.is_empty() {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "No particle species defined under `particles`.".into(),
        });
    } else if cfg.simulation.count > 0
        && cfg
            .particles
            .iter()
            .all(|s| s.def.distribution.is_finite() && s.def.distribution <= 0.0)
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "All species have `distribution <= 0`; cannot spawn particles.".into(),
        });
    }

    if cfg.simulation.count > MAX_PARTICLE_COUNT {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!(
                "`simulation.count` ({}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT}).",
                cfg.simulation.count
            ),
        });
    }

    if cfg.particles.len() > MAX_SPECIES_COUNT {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!(
                "`particles` defines {} species, exceeding the maximum allowed species count ({MAX_SPECIES_COUNT}).",
                cfg.particles.len()
            ),
        });
    }

    if check_finite(&mut msgs, "simulation.dT", cfg.simulation.dt) {
        if cfg.simulation.dt <= 0.0 {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Error,
                message: "`simulation.dT` must be > 0.".into(),
            });
        } else if cfg.simulation.dt > 0.02 {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Warning,
                message: format!(
                    "`simulation.dT = {}` is large; steep potentials may become unstable.",
                    cfg.simulation.dt
                ),
            });
        }
    }

    if cfg.simulation.passes_per_frame == 0
        || cfg.simulation.passes_per_frame > MAX_PASSES_PER_FRAME
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: format!(
                "`simulation.passesPerFrame` must be in 1..={MAX_PASSES_PER_FRAME}, got {}.",
                cfg.simulation.passes_per_frame
            ),
        });
    }

    let min_grid_finite = check_finite(
        &mut msgs,
        "simulation.minGridSize",
        cfg.simulation.min_grid_size,
    );
    if min_grid_finite && cfg.simulation.min_grid_size <= 0.0 {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "`simulation.minGridSize` must be > 0.".into(),
        });
    }

    let width_finite = check_finite(
        &mut msgs,
        "simulation.size.width",
        cfg.simulation.size.width,
    );
    let height_finite = check_finite(
        &mut msgs,
        "simulation.size.height",
        cfg.simulation.size.height,
    );
    let depth_finite = check_finite(
        &mut msgs,
        "simulation.size.depth",
        cfg.simulation.size.depth,
    );

    if (width_finite && cfg.simulation.size.width <= 0.0)
        || (height_finite && cfg.simulation.size.height <= 0.0)
        || (cfg.simulation.three_dimensions && depth_finite && cfg.simulation.size.depth <= 0.0)
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "Active `simulation.size` dimensions must be > 0.".into(),
        });
    }

    check_finite(
        &mut msgs,
        "simulation.maxVelocity",
        cfg.simulation.max_velocity,
    );
    check_finite(&mut msgs, "simulation.maxForce", cfg.simulation.max_force);
    check_finite(
        &mut msgs,
        "simulation.targetVelocity",
        cfg.simulation.target_velocity,
    );
    check_finite(
        &mut msgs,
        "simulation.targetVelocityStrength",
        cfg.simulation.target_velocity_strength,
    );
    check_finite(
        &mut msgs,
        "simulation.langevinGamma",
        cfg.simulation.langevin_gamma,
    );
    check_finite(&mut msgs, "simulation.wallSigma", cfg.simulation.wall_sigma);
    check_finite(
        &mut msgs,
        "simulation.wallEpsilon",
        cfg.simulation.wall_epsilon,
    );
    if let Err(e) = cfg
        .simulation
        .lattice_side()
        .and_then(|_| cfg.cell_species())
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: e.to_string(),
        });
    }
    if let Some(temp) = cfg.simulation.init_temperature {
        check_finite(&mut msgs, "simulation.initTemperature", temp);
    }
    check_finite(&mut msgs, "simulation.cutoffR", cfg.simulation.cutoff_r);
    check_finite(&mut msgs, "simulation.cutoffD", cfg.simulation.cutoff_d);

    for sp in &cfg.particles {
        if check_finite(
            &mut msgs,
            &format!("particles.{}.mass", sp.name),
            sp.def.mass,
        ) && sp.def.mass <= 0.0
        {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Error,
                message: format!(
                    "Species `{}` has non-positive mass {}.",
                    sp.name, sp.def.mass
                ),
            });
        }
        check_finite(
            &mut msgs,
            &format!("particles.{}.radius", sp.name),
            sp.def.radius,
        );
        check_finite(
            &mut msgs,
            &format!("particles.{}.distribution", sp.name),
            sp.def.distribution,
        );
        check_finite(
            &mut msgs,
            &format!("particles.{}.charge", sp.name),
            sp.def.charge,
        );
        if let Some(conv) = &sp.def.convert_to {
            check_finite(
                &mut msgs,
                &format!("particles.{}.convertTo.chance", sp.name),
                conv.chance,
            );
            if !names.contains(conv.target_type.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Species `{}` convertTo references unknown species `{}`.",
                        sp.name, conv.target_type
                    ),
                });
            }
        }
    }

    let mut lj_pairs = BTreeMap::new();
    for rule in &cfg.pairwise {
        for p in &rule.pair {
            if !names.contains(p.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Pairwise interaction `{}` references unknown species `{p}`.",
                        rule.kind.canonical_name()
                    ),
                });
            }
        }
        for (k, &v) in &rule.params {
            check_finite(
                &mut msgs,
                &format!(
                    "interactions.{}.{}-{}.{k}",
                    rule.kind.canonical_name(),
                    rule.pair[0],
                    rule.pair[1]
                ),
                v,
            );
        }
        if rule.kind == ForceKind::LennardJones {
            let values = |key: &'static str| {
                rule.params
                    .iter()
                    .filter(move |(k, _)| normalize_ident(k) == key)
                    .map(|(_, v)| *v)
            };
            let mut cutoffs = values("shiftedforcecutoff");
            let cutoff = cutoffs.next();
            let [a, b] = &rule.pair;
            let pair = (a.min(b), a.max(b));
            // A reverse pair or 'lj' alias writes the very same table slot.
            if lj_pairs
                .insert(pair, cutoff.is_some())
                .is_some_and(|prior| prior || cutoff.is_some())
            {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Duplicate Lennard-Jones definition for shifted pair {a}-{b}."
                    ),
                });
            }
            if let Some(rc) = cutoff {
                let mut sigmas = values("sigma");
                let mut epsilons = values("epsilon");
                let sigma = sigmas.next().unwrap_or(1.0);
                let epsilon = epsilons.next().unwrap_or(1.0);
                if sigmas.next().is_some()
                    || epsilons.next().is_some()
                    || sigma <= 0.0
                    || epsilon < 0.0
                    || sigma / rc >= crate::potentials::SIGMA_RATIO_MAX
                {
                    msgs.push(ValidationMessage {
                        level: ValidationLevel::Error,
                        message: format!("Shifted LJ {a}-{b} needs unambiguous sigma > 0, epsilon >= 0 and sigma/cutoff < 20."),
                    });
                }
                let s = &cfg.simulation;
                let mut shortest = s.size.width.min(s.size.height);
                if s.three_dimensions {
                    shortest = shortest.min(s.size.depth);
                }
                if cutoffs.next().is_some()
                    || rc <= crate::potentials::R_SAFE_MIN
                    || rc > s.min_grid_size
                    || (s.boundary == crate::BoundaryMode::Periodic && rc >= 0.5 * shortest)
                {
                    msgs.push(ValidationMessage {
                        level: ValidationLevel::Error,
                        message: format!("Lennard-Jones {}-{} needs one shiftedForceCutoff > 0.0001, <= minGridSize and below half of each periodic length (got {rc}).",
                            rule.pair[0], rule.pair[1]),
                    });
                }
            }
        }
        if rule.kind == ForceKind::Mie {
            let n = rule.params.get("n").copied().unwrap_or(12.0);
            let m = rule.params.get("m").copied().unwrap_or(6.0);
            if n.is_finite() && m.is_finite() && n <= m {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Warning,
                    message: format!(
                        "Mie potential requires repulsive exponent n ({n}) > m ({m})."
                    ),
                });
            }
        }
    }

    for rule in &cfg.three_body {
        if let Some(triplet) = &rule.triplet {
            for (idx, sp) in triplet.iter().enumerate() {
                if !names.contains(sp.as_str()) && !triplet[..idx].iter().any(|prev| prev == sp) {
                    msgs.push(ValidationMessage {
                        level: ValidationLevel::Error,
                        message: format!(
                            "Three-body interaction `{}` references unknown species `{sp}`.",
                            rule.kind.canonical_name()
                        ),
                    });
                }
            }
        }
        let scope_label = rule
            .triplet
            .as_ref()
            .map(|[a, b, c]| format!("{a}-{b}-{c}"))
            .unwrap_or_else(|| "global".to_string());
        for (k, &v) in &rule.params {
            check_finite(
                &mut msgs,
                &format!(
                    "interactions.{}.{scope_label}.{k}",
                    rule.kind.canonical_name()
                ),
                v,
            );
        }
    }

    for rule in &cfg.individual {
        if let Some(t) = &rule.target {
            if !names.contains(t.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!(
                        "Individual force `{}` references unknown species `{t}`.",
                        rule.kind.canonical_name()
                    ),
                });
            }
        }
        let target_label = rule.target.as_deref().unwrap_or("global");
        for (k, &v) in &rule.params {
            check_finite(
                &mut msgs,
                &format!(
                    "interactions.{}.{target_label}.{k}",
                    rule.kind.canonical_name()
                ),
                v,
            );
        }
    }

    for (idx, stage) in cfg.annealing.iter().enumerate() {
        check_finite(
            &mut msgs,
            &format!("annealing[{idx}].start_target_v2"),
            stage.start_target_v2,
        );
        check_finite(
            &mut msgs,
            &format!("annealing[{idx}].end_target_v2"),
            stage.end_target_v2,
        );
        check_finite(
            &mut msgs,
            &format!("annealing[{idx}].strength"),
            stage.strength,
        );
    }

    for (idx, rxn) in cfg.reactions.iter().enumerate() {
        for r in rxn.reactants.iter().chain(rxn.products.iter()) {
            if !names.contains(r.as_str()) {
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Error,
                    message: format!("Reaction references unknown species `{r}`."),
                });
            }
        }
        check_finite(&mut msgs, &format!("reactions[{idx}].cutoff"), rxn.cutoff);
        check_finite(
            &mut msgs,
            &format!("reactions[{idx}].probability"),
            rxn.probability,
        );
        check_finite(
            &mut msgs,
            &format!("reactions[{idx}].energy_barrier"),
            rxn.energy_barrier,
        );
    }

    let species_list = cfg.species_names();
    for (idx, br) in cfg.bond_rules.iter().enumerate() {
        if split_pair_name(&br.pair, &species_list).is_none() {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Warning,
                message: format!("Bond rule `{}` does not match two known species.", br.pair),
            });
        }
        check_finite(&mut msgs, &format!("bond_rules[{idx}].cutoff"), br.cutoff);
        if let Some(radius) = br.radius {
            check_finite(&mut msgs, &format!("bond_rules[{idx}].radius"), radius);
        }
        if let Some(color) = br.color {
            for (c_idx, c) in color.iter().copied().enumerate() {
                check_finite(&mut msgs, &format!("bond_rules[{idx}].color[{c_idx}]"), c);
            }
        }
    }

    for lp in &cfg.live_params {
        check_finite(&mut msgs, &format!("live_params.{}.min", lp.path), lp.min);
        check_finite(&mut msgs, &format!("live_params.{}.max", lp.path), lp.max);
        check_finite(
            &mut msgs,
            &format!("live_params.{}.default", lp.path),
            lp.default,
        );
    }

    // Grid cell cap info check (skip if dimensions or minGridSize are non-finite / non-positive)
    let is_3d = cfg.simulation.three_dimensions;
    let grid_inputs_valid = min_grid_finite
        && cfg.simulation.min_grid_size > 0.0
        && width_finite
        && cfg.simulation.size.width > 0.0
        && height_finite
        && cfg.simulation.size.height > 0.0
        && (!is_3d || (depth_finite && cfg.simulation.size.depth > 0.0));

    if grid_inputs_valid {
        let bx = cfg.simulation.size.width.max(1e-3);
        let by = cfg.simulation.size.height.max(1e-3);
        let bz = if is_3d {
            cfg.simulation.size.depth.max(1e-3)
        } else {
            1.0
        };
        let min_grid = cfg.simulation.min_grid_size.max(1e-3);
        // Same `floor()` cell counts as `SimulationConfig::effective_grid`.
        let raw_nx = (bx / min_grid).floor().max(1.0) as u64;
        let raw_ny = (by / min_grid).floor().max(1.0) as u64;
        let raw_nz = if is_3d {
            (bz / min_grid).floor().max(1.0) as u64
        } else {
            1
        };
        let raw_total = raw_nx.saturating_mul(raw_ny).saturating_mul(raw_nz);
        if raw_total > MAX_GRID_CELLS as u64 {
            let eff = cfg.effective_grid_size();
            msgs.push(ValidationMessage {
                level: ValidationLevel::Info,
                message: format!(
                    "Spatial grid auto-scaled from minGridSize={} to {:.2} to fit within {MAX_GRID_CELLS} cells.",
                    cfg.simulation.min_grid_size, eff
                ),
            });
        }
    }

    msgs
}

/// Returns `Ok(())` if `validate_config(cfg)` emits no `ValidationLevel::Error` diagnostics,
/// or an error listing all blocking validation errors.
pub fn ensure_valid_config(cfg: &SimulationConfig) -> Result<()> {
    let errors: Vec<String> = validate_config(cfg)
        .into_iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .map(|m| m.message)
        .collect();
    if !errors.is_empty() {
        anyhow::bail!(
            "Configuration validation failed:\n  - {}",
            errors.join("\n  - ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
