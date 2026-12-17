use anyhow::Result;
use serde_yaml_ng::Value;

use crate::config::{normalize_ident, parse_three_body_scope, ForceKind, ThreeBodyScopeMatch};

fn edit_distance(a: &str, b: &str) -> usize {
    let b_chars: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_chars.len()).collect();
    let mut curr = vec![0; b_chars.len() + 1];
    for (i, ca) in a.chars().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_chars.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_chars.len()]
}

pub(super) fn suggest_force_name(raw: &str) -> Option<&'static str> {
    let norm = normalize_ident(raw);
    if norm.len() < 3 {
        return None;
    }
    let mut best: Option<(usize, &'static str)> = None;
    for &(alias, kind) in ForceKind::YAML_ALIASES {
        if alias.len() < 4 {
            continue;
        }
        let max_dist = (alias.len() / 3).clamp(1, 3);
        let dist = edit_distance(&norm, alias);
        if dist <= max_dist && dist < norm.len() && best.is_none_or(|(d, _)| dist < d) {
            best = Some((dist, kind.canonical_name()));
        }
    }
    best.map(|(_, name)| name)
}

pub(super) fn is_known_interaction_scope(scope: &str, species_names: &[String]) -> bool {
    if matches!(scope, "global" | "all" | "*") || species_names.iter().any(|s| s == scope) {
        return true;
    }
    if let Some(ThreeBodyScopeMatch::Triplet(triplet)) =
        parse_three_body_scope(scope, species_names)
    {
        if triplet
            .iter()
            .all(|sp| species_names.iter().any(|s| s == sp))
        {
            return true;
        }
    }
    scope.char_indices().any(|(idx, ch)| {
        ch == '-'
            && species_names.iter().any(|s| s == scope[..idx].trim())
            && species_names.iter().any(|s| s == scope[idx + 1..].trim())
    })
}

pub(super) fn format_suggestion(suggestion: Option<&str>) -> String {
    match suggestion {
        Some(s) => format!(" (did you mean `{s}`?)"),
        None => String::new(),
    }
}

pub(super) fn unknown_interaction_error(
    top_key: &str,
    bad_force: &str,
    any_valid_child: bool,
    species_names: &[String],
) -> anyhow::Error {
    let top_suggestion = suggest_force_name(top_key);
    let child_suggestion = suggest_force_name(bad_force);
    if any_valid_child
        || is_known_interaction_scope(top_key, species_names)
        || (child_suggestion.is_some() && top_suggestion.is_none())
    {
        let hint = format_suggestion(child_suggestion);
        return anyhow::anyhow!(
            "Unrecognized interaction force `{bad_force}` under scope `{top_key}`{hint}."
        );
    }
    if let Some(suggested) = top_suggestion {
        return anyhow::anyhow!(
            "Unrecognized interaction force `{top_key}` (did you mean `{suggested}`?)."
        );
    }
    anyhow::anyhow!(
        "Unrecognized interaction key `{top_key}` (and unrecognized nested force `{bad_force}`)."
    )
}

pub(super) fn resolve_layout_b_entries<'a>(
    top_key: &str,
    v_val: &'a Value,
    species_names: &[String],
) -> Result<Vec<(ForceKind, &'a str, &'a Value)>> {
    let Some(sub_map) = v_val.as_mapping() else {
        let hint = format_suggestion(suggest_force_name(top_key));
        anyhow::bail!("Interaction `{top_key}` must map to a YAML mapping{hint}.");
    };
    if sub_map.is_empty() {
        if !is_known_interaction_scope(top_key, species_names) {
            let hint = format_suggestion(suggest_force_name(top_key));
            anyhow::bail!("Unrecognized interaction force `{top_key}`{hint}.");
        }
        return Ok(Vec::new());
    }

    let mut entries = Vec::with_capacity(sub_map.len());
    for (fk, fv) in sub_map {
        let Some(force_name) = fk.as_str() else {
            anyhow::bail!("Interaction force key under `{top_key}` must be a string.");
        };
        entries.push((force_name, fv));
    }

    if let Some((bad_force, _)) = entries
        .iter()
        .find(|(name, _)| ForceKind::from_yaml_name(name).is_none())
    {
        let any_valid_child = entries
            .iter()
            .any(|(name, _)| ForceKind::from_yaml_name(name).is_some());
        return Err(unknown_interaction_error(
            top_key,
            bad_force,
            any_valid_child,
            species_names,
        ));
    }

    Ok(entries
        .into_iter()
        .map(|(force_name, fv)| {
            let kind = ForceKind::from_yaml_name(force_name).expect("validated force name");
            (kind, force_name, fv)
        })
        .collect())
}
