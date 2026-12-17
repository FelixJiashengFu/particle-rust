use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde_yaml_ng::{Mapping, Value};

use crate::config::{
    normalize_ident, parse_three_body_scope, split_pair_name, AnnealStage, BondRule, ForceKind,
    IndividualForceRule, PairwiseForceRule, ParticleDef, ReactionDef, SimSettings,
    SimulationConfig, SpeciesSpec, ThreeBodyForceRule, ThreeBodyScopeMatch,
};

use super::anchor_guard::reject_yaml_anchors_and_aliases;
use super::force_suggestions::resolve_layout_b_entries;
use super::param_tags::{extract_tags_and_strip, preprocess_param_tags, value_as_f32};
use super::serializer::canonicalize_param_path;
use super::MAX_YAML_BYTES;

#[derive(Default)]
struct ParsedInteractions {
    pairwise: Vec<PairwiseForceRule>,
    three_body: Vec<ThreeBodyForceRule>,
    individual: Vec<IndividualForceRule>,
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

fn mark_invalid_shifted_lj_params(val: &Value, params: &mut BTreeMap<String, f32>) {
    // An invalid explicit cutoff must fail validation, never select legacy LJ silently.
    let Some(map) = val.as_mapping().filter(|map| {
        map.keys()
            .filter_map(Value::as_str)
            .any(|k| normalize_ident(k) == "shiftedforcecutoff")
    }) else {
        return;
    };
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

fn push_force_rule(
    kind: ForceKind,
    scope: &str,
    raw_name: &str,
    val: &Value,
    species_names: &[String],
    out: &mut ParsedInteractions,
) -> Result<()> {
    let mut params = extract_params_map(val);
    if kind == ForceKind::LennardJones {
        mark_invalid_shifted_lj_params(val, &mut params);
    }
    // Handle `coulomb` alias -> Yukawa with default kappa=0.0
    if raw_name.eq_ignore_ascii_case("coulomb") {
        params.entry("kappa".to_string()).or_insert(0.0);
    }

    if kind.is_pairwise() {
        let Some((a, b)) = split_pair_name(scope, species_names) else {
            anyhow::bail!(
                "Invalid pairwise interaction scope `{scope}` for `{}` (expected `A-B` pair format).",
                kind.canonical_name()
            );
        };
        out.pairwise.push(PairwiseForceRule {
            pair: [a, b],
            kind,
            params,
        });
    } else if kind.is_three_body() {
        let triplet = match parse_three_body_scope(scope, species_names) {
            Some(ThreeBodyScopeMatch::Global) => None,
            Some(ThreeBodyScopeMatch::Triplet(triplet)) => Some(triplet),
            None => {
                anyhow::bail!(
                    "Unrecognized three-body interaction scope `{scope}` for `{}` \
                     (expected `global`, `all`, `*`, a defined species name, `A-B`, or `A-B-C`).",
                    kind.canonical_name()
                );
            }
        };
        out.three_body.push(ThreeBodyForceRule {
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
        out.individual.push(IndividualForceRule {
            target,
            kind,
            params,
        });
    }
    Ok(())
}

fn parse_interactions(
    raw_interactions: &Value,
    species_names: &[String],
) -> Result<ParsedInteractions> {
    let mut out = ParsedInteractions::default();
    let Some(top_map) = raw_interactions.as_mapping() else {
        anyhow::bail!("`interactions` must be a YAML mapping");
    };

    for (k_val, v_val) in top_map {
        let Some(top_key) = k_val.as_str() else {
            anyhow::bail!("Top-level key in `interactions` must be a string");
        };
        // Layout A: interactions -> force_name -> scope_name -> { params }
        // (Or for individual forces: interactions -> gravity -> { force: -0.05 } globally)
        if let Some(kind) = ForceKind::from_yaml_name(top_key) {
            let Some(sub_map) = v_val.as_mapping() else {
                anyhow::bail!("Interaction `{top_key}` must map to a YAML mapping.");
            };
            let looks_like_direct_params = sub_map
                .values()
                .all(|sv| matches!(sv, Value::Number(_) | Value::Sequence(_) | Value::String(_)));
            if kind.is_individual() && looks_like_direct_params && !sub_map.is_empty() {
                push_force_rule(kind, "global", top_key, v_val, species_names, &mut out)?;
            } else {
                for (sk, sv) in sub_map {
                    let Some(scope) = sk.as_str() else {
                        anyhow::bail!("Interaction scope key under `{top_key}` must be a string.");
                    };
                    push_force_rule(kind, scope, top_key, sv, species_names, &mut out)?;
                }
            }
            continue;
        }

        // Layout B: interactions -> pair_or_species -> force_name -> { params }
        for (kind, force_name, fv) in resolve_layout_b_entries(top_key, v_val, species_names)? {
            push_force_rule(kind, top_key, force_name, fv, species_names, &mut out)?;
        }
    }

    Ok(out)
}

fn parse_optional_vec<T: serde::de::DeserializeOwned>(
    val: Option<&Value>,
    section: &str,
) -> Result<Vec<T>> {
    match val {
        Some(v) => serde_yaml_ng::from_value(v.clone())
            .with_context(|| format!("Invalid `{section}` section")),
        None => Ok(Vec::new()),
    }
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

    let interactions = match root_map.get("interactions") {
        Some(v) => parse_interactions(v, &species_names)?,
        None => ParsedInteractions::default(),
    };

    let annealing: Vec<AnnealStage> = parse_optional_vec(root_map.get("annealing"), "annealing")?;
    let reactions: Vec<ReactionDef> = parse_optional_vec(root_map.get("reactions"), "reactions")?;
    let bond_val = root_map
        .get("bond_rules")
        .or_else(|| root_map.get("bondRules"));
    let bond_rules: Vec<BondRule> = parse_optional_vec(bond_val, "bond_rules")?;

    let mut cfg = SimulationConfig {
        name,
        description,
        simulation,
        particles,
        pairwise: interactions.pairwise,
        three_body: interactions.three_body,
        individual: interactions.individual,
        annealing,
        reactions,
        bond_rules,
        live_params: Vec::new(),
    };

    // Normalize live_params paths to canonical form so RuntimeOverrides match editable sliders.
    cfg.live_params = live_params
        .into_iter()
        .map(|mut spec| {
            if let Some(canon) = canonicalize_param_path(&spec.path, &cfg) {
                spec.path = canon;
            }
            spec
        })
        .collect();

    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unrecognized_single_token_three_body_scope() {
        let yaml = r#"
simulation:
  count: 8
  threeDimensions: true
particles:
  Si:
    mass: 1.0
    distribution: 1.0
interactions:
  stillinger_weber:
    Sii:
      lambda: 21.0
"#;
        let err = parse_yaml_config(yaml)
            .expect_err("unrecognized single-token stillinger_weber scope must fail");
        let msg = err.to_string();
        assert!(msg.contains("Sii"), "unexpected error: {msg}");
        assert!(msg.contains("stillinger_weber"), "unexpected error: {msg}");
    }

    #[test]
    fn canonicalizes_simulation_and_particle_live_param_aliases_on_parse() {
        let yaml = r#"
simulation:
  count: 8
  dt: !param;min=0.0005;max=0.01 0.002
  size:
    x: !param;min=10;max=100 40
    height: 40
particles:
  A:
    mass: !param;min=0.5;max=5.0 1.5
    distribution: 1.0
"#;
        let cfg = parse_yaml_config(yaml).expect("parse yaml");
        let paths: Vec<&str> = cfg.live_params.iter().map(|s| s.path.as_str()).collect();
        assert!(paths.contains(&"simulation.dT"), "paths: {paths:?}");
        assert!(paths.contains(&"simulation.size.width"), "paths: {paths:?}");
        assert!(paths.contains(&"particles.A.mass"), "paths: {paths:?}");
    }

    #[test]
    fn parses_coulomb_alias_and_layout_b_interactions() {
        let yaml = r#"
simulation:
  count: 8
particles:
  A:
    mass: 1.0
    distribution: 1.0
  B:
    mass: 1.0
    distribution: 1.0
interactions:
  A-B:
    coulomb:
      strength: 2.5
"#;
        let cfg = parse_yaml_config(yaml).expect("parse layout B coulomb");
        assert_eq!(cfg.pairwise.len(), 1);
        assert_eq!(cfg.pairwise[0].kind, ForceKind::Yukawa);
        assert_eq!(cfg.pairwise[0].params.get("kappa"), Some(&0.0));
        assert_eq!(cfg.pairwise[0].params.get("strength"), Some(&2.5));
    }

    fn base_si_o_yaml(interactions_block: &str) -> String {
        format!(
            "simulation:\n  count: 8\nparticles:\n  Si: {{ mass: 1.0, distribution: 1.0 }}\n  O: {{ mass: 1.0, distribution: 1.0 }}\n{interactions_block}\n"
        )
    }

    #[test]
    fn rejects_unknown_forces_in_layout_a_and_b_with_suggestions() {
        let cases = [
            (
                "layout_a_typo",
                "interactions:\n  lenard_jones:\n    Si-O: { sigma: 1.0, epsilon: 1.0 }",
                &["lenard_jones", "lennardJones"][..],
            ),
            (
                "layout_a_hyphenated_typo",
                "interactions:\n  lenard-jones:\n    Si-O: { sigma: 1.0, epsilon: 1.0 }",
                &["lenard-jones", "lennardJones"],
            ),
            (
                "layout_b_typo",
                "interactions:\n  Si-O:\n    buckinham: { A: 100.0, rho: 0.3, C: 10.0 }",
                &["buckinham", "Si-O", "buckingham"],
            ),
            (
                "layout_a_no_suggestion",
                "interactions:\n  foo_bar:\n    baz_qux: { a: 1.0 }",
                &["foo_bar", "baz_qux"],
            ),
        ];
        for (name, block, expected) in cases {
            let err =
                parse_yaml_config(&base_si_o_yaml(block)).expect_err(&format!("{name} must fail"));
            let msg = err.to_string();
            for needle in expected {
                assert!(
                    msg.contains(needle),
                    "{name}: expected `{needle}` in `{msg}`"
                );
            }
        }
    }

    #[test]
    fn rejects_malformed_pairwise_scopes() {
        for (block, scope) in [
            (
                "interactions:\n  lennard_jones:\n    Si: { sigma: 1.0, epsilon: 1.0 }",
                "Si",
            ),
            (
                "interactions:\n  lennard_jones:\n    Si-O-Si: { sigma: 1.0, epsilon: 1.0 }",
                "Si-O-Si",
            ),
            (
                "interactions:\n  Si:\n    lennard_jones: { sigma: 1.0, epsilon: 1.0 }",
                "Si",
            ),
        ] {
            let err = parse_yaml_config(&base_si_o_yaml(block))
                .expect_err(&format!("scope `{scope}` must fail"));
            let msg = err.to_string();
            for needle in [scope, "lennardJones", "A-B"] {
                assert!(msg.contains(needle), "expected `{needle}` in `{msg}`");
            }
        }
    }

    #[test]
    fn rejects_non_mapping_interactions_and_non_string_keys() {
        for (name, block) in [
            (
                "non_mapping_interactions",
                "interactions:\n  - lennard_jones",
            ),
            (
                "non_string_top_key",
                "interactions:\n  123: { Si-O: { sigma: 1.0 } }",
            ),
            (
                "non_mapping_layout_a",
                "interactions:\n  lennard_jones: 123",
            ),
            (
                "non_string_layout_a_scope",
                "interactions:\n  lennard_jones:\n    123: { sigma: 1.0 }",
            ),
            ("non_mapping_layout_b", "interactions:\n  Si-O: 123"),
            (
                "non_string_layout_b_force",
                "interactions:\n  Si-O:\n    123: { sigma: 1.0 }",
            ),
        ] {
            assert!(
                parse_yaml_config(&base_si_o_yaml(block)).is_err(),
                "{name} must fail"
            );
        }
    }
}
