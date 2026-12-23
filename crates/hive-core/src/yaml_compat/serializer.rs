use anyhow::Result;
use serde_yaml_ng::value::{Tag, TaggedValue};
use serde_yaml_ng::{Mapping, Value};

use crate::config::{normalize_ident, CanonicalParamPath, SimulationConfig, ThreeBodyScopeMatch};

use super::param_tags::{decode_param_tags_in_yaml, format_param_tag_encoded};

/// Canonicalizes a parameter path (simulation, box size, particle, or interaction)
/// against `cfg` using the shared `CanonicalParamPath` parser.
pub fn canonicalize_param_path(raw_path: &str, cfg: &SimulationConfig) -> Option<String> {
    let names = cfg.species_names();
    CanonicalParamPath::parse(raw_path, &names).map(|p| p.to_canonical_string())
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
    let names = config.species_names();
    match CanonicalParamPath::parse(path, &names)? {
        CanonicalParamPath::Simulation(field) => {
            let sim_map = root
                .get_mut(Value::String("simulation".into()))?
                .as_mapping_mut()?;
            if field.is_size_axis() {
                let size_map = find_mapping_value_mut(sim_map, "size")?.as_mapping_mut()?;
                find_mapping_value_mut(size_map, field.yaml_leaf_key())
            } else {
                find_mapping_value_mut(sim_map, field.yaml_leaf_key())
            }
        }
        CanonicalParamPath::Particle { species, field } => {
            let pmap = root
                .get_mut(Value::String("particles".into()))?
                .as_mapping_mut()?;
            let sp_map = pmap
                .get_mut(Value::String(species.into()))?
                .as_mapping_mut()?;
            find_mapping_value_mut(sp_map, field.canonical_name())
        }
        CanonicalParamPath::Pairwise {
            kind,
            pair: [a, b],
            param,
        } => {
            let kind_map = root
                .get_mut(Value::String("interactions".into()))?
                .as_mapping_mut()?
                .get_mut(Value::String(kind.canonical_name().into()))?
                .as_mapping_mut()?;
            let ab = format!("{a}-{b}");
            let ba = format!("{b}-{a}");
            let scope_val = if kind_map.contains_key(Value::String(ab.clone())) {
                kind_map.get_mut(Value::String(ab))
            } else {
                kind_map.get_mut(Value::String(ba))
            }?;
            find_mapping_value_mut(scope_val.as_mapping_mut()?, param)
        }
        CanonicalParamPath::ThreeBody { kind, scope, param } => {
            let kind_map = root
                .get_mut(Value::String("interactions".into()))?
                .as_mapping_mut()?
                .get_mut(Value::String(kind.canonical_name().into()))?
                .as_mapping_mut()?;
            let scope_key = match scope {
                ThreeBodyScopeMatch::Global => "global".to_string(),
                ThreeBodyScopeMatch::Triplet([a, b, c]) => format!("{a}-{b}-{c}"),
            };
            let scope_val = kind_map.get_mut(Value::String(scope_key))?;
            find_mapping_value_mut(scope_val.as_mapping_mut()?, param)
        }
        CanonicalParamPath::Individual {
            kind,
            target,
            param,
        } => {
            let kind_map = root
                .get_mut(Value::String("interactions".into()))?
                .as_mapping_mut()?
                .get_mut(Value::String(kind.canonical_name().into()))?
                .as_mapping_mut()?;
            let scope_key = target.unwrap_or("global");
            let scope_val = kind_map.get_mut(Value::String(scope_key.into()))?;
            find_mapping_value_mut(scope_val.as_mapping_mut()?, param)
        }
    }
}

fn build_interactions_mapping(config: &SimulationConfig) -> Result<Mapping> {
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
    Ok(imap)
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
    let mut simulation = serde_yaml_ng::to_value(&config.simulation)?;
    if let Some(map) = simulation.as_mapping_mut() {
        // Defaults are omitted at fixed volume, but a live-parameter tag needs its key.
        let s = &config.simulation;
        let tagged = |path: &str| config.live_params.iter().any(|spec| spec.path == path);
        for (key, path, value) in [
            (
                "target_pressure",
                "simulation.targetPressure",
                serde_yaml_ng::to_value(s.target_pressure)?,
            ),
            (
                "barostat_tau",
                "simulation.barostatTau",
                serde_yaml_ng::to_value(s.barostat_tau)?,
            ),
            (
                "compressibility",
                "simulation.compressibility",
                serde_yaml_ng::to_value(s.compressibility)?,
            ),
            (
                "barostat_every",
                "simulation.barostatEvery",
                serde_yaml_ng::to_value(s.barostat_every)?,
            ),
        ] {
            if !s.barostat.is_none() || tagged(path) {
                map.insert(Value::String(key.into()), value);
            }
        }
    }
    root.insert(Value::String("simulation".into()), simulation);

    let mut pmap = Mapping::new();
    for sp in &config.particles {
        pmap.insert(
            Value::String(sp.name.clone()),
            serde_yaml_ng::to_value(&sp.def)?,
        );
    }
    root.insert(Value::String("particles".into()), Value::Mapping(pmap));
    root.insert(
        Value::String("interactions".into()),
        Value::Mapping(build_interactions_mapping(config)?),
    );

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::yaml_compat::parse_yaml_config;

    #[test]
    fn canonicalizes_simulation_size_and_particle_aliases() {
        let yaml = r#"
simulation:
  count: 8
  dT: 0.002
particles:
  Si:
    mass: 1.0
    distribution: 1.0
"#;
        let cfg = parse_yaml_config(yaml).expect("parse");

        assert_eq!(
            canonicalize_param_path("simulation.dT", &cfg),
            canonicalize_param_path("simulation.dt", &cfg)
        );
        assert_eq!(
            canonicalize_param_path("simulation.size.x", &cfg),
            canonicalize_param_path("simulation.size.width", &cfg)
        );
        assert_eq!(
            canonicalize_param_path("simulation.size.y", &cfg),
            canonicalize_param_path("simulation.size.height", &cfg)
        );
        assert_eq!(
            canonicalize_param_path("simulation.size.z", &cfg),
            canonicalize_param_path("simulation.size.depth", &cfg)
        );
        assert_eq!(
            canonicalize_param_path("particles.Si.Mass", &cfg).as_deref(),
            Some("particles.Si.mass")
        );
        assert_eq!(
            canonicalize_param_path("particles.Unknown.mass", &cfg),
            None
        );
    }

    #[test]
    fn serialize_reattaches_param_tags_via_shared_path_parser() {
        let yaml = r#"
simulation:
  count: 8
  dt: !param;min=0.0005;max=0.01 0.002
  size:
    x: !param;min=10;max=100 40
    height: 40
particles:
  Si:
    mass: !param;min=0.5;max=5.0 1.5
    distribution: 1.0
interactions:
  stillinger_weber:
    Si:
      lambda: !param;min=1;max=50 21.0
"#;
        let cfg = parse_yaml_config(yaml).expect("parse");
        let serialized = serialize_yaml_config(&cfg).expect("serialize");
        let rt = parse_yaml_config(&serialized).expect("re-parse");

        assert_eq!(rt.live_params.len(), 4);
        for spec in &cfg.live_params {
            assert!(
                rt.live_params.iter().any(|s| s.path == spec.path),
                "missing round-tripped param `{}` in {:?}",
                spec.path,
                rt.live_params
            );
        }
    }
}
