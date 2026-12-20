use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::config::sw_pack::{get_sw_param, SwParam, SW_PAIR_PARAMS, SW_STRICT_PAIR_PARAMS};
use crate::config::{ForceKind, SimulationConfig, ThreeBodyForceRule};

use super::validation::{ValidationLevel, ValidationMessage};

const PARAM_CONFLICT_TOL: f32 = 1e-6;

fn canonical_pair_names(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn rule_scope_label(rule: &ThreeBodyForceRule) -> String {
    match &rule.triplet {
        Some([a, b, c]) => format!("{a}-{b}-{c}"),
        None => "global".to_string(),
    }
}

fn values_conflict(a: f32, b: f32) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() > PARAM_CONFLICT_TOL
}

type CanonicalPair = (String, String);
type RecordedPairParams = BTreeMap<(CanonicalPair, SwParam), (String, f32)>;
type SpecificSwRule<'a> = (&'a [String; 3], String, &'a ThreeBodyForceRule);

fn record_and_check_pair_param(
    recorded: &mut RecordedPairParams,
    pair: &CanonicalPair,
    param: SwParam,
    rule_label: &str,
    val: f32,
    msgs: &mut Vec<ValidationMessage>,
) {
    if !val.is_finite() {
        return;
    }
    let key = (pair.clone(), param);
    if let Some((prev_rule, prev_val)) = recorded.get(&key) {
        if values_conflict(*prev_val, val) {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Error,
                message: format!(
                    "Conflicting Stillinger-Weber pair parameter `{}` for pair ({}, {}): \
                     rule `{prev_rule}` specifies {prev_val}, but rule `{rule_label}` specifies {val}.",
                    param.canonical_name(),
                    pair.0,
                    pair.1
                ),
            });
        }
    } else {
        recorded.insert(key, (rule_label.to_string(), val));
    }
}

fn check_global_sw_conflicts(
    global_rules: &[&ThreeBodyForceRule],
    msgs: &mut Vec<ValidationMessage>,
) -> BTreeMap<SwParam, f32> {
    let mut global_recorded: BTreeMap<SwParam, f32> = BTreeMap::new();
    for rule in global_rules {
        for param in SW_PAIR_PARAMS {
            let Some(val) = get_sw_param(&rule.params, param) else {
                continue;
            };
            if !val.is_finite() {
                continue;
            }
            if let Some(&prev_val) = global_recorded.get(&param) {
                if values_conflict(prev_val, val) {
                    msgs.push(ValidationMessage {
                        level: ValidationLevel::Error,
                        message: format!(
                            "Conflicting Stillinger-Weber pair parameter `{}` across global rules: \
                             one rule specifies {prev_val}, another specifies {val}.",
                            param.canonical_name()
                        ),
                    });
                }
            } else {
                global_recorded.insert(param, val);
            }
        }
    }
    global_recorded
}

fn check_specific_sw_conflicts(
    specific_rules: &[SpecificSwRule<'_>],
    pair_defining_pairs: &BTreeSet<CanonicalPair>,
    msgs: &mut Vec<ValidationMessage>,
) -> BTreeMap<CanonicalPair, BTreeSet<SwParam>> {
    let mut strict_recorded: RecordedPairParams = BTreeMap::new();
    let mut epsilon_recorded: RecordedPairParams = BTreeMap::new();
    let mut mixed_explicit_params: BTreeMap<CanonicalPair, BTreeSet<SwParam>> = BTreeMap::new();

    for &(triplet, ref label, rule) in specific_rules {
        let is_pair_defining = triplet[1] == triplet[2];
        let arm_pairs = if is_pair_defining {
            vec![canonical_pair_names(&triplet[0], &triplet[1])]
        } else {
            vec![
                canonical_pair_names(&triplet[0], &triplet[1]),
                canonical_pair_names(&triplet[0], &triplet[2]),
            ]
        };

        for pair in &arm_pairs {
            for param in SW_STRICT_PAIR_PARAMS {
                if let Some(val) = get_sw_param(&rule.params, param) {
                    record_and_check_pair_param(
                        &mut strict_recorded,
                        pair,
                        param,
                        label,
                        val,
                        msgs,
                    );
                    if !is_pair_defining {
                        mixed_explicit_params
                            .entry(pair.clone())
                            .or_default()
                            .insert(param);
                    }
                }
            }

            if let Some(eps) = get_sw_param(&rule.params, SwParam::Epsilon) {
                if is_pair_defining || !pair_defining_pairs.contains(pair) {
                    record_and_check_pair_param(
                        &mut epsilon_recorded,
                        pair,
                        SwParam::Epsilon,
                        label,
                        eps,
                        msgs,
                    );
                }
                if !is_pair_defining {
                    mixed_explicit_params
                        .entry(pair.clone())
                        .or_default()
                        .insert(SwParam::Epsilon);
                }
            }
        }
    }

    mixed_explicit_params
}

fn warn_implicit_pair_defaults(
    specific_rules: &[SpecificSwRule<'_>],
    pair_defining_pairs: &BTreeSet<CanonicalPair>,
    mixed_explicit_params: &BTreeMap<CanonicalPair, BTreeSet<SwParam>>,
    global_recorded: &BTreeMap<SwParam, f32>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for &(triplet, ref label, _) in specific_rules {
        if triplet[1] == triplet[2] {
            continue;
        }
        for arm in [&triplet[1], &triplet[2]] {
            let pair = canonical_pair_names(&triplet[0], arm);
            if pair_defining_pairs.contains(&pair) {
                continue;
            }
            let explicit_for_pair = mixed_explicit_params.get(&pair);
            let missing: Vec<&'static str> = SW_PAIR_PARAMS
                .iter()
                .filter(|param| {
                    let in_mixed = explicit_for_pair.is_some_and(|set| set.contains(param));
                    let in_global = global_recorded.contains_key(param);
                    !in_mixed && !in_global
                })
                .map(|param| param.canonical_name())
                .collect();
            if !missing.is_empty() {
                let owner_hint = if pair.0 == pair.1 {
                    format!("{0}-{0}-{0}", pair.0)
                } else {
                    format!("{0}-{1}-{1} or {1}-{0}-{0}", pair.0, pair.1)
                };
                msgs.push(ValidationMessage {
                    level: ValidationLevel::Warning,
                    message: format!(
                        "Stillinger-Weber mixed triplet `{label}` activates pair ({}, {}) without \
                         a pair-defining rule ({owner_hint}); omitted pair parameters ({}) will \
                         use silicon defaults.",
                        pair.0,
                        pair.1,
                        missing.join(", ")
                    ),
                });
            }
        }
    }
}

/// Validates cross-rule Stillinger-Weber pair parameter consistency and warns when a mixed
/// triplet activates an arm pair without a pair-defining rule and relies on silicon defaults.
pub(super) fn validate_stillinger_weber_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    let mut global_rules: Vec<&ThreeBodyForceRule> = Vec::new();
    let mut pair_defining_pairs: BTreeSet<CanonicalPair> = BTreeSet::new();
    let mut specific_rules: Vec<SpecificSwRule<'_>> = Vec::new();

    for rule in &cfg.three_body {
        if rule.kind != ForceKind::StillingerWeber {
            continue;
        }
        match &rule.triplet {
            None => global_rules.push(rule),
            Some(triplet) => {
                if !triplet.iter().all(|sp| names.contains(sp.as_str())) {
                    continue;
                }
                if triplet[1] == triplet[2] {
                    pair_defining_pairs.insert(canonical_pair_names(&triplet[0], &triplet[1]));
                }
                specific_rules.push((triplet, rule_scope_label(rule), rule));
            }
        }
    }

    let global_recorded = check_global_sw_conflicts(&global_rules, msgs);
    let mixed_explicit_params =
        check_specific_sw_conflicts(&specific_rules, &pair_defining_pairs, msgs);
    warn_implicit_pair_defaults(
        &specific_rules,
        &pair_defining_pairs,
        &mixed_explicit_params,
        &global_recorded,
        msgs,
    );
}
