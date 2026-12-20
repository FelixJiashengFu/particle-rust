use std::collections::BTreeMap;

use crate::gpu_types::{sw_triplet_index, PairInteractionGpu, SwTripletGpu, PAIR_STILLINGER_WEBER};

use super::reflection::normalize_ident;
use super::schema::{ForceKind, SimulationConfig, ThreeBodyForceRule};

/// Canonical Stillinger-Weber parameter identifiers shared by packing and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum SwParam {
    Epsilon,
    Sigma,
    ACut,
    BigA,
    BigB,
    P,
    Q,
    Gamma,
    Lambda,
    CosTheta0,
}

/// All 8 pair-level Stillinger-Weber parameters stored in `PairInteractionGpu`.
pub(crate) const SW_PAIR_PARAMS: [SwParam; 8] = [
    SwParam::Epsilon,
    SwParam::Sigma,
    SwParam::ACut,
    SwParam::BigA,
    SwParam::BigB,
    SwParam::P,
    SwParam::Q,
    SwParam::Gamma,
];

/// Pair-level parameters that have no independent per-triplet slot in `SwTripletGpu`.
pub(crate) const SW_STRICT_PAIR_PARAMS: [SwParam; 7] = [
    SwParam::Sigma,
    SwParam::ACut,
    SwParam::BigA,
    SwParam::BigB,
    SwParam::P,
    SwParam::Q,
    SwParam::Gamma,
];

impl SwParam {
    pub(crate) const fn canonical_name(self) -> &'static str {
        match self {
            Self::Epsilon => "epsilon",
            Self::Sigma => "sigma",
            Self::ACut => "a",
            Self::BigA => "A",
            Self::BigB => "B",
            Self::P => "p",
            Self::Q => "q",
            Self::Gamma => "gamma",
            Self::Lambda => "lambda",
            Self::CosTheta0 => "cosTheta0",
        }
    }

    pub(crate) const fn default_value(self) -> f32 {
        match self {
            Self::Epsilon => 1.0,
            Self::Sigma => 2.0,
            Self::ACut => 1.8,
            Self::BigA => 7.049_556,
            Self::BigB => 0.602_224_6,
            Self::P => 4.0,
            Self::Q => 0.0,
            Self::Gamma => 1.2,
            Self::Lambda => 21.0,
            Self::CosTheta0 => -1.0 / 3.0,
        }
    }
}

/// Looks up an explicit Stillinger-Weber parameter value without colliding `"a"` with `"A"`.
pub(crate) fn get_sw_param(params: &BTreeMap<String, f32>, param: SwParam) -> Option<f32> {
    let (exact_keys, norm_keys): (&[&str], &[&str]) = match param {
        SwParam::Epsilon => (&["epsilon"], &["epsilon"]),
        SwParam::Sigma => (&["sigma"], &["sigma"]),
        SwParam::ACut => (&["a", "a_cut", "cutoffFactor"], &["acut", "cutofffactor"]),
        SwParam::BigA => (&["A", "bigA"], &["biga"]),
        SwParam::BigB => (&["B", "bigB"], &["bigb"]),
        SwParam::P => (&["p"], &["p"]),
        SwParam::Q => (&["q"], &["q"]),
        SwParam::Gamma => (&["gamma"], &["gamma"]),
        SwParam::Lambda => (&["lambda"], &["lambda"]),
        SwParam::CosTheta0 => (&["cosTheta0", "cos_theta0"], &["costheta0"]),
    };

    exact_keys
        .iter()
        .find_map(|k| params.get(*k).copied())
        .or_else(|| {
            params
                .iter()
                .find(|(k, _)| {
                    let norm = normalize_ident(k);
                    norm_keys.contains(&norm.as_str())
                })
                .map(|(_, &v)| v)
        })
}

fn canonical_pair(a: usize, b: usize) -> (usize, usize) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn first_explicit(rules: &[&ThreeBodyForceRule], param: SwParam) -> Option<f32> {
    rules
        .iter()
        .find_map(|rule| get_sw_param(&rule.params, param))
}

type TripletKey = (usize, usize, usize);
type PairRuleMap<'a> = BTreeMap<(usize, usize), Vec<(TripletKey, &'a ThreeBodyForceRule)>>;

fn apply_resolved_sw_pair(
    table: &mut [PairInteractionGpu],
    n: usize,
    a: usize,
    b: usize,
    mut owners: Vec<(TripletKey, &ThreeBodyForceRule)>,
    mut mixed: Vec<(TripletKey, &ThreeBodyForceRule)>,
    global_rules: &[&ThreeBodyForceRule],
) {
    owners.sort_by_key(|(key, _)| *key);
    mixed.sort_by_key(|(key, _)| *key);
    let owner_rules: Vec<&ThreeBodyForceRule> = owners.into_iter().map(|(_, r)| r).collect();
    let mixed_rules: Vec<&ThreeBodyForceRule> = mixed.into_iter().map(|(_, r)| r).collect();
    let has_owner = !owner_rules.is_empty();

    let resolve_strict_pair = |param: SwParam| {
        first_explicit(&owner_rules, param)
            .or_else(|| first_explicit(&mixed_rules, param))
            .or_else(|| first_explicit(global_rules, param))
            .unwrap_or_else(|| param.default_value())
    };
    let resolve_owner_or_fallback = |param: SwParam| {
        if has_owner {
            first_explicit(&owner_rules, param)
                .or_else(|| first_explicit(global_rules, param))
                .unwrap_or_else(|| param.default_value())
        } else {
            first_explicit(&mixed_rules, param)
                .or_else(|| first_explicit(global_rules, param))
                .unwrap_or_else(|| param.default_value())
        }
    };

    let sw_two = [
        resolve_owner_or_fallback(SwParam::Epsilon),
        resolve_strict_pair(SwParam::Sigma),
        resolve_strict_pair(SwParam::ACut),
        resolve_strict_pair(SwParam::BigA),
    ];
    let sw_three = [
        resolve_strict_pair(SwParam::BigB),
        resolve_strict_pair(SwParam::P),
        resolve_strict_pair(SwParam::Q),
        resolve_owner_or_fallback(SwParam::Lambda),
    ];
    let sw_gamma = resolve_strict_pair(SwParam::Gamma);
    let sw_cos_theta0 = resolve_owner_or_fallback(SwParam::CosTheta0);

    let indices: &[usize] = if a == b {
        &[a * n + b]
    } else {
        &[a * n + b, b * n + a]
    };
    for &idx in indices {
        let entry = &mut table[idx];
        entry.meta[0] |= PAIR_STILLINGER_WEBER;
        entry.sw_two = sw_two;
        entry.sw_three = sw_three;
        entry.sw_angle[0] = sw_gamma;
        entry.sw_angle[1] = sw_cos_theta0;
    }
}

/// Packs Stillinger-Weber pair-level entries into `table` using deterministic precedence:
/// pair-defining triplets (`I-J-J` / `J-I-I` / `I-I-I`) > mixed triplets (`I-J-K`, `J != K`) >
/// global rules > silicon defaults. Output is bit-identical regardless of `three_body` order.
pub(super) fn pack_stillinger_weber_rules(
    cfg: &SimulationConfig,
    table: &mut [PairInteractionGpu],
    n: usize,
) {
    let mut global_rules: Vec<&ThreeBodyForceRule> = Vec::new();
    let mut pair_defining: PairRuleMap<'_> = BTreeMap::new();
    let mut mixed_by_pair: PairRuleMap<'_> = BTreeMap::new();

    for rule in &cfg.three_body {
        if rule.kind != ForceKind::StillingerWeber {
            continue;
        }
        match &rule.triplet {
            None => global_rules.push(rule),
            Some([t0, t1, t2]) => {
                let (Some(i0), Some(i1), Some(i2)) = (
                    cfg.species_index(t0),
                    cfg.species_index(t1),
                    cfg.species_index(t2),
                ) else {
                    continue;
                };
                if i1 == i2 {
                    let pair = canonical_pair(i0, i1);
                    pair_defining
                        .entry(pair)
                        .or_default()
                        .push(((i0, i1, i2), rule));
                } else {
                    let key = (i0, i1.min(i2), i1.max(i2));
                    for arm in [i1, i2] {
                        let pair = canonical_pair(i0, arm);
                        mixed_by_pair.entry(pair).or_default().push((key, rule));
                    }
                }
            }
        }
    }

    if global_rules.is_empty() && pair_defining.is_empty() && mixed_by_pair.is_empty() {
        return;
    }

    for a in 0..n {
        for b in a..n {
            let pair = (a, b);
            let owners = pair_defining.remove(&pair).unwrap_or_default();
            let mixed = mixed_by_pair.remove(&pair).unwrap_or_default();
            if owners.is_empty() && mixed.is_empty() && global_rules.is_empty() {
                continue;
            }
            apply_resolved_sw_pair(table, n, a, b, owners, mixed, &global_rules);
        }
    }
}

/// Packs Stillinger-Weber 3-body angular entries into `table` with global rules applied first
/// and specific triplet rules applied independently on top.
pub(super) fn pack_stillinger_weber_triplets(
    cfg: &SimulationConfig,
    table: &mut [SwTripletGpu],
    n: usize,
) {
    let mut global_rules: Vec<&ThreeBodyForceRule> = Vec::new();
    let mut specific_rules: Vec<((usize, usize, usize), &ThreeBodyForceRule)> = Vec::new();

    for rule in &cfg.three_body {
        if rule.kind != ForceKind::StillingerWeber {
            continue;
        }
        match &rule.triplet {
            None => global_rules.push(rule),
            Some([t0, t1, t2]) => {
                if let (Some(i0), Some(i1), Some(i2)) = (
                    cfg.species_index(t0),
                    cfg.species_index(t1),
                    cfg.species_index(t2),
                ) {
                    specific_rules.push(((i0, i1.min(i2), i1.max(i2)), rule));
                }
            }
        }
    }

    let global_eps = first_explicit(&global_rules, SwParam::Epsilon);
    let global_lam = first_explicit(&global_rules, SwParam::Lambda);
    let global_cos = first_explicit(&global_rules, SwParam::CosTheta0);

    if !global_rules.is_empty() {
        let entry = SwTripletGpu {
            params: [
                global_eps.unwrap_or_else(|| SwParam::Epsilon.default_value()),
                global_lam.unwrap_or_else(|| SwParam::Lambda.default_value()),
                global_cos.unwrap_or_else(|| SwParam::CosTheta0.default_value()),
                1.0,
            ],
        };
        table.fill(entry);
    }

    specific_rules.sort_by_key(|(key, _)| *key);
    for ((i0, i1, i2), rule) in specific_rules {
        let epsilon = get_sw_param(&rule.params, SwParam::Epsilon)
            .or(global_eps)
            .unwrap_or_else(|| SwParam::Epsilon.default_value());
        let lambda = get_sw_param(&rule.params, SwParam::Lambda)
            .or(global_lam)
            .unwrap_or_else(|| SwParam::Lambda.default_value());
        let cos_theta0 = get_sw_param(&rule.params, SwParam::CosTheta0)
            .or(global_cos)
            .unwrap_or_else(|| SwParam::CosTheta0.default_value());
        table[sw_triplet_index(i0, i1, i2, n)] = SwTripletGpu {
            params: [epsilon, lambda, cos_theta0, 1.0],
        };
    }
}
