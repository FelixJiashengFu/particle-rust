use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::bonds::split_pair_name;
use super::schema::{ForceKind, IntegratorMode, SimulationConfig, ThermostatMode};
use super::spatial::BoundaryMode;
use super::MAX_PASSES_PER_FRAME;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveParamSpec {
    pub path: String,
    pub label: String,
    pub min: f32,
    pub max: f32,
    pub default: f32,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SimSettingsOverrides {
    pub dt: Option<f32>,
    pub max_velocity: Option<f32>,
    pub max_force: Option<f32>,
    pub target_velocity: Option<f32>,
    pub target_velocity_strength: Option<f32>,
    pub passes_per_frame: Option<u32>,
    pub boundary: Option<BoundaryMode>,
    pub integrator: Option<IntegratorMode>,
    pub thermostat: Option<ThermostatMode>,
    pub langevin_gamma: Option<f32>,
    pub wall_sigma: Option<f32>,
    pub wall_epsilon: Option<f32>,
    pub cutoff_r: Option<f32>,
    pub cutoff_d: Option<f32>,
}

impl SimSettingsOverrides {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn override_count(&self) -> usize {
        usize::from(self.dt.is_some())
            + usize::from(self.max_velocity.is_some())
            + usize::from(self.max_force.is_some())
            + usize::from(self.target_velocity.is_some())
            + usize::from(self.target_velocity_strength.is_some())
            + usize::from(self.passes_per_frame.is_some())
            + usize::from(self.boundary.is_some())
            + usize::from(self.integrator.is_some())
            + usize::from(self.thermostat.is_some())
            + usize::from(self.langevin_gamma.is_some())
            + usize::from(self.wall_sigma.is_some())
            + usize::from(self.wall_epsilon.is_some())
            + usize::from(self.cutoff_r.is_some())
            + usize::from(self.cutoff_d.is_some())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeOverrides {
    pub sim: SimSettingsOverrides,
    pub params: BTreeMap<String, f32>,
}

impl RuntimeOverrides {
    pub fn is_empty(&self) -> bool {
        self.sim.is_empty() && self.params.is_empty()
    }

    pub fn clear(&mut self) {
        self.sim = SimSettingsOverrides::default();
        self.params.clear();
    }

    fn sim_field_param_value(&self, target: SimField) -> Option<f32> {
        // Iterate in reverse to match `apply_overrides`, where later entries in `BTreeMap` win.
        self.params.iter().rev().find_map(|(path, &val)| {
            let mut parts = path.split('.');
            match (parts.next(), parts.next(), parts.next()) {
                (Some("simulation"), Some(field), None)
                    if parse_sim_field(field) == Some(target) =>
                {
                    Some(val)
                }
                _ => None,
            }
        })
    }
}

fn parse_sim_field(name: &str) -> Option<SimField> {
    match normalize_ident(name).as_str() {
        "count" => Some(SimField::Count),
        "inittemperature" => Some(SimField::InitTemperature),
        "dt" => Some(SimField::Dt),
        "maxvelocity" => Some(SimField::MaxVelocity),
        "maxforce" => Some(SimField::MaxForce),
        "targetvelocity" => Some(SimField::TargetVelocity),
        "targetvelocitystrength" => Some(SimField::TargetVelocityStrength),
        "langevingamma" => Some(SimField::LangevinGamma),
        "wallsigma" => Some(SimField::WallSigma),
        "wallepsilon" => Some(SimField::WallEpsilon),
        "cutoffr" => Some(SimField::CutoffR),
        "cutoffd" => Some(SimField::CutoffD),
        "mingridsize" => Some(SimField::MinGridSize),
        "passesperframe" => Some(SimField::PassesPerFrame),
        "conversionrate" => Some(SimField::ConversionRate),
        _ => None,
    }
}

fn parse_size_axis(name: &str) -> Option<SimField> {
    match normalize_ident(name).as_str() {
        "x" | "width" => Some(SimField::SizeX),
        "y" | "height" => Some(SimField::SizeY),
        "z" | "depth" => Some(SimField::SizeZ),
        _ => None,
    }
}

fn parse_particle_field(name: &str) -> Option<ParticleField> {
    match normalize_ident(name).as_str() {
        "radius" => Some(ParticleField::Radius),
        "mass" => Some(ParticleField::Mass),
        "charge" => Some(ParticleField::Charge),
        "distribution" => Some(ParticleField::Distribution),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimField {
    Count,
    InitTemperature,
    SizeX,
    SizeY,
    SizeZ,
    Dt,
    MaxVelocity,
    MaxForce,
    TargetVelocity,
    TargetVelocityStrength,
    LangevinGamma,
    WallSigma,
    WallEpsilon,
    CutoffR,
    CutoffD,
    MinGridSize,
    PassesPerFrame,
    ConversionRate,
}

impl SimField {
    pub(crate) fn canonical_path(self) -> &'static str {
        match self {
            Self::Count => "simulation.count",
            Self::InitTemperature => "simulation.initTemperature",
            Self::SizeX => "simulation.size.width",
            Self::SizeY => "simulation.size.height",
            Self::SizeZ => "simulation.size.depth",
            Self::Dt => "simulation.dT",
            Self::MaxVelocity => "simulation.maxVelocity",
            Self::MaxForce => "simulation.maxForce",
            Self::TargetVelocity => "simulation.targetVelocity",
            Self::TargetVelocityStrength => "simulation.targetVelocityStrength",
            Self::LangevinGamma => "simulation.langevinGamma",
            Self::WallSigma => "simulation.wallSigma",
            Self::WallEpsilon => "simulation.wallEpsilon",
            Self::CutoffR => "simulation.cutoffR",
            Self::CutoffD => "simulation.cutoffD",
            Self::MinGridSize => "simulation.minGridSize",
            Self::PassesPerFrame => "simulation.passesPerFrame",
            Self::ConversionRate => "simulation.conversionRate",
        }
    }

    pub(crate) fn yaml_leaf_key(self) -> &'static str {
        match self {
            Self::Count => "count",
            Self::InitTemperature => "initTemperature",
            Self::SizeX => "width",
            Self::SizeY => "height",
            Self::SizeZ => "depth",
            Self::Dt => "dT",
            Self::MaxVelocity => "maxVelocity",
            Self::MaxForce => "maxForce",
            Self::TargetVelocity => "targetVelocity",
            Self::TargetVelocityStrength => "targetVelocityStrength",
            Self::LangevinGamma => "langevinGamma",
            Self::WallSigma => "wallSigma",
            Self::WallEpsilon => "wallEpsilon",
            Self::CutoffR => "cutoffR",
            Self::CutoffD => "cutoffD",
            Self::MinGridSize => "minGridSize",
            Self::PassesPerFrame => "passesPerFrame",
            Self::ConversionRate => "conversionRate",
        }
    }

    pub(crate) fn is_size_axis(self) -> bool {
        matches!(self, Self::SizeX | Self::SizeY | Self::SizeZ)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParticleField {
    Radius,
    Mass,
    Charge,
    Distribution,
}

impl ParticleField {
    pub(crate) fn canonical_name(self) -> &'static str {
        match self {
            Self::Radius => "radius",
            Self::Mass => "mass",
            Self::Charge => "charge",
            Self::Distribution => "distribution",
        }
    }
}

/// Unified parsed parameter path shared by reflection, YAML canonicalization, and serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CanonicalParamPath<'a> {
    Simulation(SimField),
    Particle {
        species: &'a str,
        field: ParticleField,
    },
    Pairwise {
        kind: ForceKind,
        pair: [String; 2],
        param: &'a str,
    },
    ThreeBody {
        kind: ForceKind,
        scope: ThreeBodyScopeMatch,
        param: &'a str,
    },
    Individual {
        kind: ForceKind,
        target: Option<&'a str>,
        param: &'a str,
    },
}

impl<'a> CanonicalParamPath<'a> {
    pub(crate) fn parse(path: &'a str, species_names: &[String]) -> Option<Self> {
        let parts: Vec<&str> = path.split('.').collect();
        match parts.as_slice() {
            ["simulation", field] => parse_sim_field(field).map(Self::Simulation),
            ["simulation", size, axis] if normalize_ident(size) == "size" => {
                parse_size_axis(axis).map(Self::Simulation)
            }
            ["particles", species, field] => {
                if !species_names.iter().any(|s| s == species) {
                    return None;
                }
                parse_particle_field(field).map(|field| Self::Particle { species, field })
            }
            ["interactions", force, param] => {
                let kind = ForceKind::from_yaml_name(force)?;
                kind.is_individual().then_some(Self::Individual {
                    kind,
                    target: None,
                    param,
                })
            }
            ["interactions", first, second, param] => {
                let (kind, scope_str) = if let Some(k) = ForceKind::from_yaml_name(first) {
                    (k, *second)
                } else {
                    (ForceKind::from_yaml_name(second)?, *first)
                };
                if kind.is_pairwise() {
                    let (a, b) = split_pair_name(scope_str, species_names)?;
                    Some(Self::Pairwise {
                        kind,
                        pair: [a, b],
                        param,
                    })
                } else if kind.is_three_body() {
                    let scope = parse_three_body_scope(scope_str, species_names)?;
                    Some(Self::ThreeBody { kind, scope, param })
                } else if kind.is_individual() {
                    let target = if matches!(scope_str, "global" | "all" | "*") {
                        None
                    } else {
                        Some(scope_str)
                    };
                    Some(Self::Individual {
                        kind,
                        target,
                        param,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(crate) fn to_canonical_string(&self) -> String {
        match self {
            Self::Simulation(field) => field.canonical_path().to_string(),
            Self::Particle { species, field } => {
                format!("particles.{species}.{}", field.canonical_name())
            }
            Self::Pairwise { kind, pair, param } => {
                SimulationConfig::canonical_pair_param_path(pair, *kind, param)
            }
            Self::ThreeBody { kind, scope, param } => {
                let scope_str = match scope {
                    ThreeBodyScopeMatch::Global => "global".to_string(),
                    ThreeBodyScopeMatch::Triplet([a, b, c]) => format!("{a}-{b}-{c}"),
                };
                format!("interactions.{}.{scope_str}.{param}", kind.canonical_name())
            }
            Self::Individual {
                kind,
                target,
                param,
            } => SimulationConfig::canonical_indiv_param_path(*target, *kind, param),
        }
    }
}

enum ParamTarget<'a> {
    Simulation(SimField),
    Particle { index: usize, field: ParticleField },
    Pairwise { index: usize, param: &'a str },
    ThreeBody { index: usize, param: &'a str },
    Individual { index: usize, param: &'a str },
}

impl SimulationConfig {
    /// Whether replacing this configuration invalidates cached forces at fixed positions.
    pub fn force_parameters_differ(&self, other: &Self) -> bool {
        let prev = &self.simulation;
        let next = &other.simulation;
        prev.size != next.size
            || prev.boundary != next.boundary
            || prev.three_dimensions != next.three_dimensions
            || prev.min_grid_size != next.min_grid_size
            || prev.max_force != next.max_force
            || prev.wall_sigma != next.wall_sigma
            || prev.wall_epsilon != next.wall_epsilon
            || prev.cutoff_r != next.cutoff_r
            || prev.cutoff_d != next.cutoff_d
            || self.particles != other.particles
            || self.pairwise != other.pairwise
            || self.three_body != other.three_body
            || self.individual != other.individual
    }

    pub fn apply_overrides(&self, overrides: &RuntimeOverrides) -> Self {
        let mut cfg = self.clone();
        let s = &mut cfg.simulation;
        let o = &overrides.sim;
        if let Some(v) = o.dt {
            s.dt = v;
        }
        if let Some(v) = o.max_velocity {
            s.max_velocity = v;
        }
        if let Some(v) = o.max_force {
            s.max_force = v;
        }
        if let Some(v) = o.target_velocity {
            s.target_velocity = v;
        }
        if let Some(v) = o.target_velocity_strength {
            s.target_velocity_strength = v;
        }
        if let Some(v) = o.passes_per_frame {
            s.passes_per_frame = v;
        }
        s.passes_per_frame = s.passes_per_frame.clamp(1, MAX_PASSES_PER_FRAME);
        if let Some(v) = o.boundary {
            s.boundary = v;
        }
        if let Some(v) = o.integrator {
            s.integrator = v;
        }
        if let Some(v) = o.thermostat {
            s.thermostat = v;
        }
        if let Some(v) = o.langevin_gamma {
            s.langevin_gamma = v;
        }
        if let Some(v) = o.wall_sigma {
            s.wall_sigma = v;
        }
        if let Some(v) = o.wall_epsilon {
            s.wall_epsilon = v;
        }
        if let Some(v) = o.cutoff_r {
            s.cutoff_r = v;
        }
        if let Some(v) = o.cutoff_d {
            s.cutoff_d = v;
        }
        for (path, val) in &overrides.params {
            cfg.set_param_by_path(path, *val);
        }
        cfg
    }

    /// Resolves effective `(target_velocity, target_velocity_strength)` at `step`,
    /// combining any active annealing stage with `RuntimeOverrides`.
    ///
    /// Overrides on `target_velocity` and `target_velocity_strength` are resolved
    /// independently across `overrides.params` (matching normalized `simulation.*` keys)
    /// and `overrides.sim`.
    pub fn resolve_thermostat_targets(
        &self,
        step: u64,
        overrides: &RuntimeOverrides,
    ) -> (f32, f32) {
        let override_v2 = overrides
            .sim_field_param_value(SimField::TargetVelocity)
            .or(overrides.sim.target_velocity);
        let override_strength = overrides
            .sim_field_param_value(SimField::TargetVelocityStrength)
            .or(overrides.sim.target_velocity_strength);

        let anneal = self.anneal_target_at_step(step);
        let target_v2 = override_v2
            .or_else(|| anneal.map(|(v2, _, _, _)| v2))
            .unwrap_or(self.simulation.target_velocity);
        let strength = override_strength
            .or_else(|| anneal.map(|(_, s, _, _)| s))
            .unwrap_or(self.simulation.target_velocity_strength);
        (target_v2, strength)
    }

    pub fn canonical_pair_param_path(pair: &[String; 2], kind: ForceKind, param: &str) -> String {
        format!(
            "interactions.{}.{}-{}.{}",
            kind.canonical_name(),
            pair[0],
            pair[1],
            param
        )
    }

    pub fn canonical_indiv_param_path(
        target: Option<&str>,
        kind: ForceKind,
        param: &str,
    ) -> String {
        format!(
            "interactions.{}.{}.{}",
            kind.canonical_name(),
            target.unwrap_or("global"),
            param
        )
    }

    pub fn canonical_sw_param_path(triplet: Option<&[String; 3]>, param: &str) -> String {
        let tgt = match triplet {
            Some([a, b, c]) => format!("{a}-{b}-{c}"),
            None => "global".to_string(),
        };
        format!(
            "interactions.{}.{}.{}",
            ForceKind::StillingerWeber.canonical_name(),
            tgt,
            param
        )
    }

    fn resolve_param_path<'a>(&self, path: &'a str) -> Option<ParamTarget<'a>> {
        let names = self.species_names();
        match CanonicalParamPath::parse(path, &names)? {
            CanonicalParamPath::Simulation(field) => Some(ParamTarget::Simulation(field)),
            CanonicalParamPath::Particle { species, field } => {
                let index = self.particles.iter().position(|s| s.name == species)?;
                Some(ParamTarget::Particle { index, field })
            }
            CanonicalParamPath::Pairwise {
                kind,
                pair: [a, b],
                param,
            } => {
                let index = self.pairwise.iter().position(|rule| {
                    rule.kind == kind
                        && ((rule.pair[0] == a && rule.pair[1] == b)
                            || (rule.pair[0] == b && rule.pair[1] == a))
                })?;
                Some(ParamTarget::Pairwise { index, param })
            }
            CanonicalParamPath::ThreeBody { kind, scope, param } => {
                let index = self.three_body.iter().position(|rule| {
                    let matches_scope = match (&scope, &rule.triplet) {
                        (ThreeBodyScopeMatch::Global, None) => true,
                        (ThreeBodyScopeMatch::Triplet(t), Some(r)) => t == r,
                        _ => false,
                    };
                    rule.kind == kind && matches_scope
                })?;
                Some(ParamTarget::ThreeBody { index, param })
            }
            CanonicalParamPath::Individual {
                kind,
                target,
                param,
            } => {
                let index = self
                    .individual
                    .iter()
                    .position(|rule| rule.kind == kind && rule.target.as_deref() == target)?;
                Some(ParamTarget::Individual { index, param })
            }
        }
    }

    pub fn set_param_by_path(&mut self, path: &str, value: f32) -> bool {
        let Some(target) = self.resolve_param_path(path) else {
            return false;
        };
        match target {
            ParamTarget::Simulation(field) => match field {
                SimField::Count => self.simulation.count = value.max(0.0).round() as u32,
                SimField::InitTemperature => {
                    self.simulation.init_temperature = Some(value.max(0.0))
                }
                SimField::SizeX => self.simulation.size.width = value,
                SimField::SizeY => self.simulation.size.height = value,
                SimField::SizeZ => self.simulation.size.depth = value,
                SimField::Dt => self.simulation.dt = value,
                SimField::MaxVelocity => self.simulation.max_velocity = value,
                SimField::MaxForce => self.simulation.max_force = value,
                SimField::TargetVelocity => self.simulation.target_velocity = value,
                SimField::TargetVelocityStrength => {
                    self.simulation.target_velocity_strength = value
                }
                SimField::LangevinGamma => self.simulation.langevin_gamma = value,
                SimField::WallSigma => self.simulation.wall_sigma = value,
                SimField::WallEpsilon => self.simulation.wall_epsilon = value,
                SimField::CutoffR => self.simulation.cutoff_r = value,
                SimField::CutoffD => self.simulation.cutoff_d = value,
                SimField::MinGridSize => self.simulation.min_grid_size = value,
                SimField::PassesPerFrame => {
                    let cur = self.simulation.passes_per_frame;
                    let clamped = if value.is_nan() {
                        cur
                    } else {
                        value.clamp(1.0, MAX_PASSES_PER_FRAME as f32) as u32
                    };
                    self.simulation.passes_per_frame = clamped.clamp(1, MAX_PASSES_PER_FRAME);
                }
                SimField::ConversionRate => self.simulation.conversion_rate = value.max(0.0) as u32,
            },
            ParamTarget::Particle { index, field } => {
                let sp = &mut self.particles[index];
                match field {
                    ParticleField::Radius => sp.def.radius = value,
                    ParticleField::Mass => sp.def.mass = value.max(1e-4),
                    ParticleField::Charge => sp.def.charge = value,
                    ParticleField::Distribution => sp.def.distribution = value.max(0.0),
                }
            }
            ParamTarget::Pairwise { index, param } => {
                set_param_case_insensitive(&mut self.pairwise[index].params, param, value);
            }
            ParamTarget::ThreeBody { index, param } => {
                set_param_case_insensitive(&mut self.three_body[index].params, param, value);
            }
            ParamTarget::Individual { index, param } => {
                set_param_case_insensitive(&mut self.individual[index].params, param, value);
            }
        }
        true
    }

    pub fn get_param_by_path(&self, path: &str) -> Option<f32> {
        match self.resolve_param_path(path)? {
            ParamTarget::Simulation(SimField::InitTemperature) => self.simulation.init_temperature,
            ParamTarget::Simulation(field) => Some(match field {
                SimField::Count => self.simulation.count as f32,
                SimField::InitTemperature => return None,
                SimField::SizeX => self.simulation.size.width,
                SimField::SizeY => self.simulation.size.height,
                SimField::SizeZ => self.simulation.size.depth,
                SimField::Dt => self.simulation.dt,
                SimField::MaxVelocity => self.simulation.max_velocity,
                SimField::MaxForce => self.simulation.max_force,
                SimField::TargetVelocity => self.simulation.target_velocity,
                SimField::TargetVelocityStrength => self.simulation.target_velocity_strength,
                SimField::LangevinGamma => self.simulation.langevin_gamma,
                SimField::WallSigma => self.simulation.wall_sigma,
                SimField::WallEpsilon => self.simulation.wall_epsilon,
                SimField::CutoffR => self.simulation.cutoff_r,
                SimField::CutoffD => self.simulation.cutoff_d,
                SimField::MinGridSize => self.simulation.min_grid_size,
                SimField::PassesPerFrame => self.simulation.passes_per_frame as f32,
                SimField::ConversionRate => self.simulation.conversion_rate as f32,
            }),
            ParamTarget::Particle { index, field } => {
                let sp = &self.particles[index];
                Some(match field {
                    ParticleField::Radius => sp.def.radius,
                    ParticleField::Mass => sp.def.mass,
                    ParticleField::Charge => sp.def.charge,
                    ParticleField::Distribution => sp.def.distribution,
                })
            }
            ParamTarget::Pairwise { index, param } => {
                get_param_case_insensitive(&self.pairwise[index].params, param)
            }
            ParamTarget::ThreeBody { index, param } => {
                get_param_case_insensitive(&self.three_body[index].params, param)
            }
            ParamTarget::Individual { index, param } => {
                get_param_case_insensitive(&self.individual[index].params, param)
            }
        }
    }
}

/// Parsed three-body scope matching `parse_interactions` semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ThreeBodyScopeMatch {
    Global,
    Triplet([String; 3]),
}

/// Parses a three-body scope string (`"global"`, `"all"`, `"*"`, `"A-B-C"`, `"A-B"`, or `"A"`).
pub(crate) fn parse_three_body_scope(
    scope: &str,
    species_names: &[String],
) -> Option<ThreeBodyScopeMatch> {
    let scope = scope.trim();
    if matches!(scope, "global" | "all" | "*") {
        return Some(ThreeBodyScopeMatch::Global);
    }
    // Exact species names may contain dashes, so match them before splitting.
    if species_names.iter().any(|s| s == scope) {
        return Some(ThreeBodyScopeMatch::Triplet(std::array::from_fn(|_| {
            scope.to_string()
        })));
    }
    // Serialization expands a one-species shorthand to name-name-name.
    if let Some(name) = species_names.iter().find(|name| {
        name.contains('-')
            && scope
                .strip_prefix(name.as_str())
                .and_then(|rest| rest.strip_prefix('-'))
                .and_then(|rest| rest.strip_prefix(name.as_str()))
                .and_then(|rest| rest.strip_prefix('-'))
                == Some(name.as_str())
    }) {
        return Some(ThreeBodyScopeMatch::Triplet(std::array::from_fn(|_| {
            name.clone()
        })));
    }
    let parts: Vec<&str> = scope.split('-').map(str::trim).collect();
    if parts.len() == 3 && parts.iter().all(|p| !p.is_empty()) {
        Some(ThreeBodyScopeMatch::Triplet([
            parts[0].to_string(),
            parts[1].to_string(),
            parts[2].to_string(),
        ]))
    } else if parts.len() == 2 && parts.iter().all(|p| !p.is_empty()) {
        Some(ThreeBodyScopeMatch::Triplet([
            parts[0].to_string(),
            parts[1].to_string(),
            parts[1].to_string(),
        ]))
    } else {
        None
    }
}

pub fn normalize_ident(s: &str) -> String {
    s.chars()
        .filter(|c| *c != '_' && *c != '-')
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub(super) fn get_param_opt(params: &BTreeMap<String, f32>, keys: &[&str]) -> Option<f32> {
    keys.iter()
        .find_map(|k| params.get(*k).copied())
        .or_else(|| {
            let norm_keys: Vec<String> = keys.iter().map(|k| normalize_ident(k)).collect();
            params
                .iter()
                .find(|(k, _)| norm_keys.contains(&normalize_ident(k)))
                .map(|(_, &v)| v)
        })
}

pub(super) fn get_param_any(params: &BTreeMap<String, f32>, keys: &[&str], default: f32) -> f32 {
    get_param_opt(params, keys).unwrap_or(default)
}

fn get_param_case_insensitive(params: &BTreeMap<String, f32>, key: &str) -> Option<f32> {
    if let Some(&v) = params.get(key) {
        return Some(v);
    }
    let norm = normalize_ident(key);
    params
        .iter()
        .find(|(k, _)| normalize_ident(k) == norm)
        .map(|(_, &v)| v)
}

fn set_param_case_insensitive(params: &mut BTreeMap<String, f32>, key: &str, val: f32) {
    if let Some(slot) = params.get_mut(key) {
        *slot = val;
        return;
    }
    let norm = normalize_ident(key);
    if let Some(existing_key) = params.keys().find(|k| normalize_ident(k) == norm).cloned() {
        params.insert(existing_key, val);
    } else {
        params.insert(key.to_string(), val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_hyphenated_species_takes_precedence_over_three_body_shorthand() {
        let names = vec!["A-B".to_string()];
        for scope in [" A-B ", "A-B-A-B-A-B"] {
            assert_eq!(
                parse_three_body_scope(scope, &names),
                Some(ThreeBodyScopeMatch::Triplet(std::array::from_fn(
                    |_| "A-B".to_string()
                )))
            );
        }
    }

    #[test]
    fn canonical_param_path_normalizes_sim_size_particle_and_interactions() {
        let species = vec!["Si".to_string(), "O".to_string()];

        assert_eq!(
            CanonicalParamPath::parse("simulation.dt", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.dT")
        );
        assert_eq!(
            CanonicalParamPath::parse("simulation.dT", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.dT")
        );
        assert_eq!(
            CanonicalParamPath::parse("simulation.size.x", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.size.width")
        );
        assert_eq!(
            CanonicalParamPath::parse("simulation.size.width", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("simulation.size.width")
        );
        assert_eq!(
            CanonicalParamPath::parse("particles.Si.Mass", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("particles.Si.mass")
        );
        assert_eq!(
            CanonicalParamPath::parse("particles.Unknown.mass", &species),
            None
        );
        assert_eq!(
            CanonicalParamPath::parse("interactions.stillinger_weber.Si.lambda", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("interactions.stillinger_weber.Si-Si-Si.lambda")
        );
        assert_eq!(
            CanonicalParamPath::parse("interactions.stillinger_weber.Typo.lambda", &species),
            None
        );
        assert_eq!(
            CanonicalParamPath::parse("interactions.gravity.force", &species)
                .map(|p| p.to_canonical_string())
                .as_deref(),
            Some("interactions.gravity.global.force")
        );
    }

    #[test]
    fn sim_settings_override_count_tracks_each_field() {
        let mut overrides = SimSettingsOverrides::default();
        assert_eq!(overrides.override_count(), 0);
        overrides.dt = Some(0.01);
        overrides.max_velocity = Some(5.0);
        overrides.boundary = Some(BoundaryMode::Periodic);
        assert_eq!(overrides.override_count(), 3);
    }
}
