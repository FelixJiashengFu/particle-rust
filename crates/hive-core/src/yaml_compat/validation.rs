use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::ops::Deref;

use anyhow::Result;

use crate::config::{
    normalize_ident, split_pair_name, ForceKind, PairwiseForceRule, RuntimeOverrides,
    SimulationConfig, MAX_GRID_CELLS, MAX_PARTICLE_COUNT, MAX_PASSES_PER_FRAME, MAX_SPECIES_COUNT,
};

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

#[derive(Clone, Copy)]
struct GridFiniteness {
    min_grid: bool,
    width: bool,
    height: bool,
    depth: bool,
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

fn validate_simulation_limits_and_dt(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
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

    if check_finite(msgs, "simulation.dT", cfg.simulation.dt) {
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
}

fn validate_simulation_scalars(
    cfg: &SimulationConfig,
    msgs: &mut Vec<ValidationMessage>,
) -> GridFiniteness {
    let min_grid = check_finite(msgs, "simulation.minGridSize", cfg.simulation.min_grid_size);
    if min_grid && cfg.simulation.min_grid_size <= 0.0 {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "`simulation.minGridSize` must be > 0.".into(),
        });
    }

    let width = check_finite(msgs, "simulation.size.width", cfg.simulation.size.width);
    let height = check_finite(msgs, "simulation.size.height", cfg.simulation.size.height);
    let depth = check_finite(msgs, "simulation.size.depth", cfg.simulation.size.depth);

    if (width && cfg.simulation.size.width <= 0.0)
        || (height && cfg.simulation.size.height <= 0.0)
        || (cfg.simulation.three_dimensions && depth && cfg.simulation.size.depth <= 0.0)
    {
        msgs.push(ValidationMessage {
            level: ValidationLevel::Error,
            message: "Active `simulation.size` dimensions must be > 0.".into(),
        });
    }

    check_finite(msgs, "simulation.maxVelocity", cfg.simulation.max_velocity);
    check_finite(msgs, "simulation.maxForce", cfg.simulation.max_force);
    check_finite(
        msgs,
        "simulation.targetVelocity",
        cfg.simulation.target_velocity,
    );
    check_finite(
        msgs,
        "simulation.targetVelocityStrength",
        cfg.simulation.target_velocity_strength,
    );
    check_finite(
        msgs,
        "simulation.langevinGamma",
        cfg.simulation.langevin_gamma,
    );
    check_finite(msgs, "simulation.wallSigma", cfg.simulation.wall_sigma);
    check_finite(msgs, "simulation.wallEpsilon", cfg.simulation.wall_epsilon);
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
        check_finite(msgs, "simulation.initTemperature", temp);
    }
    check_finite(msgs, "simulation.cutoffR", cfg.simulation.cutoff_r);
    check_finite(msgs, "simulation.cutoffD", cfg.simulation.cutoff_d);

    GridFiniteness {
        min_grid,
        width,
        height,
        depth,
    }
}

fn validate_particles(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for sp in &cfg.particles {
        if check_finite(msgs, &format!("particles.{}.mass", sp.name), sp.def.mass)
            && sp.def.mass <= 0.0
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
            msgs,
            &format!("particles.{}.radius", sp.name),
            sp.def.radius,
        );
        check_finite(
            msgs,
            &format!("particles.{}.distribution", sp.name),
            sp.def.distribution,
        );
        check_finite(
            msgs,
            &format!("particles.{}.charge", sp.name),
            sp.def.charge,
        );
        if let Some(conv) = &sp.def.convert_to {
            check_finite(
                msgs,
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
}

fn validate_shifted_lj_rule<'a>(
    cfg: &SimulationConfig,
    rule: &'a PairwiseForceRule,
    lj_pairs: &mut BTreeMap<(&'a String, &'a String), bool>,
    msgs: &mut Vec<ValidationMessage>,
) {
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
            message: format!("Duplicate Lennard-Jones definition for shifted pair {a}-{b}."),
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
                message: format!(
                    "Lennard-Jones {}-{} needs one shiftedForceCutoff > 0.0001, <= minGridSize and below half of each periodic length (got {rc}).",
                    rule.pair[0], rule.pair[1]
                ),
            });
        }
    }
}

fn validate_pairwise_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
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
                msgs,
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
            validate_shifted_lj_rule(cfg, rule, &mut lj_pairs, msgs);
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
}

fn validate_three_body_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for rule in &cfg.three_body {
        if let Some(triplet) = &rule.triplet {
            for (idx, sp) in triplet.iter().enumerate() {
                if !names.contains(sp.as_str()) && !triplet[..idx].contains(sp) {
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
        let scope_label = match &rule.triplet {
            Some([a, b, c]) => format!("{a}-{b}-{c}"),
            None => "global".to_string(),
        };
        for (k, &v) in &rule.params {
            let path = format!(
                "interactions.{}.{scope_label}.{k}",
                rule.kind.canonical_name()
            );
            check_finite(msgs, &path, v);
        }
    }
    super::sw_validation::validate_stillinger_weber_rules(cfg, names, msgs);
}

fn validate_individual_rules(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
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
                msgs,
                &format!(
                    "interactions.{}.{target_label}.{k}",
                    rule.kind.canonical_name()
                ),
                v,
            );
        }
    }
}

fn validate_annealing_and_reactions(
    cfg: &SimulationConfig,
    names: &HashSet<&str>,
    msgs: &mut Vec<ValidationMessage>,
) {
    for (idx, stage) in cfg.annealing.iter().enumerate() {
        check_finite(
            msgs,
            &format!("annealing[{idx}].start_target_v2"),
            stage.start_target_v2,
        );
        check_finite(
            msgs,
            &format!("annealing[{idx}].end_target_v2"),
            stage.end_target_v2,
        );
        check_finite(msgs, &format!("annealing[{idx}].strength"), stage.strength);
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
        check_finite(msgs, &format!("reactions[{idx}].cutoff"), rxn.cutoff);
        check_finite(
            msgs,
            &format!("reactions[{idx}].probability"),
            rxn.probability,
        );
        check_finite(
            msgs,
            &format!("reactions[{idx}].energy_barrier"),
            rxn.energy_barrier,
        );
    }
}

fn validate_bonds_and_live_params(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let species_list = cfg.species_names();
    for (idx, br) in cfg.bond_rules.iter().enumerate() {
        if split_pair_name(&br.pair, &species_list).is_none() {
            msgs.push(ValidationMessage {
                level: ValidationLevel::Warning,
                message: format!("Bond rule `{}` does not match two known species.", br.pair),
            });
        }
        check_finite(msgs, &format!("bond_rules[{idx}].cutoff"), br.cutoff);
        if let Some(radius) = br.radius {
            check_finite(msgs, &format!("bond_rules[{idx}].radius"), radius);
        }
        if let Some(color) = br.color {
            for (c_idx, c) in color.iter().copied().enumerate() {
                check_finite(msgs, &format!("bond_rules[{idx}].color[{c_idx}]"), c);
            }
        }
    }

    for lp in &cfg.live_params {
        check_finite(msgs, &format!("live_params.{}.min", lp.path), lp.min);
        check_finite(msgs, &format!("live_params.{}.max", lp.path), lp.max);
        check_finite(
            msgs,
            &format!("live_params.{}.default", lp.path),
            lp.default,
        );
    }
}

fn validate_grid_capacity(
    cfg: &SimulationConfig,
    fin: GridFiniteness,
    msgs: &mut Vec<ValidationMessage>,
) {
    let is_3d = cfg.simulation.three_dimensions;
    let grid_inputs_valid = fin.min_grid
        && cfg.simulation.min_grid_size > 0.0
        && fin.width
        && cfg.simulation.size.width > 0.0
        && fin.height
        && cfg.simulation.size.height > 0.0
        && (!is_3d || (fin.depth && cfg.simulation.size.depth > 0.0));

    if !grid_inputs_valid {
        return;
    }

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

/// Validates a `SimulationConfig` for structural errors and physics/numerical stability warnings.
pub fn validate_config(cfg: &SimulationConfig) -> Vec<ValidationMessage> {
    let mut msgs = Vec::new();
    let names: HashSet<&str> = cfg.particles.iter().map(|s| s.name.as_str()).collect();

    validate_simulation_limits_and_dt(cfg, &mut msgs);
    let fin = validate_simulation_scalars(cfg, &mut msgs);
    validate_particles(cfg, &names, &mut msgs);
    validate_pairwise_rules(cfg, &names, &mut msgs);
    validate_three_body_rules(cfg, &names, &mut msgs);
    validate_individual_rules(cfg, &names, &mut msgs);
    validate_annealing_and_reactions(cfg, &names, &mut msgs);
    validate_bonds_and_live_params(cfg, &mut msgs);
    validate_grid_capacity(cfg, fin, &mut msgs);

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
    use crate::config::{ParticleDef, SpeciesSpec, ThreeBodyForceRule};
    use crate::yaml_compat::parse_yaml_config;

    fn minimal_valid_config() -> SimulationConfig {
        let yaml = r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size:
    width: 30
    height: 30
    depth: 30
particles:
  Si:
    mass: 1.0
    radius: 1.0
    distribution: 1.0
"#;
        parse_yaml_config(yaml).expect("parse minimal config")
    }

    #[test]
    fn validates_three_body_unknown_species_in_triplet() {
        let mut cfg = minimal_valid_config();
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: Some(["Si".into(), "Ghost".into(), "Si".into()]),
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), 21.0)]),
        });

        let err = ValidatedConfig::try_new(cfg).expect_err("unknown three-body species must fail");
        let msgs: Vec<&str> = err.errors().map(|m| m.message.as_str()).collect();
        assert!(
            msgs.iter()
                .any(|m| m.contains("Three-body interaction `stillinger_weber`")
                    && m.contains("Ghost")),
            "unexpected validation errors: {msgs:?}"
        );
    }

    #[test]
    fn validates_three_body_known_species_and_global_rule() {
        let mut cfg = minimal_valid_config();
        cfg.particles.push(SpeciesSpec {
            name: "O".into(),
            def: ParticleDef::default(),
        });
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: Some(["Si".into(), "O".into(), "Si".into()]),
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), 21.0)]),
        });
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: None,
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), 5.0)]),
        });

        ValidatedConfig::try_new(cfg).expect("known triplet and global rule should pass");
    }

    #[test]
    fn reports_non_finite_three_body_params_and_grid_autoscaling() {
        let mut cfg = minimal_valid_config();
        cfg.simulation.min_grid_size = 0.01;
        cfg.three_body.push(ThreeBodyForceRule {
            triplet: Some(["Si".into(), "Si".into(), "Si".into()]),
            kind: ForceKind::StillingerWeber,
            params: BTreeMap::from([("lambda".into(), f32::NAN)]),
        });

        let diagnostics = validate_config(&cfg);
        assert!(diagnostics.iter().any(|m| m.level == ValidationLevel::Error
            && m.message
                .contains("interactions.stillinger_weber.Si-Si-Si.lambda")));
        assert!(diagnostics
            .iter()
            .any(|m| m.level == ValidationLevel::Info && m.message.contains("auto-scaled")));
    }
}
