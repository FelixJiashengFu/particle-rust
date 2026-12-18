use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::bonds::BondRule;
use super::reflection::{normalize_ident, LiveParamSpec};
use super::spatial::{BoundaryMode, BoxSize};

fn default_true() -> bool {
    true
}
fn default_anneal_strength() -> f32 {
    3.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum IntegratorMode {
    #[default]
    #[serde(
        alias = "velocity_verlet",
        alias = "velocityVerlet",
        alias = "VelocityVerlet",
        alias = "verlet"
    )]
    VelocityVerlet,
    #[serde(alias = "langevin", alias = "Langevin", alias = "baoab")]
    Langevin,
    #[serde(alias = "minimize", alias = "Minimize", alias = "steepest_descent")]
    Minimize,
}

impl IntegratorMode {
    pub fn to_u32(self) -> u32 {
        match self {
            Self::VelocityVerlet => 0,
            Self::Langevin => 1,
            Self::Minimize => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::VelocityVerlet => "Velocity Verlet",
            Self::Langevin => "Langevin (BAOAB)",
            Self::Minimize => "Energy Minimize",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ThermostatMode {
    #[serde(alias = "none", alias = "None", alias = "nve")]
    None,
    #[default]
    #[serde(alias = "berendsen", alias = "Berendsen")]
    Berendsen,
    #[serde(alias = "langevin", alias = "Langevin")]
    Langevin,
    #[serde(
        alias = "nose_hoover",
        alias = "noseHoover",
        alias = "NoseHoover",
        alias = "nh"
    )]
    NoseHoover,
}

impl ThermostatMode {
    pub fn to_u32(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Berendsen => 1,
            Self::Langevin => 2,
            Self::NoseHoover => 3,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None (NVE)",
            Self::Berendsen => "Berendsen",
            Self::Langevin => "Langevin",
            Self::NoseHoover => "Nose-Hoover",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SimSettings {
    pub count: u32,
    #[serde(alias = "conversionRate")]
    pub conversion_rate: u32,
    #[serde(alias = "minGridSize")]
    pub min_grid_size: f32,
    #[serde(alias = "dT")]
    pub dt: f32,
    #[serde(alias = "maxVelocity")]
    pub max_velocity: f32,
    #[serde(alias = "maxForce")]
    pub max_force: f32,
    #[serde(alias = "targetVelocity")]
    pub target_velocity: f32,
    #[serde(alias = "targetVelocityStrength")]
    pub target_velocity_strength: f32,
    #[serde(alias = "threeDimensions")]
    pub three_dimensions: bool,
    #[serde(alias = "passesPerFrame")]
    pub passes_per_frame: u32,
    pub size: BoxSize,
    pub boundary: BoundaryMode,
    pub integrator: IntegratorMode,
    pub thermostat: ThermostatMode,
    #[serde(alias = "langevinGamma")]
    pub langevin_gamma: f32,
    #[serde(alias = "wallSigma")]
    pub wall_sigma: f32,
    #[serde(alias = "wallEpsilon")]
    pub wall_epsilon: f32,
    #[serde(alias = "initTemperature")]
    pub init_temperature: Option<f32>,
    /// Start from cell centres of an n^d grid, with seeded velocities and species.
    #[serde(alias = "initialLattice", skip_serializing_if = "std::ops::Not::not")]
    pub initial_lattice: bool,
    /// An optional repeated basis, placed before sampling the initial velocities.
    #[serde(alias = "initialCell", skip_serializing_if = "Option::is_none")]
    pub initial_cell: Option<super::InitialCell>,
    #[serde(alias = "cutoffR")]
    pub cutoff_r: f32,
    #[serde(alias = "cutoffD")]
    pub cutoff_d: f32,
}

impl SimSettings {
    pub(crate) fn lattice_side(&self) -> anyhow::Result<Option<usize>> {
        if !self.initial_lattice {
            return Ok(None);
        }
        let n = f64::from(self.count);
        let side = if self.three_dimensions {
            n.cbrt()
        } else {
            n.sqrt()
        }
        .round() as u64;
        let power = if self.three_dimensions { 3 } else { 2 };
        anyhow::ensure!(side > 0 && side.pow(power) == u64::from(self.count),
            "simulation.initialLattice needs a positive perfect square (2D) or cube (3D) particle count");
        Ok(Some(side as usize))
    }
}

impl Default for SimSettings {
    fn default() -> Self {
        Self {
            count: 1000,
            conversion_rate: 100,
            min_grid_size: 5.0,
            dt: 0.002,
            max_velocity: 20.0,
            max_force: 100_000.0,
            target_velocity: 0.0,
            target_velocity_strength: 0.0,
            three_dimensions: false,
            passes_per_frame: 50,
            size: BoxSize::default(),
            boundary: BoundaryMode::default(),
            integrator: IntegratorMode::default(),
            thermostat: ThermostatMode::default(),
            langevin_gamma: 1.0,
            wall_sigma: 5.0,
            wall_epsilon: 0.0001,
            init_temperature: None,
            initial_lattice: false,
            initial_cell: None,
            cutoff_r: 3.0,
            cutoff_d: 0.2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionDef {
    #[serde(alias = "type")]
    pub target_type: String,
    #[serde(default)]
    pub chance: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleDef {
    pub color: String,
    pub radius: f32,
    pub distribution: f32,
    pub mass: f32,
    pub charge: f32,
    #[serde(alias = "convertTo")]
    pub convert_to: Option<ConversionDef>,
}

impl Default for ParticleDef {
    fn default() -> Self {
        Self {
            color: "ffffff".to_string(),
            radius: 1.5,
            distribution: 1.0,
            mass: 1.0,
            charge: 0.0,
            convert_to: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeciesSpec {
    pub name: String,
    #[serde(flatten)]
    pub def: ParticleDef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnealStage {
    #[serde(default)]
    pub name: String,
    #[serde(alias = "durationSteps")]
    pub duration_steps: u64,
    #[serde(alias = "startTargetV2", alias = "startTargetVelocity")]
    pub start_target_v2: f32,
    #[serde(alias = "endTargetV2", alias = "endTargetVelocity")]
    pub end_target_v2: f32,
    #[serde(default = "default_anneal_strength")]
    pub strength: f32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionDef {
    pub reactants: [String; 2],
    pub products: [String; 2],
    pub cutoff: f32,
    pub probability: f32,
    #[serde(alias = "energyBarrier", default)]
    pub energy_barrier: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ForceKind {
    // 9 pairwise potentials
    LennardJones,
    Morse,
    TersoffSimple,
    Yukawa,
    Wca,
    Buckingham,
    Harmonic,
    Mie,
    Gaussian,
    // 1 true three-body angular potential
    StillingerWeber,
    // 5 individual / external forces
    Gravity,
    ElectricField,
    MagneticField,
    Vortex,
    HarmonicTrap,
}

impl ForceKind {
    pub fn is_pairwise(self) -> bool {
        !self.is_three_body() && !self.is_individual()
    }

    pub fn is_three_body(self) -> bool {
        matches!(self, Self::StillingerWeber)
    }

    pub fn is_individual(self) -> bool {
        matches!(
            self,
            Self::Gravity
                | Self::ElectricField
                | Self::MagneticField
                | Self::Vortex
                | Self::HarmonicTrap
        )
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::LennardJones => "lennardJones",
            Self::Morse => "morse",
            Self::TersoffSimple => "tersoff_simple",
            Self::Yukawa => "yukawa",
            Self::Wca => "wca",
            Self::Buckingham => "buckingham",
            Self::Harmonic => "harmonic",
            Self::Mie => "mie",
            Self::Gaussian => "gaussian",
            Self::StillingerWeber => "stillinger_weber",
            Self::Gravity => "gravity",
            Self::ElectricField => "electric_field",
            Self::MagneticField => "magnetic_field",
            Self::Vortex => "vortex",
            Self::HarmonicTrap => "harmonic_trap",
        }
    }

    pub const YAML_ALIASES: &[(&'static str, Self)] = &[
        ("lennardjones", Self::LennardJones),
        ("lj", Self::LennardJones),
        ("morse", Self::Morse),
        ("tersoffsimple", Self::TersoffSimple),
        ("tersoff", Self::TersoffSimple),
        ("yukawa", Self::Yukawa),
        ("coulomb", Self::Yukawa),
        ("wca", Self::Wca),
        ("weekschandlerandersen", Self::Wca),
        ("buckingham", Self::Buckingham),
        ("harmonic", Self::Harmonic),
        ("spring", Self::Harmonic),
        ("mie", Self::Mie),
        ("gaussian", Self::Gaussian),
        ("stillingerweber", Self::StillingerWeber),
        ("sw", Self::StillingerWeber),
        ("gravity", Self::Gravity),
        ("constantforce", Self::Gravity),
        ("electricfield", Self::ElectricField),
        ("electric", Self::ElectricField),
        ("magneticfield", Self::MagneticField),
        ("magnetic", Self::MagneticField),
        ("vortex", Self::Vortex),
        ("harmonictrap", Self::HarmonicTrap),
        ("trap", Self::HarmonicTrap),
    ];

    pub fn from_yaml_name(raw: &str) -> Option<Self> {
        let norm = normalize_ident(raw);
        Self::YAML_ALIASES
            .iter()
            .find_map(|&(alias, kind)| (alias == norm).then_some(kind))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseForceRule {
    pub pair: [String; 2],
    pub kind: ForceKind,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeBodyForceRule {
    #[serde(default)]
    pub triplet: Option<[String; 3]>,
    pub kind: ForceKind,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndividualForceRule {
    #[serde(default)]
    pub target: Option<String>,
    pub kind: ForceKind,
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SimulationConfig {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub simulation: SimSettings,
    #[serde(default)]
    pub particles: Vec<SpeciesSpec>,
    #[serde(default)]
    pub pairwise: Vec<PairwiseForceRule>,
    #[serde(default)]
    pub three_body: Vec<ThreeBodyForceRule>,
    #[serde(default)]
    pub individual: Vec<IndividualForceRule>,
    #[serde(default)]
    pub annealing: Vec<AnnealStage>,
    #[serde(default)]
    pub reactions: Vec<ReactionDef>,
    #[serde(default)]
    pub bond_rules: Vec<BondRule>,
    #[serde(default)]
    pub live_params: Vec<LiveParamSpec>,
}

impl SimulationConfig {
    pub fn species_count(&self) -> usize {
        self.particles.len()
    }

    pub fn species_names(&self) -> Vec<String> {
        self.particles.iter().map(|s| s.name.clone()).collect()
    }

    pub fn species_index(&self, name: &str) -> Option<usize> {
        self.particles.iter().position(|s| s.name == name)
    }

    pub fn species_def(&self, idx: usize) -> Option<&ParticleDef> {
        self.particles.get(idx).map(|s| &s.def)
    }

    /// Evaluates active annealing stage at `step`, returning `(target_v2, strength, stage_index, progress_0_1)`.
    pub fn anneal_target_at_step(&self, step: u64) -> Option<(f32, f32, usize, f32)> {
        let mut elapsed = 0u64;
        let mut last_enabled: Option<(usize, &AnnealStage)> = None;
        for (idx, stage) in self.annealing.iter().enumerate() {
            if !stage.enabled || stage.duration_steps == 0 {
                continue;
            }
            last_enabled = Some((idx, stage));
            let end = elapsed.saturating_add(stage.duration_steps);
            if step < end {
                let t = (step - elapsed) as f32 / stage.duration_steps as f32;
                let v2 = stage.start_target_v2 + (stage.end_target_v2 - stage.start_target_v2) * t;
                return Some((v2, stage.strength, idx, t));
            }
            elapsed = end;
        }
        last_enabled.map(|(idx, s)| (s.end_target_v2, s.strength, idx, 1.0))
    }

    /// Returns whether chemical reactions / spontaneous conversions should run after `completed_step`.
    ///
    /// A `conversion_rate` of `0` disables reactions completely.
    #[inline]
    pub fn should_run_reactions_at_step(&self, completed_step: u64) -> bool {
        should_run_reactions(completed_step, self.simulation.conversion_rate)
    }
}

/// Returns whether chemical reactions / spontaneous conversions should run after `completed_step`.
///
/// A `conversion_rate` of `0` disables reactions completely.
#[inline]
pub fn should_run_reactions(completed_step: u64, conversion_rate: u32) -> bool {
    conversion_rate > 0
        && completed_step > 0
        && completed_step.is_multiple_of(u64::from(conversion_rate))
}
