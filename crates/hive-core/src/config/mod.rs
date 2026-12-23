mod bonds;
mod cell;
mod gpu_pack;
mod modes;
mod reflection;
mod schema;
mod sim_field;
mod spatial;
pub(crate) mod sw_pack;

pub use bonds::{parse_hex_color, split_pair_name, BondRule, BondStyle, ResolvedBondRule};
pub use cell::{CellSite, InitialCell};
pub use modes::{BarostatMode, IntegratorMode, ThermostatMode};
pub use reflection::{normalize_ident, LiveParamSpec, RuntimeOverrides, SimSettingsOverrides};
pub(crate) use reflection::{parse_three_body_scope, CanonicalParamPath, ThreeBodyScopeMatch};
pub use schema::{
    should_run_reactions, AnnealStage, ConversionDef, ForceKind, IndividualForceRule,
    PairwiseForceRule, ParticleDef, ReactionDef, SimSettings, SimulationConfig, SpeciesSpec,
    ThreeBodyForceRule,
};
pub use spatial::{BoundaryMode, BoxSize, MAX_GRID_CELLS};

/// Maximum number of particles allowed by default in a simulation configuration.
pub const MAX_PARTICLE_COUNT: u32 = 1_000_000;

/// Maximum number of distinct particle species allowed by default in a simulation configuration.
pub const MAX_SPECIES_COUNT: usize = 256;

/// Maximum simulation passes per rendered frame allowed by validation and GUI.
pub const MAX_PASSES_PER_FRAME: u32 = 200;
