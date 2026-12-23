//! Integrator, thermostat and barostat choices.

use serde::{Deserialize, Serialize};

pub(super) const DEFAULT_BAROSTAT_TAU: f32 = 1.0;
pub(super) const DEFAULT_COMPRESSIBILITY: f32 = 0.1;
pub(super) const DEFAULT_BAROSTAT_EVERY: u32 = 10;

pub(super) fn is_default_pressure(value: &f32) -> bool {
    *value == 0.0
}
pub(super) fn is_default_barostat_tau(value: &f32) -> bool {
    *value == DEFAULT_BAROSTAT_TAU
}
pub(super) fn is_default_compressibility(value: &f32) -> bool {
    *value == DEFAULT_COMPRESSIBILITY
}
pub(super) fn is_default_barostat_every(value: &u32) -> bool {
    *value == DEFAULT_BAROSTAT_EVERY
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

/// How the box volume is controlled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BarostatMode {
    /// Fixed volume.
    #[default]
    #[serde(alias = "none", alias = "None", alias = "nvt")]
    None,
    /// Isotropic stochastic cell rescaling with a Metropolis test on every volume move.
    #[serde(
        alias = "cell_rescale",
        alias = "cellRescale",
        alias = "CellRescale",
        alias = "stochastic_cell_rescaling",
        alias = "c-rescale",
        alias = "npt"
    )]
    CellRescale,
}

impl BarostatMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None (fixed volume)",
            Self::CellRescale => "Stochastic cell rescaling",
        }
    }

    pub fn is_none(&self) -> bool {
        *self == Self::None
    }
}
