//! Scalar `simulation.*` settings reachable by a parameter path.

use super::reflection::{normalize_ident, RuntimeOverrides, SimSettingsOverrides};
use super::schema::SimSettings;
use super::MAX_PASSES_PER_FRAME;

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
    TargetPressure,
    BarostatTau,
    Compressibility,
    BarostatEvery,
    WallSigma,
    WallEpsilon,
    CutoffR,
    CutoffD,
    MinGridSize,
    PassesPerFrame,
    ConversionRate,
}

pub(super) fn parse_sim_field(name: &str) -> Option<SimField> {
    match normalize_ident(name).as_str() {
        "count" => Some(SimField::Count),
        "inittemperature" => Some(SimField::InitTemperature),
        "dt" => Some(SimField::Dt),
        "maxvelocity" => Some(SimField::MaxVelocity),
        "maxforce" => Some(SimField::MaxForce),
        "targetvelocity" => Some(SimField::TargetVelocity),
        "targetvelocitystrength" => Some(SimField::TargetVelocityStrength),
        "langevingamma" => Some(SimField::LangevinGamma),
        "targetpressure" => Some(SimField::TargetPressure),
        "barostattau" => Some(SimField::BarostatTau),
        "compressibility" => Some(SimField::Compressibility),
        "barostatevery" => Some(SimField::BarostatEvery),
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

pub(super) fn parse_size_axis(name: &str) -> Option<SimField> {
    match normalize_ident(name).as_str() {
        "x" | "width" => Some(SimField::SizeX),
        "y" | "height" => Some(SimField::SizeY),
        "z" | "depth" => Some(SimField::SizeZ),
        _ => None,
    }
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
            Self::TargetPressure => "simulation.targetPressure",
            Self::BarostatTau => "simulation.barostatTau",
            Self::Compressibility => "simulation.compressibility",
            Self::BarostatEvery => "simulation.barostatEvery",
            Self::WallSigma => "simulation.wallSigma",
            Self::WallEpsilon => "simulation.wallEpsilon",
            Self::CutoffR => "simulation.cutoffR",
            Self::CutoffD => "simulation.cutoffD",
            Self::MinGridSize => "simulation.minGridSize",
            Self::PassesPerFrame => "simulation.passesPerFrame",
            Self::ConversionRate => "simulation.conversionRate",
        }
    }

    /// The key under `simulation` (or `simulation.size`) that holds this field in YAML.
    pub(crate) fn yaml_leaf_key(self) -> &'static str {
        let path = self.canonical_path();
        path.rsplit('.').next().unwrap_or(path)
    }

    pub(crate) fn is_size_axis(self) -> bool {
        matches!(self, Self::SizeX | Self::SizeY | Self::SizeZ)
    }
}

impl SimSettings {
    pub(super) fn set_field(&mut self, field: SimField, value: f32) {
        match field {
            SimField::Count => self.count = value.max(0.0).round() as u32,
            SimField::InitTemperature => self.init_temperature = Some(value.max(0.0)),
            SimField::SizeX => self.size.width = value,
            SimField::SizeY => self.size.height = value,
            SimField::SizeZ => self.size.depth = value,
            SimField::Dt => self.dt = value,
            SimField::MaxVelocity => self.max_velocity = value,
            SimField::MaxForce => self.max_force = value,
            SimField::TargetVelocity => self.target_velocity = value,
            SimField::TargetVelocityStrength => self.target_velocity_strength = value,
            SimField::LangevinGamma => self.langevin_gamma = value,
            SimField::TargetPressure => self.target_pressure = value,
            SimField::BarostatTau => self.barostat_tau = value,
            SimField::Compressibility => self.compressibility = value,
            // NaN and values below one stay invalid, so validation can report them.
            SimField::BarostatEvery => self.barostat_every = value.round() as u32,
            SimField::WallSigma => self.wall_sigma = value,
            SimField::WallEpsilon => self.wall_epsilon = value,
            SimField::CutoffR => self.cutoff_r = value,
            SimField::CutoffD => self.cutoff_d = value,
            SimField::MinGridSize => self.min_grid_size = value,
            SimField::PassesPerFrame => {
                let cur = self.passes_per_frame;
                let clamped = if value.is_nan() {
                    cur
                } else {
                    value.clamp(1.0, MAX_PASSES_PER_FRAME as f32) as u32
                };
                self.passes_per_frame = clamped.clamp(1, MAX_PASSES_PER_FRAME);
            }
            SimField::ConversionRate => self.conversion_rate = value.max(0.0) as u32,
        }
    }

    pub(super) fn field(&self, field: SimField) -> Option<f32> {
        Some(match field {
            SimField::Count => self.count as f32,
            SimField::InitTemperature => return self.init_temperature,
            SimField::SizeX => self.size.width,
            SimField::SizeY => self.size.height,
            SimField::SizeZ => self.size.depth,
            SimField::Dt => self.dt,
            SimField::MaxVelocity => self.max_velocity,
            SimField::MaxForce => self.max_force,
            SimField::TargetVelocity => self.target_velocity,
            SimField::TargetVelocityStrength => self.target_velocity_strength,
            SimField::LangevinGamma => self.langevin_gamma,
            SimField::TargetPressure => self.target_pressure,
            SimField::BarostatTau => self.barostat_tau,
            SimField::Compressibility => self.compressibility,
            SimField::BarostatEvery => self.barostat_every as f32,
            SimField::WallSigma => self.wall_sigma,
            SimField::WallEpsilon => self.wall_epsilon,
            SimField::CutoffR => self.cutoff_r,
            SimField::CutoffD => self.cutoff_d,
            SimField::MinGridSize => self.min_grid_size,
            SimField::PassesPerFrame => self.passes_per_frame as f32,
            SimField::ConversionRate => self.conversion_rate as f32,
        })
    }
}

/// The scalar setting that a parameter path `simulation.*` names.
fn sim_field_of(path: &str) -> Option<SimField> {
    let field = path.strip_prefix("simulation.")?;
    (!field.contains('.')).then(|| parse_sim_field(field))?
}

impl SimSettingsOverrides {
    /// The typed override that shares its setting with a parameter path.
    fn value(&self, field: SimField) -> Option<f32> {
        match field {
            SimField::Dt => self.dt,
            SimField::MaxVelocity => self.max_velocity,
            SimField::MaxForce => self.max_force,
            SimField::TargetVelocity => self.target_velocity,
            SimField::TargetVelocityStrength => self.target_velocity_strength,
            SimField::LangevinGamma => self.langevin_gamma,
            SimField::TargetPressure => self.target_pressure,
            SimField::BarostatTau => self.barostat_tau,
            SimField::Compressibility => self.compressibility,
            SimField::BarostatEvery => self.barostat_every.map(|v| v as f32),
            SimField::WallSigma => self.wall_sigma,
            SimField::WallEpsilon => self.wall_epsilon,
            SimField::CutoffR => self.cutoff_r,
            SimField::CutoffD => self.cutoff_d,
            SimField::PassesPerFrame => self.passes_per_frame.map(|v| v as f32),
            _ => None,
        }
    }

    fn clear(&mut self, field: SimField) {
        match field {
            SimField::Dt => self.dt = None,
            SimField::MaxVelocity => self.max_velocity = None,
            SimField::MaxForce => self.max_force = None,
            SimField::TargetVelocity => self.target_velocity = None,
            SimField::TargetVelocityStrength => self.target_velocity_strength = None,
            SimField::LangevinGamma => self.langevin_gamma = None,
            SimField::TargetPressure => self.target_pressure = None,
            SimField::BarostatTau => self.barostat_tau = None,
            SimField::Compressibility => self.compressibility = None,
            SimField::BarostatEvery => self.barostat_every = None,
            SimField::WallSigma => self.wall_sigma = None,
            SimField::WallEpsilon => self.wall_epsilon = None,
            SimField::CutoffR => self.cutoff_r = None,
            SimField::CutoffD => self.cutoff_d = None,
            SimField::PassesPerFrame => self.passes_per_frame = None,
            _ => {}
        }
    }
}

impl RuntimeOverrides {
    fn sim_field_param_value(&self, target: SimField) -> Option<f32> {
        // Iterate in reverse to match `apply_overrides`, where later entries in `BTreeMap` win.
        let mut entries = self.params.iter().rev();
        entries.find_map(|(path, &value)| (sim_field_of(path) == Some(target)).then_some(value))
    }

    /// Overridden `(target_velocity, target_velocity_strength)`.
    pub(super) fn thermostat_targets(&self) -> (Option<f32>, Option<f32>) {
        (
            self.sim_field_param_value(SimField::TargetVelocity)
                .or(self.sim.target_velocity),
            self.sim_field_param_value(SimField::TargetVelocityStrength)
                .or(self.sim.target_velocity_strength),
        )
    }

    /// The thermostat targets alone. A configuration that already contains all overrides still
    /// needs these, because they also take the place of an annealing schedule.
    pub fn thermostat_only(&self) -> Self {
        let mut kept = Self::default();
        (kept.sim.target_velocity, kept.sim.target_velocity_strength) = self.thermostat_targets();
        kept
    }

    /// Edits the typed settings. An entry of `params` for an edited setting is dropped, because
    /// it would win over the new value.
    pub fn edit_sim(&mut self, edit: impl FnOnce(&mut SimSettingsOverrides)) {
        let before = self.sim.clone();
        edit(&mut self.sim);
        let after = &self.sim;
        self.params.retain(|path, _| {
            sim_field_of(path).is_none_or(|field| before.value(field) == after.value(field))
        });
    }

    /// Sets a parameter and drops a typed override of the same setting. Removing the parameter
    /// again then restores the configured value.
    pub fn set_param(&mut self, path: &str, value: f32) {
        if let Some(field) = sim_field_of(path) {
            self.sim.clear(field);
        }
        self.params.insert(path.to_string(), value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_edit_of_a_setting_wins_and_reset_restores_the_file() {
        let base = crate::SimulationConfig::default();
        let pressure = |o: &RuntimeOverrides| base.apply_overrides(o).simulation.target_pressure;
        let path = "simulation.targetPressure";
        let mut overrides = RuntimeOverrides::default();
        overrides.set_param("simulation.dT", 0.001);
        overrides.set_param(path, 2.0);
        assert_eq!(pressure(&overrides), 2.0);
        overrides.edit_sim(|sim| sim.target_pressure = Some(3.0));
        assert_eq!(pressure(&overrides), 3.0);
        overrides.set_param(path, 4.0);
        assert_eq!(pressure(&overrides), 4.0);
        overrides.params.remove(path);
        assert_eq!(pressure(&overrides), base.simulation.target_pressure);
        overrides.set_param("simulation.passesPerFrame", 40.0);
        overrides.edit_sim(|sim| sim.passes_per_frame = Some(5));
        assert_eq!(
            base.apply_overrides(&overrides).simulation.passes_per_frame,
            5
        );
        // Other settings are left alone.
        overrides.edit_sim(|sim| sim.target_velocity = Some(1.0));
        assert_eq!(base.apply_overrides(&overrides).simulation.dt, 0.001);
    }
}
