use std::path::PathBuf;

use anyhow::{bail, Result};
use clap::{Args, ValueEnum};

use crate::config_io::{load_config_source, LoadedConfig};
use crate::export_helpers::{EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};

/// Largest `--width` / `--height` accepted for rendered images (the GPU may cap it lower).
pub const MAX_IMAGE_DIMENSION: u32 = 16_384;

pub(crate) fn parse_window_fraction(s: &str) -> Result<f64, String> {
    let v: f64 = s
        .parse()
        .map_err(|_| format!("invalid floating-point value `{s}`"))?;
    if !v.is_finite() || !(0.0..=0.9).contains(&v) {
        return Err(format!(
            "value `{s}` must be a finite number in the range 0.0..=0.9"
        ));
    }
    Ok(if v == 0.0 { 0.0 } else { v })
}

/// Backend selection for `run` and `bench` subcommands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackendChoice {
    Gpu,
    Cpu,
}

/// Shared YAML configuration file or built-in preset selector.
#[derive(Debug, Clone, Default, Args)]
pub struct ConfigSourceArgs {
    /// Path to YAML simulation configuration file
    #[arg(value_name = "CONFIG_YML", conflicts_with = "preset")]
    pub config: Option<PathBuf>,

    /// Built-in preset ID (alternative to positional CONFIG_YML)
    #[arg(long)]
    pub preset: Option<String>,
}

impl ConfigSourceArgs {
    /// Loads the specified YAML file or preset, falling back to `default_preset` if neither is set.
    pub fn load_or_default(&self, default_preset: &str) -> Result<LoadedConfig> {
        load_config_source(
            self.config.as_deref(),
            self.preset.as_deref(),
            default_preset,
        )
    }

    /// Requires either `CONFIG_YML` or `--preset` to be specified, then loads the configuration.
    pub fn require_and_load(&self, command: &str, default_preset: &str) -> Result<LoadedConfig> {
        if self.config.is_none() && self.preset.is_none() {
            bail!("`{command}` requires either <CONFIG_YML> or --preset <id>.");
        }
        self.load_or_default(default_preset)
    }
}

/// Optional material morphology analysis parameters for `run` and `sweep`.
#[derive(Debug, Clone, Args, Default, PartialEq)]
pub struct MaterialsCliArgs {
    /// First species for material morphology (name or 0-based species index)
    #[arg(long, value_name = "SPECIES")]
    pub materials_species_a: Option<String>,

    /// Second species for material morphology (name or 0-based species index)
    #[arg(long, value_name = "SPECIES")]
    pub materials_species_b: Option<String>,

    /// Strict contact cutoff radius in reduced length units for material morphology
    #[arg(long, value_name = "R")]
    pub materials_cutoff: Option<f32>,

    /// Composition profile axis for material morphology (`x`, `y`, `z`, or `0`, `1`, `2`)
    #[arg(long, value_name = "AXIS")]
    pub materials_axis: Option<String>,

    /// Number of composition slabs for material morphology (2..=400)
    #[arg(long, alias = "materials-bins", value_name = "N")]
    pub materials_slabs: Option<usize>,
}

/// Shared sampling stride and analysis window options for headless `run` and `sweep`.
#[derive(Debug, Clone, Args)]
pub struct AnalysisWindowArgs {
    /// Sample thermodynamics every K steps for CSV/JSON statistics (default: ~400 samples)
    #[arg(long, value_name = "K")]
    pub thermo_every: Option<u64>,

    /// Fraction of thermodynamic history discarded as equilibration (0.0..=0.9)
    #[arg(
        long,
        alias = "stats-discard",
        value_name = "FRAC",
        default_value_t = EXPORT_DISCARD,
        value_parser = parse_window_fraction
    )]
    pub equilibration_discard: f64,

    /// Fraction of MSD time span skipped before fitting diffusion slope (0.0..=0.9)
    #[arg(
        long,
        value_name = "FRAC",
        default_value_t = EXPORT_MSD_FIT_SKIP,
        value_parser = parse_window_fraction
    )]
    pub msd_fit_skip: f64,
}

impl Default for AnalysisWindowArgs {
    fn default() -> Self {
        Self {
            thermo_every: None,
            equilibration_discard: EXPORT_DISCARD,
            msd_fit_skip: EXPORT_MSD_FIT_SKIP,
        }
    }
}
