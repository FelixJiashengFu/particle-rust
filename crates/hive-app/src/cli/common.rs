use crate::export_helpers::{EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};
use clap::{Args, ValueEnum};
use std::path::PathBuf;

/// Largest `--width` / `--height` accepted for rendered images (the GPU may cap it lower).
pub const MAX_IMAGE_DIMENSION: u32 = 16_384;

fn parse_window_fraction(s: &str) -> Result<f64, String> {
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

/// Target frame selector for trajectory-based CLI subcommands (`<INDEX|last>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FrameSelector {
    Index(usize),
    #[default]
    Last,
}

impl std::fmt::Display for FrameSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Index(idx) => write!(f, "{idx}"),
            Self::Last => f.write_str("last"),
        }
    }
}

impl FrameSelector {
    /// Resolves this selector against `frame_count`, returning an error that prints the valid
    /// frame count when an index is out of range.
    pub fn resolve(self, frame_count: usize) -> anyhow::Result<usize> {
        if frame_count == 0 {
            anyhow::bail!("Trajectory contains 0 frames.");
        }
        match self {
            Self::Last => Ok(frame_count - 1),
            Self::Index(idx) if idx < frame_count => Ok(idx),
            Self::Index(idx) => anyhow::bail!(
                "Frame index {idx} is out of range: trajectory has {frame_count} frame(s) (valid indices: 0..={})",
                frame_count - 1
            ),
        }
    }
}

pub(super) fn parse_frame_selector(s: &str) -> Result<FrameSelector, String> {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("last") {
        return Ok(FrameSelector::Last);
    }
    trimmed
        .parse::<usize>()
        .map(FrameSelector::Index)
        .map_err(|_| format!("invalid frame `{s}` (expected a 0-based frame index or `last`)"))
}

/// Backend selection for `run` and `bench` subcommands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackendChoice {
    Gpu,
    Cpu,
}

/// Shared positional `CONFIG_YML` and `--preset` config-source arguments.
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
    pub(crate) fn require_and_load(
        &self,
        command: &str,
        default_preset: &str,
    ) -> anyhow::Result<crate::config_io::LoadedConfig> {
        if self.is_empty() {
            anyhow::bail!("`{command}` requires either <CONFIG_YML> or --preset <id>.");
        }
        self.load(default_preset)
    }

    pub fn load(&self, default_preset: &str) -> anyhow::Result<crate::config_io::LoadedConfig> {
        crate::config_io::load_config_source(
            self.config.as_deref(),
            self.preset.as_deref(),
            default_preset,
        )
    }

    pub fn is_empty(&self) -> bool {
        self.config.is_none() && self.preset.is_none()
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

/// Optional analytics parameters for `run` and `sweep`.
#[derive(Debug, Clone, Args, Default, PartialEq)]
pub struct AnalyticsCliArgs {
    /// Maximum radial distance r_max for g(r) RDF calculation (> 0)
    #[arg(long, value_name = "R")]
    pub rdf_r_max: Option<f32>,

    /// Number of radial bins for g(r) RDF calculation (8..=2000)
    #[arg(long, value_name = "N")]
    pub rdf_bins: Option<usize>,

    /// Number of wavevector q points for static structure factor S(q) (16..=2000)
    #[arg(long, value_name = "N")]
    pub sq_q_points: Option<usize>,

    /// Slab axis for density profile (`x`, `y`, `z`, or `0`, `1`, `2`)
    #[arg(long, value_name = "AXIS")]
    pub density_axis: Option<String>,

    /// Number of slab bins for density profile (4..=400)
    #[arg(long, value_name = "N")]
    pub density_bins: Option<usize>,

    /// Number of speed histogram bins for velocity distribution (8..=512)
    #[arg(long, value_name = "N")]
    pub velocity_bins: Option<usize>,

    /// DBSCAN clustering neighborhood cutoff radius (> 0)
    #[arg(long, value_name = "R")]
    pub dbscan_radius: Option<f32>,

    /// DBSCAN minimum points per core neighborhood (>= 1)
    #[arg(long, value_name = "N")]
    pub dbscan_min_points: Option<usize>,

    /// Filter DBSCAN clustering to specific species (names or 0-based indices, comma-separated or repeatable)
    #[arg(long, value_delimiter = ',', value_name = "SPECIES")]
    pub dbscan_species: Option<Vec<String>>,

    /// Maximum particle count before omitting heavy O(N*k) analytics in export bundles
    #[arg(long, value_name = "N")]
    pub max_heavy_particles: Option<usize>,
}

/// Equilibration and MSD fit window fractions for trajectory post-analysis (`analyze`, `trajectory bundle`).
#[derive(Debug, Clone, Copy, Args)]
pub struct WindowFractionArgs {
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

impl Default for WindowFractionArgs {
    fn default() -> Self {
        Self {
            equilibration_discard: EXPORT_DISCARD,
            msd_fit_skip: EXPORT_MSD_FIT_SKIP,
        }
    }
}

/// Shared sampling stride and analysis window options for headless `run` and `sweep`.
#[derive(Debug, Clone, Args)]
pub struct AnalysisWindowArgs {
    /// Sample thermodynamics every K steps for CSV/JSON statistics (default: ~400 samples)
    #[arg(long, value_name = "K")]
    pub thermo_every: Option<u64>,

    /// Sample order-parameter history every K steps (default: decimated ~64 samples)
    #[arg(long, value_name = "K")]
    pub order_every: Option<u64>,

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

impl AnalysisWindowArgs {
    /// Extracts the equilibration and MSD fit window fractions for analytics parameter resolution.
    pub fn window_fractions(&self) -> WindowFractionArgs {
        WindowFractionArgs {
            equilibration_discard: self.equilibration_discard,
            msd_fit_skip: self.msd_fit_skip,
        }
    }
}

impl Default for AnalysisWindowArgs {
    fn default() -> Self {
        Self {
            thermo_every: None,
            order_every: None,
            equilibration_discard: EXPORT_DISCARD,
            msd_fit_skip: EXPORT_MSD_FIT_SKIP,
        }
    }
}

/// Shared offline trajectory analysis arguments flattened into both `analyze` and `trajectory bundle`.
#[derive(Debug, Clone, Args)]
pub struct OfflineTrajectoryArgs {
    /// Path to Extended XYZ trajectory file (plain `.xyz` or gzipped `.xyz.gz`)
    #[arg(value_name = "TRAJECTORY_XYZ")]
    pub trajectory: PathBuf,

    /// Optional YAML simulation configuration file for species colors, masses, ensemble, and bond rules
    #[arg(long, value_name = "CONFIG_YML", conflicts_with = "preset")]
    pub config: Option<PathBuf>,

    /// Optional built-in preset ID for species colors, masses, ensemble, and bond rules
    #[arg(long, conflicts_with = "config")]
    pub preset: Option<String>,

    /// Inclusive lower simulation step bound
    #[arg(long)]
    pub start_step: Option<u64>,

    /// Inclusive upper simulation step bound
    #[arg(long)]
    pub stop_step: Option<u64>,

    /// Target frame index (0-based within the filtered step window) or `last`
    #[arg(
        long,
        value_name = "INDEX|last",
        default_value_t = FrameSelector::Last,
        value_parser = parse_frame_selector
    )]
    pub frame: FrameSelector,

    /// Export thermodynamics time-series CSV path
    #[arg(long, value_name = "PATH")]
    pub out_csv: Option<PathBuf>,

    /// Export run summary JSON path
    #[arg(long, value_name = "PATH")]
    pub out_json: Option<PathBuf>,

    /// Export speed distribution and Maxwell-Boltzmann CSV path
    #[arg(long, value_name = "PATH")]
    pub out_speeds: Option<PathBuf>,

    /// Export radial distribution function g(r) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_rdf: Option<PathBuf>,

    /// Export mean-squared displacement MSD(t) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_msd: Option<PathBuf>,

    /// Export per-particle DBSCAN cluster assignments CSV path
    #[arg(long, value_name = "PATH")]
    pub out_clusters: Option<PathBuf>,

    /// Export static structure factor S(q) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_sq: Option<PathBuf>,

    /// Export slab density profile CSV path
    #[arg(long, value_name = "PATH")]
    pub out_density: Option<PathBuf>,

    /// Export material morphology slab table CSV path
    #[arg(long, value_name = "PATH")]
    pub out_materials: Option<PathBuf>,

    /// Export complete analytics bundle directory (manifest.json, summary.json, and all curve CSVs)
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,

    /// Embed raw curve arrays directly inside summary.json under "curves"
    #[arg(long, default_value_t = false)]
    pub include_curves: bool,

    #[command(flatten)]
    pub analysis: WindowFractionArgs,

    #[command(flatten)]
    pub analytics: AnalyticsCliArgs,

    #[command(flatten)]
    pub materials: MaterialsCliArgs,
}

#[cfg(test)]
impl OfflineTrajectoryArgs {
    pub fn for_trajectory(trajectory: PathBuf) -> Self {
        Self {
            trajectory,
            config: None,
            preset: None,
            start_step: None,
            stop_step: None,
            frame: FrameSelector::Last,
            out_csv: None,
            out_json: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_dir: None,
            include_curves: false,
            analysis: WindowFractionArgs::default(),
            analytics: AnalyticsCliArgs::default(),
            materials: MaterialsCliArgs::default(),
        }
    }
}
