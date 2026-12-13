use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

use crate::export_helpers::{EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};
use crate::ui::i18n::UiLang;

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

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|_| format!("invalid positive integer `{s}`"))?;
    if v == 0 {
        return Err("value must be >= 1".to_string());
    }
    Ok(v)
}

/// Sort mode for `compare` observable rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum)]
pub enum CompareSortBy {
    /// Sort alphabetically by observable name (default)
    #[default]
    Name,
    /// Sort by descending |z_score|
    AbsZ,
    /// Sort by descending |delta|
    AbsDelta,
    /// Sort by descending |rel_delta|
    AbsRelDelta,
}

impl CompareSortBy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::AbsZ => "abs-z",
            Self::AbsDelta => "abs-delta",
            Self::AbsRelDelta => "abs-rel-delta",
        }
    }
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

fn parse_frame_selector(s: &str) -> Result<FrameSelector, String> {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("last") {
        return Ok(FrameSelector::Last);
    }
    trimmed
        .parse::<usize>()
        .map(FrameSelector::Index)
        .map_err(|_| format!("invalid frame `{s}` (expected a 0-based frame index or `last`)"))
}

/// Largest `--width` / `--height` accepted for rendered images (the GPU may cap it lower).
pub const MAX_IMAGE_DIMENSION: u32 = 16_384;

/// GUI interface language override.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LangChoice {
    Zh,
    En,
    Uk,
}

impl LangChoice {
    pub fn to_ui_lang(self) -> UiLang {
        match self {
            Self::Zh => UiLang::Zh,
            Self::En => UiLang::En,
            Self::Uk => UiLang::Uk,
        }
    }
}

/// Backend selection for `run` and `bench` subcommands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackendChoice {
    Gpu,
    Cpu,
}

/// Particle coloring modes supported by renderer and UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColorModeChoice {
    Type,
    Speed,
    Force,
    Energy,
    Neighbors,
    Cluster,
    Order,
}

impl ColorModeChoice {
    pub const ALL: [Self; 7] = [
        Self::Type,
        Self::Speed,
        Self::Force,
        Self::Energy,
        Self::Neighbors,
        Self::Cluster,
        Self::Order,
    ];

    pub const SCALAR_MODES: [Self; 5] = [
        Self::Speed,
        Self::Force,
        Self::Energy,
        Self::Neighbors,
        Self::Order,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Type => "Species Type",
            Self::Speed => "Speed |v|",
            Self::Force => "Force |F|",
            Self::Energy => "Potential Energy",
            Self::Neighbors => "Local Neighbors",
            Self::Cluster => "Cluster ID",
            Self::Order => "Order Parameter",
        }
    }

    pub fn to_gpu(self) -> hive_gpu::ColorMode {
        match self {
            Self::Type => hive_gpu::ColorMode::Type,
            Self::Speed => hive_gpu::ColorMode::Speed,
            Self::Force => hive_gpu::ColorMode::Force,
            Self::Energy => hive_gpu::ColorMode::PotentialEnergy,
            Self::Neighbors => hive_gpu::ColorMode::Neighbors,
            Self::Cluster => hive_gpu::ColorMode::Cluster,
            Self::Order => hive_gpu::ColorMode::OrderParam,
        }
    }
}

/// Scientific colormaps supported by renderer and UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ColormapChoice {
    Inferno,
    Viridis,
    Plasma,
    Magma,
    Turbo,
    Coolwarm,
}

impl ColormapChoice {
    pub const ALL: [Self; 6] = [
        Self::Inferno,
        Self::Viridis,
        Self::Plasma,
        Self::Magma,
        Self::Turbo,
        Self::Coolwarm,
    ];

    #[cfg(test)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Inferno => "Inferno",
            Self::Viridis => "Viridis",
            Self::Plasma => "Plasma",
            Self::Magma => "Magma",
            Self::Turbo => "Turbo",
            Self::Coolwarm => "Coolwarm",
        }
    }

    pub fn to_gpu(self) -> hive_gpu::Colormap {
        match self {
            Self::Inferno => hive_gpu::Colormap::Inferno,
            Self::Viridis => hive_gpu::Colormap::Viridis,
            Self::Plasma => hive_gpu::Colormap::Plasma,
            Self::Magma => hive_gpu::Colormap::Magma,
            Self::Turbo => hive_gpu::Colormap::Turbo,
            Self::Coolwarm => hive_gpu::Colormap::Coolwarm,
        }
    }
}

/// Camera view presets for CLI render and GUI toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CameraPresetChoice {
    Iso,
    Xy,
    Xz,
    Yz,
}

#[derive(Debug, Parser)]
#[command(
    name = "particle-hive-rs",
    version,
    about = "Next-generation GPU force-field & molecular dynamics simulator (wgpu + egui)",
    args_conflicts_with_subcommands = true
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,

    #[command(flatten)]
    pub gui: GuiArgs,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Launch the interactive Scientific Studio GUI (default when no subcommand is given)
    Gui(GuiArgs),
    /// Run a headless simulation and optionally export XYZ, CSV, JSON, or PNG
    Run(Box<RunArgs>),
    /// Analyze a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`) and export observables
    Analyze(Box<AnalyzeArgs>),
    /// Run a deterministic multi-seed parameter sweep and export aggregated statistics
    Sweep(Box<SweepArgs>),
    /// Compare sweep conditions by matched seed with caveat auditing and multiple-testing adjustment
    PairedSweep(crate::paired_sweep::Args),
    /// Analyze HIVE trajectories (periodic CSV analyses or full analytics bundles)
    #[command(subcommand)]
    Trajectory(crate::trajectory::Analysis),
    /// Compare two ensembles of summary JSON runs and report observable deltas
    Compare(CompareArgs),
    /// Benchmark GPU or CPU simulation throughput across particle counts
    Bench(BenchArgs),
    /// Run a simulation and render a high-resolution PNG via the offscreen 3D pipeline
    Render(RenderArgs),
    /// Parse and validate one or more YAML simulation configuration files
    Validate(ValidateArgs),
    /// Compare matched seeds and export shell measurements, local deformation and S(k)
    Lab(crate::lab::cli::Lab),
    /// Build an editable supercell with strain, vacancies or substitutions
    Crystal(crate::lab::cli::Crystal),
    /// List all built-in simulation presets
    Presets,
    /// List the 30 built-in themes (for `gui --theme` and `render --theme`)
    Themes,
}

#[derive(Debug, Clone, Default, Args)]
pub struct GuiArgs {
    /// Open the materials laboratory. Defaults to the graphene preset.
    #[arg(long)]
    pub lab: bool,

    /// Optional YAML configuration file to open at startup
    #[arg(value_name = "FILE_YML")]
    pub file: Option<PathBuf>,

    /// Built-in preset ID or substring to load at startup
    #[arg(long)]
    pub preset: Option<String>,

    /// Automatically exit cleanly after rendering N frames (for automated QA)
    #[arg(long, value_name = "N")]
    pub exit_after_frames: Option<u64>,

    /// Capture a PNG screenshot of the live GUI window before exiting
    #[arg(long, value_name = "PATH")]
    pub screenshot: Option<PathBuf>,

    /// Interface display language (`zh`, `en` or `uk`); defaults to the last session's, then the OS locale
    #[arg(long, value_enum)]
    pub lang: Option<LangChoice>,

    /// Ignore (and do not overwrite) the interface preferences saved by earlier sessions
    #[arg(long)]
    pub fresh: bool,

    /// Start with a theme (see `particle-hive-rs themes`), e.g. `rice_paper` or `nebula`
    #[arg(long, value_name = "ID")]
    pub theme: Option<String>,

    /// Start with a panel arrangement
    #[arg(long, value_enum)]
    pub layout: Option<LayoutChoice>,

    /// Open a part of the interface at startup (for screenshots and QA)
    #[arg(long, value_enum, hide = true)]
    pub ui_demo: Option<UiDemo>,
}

/// Panel arrangements for `--layout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LayoutChoice {
    Classic,
    Mirrored,
    BottomDrawer,
    StackedRight,
    Floating,
    Focus,
}

impl LayoutChoice {
    pub fn to_preset(self) -> crate::ui::panels::LayoutPreset {
        use crate::ui::panels::LayoutPreset as L;
        match self {
            Self::Classic => L::Classic,
            Self::Mirrored => L::Mirrored,
            Self::BottomDrawer => L::BottomDrawer,
            Self::StackedRight => L::StackedRight,
            Self::Floating => L::Floating,
            Self::Focus => L::Focus,
        }
    }
}

/// Interface states `--ui-demo` can open at startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum UiDemo {
    LabScan,
    Palette,
    Help,
    Analytics,
    Brush,
    Inspect,
    Appearance,
    Stats,
    Materials,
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

#[derive(Debug, Clone, Args)]
pub struct RunArgs {
    #[command(flatten)]
    pub source: ConfigSourceArgs,

    /// Number of simulation steps to advance
    #[arg(long, default_value_t = 1000)]
    pub steps: u64,

    /// Simulation execution backend
    #[arg(long, value_enum, default_value_t = BackendChoice::Gpu)]
    pub backend: BackendChoice,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Export Extended XYZ trajectory/snapshot path
    #[arg(long, value_name = "PATH")]
    pub out_xyz: Option<PathBuf>,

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

    /// Render final frame to PNG path
    #[arg(long, value_name = "PATH")]
    pub render_png: Option<PathBuf>,

    /// Output image width when `--render-png` is specified
    #[arg(long, default_value_t = 1280, value_parser = clap::value_parser!(u32).range(1..=MAX_IMAGE_DIMENSION as i64))]
    pub width: u32,

    /// Output image height when `--render-png` is specified
    #[arg(long, default_value_t = 720, value_parser = clap::value_parser!(u32).range(1..=MAX_IMAGE_DIMENSION as i64))]
    pub height: u32,

    /// Write an Extended XYZ frame every K steps (default: final frame only)
    #[arg(long, value_name = "K")]
    pub xyz_every: Option<u64>,

    /// Compute and include per-particle order and cluster columns on periodic `--xyz-every` frames
    #[arg(long, default_value_t = false)]
    pub xyz_include_analytics: bool,

    /// Override a simulation, species, or interaction parameter (repeatable: `PATH=VALUE`)
    #[arg(long = "set", value_name = "PATH=VALUE")]
    pub set: Vec<String>,

    #[command(flatten)]
    pub analysis: AnalysisWindowArgs,

    #[command(flatten)]
    pub analytics: AnalyticsCliArgs,

    #[command(flatten)]
    pub materials: MaterialsCliArgs,
}

#[derive(Debug, Clone, Args)]
pub struct AnalyzeArgs {
    /// Path to Extended XYZ trajectory file (plain `.xyz` or gzipped `.xyz.gz`)
    #[arg(value_name = "TRAJECTORY_XYZ")]
    pub trajectory: PathBuf,

    /// Optional YAML simulation configuration file for species colors, masses, and bond rules
    #[arg(long, value_name = "CONFIG_YML", conflicts_with = "preset")]
    pub config: Option<PathBuf>,

    /// Optional built-in preset ID for species colors, masses, and bond rules
    #[arg(long, conflicts_with = "config")]
    pub preset: Option<String>,

    /// Target frame index (0-based) or `last` for static observables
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
    pub analysis: AnalysisWindowArgs,

    #[command(flatten)]
    pub materials: MaterialsCliArgs,
}

#[derive(Debug, Clone, Args)]
pub struct SweepArgs {
    #[command(flatten)]
    pub source: ConfigSourceArgs,

    /// Repeatable parameter sweep axis with explicit comma-separated values: `PATH=V1,V2,...`
    #[arg(long = "param", value_name = "PATH=V1,V2,...")]
    pub params: Vec<String>,

    /// Repeatable linearly-spaced parameter sweep axis: `PATH=START:END:N`
    #[arg(long = "linspace", value_name = "PATH=START:END:N")]
    pub linspace: Vec<String>,

    /// Fixed parameter override applied to every run (repeatable: `PATH=VALUE`)
    #[arg(long = "set", value_name = "PATH=VALUE")]
    pub set: Vec<String>,

    /// Comma-separated deterministic PRNG seeds (e.g. `1,2,3`)
    #[arg(long, value_delimiter = ',', value_name = "S1,S2,...")]
    pub seeds: Option<Vec<u64>>,

    /// Number of sequential seeds starting from `--seed-start` (conflicts with `--seeds`)
    #[arg(long, value_name = "N", conflicts_with = "seeds")]
    pub seed_count: Option<usize>,

    /// Starting seed when `--seed-count` is used
    #[arg(long, default_value_t = 1)]
    pub seed_start: u64,

    /// Number of simulation steps per run
    #[arg(long, default_value_t = 1000)]
    pub steps: u64,

    /// Simulation execution backend (CPU runs in parallel with Rayon; GPU runs sequentially)
    #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
    pub backend: BackendChoice,

    /// Output directory for per-run summary JSONs, `sweep_summary.json`, and `sweep_table.csv`
    #[arg(long, value_name = "DIR")]
    pub out_dir: PathBuf,

    /// Also write per-run material morphology CSV files (`run_cXXX_sY_materials.csv`) into `--out-dir`
    #[arg(long, default_value_t = false)]
    pub out_materials: bool,

    /// Embed raw curve arrays directly inside each per-run summary JSON under "curves"
    #[arg(long, default_value_t = false)]
    pub include_curves: bool,

    /// Write a full per-run analytics bundle directory (`run_cXXX_sY/`) with curve CSVs and `manifest.json`
    #[arg(long, default_value_t = false)]
    pub out_bundles: bool,

    #[command(flatten)]
    pub materials: MaterialsCliArgs,

    #[command(flatten)]
    pub analytics: AnalyticsCliArgs,

    #[command(flatten)]
    pub analysis: AnalysisWindowArgs,
}

#[derive(Debug, Clone, Args)]
pub struct CompareArgs {
    /// Baseline summary JSON files or a sweep/run output directory
    #[arg(value_name = "BASELINE_PATH", required = true)]
    pub baseline: Vec<PathBuf>,

    /// Candidate summary JSON files or a sweep/run output directory
    #[arg(
        long = "against",
        value_name = "CANDIDATE_PATH",
        required_unless_present = "all_conditions",
        conflicts_with = "all_conditions",
        num_args = 1..
    )]
    pub against: Vec<PathBuf>,

    /// Condition index to select when baseline includes a multi-condition sweep directory
    #[arg(long, value_name = "INDEX")]
    pub baseline_condition: Option<usize>,

    /// Condition index to select when candidate includes a multi-condition sweep directory
    #[arg(long, value_name = "INDEX", conflicts_with = "all_conditions")]
    pub against_condition: Option<usize>,

    /// Explicitly allow pooling all conditions from a multi-condition sweep directory
    #[arg(long, default_value_t = false, conflicts_with = "all_conditions")]
    pub pool_conditions: bool,

    /// Compare every non-baseline condition in a sweep directory against `--baseline-condition` (default: 0)
    #[arg(long, default_value_t = false)]
    pub all_conditions: bool,

    /// Filter observables by case-insensitive substring or glob pattern (repeatable; matches any)
    #[arg(long = "filter", value_name = "PATTERN")]
    pub filter: Vec<String>,

    /// Sort order for displayed and exported observable rows
    #[arg(long, value_enum, default_value_t = CompareSortBy::Name)]
    pub sort_by: CompareSortBy,

    /// Limit displayed and exported rows to the top N after filtering and sorting
    #[arg(long, value_name = "N", value_parser = parse_positive_usize)]
    pub top: Option<usize>,

    /// Optional output path for JSON comparison report
    #[arg(long, value_name = "PATH")]
    pub out_json: Option<PathBuf>,

    /// Optional output path for CSV comparison table
    #[arg(long, value_name = "PATH")]
    pub out_csv: Option<PathBuf>,

    /// Optional output path for GitHub-flavored Markdown comparison table
    #[arg(long, value_name = "PATH")]
    pub out_md: Option<PathBuf>,
    /// Fail fast with a non-zero exit code when compatibility mismatches, drift, or non-canonical caveats are present
    #[arg(long, default_value_t = false)]
    pub strict: bool,
}

#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    /// Comma-separated particle counts to benchmark
    #[arg(
        long,
        value_delimiter = ',',
        default_values_t = [1000_u32, 10000, 50000, 100000]
    )]
    pub counts: Vec<u32>,

    /// Number of simulation steps per benchmark size
    #[arg(long, default_value_t = 300)]
    pub steps: u64,

    /// Simulation backend to benchmark
    #[arg(long, value_enum, default_value_t = BackendChoice::Gpu)]
    pub backend: BackendChoice,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Built-in preset ID to use as the benchmark system (defaults to 10_benchmark_100k)
    #[arg(long)]
    pub preset: Option<String>,
}

#[derive(Debug, Clone, Args)]
pub struct RenderArgs {
    /// Path to YAML simulation configuration file
    #[arg(value_name = "CONFIG_YML")]
    pub config: Option<PathBuf>,

    /// Optional YAML simulation configuration file (alternative to positional CONFIG_YML)
    #[arg(
        long = "config",
        value_name = "CONFIG_YML",
        conflicts_with_all = ["config", "preset"]
    )]
    pub config_file: Option<PathBuf>,

    /// Built-in preset ID (alternative to positional CONFIG_YML)
    #[arg(long, conflicts_with = "config")]
    pub preset: Option<String>,

    /// Render a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`) without stepping a simulation
    #[arg(long, value_name = "PATH", conflicts_with_all = ["steps", "set", "seed"])]
    pub from_xyz: Option<PathBuf>,

    /// Target frame index (0-based) or `last` when `--from-xyz` is set (default: `last`)
    #[arg(
        long,
        value_name = "INDEX|last",
        requires = "from_xyz",
        value_parser = parse_frame_selector
    )]
    pub frame: Option<FrameSelector>,

    /// Number of simulation steps to run before rendering
    #[arg(long, default_value_t = 500)]
    pub steps: u64,

    /// Output PNG file path
    #[arg(long, value_name = "PATH")]
    pub out: PathBuf,

    /// Output image width in pixels
    #[arg(long, default_value_t = 1440, value_parser = clap::value_parser!(u32).range(1..=MAX_IMAGE_DIMENSION as i64))]
    pub width: u32,

    /// Output image height in pixels
    #[arg(long, default_value_t = 900, value_parser = clap::value_parser!(u32).range(1..=MAX_IMAGE_DIMENSION as i64))]
    pub height: u32,

    /// Particle coloring mode
    #[arg(long, value_enum, default_value_t = ColorModeChoice::Type)]
    pub color_mode: ColorModeChoice,

    /// Scientific colormap used for scalar coloring modes
    #[arg(long, value_enum, default_value_t = ColormapChoice::Inferno)]
    pub colormap: ColormapChoice,

    /// Render dynamic covalent/hydrogen/weak bond cylinders
    #[arg(long, default_value_t = false)]
    pub bonds: bool,

    /// Deterministic PRNG seed
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Optional camera preset override (`iso`, `xy`, `xz`, `yz`)
    #[arg(long, value_enum)]
    pub camera: Option<CameraPresetChoice>,

    /// Scene backdrop: one flat colour, or the studio's gradient with a soft glow
    #[arg(long, value_enum, default_value_t = BackdropChoice::Solid)]
    pub backdrop: BackdropChoice,

    /// Draw the scene on a studio theme's backdrop instead (see `particle-hive-rs themes`)
    #[arg(long, value_name = "ID")]
    pub theme: Option<String>,

    /// Override a simulation, species, or interaction parameter (repeatable: `PATH=VALUE`)
    #[arg(long = "set", value_name = "PATH=VALUE")]
    pub set: Vec<String>,
}

/// Backdrop of headless renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BackdropChoice {
    Solid,
    Gradient,
}

impl BackdropChoice {
    pub fn to_gpu(self) -> hive_gpu::SceneBackground {
        match self {
            Self::Solid => hive_gpu::SceneBackground::Solid,
            Self::Gradient => hive_gpu::SceneBackground::studio(),
        }
    }
}

#[derive(Debug, Clone, Args)]
pub struct ValidateArgs {
    /// One or more YAML simulation files to parse and validate
    #[arg(value_name = "CONFIG_YML", required = true)]
    pub configs: Vec<PathBuf>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_and_run_dimensions_are_bounded() {
        for (cmd, extra) in [
            ("render", vec!["--out", "out.png"]),
            ("run", vec!["--render-png", "out.png"]),
        ] {
            for (w, ok) in [("0", false), ("1", true), ("16384", true), ("16385", false)] {
                let mut args = vec!["particle-hive-rs", cmd, "--width", w];
                args.extend(extra.iter().copied());
                assert_eq!(Cli::try_parse_from(&args).is_ok(), ok, "{cmd} --width {w}");
            }
            let mut args = vec!["particle-hive-rs", cmd, "--height", "20000"];
            args.extend(extra.iter().copied());
            assert!(Cli::try_parse_from(&args).is_err(), "{cmd} --height 20000");
        }
    }

    #[test]
    fn parse_default_gui_no_args() {
        let cli = Cli::try_parse_from(["particle-hive-rs"]).expect("parse empty");
        assert!(cli.command.is_none());
        assert!(cli.gui.file.is_none());
        assert!(cli.gui.preset.is_none());
    }

    #[test]
    fn parse_gui_subcommand_flags() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "gui",
            "--preset",
            "oled_host_guest",
            "--exit-after-frames",
            "20",
            "--screenshot",
            "docs/assets/studio_gui.png",
        ])
        .expect("parse gui");
        match cli.command {
            Some(Command::Gui(g)) => {
                assert_eq!(g.preset.as_deref(), Some("oled_host_guest"));
                assert_eq!(g.exit_after_frames, Some(20));
                assert_eq!(
                    g.screenshot,
                    Some(PathBuf::from("docs/assets/studio_gui.png"))
                );
                assert!(g.lang.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_gui_lang_override() {
        for (arg, lang) in [("zh", UiLang::Zh), ("en", UiLang::En), ("uk", UiLang::Uk)] {
            let cli = Cli::try_parse_from(["particle-hive-rs", "gui", "--lang", arg]).unwrap();
            let Some(Command::Gui(gui)) = cli.command else {
                panic!("expected the gui subcommand");
            };
            assert_eq!(gui.lang.unwrap().to_ui_lang(), lang);
            let cli = Cli::try_parse_from(["particle-hive-rs", "--lang", arg]).unwrap();
            assert_eq!(cli.gui.lang.unwrap().to_ui_lang(), lang);
        }
    }

    #[test]
    fn parse_run_subcommand_all_flags() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "presets/01_morse_liquids.yml",
            "--steps",
            "250",
            "--backend",
            "cpu",
            "--seed",
            "99",
            "--out-xyz",
            "out.xyz",
            "--out-csv",
            "thermo.csv",
            "--out-json",
            "summary.json",
            "--render-png",
            "frame.png",
            "--width",
            "1600",
            "--height",
            "900",
            "--xyz-every",
            "50",
            "--out-clusters",
            "clusters.csv",
            "--out-dir",
            "bundle_out",
            "--equilibration-discard",
            "0.25",
            "--msd-fit-skip",
            "0.4",
            "--include-curves",
        ])
        .expect("parse run");
        match cli.command {
            Some(Command::Run(r)) => {
                assert_eq!(
                    r.source.config,
                    Some(PathBuf::from("presets/01_morse_liquids.yml"))
                );
                assert_eq!(r.steps, 250);
                assert_eq!(r.backend, BackendChoice::Cpu);
                assert_eq!(r.seed, 99);
                assert_eq!(r.width, 1600);
                assert_eq!(r.height, 900);
                assert_eq!(r.xyz_every, Some(50));
                assert_eq!(r.analysis.thermo_every, None);
                assert_eq!(r.analysis.equilibration_discard, 0.25);
                assert_eq!(r.analysis.msd_fit_skip, 0.4);
                assert_eq!(r.out_dir, Some(PathBuf::from("bundle_out")));
                assert!(r.include_curves);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_run_thermo_every_flag() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "18_oled_host_guest",
            "--steps",
            "1000",
            "--xyz-every",
            "500",
            "--thermo-every",
            "5",
        ])
        .expect("parse run with thermo-every");
        match cli.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.source.preset.as_deref(), Some("18_oled_host_guest"));
                assert_eq!(r.steps, 1000);
                assert_eq!(r.xyz_every, Some(500));
                assert_eq!(r.analysis.thermo_every, Some(5));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_run_window_fractions_valid_and_invalid() {
        let cli_default =
            Cli::try_parse_from(["particle-hive-rs", "run", "--preset", "01_morse_liquids"])
                .expect("parse default window fractions");
        match cli_default.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.analysis.equilibration_discard, EXPORT_DISCARD);
                assert_eq!(r.analysis.msd_fit_skip, EXPORT_MSD_FIT_SKIP);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "01_morse_liquids",
            "--equilibration-discard",
            "0.0",
            "--msd-fit-skip",
            "0.9",
        ])
        .expect("parse boundary window fractions");
        match cli.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.analysis.equilibration_discard, 0.0);
                assert_eq!(r.analysis.msd_fit_skip, 0.9);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli2 = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "01_morse_liquids",
            "--equilibration-discard",
            "0.35",
            "--msd-fit-skip",
            "0.45",
        ])
        .expect("parse custom window fractions");
        match cli2.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.analysis.equilibration_discard, 0.35);
                assert_eq!(r.analysis.msd_fit_skip, 0.45);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        for bad in ["-0.1", "0.91", "1.0", "NaN", "inf", "-inf", "abc"] {
            assert!(
                Cli::try_parse_from([
                    "particle-hive-rs",
                    "run",
                    "--preset",
                    "01_morse_liquids",
                    &format!("--equilibration-discard={bad}"),
                ])
                .is_err(),
                "expected --equilibration-discard={bad} to fail"
            );
            assert!(
                Cli::try_parse_from([
                    "particle-hive-rs",
                    "run",
                    "--preset",
                    "01_morse_liquids",
                    &format!("--msd-fit-skip={bad}"),
                ])
                .is_err(),
                "expected --msd-fit-skip={bad} to fail"
            );
        }
    }

    #[test]
    fn parse_bench_defaults_and_custom() {
        let cli = Cli::try_parse_from(["particle-hive-rs", "bench"]).expect("parse bench");
        match cli.command {
            Some(Command::Bench(b)) => {
                assert_eq!(b.counts, vec![1000, 10000, 50000, 100000]);
                assert_eq!(b.steps, 300);
                assert_eq!(b.backend, BackendChoice::Gpu);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli2 = Cli::try_parse_from([
            "particle-hive-rs",
            "bench",
            "--counts",
            "500,2000",
            "--steps",
            "100",
            "--backend",
            "cpu",
        ])
        .expect("parse custom bench");
        match cli2.command {
            Some(Command::Bench(b)) => {
                assert_eq!(b.counts, vec![500, 2000]);
                assert_eq!(b.steps, 100);
                assert_eq!(b.backend, BackendChoice::Cpu);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_render_with_preset_or_file() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "render",
            "--preset",
            "19_oled_bilayer_interface",
            "--steps",
            "1500",
            "--out",
            "docs/assets/oled_interface.png",
            "--color-mode",
            "order",
            "--colormap",
            "viridis",
            "--bonds",
        ])
        .expect("parse render preset");
        match cli.command {
            Some(Command::Render(r)) => {
                assert!(r.config.is_none());
                assert_eq!(r.preset.as_deref(), Some("19_oled_bilayer_interface"));
                assert_eq!(r.steps, 1500);
                assert_eq!(r.width, 1440);
                assert_eq!(r.height, 900);
                assert_eq!(r.color_mode, ColorModeChoice::Order);
                assert_eq!(r.colormap, ColormapChoice::Viridis);
                assert!(r.bonds);
                assert_eq!(r.backdrop, BackdropChoice::Solid);
            }
            other => panic!("unexpected command: {other:?}"),
        }
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "render",
            "--preset",
            "07",
            "--out",
            "x.png",
            "--backdrop",
            "gradient",
        ])
        .expect("parse render backdrop");
        match cli.command {
            Some(Command::Render(r)) => assert_eq!(r.backdrop, BackdropChoice::Gradient),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_gui_fresh_and_hidden_demo() {
        let cli =
            Cli::try_parse_from(["particle-hive-rs", "gui", "--fresh", "--ui-demo", "palette"])
                .expect("parse gui flags");
        match cli.command {
            Some(Command::Gui(g)) => {
                assert!(g.fresh);
                assert_eq!(g.ui_demo, Some(UiDemo::Palette));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_validate_and_presets() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "validate",
            "presets/01_morse_liquids.yml",
            "presets/18_oled_host_guest.yml",
        ])
        .expect("parse validate");
        match cli.command {
            Some(Command::Validate(v)) => {
                assert_eq!(v.configs.len(), 2);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli2 = Cli::try_parse_from(["particle-hive-rs", "presets"]).expect("parse presets");
        assert!(matches!(cli2.command, Some(Command::Presets)));
    }

    #[test]
    fn parse_run_and_render_set_overrides() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "06_stillinger_weber_3d",
            "--set",
            "interactions.stillinger_weber.Si-Si-Si.lambda=30",
            "--set",
            "simulation.targetVelocity=2.0",
        ])
        .expect("parse run --set");
        match cli.command {
            Some(Command::Run(r)) => {
                assert_eq!(
                    r.set,
                    vec![
                        "interactions.stillinger_weber.Si-Si-Si.lambda=30",
                        "simulation.targetVelocity=2.0"
                    ]
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_r = Cli::try_parse_from([
            "particle-hive-rs",
            "render",
            "--preset",
            "01_morse_liquids",
            "--out",
            "frame.png",
            "--set",
            "simulation.cutoffR=3.5",
        ])
        .expect("parse render --set");
        match cli_r.command {
            Some(Command::Render(r)) => {
                assert_eq!(r.set, vec!["simulation.cutoffR=3.5"]);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_run_materials_flags() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "18_oled_host_guest",
            "--out-materials",
            "materials.csv",
            "--materials-species-a",
            "0",
            "--materials-species-b",
            "1",
            "--materials-cutoff",
            "2.25",
            "--materials-axis",
            "2",
            "--materials-bins",
            "32",
        ])
        .expect("parse run materials flags");
        match cli.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.out_materials, Some(PathBuf::from("materials.csv")));
                assert_eq!(r.materials.materials_species_a.as_deref(), Some("0"));
                assert_eq!(r.materials.materials_species_b.as_deref(), Some("1"));
                assert_eq!(r.materials.materials_cutoff, Some(2.25));
                assert_eq!(r.materials.materials_axis.as_deref(), Some("2"));
                assert_eq!(r.materials.materials_slabs, Some(32));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_sweep_and_compare_subcommands() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "06_stillinger_weber_3d",
            "--linspace",
            "interactions.stillinger_weber.Si-Si-Si.lambda=10:30:5",
            "--param",
            "simulation.targetVelocity=0.5,1.0",
            "--set",
            "simulation.count=64",
            "--seeds",
            "1,2,3",
            "--steps",
            "200",
            "--out-dir",
            "results/sw_sweep",
        ])
        .expect("parse sweep");
        match cli.command {
            Some(Command::Sweep(s)) => {
                assert_eq!(s.source.preset.as_deref(), Some("06_stillinger_weber_3d"));
                assert_eq!(
                    s.linspace,
                    vec!["interactions.stillinger_weber.Si-Si-Si.lambda=10:30:5"]
                );
                assert_eq!(s.params, vec!["simulation.targetVelocity=0.5,1.0"]);
                assert_eq!(s.set, vec!["simulation.count=64"]);
                assert_eq!(s.seeds, Some(vec![1, 2, 3]));
                assert_eq!(s.steps, 200);
                assert_eq!(s.out_dir, PathBuf::from("results/sw_sweep"));
                assert_eq!(s.analysis.thermo_every, None);
                assert_eq!(s.analysis.equilibration_discard, EXPORT_DISCARD);
                assert_eq!(s.analysis.msd_fit_skip, EXPORT_MSD_FIT_SKIP);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_sweep_win = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "18_oled_host_guest",
            "--out-dir",
            "results/oled_sweep",
            "--thermo-every",
            "10",
            "--stats-discard",
            "0.25",
            "--msd-fit-skip",
            "0.4",
        ])
        .expect("parse sweep with analysis window flags");
        match cli_sweep_win.command {
            Some(Command::Sweep(s)) => {
                assert_eq!(s.analysis.thermo_every, Some(10));
                assert_eq!(s.analysis.equilibration_discard, 0.25);
                assert_eq!(s.analysis.msd_fit_skip, 0.4);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        for bad in ["-0.1", "0.91", "1.0", "NaN", "inf", "-inf", "abc"] {
            assert!(
                Cli::try_parse_from([
                    "particle-hive-rs",
                    "sweep",
                    "--preset",
                    "18_oled_host_guest",
                    "--out-dir",
                    "results/oled_sweep",
                    &format!("--equilibration-discard={bad}"),
                ])
                .is_err(),
                "expected sweep --equilibration-discard={bad} to fail"
            );
            assert!(
                Cli::try_parse_from([
                    "particle-hive-rs",
                    "sweep",
                    "--preset",
                    "18_oled_host_guest",
                    "--out-dir",
                    "results/oled_sweep",
                    &format!("--msd-fit-skip={bad}"),
                ])
                .is_err(),
                "expected sweep --msd-fit-skip={bad} to fail"
            );
        }

        let cli_cmp = Cli::try_parse_from([
            "particle-hive-rs",
            "compare",
            "base1.json",
            "base2.json",
            "--against",
            "cand1.json",
            "cand2.json",
            "--out-json",
            "diff.json",
            "--out-csv",
            "diff.csv",
        ])
        .expect("parse compare");
        match cli_cmp.command {
            Some(Command::Compare(c)) => {
                assert_eq!(
                    c.baseline,
                    vec![PathBuf::from("base1.json"), PathBuf::from("base2.json")]
                );
                assert_eq!(
                    c.against,
                    vec![PathBuf::from("cand1.json"), PathBuf::from("cand2.json")]
                );
                assert_eq!(c.out_json, Some(PathBuf::from("diff.json")));
                assert_eq!(c.out_csv, Some(PathBuf::from("diff.csv")));
                assert_eq!(c.baseline_condition, None);
                assert_eq!(c.against_condition, None);
                assert!(!c.pool_conditions);
                assert!(!c.strict);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_cmp_cond = Cli::try_parse_from([
            "particle-hive-rs",
            "compare",
            "results/sweep",
            "--against",
            "results/sweep",
            "--baseline-condition",
            "0",
            "--against-condition",
            "2",
            "--pool-conditions",
            "--strict",
        ])
        .expect("parse compare with condition flags");
        match cli_cmp_cond.command {
            Some(Command::Compare(c)) => {
                assert_eq!(c.baseline, vec![PathBuf::from("results/sweep")]);
                assert_eq!(c.against, vec![PathBuf::from("results/sweep")]);
                assert_eq!(c.baseline_condition, Some(0));
                assert_eq!(c.against_condition, Some(2));
                assert!(c.pool_conditions);
                assert!(c.strict);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_run_and_sweep_materials_flags() {
        let cli_run = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "18_oled_host_guest",
            "--materials-species-a",
            "Host",
            "--materials-species-b",
            "Guest",
            "--materials-cutoff",
            "2.25",
            "--materials-axis",
            "z",
            "--materials-slabs",
            "32",
            "--out-materials",
            "mat.csv",
        ])
        .expect("parse run with materials flags");
        match cli_run.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.materials.materials_species_a.as_deref(), Some("Host"));
                assert_eq!(r.materials.materials_species_b.as_deref(), Some("Guest"));
                assert_eq!(r.materials.materials_cutoff, Some(2.25));
                assert_eq!(r.materials.materials_axis.as_deref(), Some("z"));
                assert_eq!(r.materials.materials_slabs, Some(32));
                assert_eq!(r.out_materials, Some(PathBuf::from("mat.csv")));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_sweep = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "18_oled_host_guest",
            "--materials-species-a",
            "0",
            "--materials-species-b",
            "1",
            "--materials-cutoff",
            "1.8",
            "--materials-axis",
            "y",
            "--materials-bins",
            "16",
            "--out-materials",
            "--out-dir",
            "results/oled_sweep",
        ])
        .expect("parse sweep with materials flags");
        match cli_sweep.command {
            Some(Command::Sweep(s)) => {
                assert_eq!(s.materials.materials_species_a.as_deref(), Some("0"));
                assert_eq!(s.materials.materials_species_b.as_deref(), Some("1"));
                assert_eq!(s.materials.materials_cutoff, Some(1.8));
                assert_eq!(s.materials.materials_axis.as_deref(), Some("y"));
                assert_eq!(s.materials.materials_slabs, Some(16));
                assert!(s.out_materials);
                assert!(!s.include_curves);
                assert!(!s.out_bundles);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_run_and_sweep_order_every_flag() {
        let cli_run = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "01_morse_liquids",
            "--thermo-every",
            "5",
            "--order-every",
            "10",
        ])
        .expect("parse run with --order-every");
        match cli_run.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.analysis.thermo_every, Some(5));
                assert_eq!(r.analysis.order_every, Some(10));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_sweep = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "01_morse_liquids",
            "--order-every",
            "20",
            "--out-dir",
            "results/sweep",
        ])
        .expect("parse sweep with --order-every");
        match cli_sweep.command {
            Some(Command::Sweep(s)) => {
                assert_eq!(s.analysis.order_every, Some(20));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_sweep_curve_and_bundle_flags() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "01_morse_liquids",
            "--out-dir",
            "results/sweep_curves",
            "--include-curves",
            "--out-bundles",
        ])
        .expect("parse sweep curve and bundle flags");
        match cli.command {
            Some(Command::Sweep(s)) => {
                assert!(s.include_curves);
                assert!(s.out_bundles);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_compare_filter_sort_top_md_and_all_conditions() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "compare",
            "results/sweep",
            "--all-conditions",
            "--baseline-condition",
            "1",
            "--filter",
            "order_parameters",
            "--filter",
            "*rdf_shells*",
            "--sort-by",
            "abs-z",
            "--top",
            "15",
            "--out-md",
            "report.md",
            "--out-json",
            "report.json",
            "--out-csv",
            "report.csv",
        ])
        .expect("parse compare --all-conditions");
        match cli.command {
            Some(Command::Compare(c)) => {
                assert_eq!(c.baseline, vec![PathBuf::from("results/sweep")]);
                assert!(c.against.is_empty());
                assert!(c.all_conditions);
                assert_eq!(c.baseline_condition, Some(1));
                assert_eq!(
                    c.filter,
                    vec!["order_parameters".to_string(), "*rdf_shells*".to_string()]
                );
                assert_eq!(c.sort_by, CompareSortBy::AbsZ);
                assert_eq!(c.top, Some(15));
                assert_eq!(c.out_md, Some(PathBuf::from("report.md")));
                assert_eq!(c.out_json, Some(PathBuf::from("report.json")));
                assert_eq!(c.out_csv, Some(PathBuf::from("report.csv")));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Verify all sort modes parse
        for (raw, expected) in [
            ("name", CompareSortBy::Name),
            ("abs-z", CompareSortBy::AbsZ),
            ("abs-delta", CompareSortBy::AbsDelta),
            ("abs-rel-delta", CompareSortBy::AbsRelDelta),
        ] {
            let cli_sort = Cli::try_parse_from([
                "particle-hive-rs",
                "compare",
                "a.json",
                "--against",
                "b.json",
                "--sort-by",
                raw,
            ])
            .expect("parse compare --sort-by");
            match cli_sort.command {
                Some(Command::Compare(c)) => assert_eq!(c.sort_by, expected),
                other => panic!("unexpected command: {other:?}"),
            }
        }

        // Reject missing --against when --all-conditions is not set
        assert!(Cli::try_parse_from(["particle-hive-rs", "compare", "results/sweep"]).is_err());

        // Reject --against alongside --all-conditions
        assert!(Cli::try_parse_from([
            "particle-hive-rs",
            "compare",
            "results/sweep",
            "--all-conditions",
            "--against",
            "other"
        ])
        .is_err());

        // Reject --top 0
        assert!(Cli::try_parse_from([
            "particle-hive-rs",
            "compare",
            "a.json",
            "--against",
            "b.json",
            "--top",
            "0"
        ])
        .is_err());
    }

    #[test]
    fn parse_run_and_sweep_analytics_flags() {
        let cli_run = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "07_ionic_nacl_crystal",
            "--rdf-r-max",
            "12.5",
            "--rdf-bins",
            "64",
            "--sq-q-points",
            "96",
            "--density-axis",
            "z",
            "--density-bins",
            "24",
            "--velocity-bins",
            "48",
            "--dbscan-radius",
            "3.25",
            "--dbscan-min-points",
            "4",
            "--dbscan-species",
            "Na,Cl",
            "--max-heavy-particles",
            "5000",
        ])
        .expect("parse run with analytics flags");
        match cli_run.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.analytics.rdf_r_max, Some(12.5));
                assert_eq!(r.analytics.rdf_bins, Some(64));
                assert_eq!(r.analytics.sq_q_points, Some(96));
                assert_eq!(r.analytics.density_axis.as_deref(), Some("z"));
                assert_eq!(r.analytics.density_bins, Some(24));
                assert_eq!(r.analytics.velocity_bins, Some(48));
                assert_eq!(r.analytics.dbscan_radius, Some(3.25));
                assert_eq!(r.analytics.dbscan_min_points, Some(4));
                assert_eq!(
                    r.analytics.dbscan_species,
                    Some(vec!["Na".to_string(), "Cl".to_string()])
                );
                assert_eq!(r.analytics.max_heavy_particles, Some(5000));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_sweep = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "07_ionic_nacl_crystal",
            "--rdf-r-max",
            "10.0",
            "--rdf-bins",
            "32",
            "--sq-q-points",
            "64",
            "--density-axis",
            "1",
            "--density-bins",
            "16",
            "--velocity-bins",
            "20",
            "--dbscan-radius",
            "2.8",
            "--dbscan-min-points",
            "5",
            "--dbscan-species",
            "0",
            "--dbscan-species",
            "1",
            "--max-heavy-particles",
            "10000",
            "--out-dir",
            "results/nacl_sweep",
        ])
        .expect("parse sweep with analytics flags");
        match cli_sweep.command {
            Some(Command::Sweep(s)) => {
                assert_eq!(s.analytics.rdf_r_max, Some(10.0));
                assert_eq!(s.analytics.rdf_bins, Some(32));
                assert_eq!(s.analytics.sq_q_points, Some(64));
                assert_eq!(s.analytics.density_axis.as_deref(), Some("1"));
                assert_eq!(s.analytics.density_bins, Some(16));
                assert_eq!(s.analytics.velocity_bins, Some(20));
                assert_eq!(s.analytics.dbscan_radius, Some(2.8));
                assert_eq!(s.analytics.dbscan_min_points, Some(5));
                assert_eq!(
                    s.analytics.dbscan_species,
                    Some(vec!["0".to_string(), "1".to_string()])
                );
                assert_eq!(s.analytics.max_heavy_particles, Some(10000));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_run_and_sweep_structural_flags() {
        let cli_run = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "19_oled_bilayer_interface",
            "--density-axis",
            "y",
            "--density-bins",
            "24",
            "--dbscan-radius",
            "2.5",
            "--dbscan-min-points",
            "4",
            "--dbscan-species",
            "HTL,ETL",
        ])
        .expect("parse run with structural flags");
        match cli_run.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.analytics.density_axis.as_deref(), Some("y"));
                assert_eq!(r.analytics.density_bins, Some(24));
                assert_eq!(r.analytics.dbscan_radius, Some(2.5));
                assert_eq!(r.analytics.dbscan_min_points, Some(4));
                assert_eq!(
                    r.analytics.dbscan_species,
                    Some(vec!["HTL".to_string(), "ETL".to_string()])
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_sweep = Cli::try_parse_from([
            "particle-hive-rs",
            "sweep",
            "--preset",
            "19_oled_bilayer_interface",
            "--density-axis",
            "2",
            "--density-bins",
            "16",
            "--dbscan-radius",
            "1.75",
            "--dbscan-min-points",
            "2",
            "--dbscan-species",
            "1",
            "--out-dir",
            "results/oled_structural_sweep",
        ])
        .expect("parse sweep with structural flags");
        match cli_sweep.command {
            Some(Command::Sweep(s)) => {
                assert_eq!(s.analytics.density_axis.as_deref(), Some("2"));
                assert_eq!(s.analytics.density_bins, Some(16));
                assert_eq!(s.analytics.dbscan_radius, Some(1.75));
                assert_eq!(s.analytics.dbscan_min_points, Some(2));
                assert_eq!(s.analytics.dbscan_species, Some(vec!["1".to_string()]));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_analyze_subcommand_and_frame_selector() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "analyze",
            "run.xyz.gz",
            "--out-dir",
            "./analysis",
            "--equilibration-discard",
            "0.3",
            "--msd-fit-skip",
            "0.2",
            "--include-curves",
        ])
        .expect("parse analyze defaults");
        match cli.command {
            Some(Command::Analyze(a)) => {
                assert_eq!(a.trajectory, PathBuf::from("run.xyz.gz"));
                assert!(a.config.is_none());
                assert!(a.preset.is_none());
                assert_eq!(a.frame, FrameSelector::Last);
                assert_eq!(a.out_dir, Some(PathBuf::from("./analysis")));
                assert_eq!(a.analysis.equilibration_discard, 0.3);
                assert_eq!(a.analysis.msd_fit_skip, 0.2);
                assert!(a.include_curves);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_frame = Cli::try_parse_from([
            "particle-hive-rs",
            "analyze",
            "run.xyz",
            "--preset",
            "18_oled_host_guest",
            "--frame",
            "12",
            "--out-json",
            "summary.json",
            "--out-rdf",
            "rdf.csv",
            "--materials-species-a",
            "Host",
            "--materials-species-b",
            "Guest",
        ])
        .expect("parse analyze with frame and preset");
        match cli_frame.command {
            Some(Command::Analyze(a)) => {
                assert_eq!(a.trajectory, PathBuf::from("run.xyz"));
                assert_eq!(a.preset.as_deref(), Some("18_oled_host_guest"));
                assert_eq!(a.frame, FrameSelector::Index(12));
                assert_eq!(a.out_json, Some(PathBuf::from("summary.json")));
                assert_eq!(a.out_rdf, Some(PathBuf::from("rdf.csv")));
                assert_eq!(a.materials.materials_species_a.as_deref(), Some("Host"));
                assert_eq!(a.materials.materials_species_b.as_deref(), Some("Guest"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // --config and --preset conflict on analyze
        assert!(Cli::try_parse_from([
            "particle-hive-rs",
            "analyze",
            "run.xyz",
            "--config",
            "cfg.yml",
            "--preset",
            "01_morse_liquids",
        ])
        .is_err());

        // Invalid --frame value is rejected
        assert!(
            Cli::try_parse_from(["particle-hive-rs", "analyze", "run.xyz", "--frame", "abc"])
                .is_err()
        );

        // FrameSelector::resolve checks bounds and prints frame count
        assert_eq!(FrameSelector::Last.resolve(5).unwrap(), 4);
        assert_eq!(FrameSelector::Index(2).resolve(5).unwrap(), 2);
        let err = FrameSelector::Index(5).resolve(5).unwrap_err().to_string();
        assert!(err.contains("5"), "expected frame count in error: {err}");
    }

    #[test]
    fn parse_render_from_xyz_and_conflicts() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "render",
            "--from-xyz",
            "run.xyz.gz",
            "--frame",
            "25",
            "--color-mode",
            "cluster",
            "--theme",
            "nebula",
            "--bonds",
            "--out",
            "frame25.png",
        ])
        .expect("parse render --from-xyz");
        match cli.command {
            Some(Command::Render(r)) => {
                assert_eq!(r.from_xyz, Some(PathBuf::from("run.xyz.gz")));
                assert_eq!(r.frame, Some(FrameSelector::Index(25)));
                assert_eq!(r.color_mode, ColorModeChoice::Cluster);
                assert_eq!(r.theme.as_deref(), Some("nebula"));
                assert!(r.bonds);
                assert_eq!(r.out, PathBuf::from("frame25.png"));
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_cfg = Cli::try_parse_from([
            "particle-hive-rs",
            "render",
            "--from-xyz",
            "run.xyz",
            "--config",
            "custom.yml",
            "--out",
            "out.png",
        ])
        .expect("parse render --from-xyz --config");
        match cli_cfg.command {
            Some(Command::Render(r)) => {
                assert_eq!(r.config_file, Some(PathBuf::from("custom.yml")));
                assert!(r.frame.is_none());
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Conflicting flag combinations must fail at parse time
        for bad_args in [
            vec![
                "particle-hive-rs",
                "render",
                "--from-xyz",
                "run.xyz",
                "--steps",
                "100",
                "--out",
                "out.png",
            ],
            vec![
                "particle-hive-rs",
                "render",
                "--from-xyz",
                "run.xyz",
                "--set",
                "simulation.count=32",
                "--out",
                "out.png",
            ],
            vec![
                "particle-hive-rs",
                "render",
                "--from-xyz",
                "run.xyz",
                "--seed",
                "99",
                "--out",
                "out.png",
            ],
            vec![
                "particle-hive-rs",
                "render",
                "--preset",
                "01_morse_liquids",
                "--frame",
                "0",
                "--out",
                "out.png",
            ],
            vec![
                "particle-hive-rs",
                "render",
                "--from-xyz",
                "run.xyz",
                "--config",
                "a.yml",
                "--preset",
                "01_morse_liquids",
                "--out",
                "out.png",
            ],
        ] {
            assert!(
                Cli::try_parse_from(&bad_args).is_err(),
                "expected conflicting render flags to fail: {bad_args:?}"
            );
        }
    }

    #[test]
    fn parse_run_xyz_include_analytics_flag() {
        let cli_default =
            Cli::try_parse_from(["particle-hive-rs", "run", "--preset", "01_morse_liquids"])
                .expect("parse run default");
        match cli_default.command {
            Some(Command::Run(r)) => assert!(!r.xyz_include_analytics),
            other => panic!("unexpected command: {other:?}"),
        }

        let cli_opt = Cli::try_parse_from([
            "particle-hive-rs",
            "run",
            "--preset",
            "01_morse_liquids",
            "--out-xyz",
            "traj.xyz",
            "--xyz-every",
            "10",
            "--xyz-include-analytics",
        ])
        .expect("parse run --xyz-include-analytics");
        match cli_opt.command {
            Some(Command::Run(r)) => {
                assert_eq!(r.xyz_every, Some(10));
                assert!(r.xyz_include_analytics);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn parse_trajectory_bundle_flags() {
        let cli = Cli::try_parse_from([
            "particle-hive-rs",
            "trajectory",
            "bundle",
            "run.xyz.gz",
            "--start-step",
            "10",
            "--stop-step",
            "200",
            "--config",
            "run.yml",
            "--equilibration-discard",
            "0.4",
            "--msd-fit-skip",
            "0.2",
            "--materials-species-a",
            "Host",
            "--materials-species-b",
            "Guest",
            "--materials-cutoff",
            "2.5",
            "--include-curves",
            "--out-dir",
            "./reanalyzed",
            "--out-json",
            "summary.json",
            "--out-csv",
            "thermo.csv",
            "--out-msd",
            "msd.csv",
            "--out-materials",
            "mat.csv",
        ])
        .expect("parse trajectory bundle");
        match cli.command {
            Some(Command::Trajectory(crate::trajectory::Analysis::Bundle(b))) => {
                assert_eq!(b.trajectory, PathBuf::from("run.xyz.gz"));
                assert_eq!(b.start_step, Some(10));
                assert_eq!(b.stop_step, Some(200));
                assert_eq!(b.config, Some(PathBuf::from("run.yml")));
                assert_eq!(b.analysis.equilibration_discard, 0.4);
                assert_eq!(b.analysis.msd_fit_skip, 0.2);
                assert_eq!(b.materials.materials_species_a.as_deref(), Some("Host"));
                assert_eq!(b.materials.materials_species_b.as_deref(), Some("Guest"));
                assert_eq!(b.materials.materials_cutoff, Some(2.5));
                assert!(b.include_curves);
                assert_eq!(b.out_dir, Some(PathBuf::from("./reanalyzed")));
                assert_eq!(b.out_json, Some(PathBuf::from("summary.json")));
                assert_eq!(b.out_csv, Some(PathBuf::from("thermo.csv")));
                assert_eq!(b.out_msd, Some(PathBuf::from("msd.csv")));
                assert_eq!(b.out_materials, Some(PathBuf::from("mat.csv")));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
