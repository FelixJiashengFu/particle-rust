use super::common::{
    parse_frame_selector, AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, ConfigSourceArgs,
    FrameSelector, MaterialsCliArgs, WindowFractionArgs, MAX_IMAGE_DIMENSION,
};
use clap::Args;
use std::path::PathBuf;

/// Options for runs that go on after a crash or a time limit.
#[derive(Debug, Clone, Default, Args)]
pub struct RestartArgs {
    /// Save the complete state of the run to this file, from which `--resume` continues it
    #[arg(long, value_name = "PATH")]
    pub checkpoint: Option<PathBuf>,

    /// Save it every K steps (default: about every 5 minutes)
    #[arg(
        long,
        value_name = "K",
        requires = "checkpoint",
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub checkpoint_every: Option<u64>,

    /// Continue from the `--checkpoint` file, or start from the beginning if there is none yet.
    /// Repeat the command of the interrupted run. A larger `--steps` extends the run
    #[arg(long, requires = "checkpoint")]
    pub resume: bool,

    /// Replace the trajectory and the checkpoint that an earlier run left at these paths
    #[arg(long, conflicts_with = "resume")]
    pub overwrite: bool,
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

    /// Start from a saved Extended XYZ frame: its particles, box, velocities and step replace the
    /// configured start
    #[arg(long, value_name = "XYZ")]
    pub start_from: Option<PathBuf>,

    /// Frame of the `--start-from` file: 0-based index or `last`
    #[arg(
        long,
        value_name = "INDEX|last",
        default_value_t = FrameSelector::Last,
        value_parser = parse_frame_selector,
        requires = "start_from"
    )]
    pub start_frame: FrameSelector,

    #[command(flatten)]
    pub restart: RestartArgs,

    /// Export Extended XYZ trajectory/snapshot path. An existing file is kept unless `--overwrite`
    /// is given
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

    /// Export contact mixing pairs CSV path
    #[arg(long, value_name = "PATH")]
    pub out_mixing: Option<PathBuf>,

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

    /// Inclusive lower simulation step bound
    #[arg(long)]
    pub start_step: Option<u64>,

    /// Inclusive upper simulation step bound
    #[arg(long)]
    pub stop_step: Option<u64>,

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

    /// Export contact mixing pairs CSV path
    #[arg(long, value_name = "PATH")]
    pub out_mixing: Option<PathBuf>,

    /// Export complete analytics bundle directory (manifest.json, summary.json, and all curve CSVs)
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,

    /// Embed raw curve arrays directly inside summary.json under "curves"
    #[arg(long, default_value_t = false)]
    pub include_curves: bool,

    /// Optional deterministic PRNG seed recorded in provenance (default: 0)
    #[arg(long)]
    pub seed: Option<u64>,

    /// Optional simulation parameter override recorded in provenance (repeatable: `PATH=VALUE`)
    #[arg(long = "set", value_name = "PATH=VALUE")]
    pub set: Vec<String>,

    #[command(flatten)]
    pub analysis: WindowFractionArgs,

    #[command(flatten)]
    pub analytics: AnalyticsCliArgs,

    #[command(flatten)]
    pub materials: MaterialsCliArgs,
}

impl Default for AnalyzeArgs {
    fn default() -> Self {
        Self {
            trajectory: PathBuf::new(),
            config: None,
            preset: None,
            frame: FrameSelector::Last,
            start_step: None,
            stop_step: None,
            out_csv: None,
            out_json: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_mixing: None,
            out_dir: None,
            include_curves: false,
            seed: None,
            set: Vec::new(),
            analysis: WindowFractionArgs::default(),
            analytics: AnalyticsCliArgs::default(),
            materials: MaterialsCliArgs::default(),
        }
    }
}
