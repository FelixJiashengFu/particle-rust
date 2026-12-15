use super::common::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, ConfigSourceArgs, MaterialsCliArgs,
    OfflineTrajectoryArgs, MAX_IMAGE_DIMENSION,
};
use clap::Args;
use std::path::PathBuf;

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
    #[command(flatten)]
    pub offline: OfflineTrajectoryArgs,
}
