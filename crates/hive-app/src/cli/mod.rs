mod common;
mod gui;
mod render;
mod run;
mod sweep;
#[cfg(test)]
mod tests;
pub use self::common::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, ConfigSourceArgs, FrameSelector,
    MaterialsCliArgs,
};
pub use self::gui::GuiArgs;
pub use self::render::RenderArgs;
pub use self::run::{AnalyzeArgs, RunArgs};
pub use self::sweep::{CompareArgs, CompareSortBy, SweepArgs};
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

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
pub struct ValidateArgs {
    /// One or more YAML simulation files to parse and validate
    #[arg(value_name = "CONFIG_YML", required = true)]
    pub configs: Vec<PathBuf>,
}
