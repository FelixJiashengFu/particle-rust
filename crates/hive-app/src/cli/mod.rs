mod common;
mod gui;
mod render;
mod run;
mod sweep;
#[cfg(test)]
mod tests;
pub use self::common::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, ConfigSourceArgs, FrameSelector,
    MaterialsCliArgs, WindowFractionArgs,
};
pub use self::gui::GuiArgs;
pub use self::render::RenderArgs;
pub use self::run::{AnalyzeArgs, RestartArgs, RunArgs};
pub use self::sweep::{CompareArgs, CompareSortBy, SweepArgs};
use clap::{Args, Parser, Subcommand};
use std::ffi::OsString;
use std::path::PathBuf;

/// Filters out macOS LaunchServices process serial number arguments (`-psn_0_...`)
/// while preserving argv[0] and all user-supplied flags.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn strip_macos_psn_args<I, S>(args: I) -> Vec<OsString>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut iter = args.into_iter().map(Into::into);
    let mut out = Vec::new();
    if let Some(program) = iter.next() {
        out.push(program);
    }
    for arg in iter {
        if arg.to_str().is_some_and(|s| s.starts_with("-psn_")) {
            continue;
        }
        out.push(arg);
    }
    out
}

/// Returns process arguments ready for `Cli::parse_from`, stripping macOS `-psn_*` launch flags.
pub fn sanitized_os_args() -> Vec<OsString> {
    #[cfg(target_os = "macos")]
    {
        strip_macos_psn_args(std::env::args_os())
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::env::args_os().collect()
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "particle-dance",
    version,
    about = "Particle/Dance · GPU molecular dynamics, materials analysis & molecular workbench",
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
    /// Analyze electrolysis, hydrogen adsorption, battery life or charge transport
    #[command(subcommand)]
    Energy(crate::energy::Command),
    /// Measure bulk properties of a fluid: equation of state, viscosity and diffusion
    #[command(subcommand)]
    Fluid(crate::fluid::Command),
    /// Reconstruct a one-dimensional free-energy profile from harmonic umbrella windows (WHAM)
    Umbrella(crate::umbrella::Args),
    /// Explore two collective variables and compare equilibrium region populations
    Landscape(Box<crate::landscape::Args>),
    /// Evaluate the bundled local cyclohexane neural potential or run isolated NVE
    Deepmd(crate::deepmd::Args),
    /// Benchmark GPU or CPU simulation throughput across particle counts
    Bench(BenchArgs),
    /// Run a simulation and render a high-resolution PNG via the offscreen 3D pipeline
    Render(RenderArgs),
    /// Parse and validate one or more YAML simulation configuration files
    Validate(ValidateArgs),
    /// Compare matched seeds and export shell measurements, local deformation and S(k)
    Lab(Box<crate::lab::cli::Lab>),
    /// Generate molecular conformers and optional ZAO embeddings with local ZAO Workbench
    Zao(crate::zao::Args),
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
        default_values_t = [1000_u32, 10000, 50000, 100000],
        value_parser = clap::value_parser!(u32).range(1..=hive_core::MAX_PARTICLE_COUNT as i64)
    )]
    pub counts: Vec<u32>,

    /// Number of simulation steps per benchmark size
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..))]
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
