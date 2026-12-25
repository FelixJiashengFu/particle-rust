use super::common::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, ConfigSourceArgs, MaterialsCliArgs,
};
use crate::experiment::{PrecisionTarget, Shard};
use clap::{Args, ValueEnum};
use std::path::PathBuf;

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|_| format!("invalid positive integer `{s}`"))?;
    if v == 0 {
        return Err("value must be >= 1".to_string());
    }
    Ok(v)
}

fn parse_positive_f64(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("`{s}` is not a positive number")),
    }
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

    /// Particle counts at constant density: the box grows with the count
    #[arg(long, value_delimiter = ',', value_name = "N1,N2,...", value_parser = clap::value_parser!(u32).range(1..))]
    pub sizes: Vec<u32>,

    /// Number of simulation steps per run
    #[arg(long, default_value_t = 1000)]
    pub steps: u64,

    /// Simulated time per run instead of `--steps`, so that different time steps can be compared
    #[arg(long, value_name = "T", conflicts_with = "steps", value_parser = parse_positive_f64)]
    pub time: Option<f64>,

    /// Simulation execution backend (CPU runs in parallel with Rayon; GPU runs sequentially)
    #[arg(long, value_enum, default_value_t = BackendChoice::Cpu)]
    pub backend: BackendChoice,

    /// Output directory for per-run summary JSONs, `sweep_summary.json`, and `sweep_table.csv`
    #[arg(long, value_name = "DIR")]
    pub out_dir: PathBuf,

    /// Continue an interrupted sweep, or start it if there is nothing to continue. Seeds may be added
    #[arg(long, default_value_t = false)]
    pub resume: bool,

    /// Publish the study even if runs failed, without the conditions they belong to
    #[arg(long, default_value_t = false)]
    pub allow_failures: bool,

    /// Runs to compute at the same time with the CPU backend [default: one per core]
    #[arg(long, value_name = "N", value_parser = parse_positive_usize)]
    pub jobs: Option<usize>,

    /// Compute only part K of N, for example on one of N machines. Put the parts together with `--reuse`
    #[arg(long, value_name = "K/N", conflicts_with_all = ["allow_failures", "target"])]
    pub shard: Option<Shard>,

    /// Take over matching runs of earlier sweeps or parts, and compute only what is missing
    #[arg(long, value_name = "DIR", num_args = 1..)]
    pub reuse: Vec<PathBuf>,

    /// Add seeds until the 95 % confidence interval of an observable is at most this wide on each side: `METRIC=HALF_WIDTH` or `METRIC=PERCENT%`
    #[arg(long, value_name = "METRIC=X", requires = "max_seeds")]
    pub target: Option<PrecisionTarget>,

    /// Largest number of seeds that `--target` may use
    #[arg(long, value_name = "N", requires = "target", value_parser = parse_positive_usize)]
    pub max_seeds: Option<usize>,

    /// Also write per-run material morphology CSV files (`run_cXXX_sY_materials.csv`) into `--out-dir`
    #[arg(long, default_value_t = false)]
    pub out_materials: bool,

    /// Embed raw curve arrays directly inside each per-run summary JSON under "curves"
    #[arg(long, default_value_t = false)]
    pub include_curves: bool,

    /// Write a full per-run analytics bundle directory (`run_cXXX_sY/`) with curve CSVs and `manifest.json`
    #[arg(long, default_value_t = false)]
    pub out_bundles: bool,

    /// Export canonical per-run gzipped Extended XYZ trajectories (`run_cXXX_sY.xyz.gz`) into `--out-dir`
    #[arg(long, default_value_t = false)]
    pub out_xyz: bool,

    /// Write an Extended XYZ frame every K steps when `--out-xyz` is enabled (default: final frame only)
    #[arg(long, value_name = "K")]
    pub xyz_every: Option<u64>,

    /// Compute and include per-particle order and cluster columns on periodic `--xyz-every` frames
    #[arg(long, default_value_t = false)]
    pub xyz_include_analytics: bool,

    #[command(flatten)]
    pub materials: MaterialsCliArgs,

    #[command(flatten)]
    pub analytics: AnalyticsCliArgs,

    #[command(flatten)]
    pub analysis: AnalysisWindowArgs,
}

impl Default for SweepArgs {
    fn default() -> Self {
        Self {
            source: ConfigSourceArgs::default(),
            params: Vec::new(),
            linspace: Vec::new(),
            set: Vec::new(),
            seeds: None,
            seed_count: None,
            seed_start: 1,
            sizes: Vec::new(),
            steps: 1000,
            time: None,
            backend: BackendChoice::Cpu,
            out_dir: PathBuf::new(),
            resume: false,
            allow_failures: false,
            jobs: None,
            shard: None,
            reuse: Vec::new(),
            target: None,
            max_seeds: None,
            out_materials: false,
            include_curves: false,
            out_bundles: false,
            out_xyz: false,
            xyz_every: None,
            xyz_include_analytics: false,
            materials: MaterialsCliArgs::default(),
            analytics: AnalyticsCliArgs::default(),
            analysis: AnalysisWindowArgs::default(),
        }
    }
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
    /// Exit non-zero when the runs are incompatible or carry a caveat: unstable, off the target temperature, drifting or not tested for drift, not converged, non-canonical
    #[arg(long, default_value_t = false)]
    pub strict: bool,
}
