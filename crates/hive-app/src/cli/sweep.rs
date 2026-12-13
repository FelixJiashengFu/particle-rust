use std::path::PathBuf;

use clap::Args;

use super::common::{AnalysisWindowArgs, BackendChoice, ConfigSourceArgs, MaterialsCliArgs};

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

    #[command(flatten)]
    pub materials: MaterialsCliArgs,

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
        required = true,
        num_args = 1..
    )]
    pub against: Vec<PathBuf>,

    /// Condition index to select when baseline includes a multi-condition sweep directory
    #[arg(long, value_name = "INDEX")]
    pub baseline_condition: Option<usize>,

    /// Condition index to select when candidate includes a multi-condition sweep directory
    #[arg(long, value_name = "INDEX")]
    pub against_condition: Option<usize>,

    /// Explicitly allow pooling all conditions from a multi-condition sweep directory
    #[arg(long, default_value_t = false)]
    pub pool_conditions: bool,

    /// Optional output path for JSON comparison report
    #[arg(long, value_name = "PATH")]
    pub out_json: Option<PathBuf>,

    /// Optional output path for CSV comparison table
    #[arg(long, value_name = "PATH")]
    pub out_csv: Option<PathBuf>,
}
