use std::path::PathBuf;

use anyhow::Result;
use hive_analytics::sweep::compare_paired_sweep;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Sweep output directory containing sweep_summary.json
    folder: PathBuf,
    #[arg(long)]
    baseline: usize,
    #[arg(long)]
    candidate: usize,
    /// Dot-separated scalar path in each run's JSON summary
    #[arg(long)]
    metric: String,
}

pub fn run(args: Args) -> Result<()> {
    let report = compare_paired_sweep(&args.folder, args.baseline, args.candidate, &args.metric)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
