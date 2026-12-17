use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::Serialize;

mod compare;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PAdjustMethod {
    /// Holm-Bonferroni step-down family-wise error rate adjustment
    Holm,
    /// Benjamini-Hochberg step-up false discovery rate adjustment
    Bh,
}

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Sweep output directory containing sweep_summary.json
    folder: PathBuf,
    #[arg(long)]
    baseline: usize,
    /// Candidate condition index to compare against baseline (repeatable)
    #[arg(long = "candidate", conflicts_with = "all_conditions")]
    candidate: Vec<usize>,
    /// Compare every non-baseline condition in sweep_summary.json against baseline
    #[arg(long, conflicts_with = "candidate")]
    all_conditions: bool,
    /// Dot-separated scalar path in each run's JSON summary (repeatable)
    #[arg(long = "metric", required = true)]
    metric: Vec<String>,
    /// Write JSON report to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// Exit non-zero after writing the report if any compared run has caveats
    #[arg(long)]
    fail_on_caveats: bool,
    /// Multiple-testing adjustment method for batch comparisons
    #[arg(long, value_enum, default_value_t = PAdjustMethod::Holm)]
    p_adjust: PAdjustMethod,
}

pub fn run(args: Args) -> Result<()> {
    let (report, caveats) = compare::compare(&args)?;
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(ref path) = args.out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(writer, "{rendered}")?;
        writer.flush()?;
    } else {
        println!("{rendered}");
    }
    if args.fail_on_caveats && caveats.has_caveats {
        bail!(
            "caveats detected in {} flagged run(s); inspect the caveats field in the report",
            caveats.flagged_runs.len()
        );
    }
    Ok(())
}
