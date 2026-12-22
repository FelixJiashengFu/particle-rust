//! Offline harmonic umbrella analysis, independent of the simulation backend.
mod bootstrap;
mod export;
mod results;
mod tools;
mod view;
pub use view::Panel;
#[cfg(test)]
mod tests;

use std::{io::Read, path::PathBuf};

use crate::ui::i18n::UiLang;
use anyhow::{ensure, Context, Result};
#[cfg(test)]
use hive_analytics::umbrella::solve;
use hive_analytics::umbrella::{solve_interruptible, Options, Window};
use serde::Serialize;
use std::sync::atomic::AtomicBool;

pub const SHORTCUT: &str = if cfg!(target_os = "macos") {
    "⇧⌘ U"
} else {
    "Ctrl+Shift+U"
};

pub(crate) fn tr(
    l: UiLang,
    en: &'static str,
    zh: &'static str,
    fr: &'static str,
    de: &'static str,
    uk: &'static str,
) -> &'static str {
    match l {
        UiLang::En => en,
        UiLang::Zh => zh,
        UiLang::Fr => fr,
        UiLang::De => de,
        UiLang::Uk => uk,
    }
}

#[derive(Debug, clap::Args)]
pub struct Args {
    /// Plain CSV with columns window,step,cv,center,kappa (kappa in kBT/unit²)
    input: PathBuf,
    /// Lower edge of first bin. No observations may be excluded.
    #[arg(long, allow_negative_numbers = true)]
    min: f64,
    /// Upper edge of last bin (inclusive)
    #[arg(long, allow_negative_numbers = true)]
    max: f64,
    /// Number of equal-width bins
    #[arg(long, default_value_t = 80)]
    bins: usize,
    /// Coordinate unit (metadata only). Use 1 for a dimensionless CV.
    #[arg(long, value_parser = ["nm", "angstrom", "1", "reduced"])]
    unit: String,
    /// Maximum absolute change in reduced offsets
    #[arg(long, default_value_t = 1e-9)]
    tolerance: f64,
    #[arg(long, default_value_t = 20000)]
    max_iterations: usize,
    /// Circular moving-block bootstrap replicates (50..1000). Off by default.
    #[arg(long, requires = "block_size", value_parser = clap::value_parser!(u32).range(50..=1000))]
    bootstrap: Option<u32>,
    /// Consecutive samples per block, after discard and any thinning
    #[arg(long, requires = "bootstrap")]
    block_size: Option<usize>,
    /// ChaCha8 seed for bootstrap resampling
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// New directory for offline HTML, CSV, JSON and checksums
    #[arg(long)]
    out: PathBuf,
}

#[derive(Serialize)]
struct Grid {
    label: String,
    first_step: u64,
    last_step: u64,
    stride: u64,
}

struct Input {
    windows: Vec<Window>,
    grids: Vec<Grid>,
    sha256: String,
}

fn valid_label(label: &str) -> bool {
    (1..=64).contains(&label.len())
        && label.bytes().enumerate().all(|(i, b)| {
            b.is_ascii_alphanumeric() || b == b'_' || (i != 0 && matches!(b, b'.' | b'-'))
        })
}

impl Input {
    fn read(source: impl Read) -> Result<Self> {
        const LIMIT: u64 = 64 * 1024 * 1024;
        let mut bytes = Vec::new();
        source.take(LIMIT + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= LIMIT as usize, "input exceeds 64 MiB");
        let mut lines = std::str::from_utf8(&bytes)?.lines();
        ensure!(
            lines.next() == Some("window,step,cv,center,kappa"),
            "expected window,step,cv,center,kappa"
        );
        let mut input = Self {
            windows: Vec::new(),
            grids: Vec::new(),
            sha256: crate::study_bundle::sha256_hex(&bytes),
        };
        for (row, line) in lines.enumerate() {
            ensure!(row < 1_000_000, "more than 1,000,000 observations");
            input
                .record(line)
                .with_context(|| format!("CSV line {}", row + 2))?;
        }
        ensure!(input.windows.len() >= 2, "need at least two windows");
        for w in &input.windows {
            ensure!(
                w.samples.len() >= 2,
                "need at least two samples in {}",
                w.label
            );
        }
        Ok(input)
    }

    fn record(&mut self, line: &str) -> Result<()> {
        let mut columns = line.split(',');
        let mut field = || columns.next().context("expected five columns");
        let label = field()?;
        ensure!(valid_label(label), "invalid window label");
        let step_str = field()?;
        ensure!(step_str.bytes().all(|b| b.is_ascii_digit()), "invalid step");
        let step = step_str.parse::<u64>()?;
        let cv = field()?.parse::<f64>()?;
        let center = field()?.parse::<f64>()?;
        let kappa = field()?.parse::<f64>()?;
        ensure!(columns.next().is_none(), "expected five columns");
        ensure!(
            cv.is_finite() && center.is_finite() && kappa.is_finite() && kappa > 0.0,
            "expected finite values and positive kappa"
        );
        if self.windows.last().is_none_or(|w| w.label != label) {
            ensure!(self.windows.len() < 256, "too many windows");
            ensure!(
                !self.windows.iter().any(|w| w.label == label),
                "split window {label}"
            );
            ensure!(
                self.windows.last().is_none_or(|w| center > w.center),
                "order windows by increasing center"
            );
            self.windows.push(Window {
                label: label.into(),
                center,
                kappa,
                samples: vec![cv],
            });
            self.grids.push(Grid {
                label: label.into(),
                first_step: step,
                last_step: step,
                stride: 0,
            });
        } else {
            let w = self.windows.last_mut().context("missing window")?;
            let grid = self.grids.last_mut().context("missing grid")?;
            ensure!(
                center == w.center && kappa == w.kappa,
                "restraint changed within {label}"
            );
            ensure!(step > grid.last_step, "non-increasing step in {label}");
            let stride = step - grid.last_step;
            ensure!(
                grid.stride == 0 || grid.stride == stride,
                "uneven step in {label}"
            );
            grid.stride = stride;
            grid.last_step = step;
            w.samples.push(cv);
        }
        Ok(())
    }
}

pub fn run(args: Args) -> Result<()> {
    compute(&args, &AtomicBool::new(false), true)
}

fn compute(args: &Args, cancel: &AtomicBool, verbose: bool) -> Result<()> {
    ensure!(
        args.out.symlink_metadata().is_err(),
        "output already exists"
    );
    let input = Input::read(std::fs::File::open(&args.input).context("opening umbrella CSV")?)?;
    let opt = Options {
        min: args.min,
        max: args.max,
        bins: args.bins,
        tolerance: args.tolerance,
        max_iterations: args.max_iterations,
    };
    let profile = solve_interruptible(&input.windows, opt, cancel)?;
    let intervals = args
        .bootstrap
        .zip(args.block_size)
        .map(|(n, block)| {
            bootstrap::estimate(&input.windows, opt, &profile, n, block, args.seed, cancel)
        })
        .transpose()?;
    let warnings = export::write(args, &input, &profile, intervals.as_ref())?;
    if !verbose {
        return Ok(());
    }
    println!(
        "WHAM: {} windows, {} iterations, residual {:.3e}. Report: {}",
        profile.windows.len(),
        profile.iterations,
        profile.residual,
        args.out.join("index.html").display()
    );
    for note in warnings {
        eprintln!("Warning: {note}");
    }
    Ok(())
}
