//! Report data shared by the fluid studies, and the finished output directory.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hive_analytics::fluid::Estimate;
use hive_core::{serialize_yaml_config, SimulationConfig};
use serde::Serialize;

use crate::export_helpers::save_xyz;
use crate::headless::SimBackend;
use crate::study_bundle::{publish_staged_dir, seal_bundle};

const HTML: &str = include_str!("report.html");

/// English and Chinese wording of one report item.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Text {
    pub en: String,
    pub zh: String,
}

pub fn text(en: impl Into<String>, zh: impl Into<String>) -> Text {
    Text {
        en: en.into(),
        zh: zh.into(),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Quantity {
    pub symbol: String,
    pub name: Text,
    pub estimate: Estimate,
    pub note: Option<Text>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Line {
    pub label: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Half width of a band around the line.
    pub band: Option<Vec<f64>>,
    pub faint: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Chart {
    pub title: Text,
    pub x: Text,
    pub y: Text,
    pub lines: Vec<Line>,
    /// A vertical line with its meaning.
    pub mark: Option<(f64, Text)>,
}

/// Numbers of every run. Seeds are names and keep all their digits.
#[derive(Debug, Clone, Serialize)]
pub struct Table {
    pub columns: Vec<Text>,
    pub rows: Vec<(String, Vec<f64>)>,
}

/// Everything a reader sees. The same data feeds the HTML page and the terminal.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub title: Text,
    pub subtitle: String,
    pub quantities: Vec<Quantity>,
    pub warnings: Vec<Text>,
    pub charts: Vec<Chart>,
    pub runs: Table,
    pub method: Text,
}

impl Report {
    pub fn print(&self) {
        println!("\n{} · {}", self.title.en, self.subtitle);
        for q in &self.quantities {
            let note = q.note.as_ref().map_or("", |n| n.en.as_str());
            println!(
                "  {:<28} {:<10} {} {note}",
                q.name.en,
                q.symbol,
                with_error(&q.estimate)
            );
        }
        for warning in &self.warnings {
            eprintln!("Warning: {}", warning.en);
        }
    }
}

/// Note for a study with too few independent runs.
pub fn few_runs() -> Text {
    text(
        "Fewer than four runs sample few starting states, and their spread is uncertain. Use at least eight.",
        "独立运行少于四次时，初始状态太少，误差估计不可靠，建议至少八次。",
    )
}

/// `value ± error`, with as many digits as two digits of the error support.
pub fn with_error(estimate: &Estimate) -> String {
    let Estimate { value, sem } = *estimate;
    if !(sem.is_finite() && sem > 0.0 && value.is_finite()) {
        return format!("{value:.6}");
    }
    let decimals = (1 - sem.log10().floor() as i32).clamp(0, 12) as usize;
    format!("{value:.decimals$} ± {sem:.decimals$}")
}

/// Averages neighbors until at most `limit` points remain, for plotting.
pub fn thinned(x: &[f64], y: &[f64], limit: usize) -> (Vec<f64>, Vec<f64>) {
    let size = x.len().div_ceil(limit).max(1);
    let mean = |values: &[f64]| -> Vec<f64> {
        values
            .chunks(size)
            .map(|c| c.iter().sum::<f64>() / c.len() as f64)
            .collect()
    };
    (mean(x), mean(y))
}

/// Files of a study, collected next to the final directory and moved there when complete.
pub struct Stage {
    dir: tempfile::TempDir,
    out: PathBuf,
}

impl Stage {
    pub fn new(out: &Path) -> Result<Self> {
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("Cannot create parent directory {}", parent.display()))?;
        Ok(Self {
            dir: tempfile::tempdir_in(parent)?,
            out: out.to_path_buf(),
        })
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// Saves the configuration that a run ended with.
    pub fn save_final_frame(&self, sim: &mut SimBackend<'_>, seed: u64) -> Result<()> {
        let (frame, _) = sim.snapshot_with_stats()?;
        let path = self.path(&format!("final_seed{seed}.xyz"));
        save_xyz(&path, &frame, sim.config(), None, None, false)
    }

    pub fn table<R: Serialize>(
        &self,
        name: &str,
        header: &[String],
        rows: impl IntoIterator<Item = R>,
    ) -> Result<()> {
        let mut writer = csv::WriterBuilder::new()
            .has_headers(false)
            .from_path(self.path(name))?;
        writer.write_record(header)?;
        for row in rows {
            writer.serialize(row)?;
        }
        writer.flush()?;
        Ok(())
    }

    /// Adds the summary, the configuration and the report, then publishes the directory.
    pub fn finish(
        self,
        cfg: &SimulationConfig,
        summary: &impl Serialize,
        report: &Report,
    ) -> Result<()> {
        let mut json = serde_json::to_string_pretty(summary)?;
        json.push('\n');
        fs::write(self.path("summary.json"), json)?;
        fs::write(self.path("config.yml"), serialize_yaml_config(cfg)?)?;
        let payload = serde_json::to_string(report)?.replace('<', "\\u003c");
        fs::write(
            self.path("index.html"),
            HTML.replace("__REPORT__", &payload),
        )?;
        seal_bundle(self.dir.path(), &report.title.en, &report.subtitle)?;
        publish_staged_dir(self.dir.path(), &self.out, false)?;
        println!("Report: {}", self.out.join("index.html").display());
        Ok(())
    }
}
