mod bundle;
mod contacts;
mod dynamics;
mod enrich;
pub(crate) mod mixing;
mod silicon;
mod structure_factor;
mod transport;

#[cfg(test)]
mod atomic_output_tests;
#[cfg(test)]
mod provenance_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use hive_analytics::replicates::{aggregate_scalars, PlateauWindow, ValidatedReplicates};
use hive_analytics::trajectory::{Fields, Trajectory};
use serde::Serialize;
use serde_json::{json, Value};

pub use self::bundle::BundleArgs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    Csv,
    Json,
    Html,
}

#[derive(Debug, Clone, clap::Args)]
pub struct Window {
    /// One or more periodic HIVE Extended XYZ files, optionally gzip compressed
    #[arg(required_unless_present = "sweep_dir", conflicts_with = "sweep_dir")]
    pub(super) trajectories: Vec<PathBuf>,
    /// Enrich an existing sweep output directory in place using its recorded per-run trajectories
    #[arg(long, value_name = "DIR", conflicts_with = "trajectories")]
    pub(super) sweep_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub(super) start_step: u64,
    #[arg(long)]
    pub(super) stop_step: Option<u64>,
    /// Write output to a file instead of stdout
    #[arg(long)]
    pub(super) out: Option<PathBuf>,
    /// Output format: csv (default), json, or html (mixing only)
    #[arg(long, value_enum, default_value_t = OutputFormat::Csv)]
    pub(super) format: OutputFormat,
    /// Prepend `# ` provenance comment lines before the CSV header
    #[arg(long)]
    pub(super) with_provenance: bool,
    /// Omit per-replicate curve arrays from JSON output
    #[arg(long)]
    pub(super) omit_curves: bool,
}

impl Default for Window {
    fn default() -> Self {
        Self {
            trajectories: Vec::new(),
            sweep_dir: None,
            start_step: 0,
            stop_step: None,
            out: None,
            format: OutputFormat::Csv,
            with_provenance: false,
            omit_curves: false,
        }
    }
}

impl Window {
    pub(super) fn read_single(&self, fields: Fields) -> Result<Trajectory> {
        ensure!(
            self.trajectories.len() == 1,
            "CSV output requires a single trajectory file; pass --format json for multiple replicates"
        );
        Trajectory::read(
            &self.trajectories[0],
            fields,
            self.start_step,
            self.stop_step,
        )
    }

    pub(super) fn read_all(&self, fields: Fields) -> Result<Vec<(PathBuf, Trajectory)>> {
        ensure!(
            !self.trajectories.is_empty(),
            "provide at least one trajectory path"
        );
        let mut loaded = Vec::with_capacity(self.trajectories.len());
        for path in &self.trajectories {
            let traj = Trajectory::read(path, fields, self.start_step, self.stop_step)
                .with_context(|| format!("failed to read trajectory {}", path.display()))?;
            loaded.push((path.clone(), traj));
        }
        Ok(loaded)
    }
}

#[derive(Debug, Clone, clap::Subcommand)]
pub enum Analysis {
    /// Measure contact mixing, pair enrichment and same-species domains over time
    Mixing(mixing::Args),
    /// [Deprecated: use `analyze`] Hydrate a saved Extended XYZ trajectory into standard summary.json and curve CSV bundles
    Bundle(Box<BundleArgs>),
    /// Continuous pair survival and endpoint contact probabilities
    ContactSurvival {
        #[command(flatten)]
        window: Window,
        #[arg(long)]
        tracer: String,
        #[arg(long)]
        site: String,
        #[arg(long)]
        cutoff: f64,
        /// Maximum lag in frames (default half the window)
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Collective and independent-ion displacements in a neutral cell
    ChargeTransport {
        #[command(flatten)]
        window: Window,
        #[arg(long, required = true, value_name = "SPECIES=Q")]
        charge: Vec<String>,
        /// Thermal energy in model units
        #[arg(long)]
        kbt: f64,
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Velocity autocorrelation and moments of unwrapped displacement
    TracerDynamics {
        #[command(flatten)]
        window: Window,
        #[arg(long)]
        species: String,
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Direct static S(k) from the periodic cell's nonzero reciprocal vectors
    StructureFactor {
        #[command(flatten)]
        window: Window,
        /// Use only these particles, including for normalization (default all)
        #[arg(long)]
        species: Option<String>,
        /// Maximum angular wavenumber, inclusive (default 6 × 2π / longest side)
        #[arg(long)]
        k_max: Option<f64>,
        /// Radial bins, empty bins omitted
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..=65536))]
        bins: u32,
        /// Write one row per ±k pair, retaining directional information
        #[arg(long, conflicts_with = "bins")]
        per_mode: bool,
    },
    /// Tetrahedral order, coordination and neighbor exchange in 3D
    SiliconOrder {
        #[command(flatten)]
        window: Window,
        #[arg(long, default_value = "Si")]
        species: String,
        #[arg(long, default_value_t = 2.8)]
        cutoff: f64,
        #[arg(long)]
        per_site: bool,
    },
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct ReplicateOutput {
    pub(super) path: String,
    pub(super) frames: usize,
    pub(super) scalars: BTreeMap<String, Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) curve: Option<Vec<Value>>,
}

pub(super) struct JsonSummaryMeta<'a> {
    pub(super) analysis: &'a str,
    pub(super) window: &'a Window,
    pub(super) validated: ValidatedReplicates,
    pub(super) params: Value,
    pub(super) plateau_window: Option<PlateauWindow>,
    pub(super) scalar_keys: &'a [&'a str],
}

pub(super) fn write_output(
    out: Option<&Path>,
    write_fn: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<()> {
    if let Some(path) = out {
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)
            .with_context(|| format!("create temporary file in {}", parent.display()))?;
        {
            let mut writer = BufWriter::new(&mut tmp);
            write_fn(&mut writer)?;
            writer.flush()?;
        }
        tmp.persist(path)
            .map_err(|err| err.error)
            .with_context(|| format!("publish output {}", path.display()))?;
    } else {
        let mut writer = BufWriter::new(io::stdout().lock());
        write_fn(&mut writer)?;
        writer.flush()?;
    }
    Ok(())
}

fn sanitize_csv_comment_value(raw: &str) -> String {
    let mut sanitized = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\n' => sanitized.push_str("\\n"),
            '\r' => sanitized.push_str("\\r"),
            '\t' => sanitized.push_str("\\t"),
            '\0' => sanitized.push_str("\\0"),
            c if c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') => {
                sanitized.extend(c.escape_unicode());
            }
            c => sanitized.push(c),
        }
    }
    sanitized
}

pub(super) fn write_csv_provenance(
    out: &mut (impl Write + ?Sized),
    subcommand: &str,
    window: &Window,
    params: &str,
) -> Result<()> {
    if !window.with_provenance {
        return Ok(());
    }
    let subcommand = sanitize_csv_comment_value(subcommand);
    let inputs: Vec<String> = window
        .trajectories
        .iter()
        .map(|p| sanitize_csv_comment_value(&p.display().to_string()))
        .collect();
    let stop = window
        .stop_step
        .map_or_else(|| "none".to_string(), |s| s.to_string());
    let params = sanitize_csv_comment_value(params);
    writeln!(out, "# command: particle-hive-rs trajectory {subcommand}")?;
    writeln!(out, "# version: {}", env!("CARGO_PKG_VERSION"))?;
    writeln!(out, "# inputs: {}", inputs.join(", "))?;
    writeln!(
        out,
        "# step_window: start_step={} stop_step={stop}",
        window.start_step
    )?;
    writeln!(out, "# params: {params}")?;
    Ok(())
}

pub(super) fn write_json_summary(
    out: &mut (impl Write + ?Sized),
    meta: JsonSummaryMeta<'_>,
    replicates: Vec<ReplicateOutput>,
) -> Result<()> {
    let summary = aggregate_scalars(meta.scalar_keys, replicates.iter().map(|r| &r.scalars));
    let inputs: Vec<String> = meta
        .window
        .trajectories
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let mut provenance = json!({
        "tool": "particle-hive-rs",
        "version": env!("CARGO_PKG_VERSION"),
        "subcommand": format!("trajectory {}", meta.analysis),
        "inputs": inputs,
        "replicate_count": replicates.len(),
        "start_step": meta.window.start_step,
        "stop_step": meta.window.stop_step,
        "dimensions": meta.validated.dimensions,
        "species": meta.validated.species,
        "params": meta.params,
    });
    if let Some(pw) = meta.plateau_window {
        provenance
            .as_object_mut()
            .expect("provenance is object")
            .insert("plateau_window".into(), serde_json::to_value(pw)?);
    }
    let payload = json!({
        "analysis": meta.analysis,
        "provenance": provenance,
        "summary": summary,
        "replicates": replicates,
    });
    writeln!(out, "{}", serde_json::to_string_pretty(&payload)?)?;
    Ok(())
}

pub(super) fn fmt_opt_f64(value: Option<f64>) -> String {
    value.map_or_else(String::new, |v| v.to_string())
}

pub fn run(analysis: Analysis) -> Result<()> {
    match analysis {
        Analysis::Mixing(args) => mixing::run(args),
        Analysis::Bundle(args) => bundle::run(*args),
        Analysis::ContactSurvival {
            window,
            tracer,
            site,
            cutoff,
            max_lag,
        } => contacts::run(window, tracer, site, cutoff, max_lag),
        Analysis::ChargeTransport {
            window,
            charge,
            kbt,
            max_lag,
        } => transport::run(window, charge, kbt, max_lag),
        Analysis::TracerDynamics {
            window,
            species,
            max_lag,
        } => dynamics::run(window, species, max_lag),
        Analysis::StructureFactor {
            window,
            species,
            k_max,
            bins,
            per_mode,
        } => structure_factor::run(window, species, k_max, bins, per_mode),
        Analysis::SiliconOrder {
            window,
            species,
            cutoff,
            per_site,
        } => silicon::run(window, species, cutoff, per_site),
    }
}
