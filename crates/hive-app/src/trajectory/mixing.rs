//! Native mixing analysis for one periodic trajectory. All output formats
//! use the same sampled frames and the same without-replacement reference.
use anyhow::{ensure, Context, Result};
use hive_analytics::format_csv_field;
use hive_analytics::mixing::{mixing_scalars, mixing_series, MixingFrame, MixingSeries};
use hive_analytics::replicates::{aggregate_scalars, validate_replicates};
use hive_analytics::trajectory::{Fields, Trajectory};
use serde_json::json;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use super::enrich::{enrich_sweep_dir, SweepEnrichSpec};
use super::ReplicateOutput;

#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
enum Format {
    Csv,
    Json,
    Html,
}

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// One or more periodic Extended XYZ files with stable IDs and species, optionally gzip compressed
    #[arg(required_unless_present = "sweep_dir", conflicts_with = "sweep_dir")]
    pub(super) trajectories: Vec<PathBuf>,
    /// Enrich an existing sweep output directory in place using its recorded per-run trajectories
    #[arg(long, value_name = "DIR", conflicts_with = "trajectories")]
    pub(super) sweep_dir: Option<PathBuf>,
    /// Strict contact radius in model units (at most half the shortest periodic side)
    #[arg(long)]
    cutoff: f64,
    /// First step to include
    #[arg(long, default_value_t = 0)]
    start_step: u64,
    /// Last step to include
    #[arg(long)]
    stop_step: Option<u64>,
    /// Sample every Nth frame, starting with the first retained frame
    #[arg(long, default_value = "1")]
    every: std::num::NonZeroUsize,
    /// Per-frame summary CSV, complete JSON or a standalone interactive HTML report
    #[arg(long, value_enum, default_value = "csv")]
    format: Format,
    /// Write CSV rows for every unordered pair of species, including like pairs
    #[arg(long)]
    pairs: bool,
    /// Omit per-replicate curve arrays from multi-replicate JSON output
    #[arg(long)]
    omit_curves: bool,
    /// Create a new output file (default stdout)
    #[arg(long)]
    out: Option<PathBuf>,
}

fn number(x: Option<f64>) -> String {
    x.map(|v| v.to_string()).unwrap_or_default()
}

pub(crate) fn pair_csv(
    w: &mut impl Write,
    names: &[String],
    cutoff: f64,
    f: &MixingFrame,
    header: bool,
) -> Result<()> {
    if header {
        writeln!(w,"step,time,cutoff,species_a,species_b,n_a,n_b,pair_contacts,all_contacts,fraction,random_fraction,enrichment")?;
    }
    for p in &f.pairs {
        writeln!(
            w,
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            f.step,
            f.time,
            cutoff,
            format_csv_field(&names[p.a]),
            format_csv_field(&names[p.b]),
            f.species_counts[p.a],
            f.species_counts[p.b],
            p.contacts,
            f.contacts,
            number(p.fraction),
            number(p.random_fraction),
            number(p.enrichment)
        )?;
    }
    Ok(())
}

fn write_csv(w: &mut impl Write, report: &MixingSeries, pairs: bool) -> Result<()> {
    if !pairs {
        writeln!(w,"step,time,cutoff,particles,contacts,unlike_contacts,unlike_fraction,random_unlike,mixing_ratio,domains,largest_domain")?;
    }
    for (idx, f) in report.frames.iter().enumerate() {
        if pairs {
            pair_csv(w, &report.species, report.cutoff, f, idx == 0)?;
        } else {
            writeln!(
                w,
                "{},{},{},{},{},{},{},{},{},{},{}",
                f.step,
                f.time,
                report.cutoff,
                f.species_counts.iter().sum::<usize>(),
                f.contacts,
                f.unlike,
                number(f.unlike_fraction),
                number(f.random_unlike),
                number(f.mixing_ratio),
                f.domains,
                f.largest_domain
            )?;
        }
    }
    Ok(())
}

fn write_html(w: &mut impl Write, report: &MixingSeries) -> Result<()> {
    let mut payload = serde_json::to_value(report)?;
    for (item, frame) in payload["frames"]
        .as_array_mut()
        .context("missing frames")?
        .iter_mut()
        .zip(&report.frames)
    {
        // Preserve steps larger than Number.MAX_SAFE_INTEGER in the HTML viewer.
        item["step"] = serde_json::Value::String(frame.step.to_string());
    }
    let html = crate::report::render_html(
        include_str!("mixing.html"),
        &payload,
        crate::report::MIXING_TRANSLATIONS_JSON,
    )?;
    w.write_all(html.as_bytes())?;
    Ok(())
}

fn render(writer: impl Write, args: &Args, report: &MixingSeries) -> Result<()> {
    let mut w = BufWriter::new(writer);
    match args.format {
        Format::Csv => write_csv(&mut w, report, args.pairs)?,
        Format::Json => {
            serde_json::to_writer_pretty(&mut w, report)?;
            writeln!(w)?;
        }
        Format::Html => write_html(&mut w, report)?,
    }
    w.flush()?;
    Ok(())
}

const MIXING_SCALAR_KEYS: &[&str] = &[
    "mean_mixing_ratio",
    "mean_unlike_fraction",
    "mean_largest_domain",
    "mean_domains",
    "final_mixing_ratio",
    "final_unlike_fraction",
    "final_largest_domain",
];

fn write_multi_replicate_json(writer: impl Write, args: &Args) -> Result<()> {
    let mut loaded = Vec::with_capacity(args.trajectories.len());
    for path in &args.trajectories {
        let traj = Trajectory::read(path, Fields::Positions, args.start_step, args.stop_step)
            .with_context(|| format!("read {}", path.display()))?;
        loaded.push((path.clone(), traj));
    }
    let validated = validate_replicates(&loaded, false, None)?;
    let mut replicates = Vec::with_capacity(loaded.len());
    for (path, traj) in &loaded {
        let report = mixing_series(traj, args.cutoff, args.every.get())?;
        let scalars = mixing_scalars(&report.frames);
        let curve = (!args.omit_curves).then(|| {
            report
                .frames
                .iter()
                .map(|f| serde_json::to_value(f).expect("serializable mixing frame"))
                .collect()
        });
        replicates.push(ReplicateOutput {
            path: path.display().to_string(),
            frames: report.frames.len(),
            scalars,
            curve,
        });
    }
    let summary = aggregate_scalars(MIXING_SCALAR_KEYS, replicates.iter().map(|r| &r.scalars));
    let inputs: Vec<String> = args
        .trajectories
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let payload = json!({
        "analysis": "mixing",
        "provenance": {
            "tool": "particle-hive-rs",
            "version": env!("CARGO_PKG_VERSION"),
            "subcommand": "trajectory mixing",
            "inputs": inputs,
            "replicate_count": replicates.len(),
            "start_step": args.start_step,
            "stop_step": args.stop_step,
            "dimensions": validated.dimensions,
            "species": validated.species,
            "params": {
                "cutoff": args.cutoff,
                "every": args.every.get(),
            },
        },
        "summary": summary,
        "replicates": replicates,
    });
    let mut w = BufWriter::new(writer);
    writeln!(w, "{}", serde_json::to_string_pretty(&payload)?)?;
    w.flush()?;
    Ok(())
}

fn write_output(
    out: Option<&Path>,
    write_fn: impl FnOnce(Box<dyn Write>) -> Result<()>,
) -> Result<()> {
    if let Some(path) = out {
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let tmp = tempfile::NamedTempFile::new_in(parent)?;
        let file = tmp.reopen()?;
        write_fn(Box::new(file))?;
        tmp.persist_noclobber(path)
            .with_context(|| format!("publish {}", path.display()))?;
    } else {
        write_fn(Box::new(io::stdout().lock()))?;
    }
    Ok(())
}

pub(super) fn run(args: Args) -> Result<()> {
    ensure!(
        args.cutoff.is_finite() && args.cutoff > 0.,
        "cutoff must be positive and finite"
    );
    if let Some(ref sweep_dir) = args.sweep_dir {
        ensure!(
            args.out.is_none(),
            "--out cannot be combined with --sweep-dir"
        );
        ensure!(!args.pairs, "--pairs cannot be combined with --sweep-dir");
        let cutoff = args.cutoff;
        let every = args.every.get();
        let start_step = args.start_step;
        let stop_step = args.stop_step;
        let spec = SweepEnrichSpec {
            analysis_key: "mixing",
            params: json!({
                "start_step": start_step,
                "stop_step": stop_step,
                "cutoff": cutoff,
                "every": every,
            }),
        };
        return enrich_sweep_dir(sweep_dir, spec, |xyz_path| {
            let tr = Trajectory::read(xyz_path, Fields::Positions, start_step, stop_step)?;
            let report = mixing_series(&tr, cutoff, every)?;
            Ok(mixing_scalars(&report.frames))
        });
    }
    ensure!(
        args.format == Format::Csv || !args.pairs,
        "--pairs is only for CSV; JSON and HTML already include all pairs"
    );
    ensure!(
        !args.trajectories.is_empty(),
        "provide at least one trajectory path or --sweep-dir"
    );
    if let Some(path) = &args.out {
        ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "output already exists: {}",
            path.display()
        );
    }
    if args.trajectories.len() > 1 {
        ensure!(
            args.format == Format::Json,
            "multiple replicate trajectories require --format json"
        );
        return write_output(args.out.as_deref(), |w| {
            write_multi_replicate_json(w, &args)
        });
    }
    let traj_path = &args.trajectories[0];
    let trajectory = Trajectory::read(
        traj_path,
        Fields::Positions,
        args.start_step,
        args.stop_step,
    )
    .with_context(|| format!("read {}", traj_path.display()))?;
    let report = mixing_series(&trajectory, args.cutoff, args.every.get())?;
    write_output(args.out.as_deref(), |w| render(w, &args, &report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_html_escapes_all_five_chars_and_enforces_strict_csp() {
        let report = MixingSeries {
            schema: "hive-mixing/1",
            dimensions: 2,
            cutoff: 3.6,
            every: 1,
            species: vec!["</script>&\u{2028}\u{2029}".to_owned(), "B".to_owned()],
            frames: vec![MixingFrame {
                step: 9007199254740993,
                time: 1.25,
                species_counts: vec![1, 1],
                contacts: 1,
                unlike: 1,
                unlike_fraction: Some(1.0),
                random_unlike: Some(1.0),
                mixing_ratio: Some(1.0),
                domains: 2,
                largest_domain: 1,
                largest_by_species: vec![1, 1],
                pairs: vec![],
            }],
        };
        let mut buf = Vec::new();
        write_html(&mut buf, &report).unwrap();
        let html = String::from_utf8(buf).unwrap();
        assert!(html.contains(r#"\u003c/script\u003e\u0026\u2028\u2029"#));
        assert!(!html.contains('\u{2028}'));
        assert!(!html.contains('\u{2029}'));
        assert!(html.contains("base-uri 'none'"));
        assert!(html.contains("form-action 'none'"));
        assert!(html.contains("--hive-bg:"));
        assert!(!html.contains("http://"));
        assert!(!html.contains("https://"));
    }
}
