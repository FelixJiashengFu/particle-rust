//! Native mixing analysis for one periodic trajectory. All output formats
//! use the same sampled frames and the same without-replacement reference.
use anyhow::{ensure, Context, Result};
use hive_analytics::format_csv_field;
use hive_analytics::mixing::{mixing_series, MixingFrame, MixingSeries};
use hive_analytics::trajectory::{Fields, Trajectory};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
enum Format {
    Csv,
    Json,
    Html,
}

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Periodic Extended XYZ with stable IDs and species, optionally gzip compressed
    trajectory: PathBuf,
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

pub(super) fn run(args: Args) -> Result<()> {
    ensure!(
        args.format == Format::Csv || !args.pairs,
        "--pairs is only for CSV; JSON and HTML already include all pairs"
    );
    ensure!(
        args.cutoff.is_finite() && args.cutoff > 0.,
        "cutoff must be positive and finite"
    );
    if let Some(path) = &args.out {
        ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "output already exists: {}",
            path.display()
        );
    }
    let trajectory = Trajectory::read(
        &args.trajectory,
        Fields::Positions,
        args.start_step,
        args.stop_step,
    )
    .with_context(|| format!("read {}", args.trajectory.display()))?;
    let report = mixing_series(&trajectory, args.cutoff, args.every.get())?;
    if let Some(path) = &args.out {
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        render(&mut tmp, &args, &report)?;
        tmp.persist_noclobber(path)
            .with_context(|| format!("publish {}", path.display()))?;
    } else {
        render(io::stdout().lock(), &args, &report)?;
    }
    Ok(())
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
