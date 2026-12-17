//! Native mixing analysis for one or more periodic trajectories. All output formats
//! use the same sampled frames and the same without-replacement reference.
use std::collections::BTreeMap;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use hive_analytics::mixing::{mixing_series, MixingFrame, MixingSeries};
use hive_analytics::replicates::{
    aggregate_scalars, mean_finite, validate_replicates, ValidatedReplicates,
};
use hive_analytics::trajectory::{Fields, Trajectory};
use hive_analytics::{write_mixing_frames_rows, write_mixing_pairs_rows};
use serde_json::{json, Value};

use super::enrich::{enrich_sweep_dir, SweepEnrichSpec};
use super::{write_csv_provenance, OutputFormat, ReplicateOutput, Window};

const SCALAR_KEYS: &[&str] = &[
    "mean_unlike_fraction",
    "mean_mixing_ratio",
    "final_unlike_fraction",
    "final_mixing_ratio",
    "mean_largest_domain",
    "final_largest_domain",
    "mean_domains",
];

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[command(flatten)]
    pub window: Window,
    /// Strict contact radius in model units (at most half the shortest periodic side)
    #[arg(long)]
    pub cutoff: f64,
    /// Sample every Nth frame, starting with the first retained frame
    #[arg(long, default_value = "1")]
    pub every: std::num::NonZeroUsize,
    /// Write CSV rows for every unordered pair of species, including like pairs
    #[arg(long)]
    pub pairs: bool,
}

pub(crate) fn pair_csv(
    w: &mut impl Write,
    names: &[String],
    cutoff: f64,
    f: &MixingFrame,
    header: bool,
) -> Result<()> {
    write_mixing_pairs_rows(w, names, cutoff, f, header)
}

fn write_csv(w: &mut impl Write, report: &MixingSeries, pairs: bool) -> Result<()> {
    if pairs {
        for (idx, f) in report.frames.iter().enumerate() {
            pair_csv(w, &report.species, report.cutoff, f, idx == 0)?;
        }
    } else {
        write_mixing_frames_rows(w, report.cutoff, &report.frames, true)?;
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
        item["step"] = Value::String(frame.step.to_string());
    }
    let html = crate::report::render_html(
        include_str!("mixing.html"),
        &payload,
        crate::report::MIXING_TRANSLATIONS_JSON,
    )?;
    w.write_all(html.as_bytes())?;
    Ok(())
}

fn mixing_scalars(report: &MixingSeries) -> BTreeMap<String, Option<f64>> {
    let unlike_vals: Vec<Option<f64>> = report.frames.iter().map(|f| f.unlike_fraction).collect();
    let ratio_vals: Vec<Option<f64>> = report.frames.iter().map(|f| f.mixing_ratio).collect();
    let largest_vals: Vec<Option<f64>> = report
        .frames
        .iter()
        .map(|f| Some(f.largest_domain as f64))
        .collect();
    let domains_vals: Vec<Option<f64>> = report
        .frames
        .iter()
        .map(|f| Some(f.domains as f64))
        .collect();
    let last = report.frames.last();
    let mut scalars = BTreeMap::new();
    scalars.insert("mean_unlike_fraction".into(), mean_finite(&unlike_vals));
    scalars.insert("mean_mixing_ratio".into(), mean_finite(&ratio_vals));
    scalars.insert(
        "final_unlike_fraction".into(),
        last.and_then(|f| f.unlike_fraction),
    );
    scalars.insert(
        "final_mixing_ratio".into(),
        last.and_then(|f| f.mixing_ratio),
    );
    scalars.insert("mean_largest_domain".into(), mean_finite(&largest_vals));
    scalars.insert(
        "final_largest_domain".into(),
        last.map(|f| f.largest_domain as f64),
    );
    scalars.insert("mean_domains".into(), mean_finite(&domains_vals));
    scalars
}

fn write_json(
    w: &mut impl Write,
    args: &Args,
    validated: ValidatedReplicates,
    reports: &[(String, MixingSeries)],
) -> Result<()> {
    let mut replicates = Vec::with_capacity(reports.len());
    for (path, report) in reports {
        let scalars = mixing_scalars(report);
        let curve = (!args.window.omit_curves).then(|| {
            report
                .frames
                .iter()
                .map(|f| serde_json::to_value(f).expect("serializable mixing frame"))
                .collect()
        });
        replicates.push(ReplicateOutput {
            path: path.clone(),
            frames: report.frames.len(),
            scalars,
            curve,
        });
    }
    let summary = aggregate_scalars(SCALAR_KEYS, replicates.iter().map(|r| &r.scalars));
    let inputs: Vec<String> = args
        .window
        .trajectories
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let provenance = json!({
        "tool": "particle-hive-rs",
        "version": env!("CARGO_PKG_VERSION"),
        "subcommand": "trajectory mixing",
        "inputs": inputs,
        "replicate_count": replicates.len(),
        "start_step": args.window.start_step,
        "stop_step": args.window.stop_step,
        "dimensions": validated.dimensions,
        "species": validated.species,
        "params": {
            "cutoff": args.cutoff,
            "every": args.every.get(),
        },
    });
    let mut payload = json!({
        "analysis": "mixing",
        "provenance": provenance,
        "summary": summary,
        "replicates": replicates,
    });
    // Preserve single-file MixingSeries top-level fields for backwards compatibility.
    if let [(_, single)] = reports {
        if !args.window.omit_curves {
            let obj = payload.as_object_mut().expect("payload is object");
            obj.insert("schema".into(), json!(single.schema));
            obj.insert("dimensions".into(), json!(single.dimensions));
            obj.insert("cutoff".into(), json!(single.cutoff));
            obj.insert("every".into(), json!(single.every));
            obj.insert("species".into(), json!(single.species));
            obj.insert("frames".into(), serde_json::to_value(&single.frames)?);
        }
    }
    serde_json::to_writer_pretty(&mut *w, &payload)?;
    writeln!(w)?;
    Ok(())
}

fn write_output(
    out: Option<&Path>,
    render: impl FnOnce(&mut BufWriter<&mut dyn Write>) -> Result<()>,
) -> Result<()> {
    if let Some(path) = out {
        let parent = path
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
        {
            let mut w = BufWriter::new(&mut tmp as &mut dyn Write);
            render(&mut w)?;
            w.flush()?;
        }
        tmp.persist_noclobber(path)
            .with_context(|| format!("publish {}", path.display()))?;
    } else {
        let mut stdout = io::stdout().lock();
        let mut w = BufWriter::new(&mut stdout as &mut dyn Write);
        render(&mut w)?;
        w.flush()?;
    }
    Ok(())
}

pub(super) fn run(args: Args) -> Result<()> {
    if let Some(ref sweep_dir) = args.window.sweep_dir {
        ensure!(
            args.window.out.is_none(),
            "--out cannot be combined with --sweep-dir"
        );
        ensure!(!args.pairs, "--pairs cannot be combined with --sweep-dir");
        ensure!(
            args.cutoff.is_finite() && args.cutoff > 0.,
            "cutoff must be positive and finite"
        );
        let cutoff = args.cutoff;
        let every = args.every.get();
        let start_step = args.window.start_step;
        let stop_step = args.window.stop_step;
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
            Ok(hive_analytics::mixing::mixing_scalars(&report.frames))
        });
    }
    ensure!(
        args.window.format == OutputFormat::Csv || !args.pairs,
        "--pairs is only for CSV; JSON and HTML already include all pairs"
    );
    ensure!(
        args.cutoff.is_finite() && args.cutoff > 0.,
        "cutoff must be positive and finite"
    );
    if let Some(path) = &args.window.out {
        ensure!(
            !path.try_exists()? && !path.is_symlink(),
            "output already exists: {}",
            path.display()
        );
    }
    match args.window.format {
        OutputFormat::Csv => {
            let trajectory = args.window.read_single(Fields::Positions)?;
            let report = mixing_series(&trajectory, args.cutoff, args.every.get())?;
            let params = format!(
                "cutoff={} every={} pairs={}",
                args.cutoff,
                args.every.get(),
                args.pairs
            );
            write_output(args.window.out.as_deref(), |w| {
                write_csv_provenance(w, "mixing", &args.window, &params)?;
                write_csv(w, &report, args.pairs)
            })?;
        }
        OutputFormat::Html => {
            ensure!(
                args.window.trajectories.len() == 1,
                "HTML output requires a single trajectory file; pass --format json for multiple replicates"
            );
            let trajectory = args.window.read_single(Fields::Positions)?;
            let report = mixing_series(&trajectory, args.cutoff, args.every.get())?;
            write_output(args.window.out.as_deref(), |w| write_html(w, &report))?;
        }
        OutputFormat::Json => {
            let loaded = args.window.read_all(Fields::Positions)?;
            let validated = validate_replicates(&loaded, false, None)?;
            let mut reports = Vec::with_capacity(loaded.len());
            for (path, traj) in &loaded {
                let series = mixing_series(traj, args.cutoff, args.every.get())
                    .with_context(|| format!("compute mixing for {}", path.display()))?;
                reports.push((path.display().to_string(), series));
            }
            write_output(args.window.out.as_deref(), |w| {
                write_json(w, &args, validated, &reports)
            })?;
        }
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
