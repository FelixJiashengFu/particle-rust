use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

use crate::mixing::MixingFrame;

use super::{ensure_parent_dir, format_csv_field};

fn fmt_opt_f64(value: Option<f64>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

fn write_csv_with_comment(
    path: &Path,
    comment_header: Option<&str>,
    write_body: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file = File::create(path)
        .with_context(|| format!("failed to create CSV file {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    if let Some(comment) = comment_header {
        for line in comment.lines() {
            writeln!(writer, "# {line}")?;
        }
    }
    write_body(&mut writer)?;
    writer.flush()?;
    Ok(())
}

/// Writes per-pair contact mixing rows for a single frame to any writer.
pub fn write_mixing_pairs_rows(
    out: &mut impl Write,
    names: &[String],
    cutoff: f64,
    frame: &MixingFrame,
    include_header: bool,
) -> Result<()> {
    if include_header {
        writeln!(
            out,
            "step,time,cutoff,species_a,species_b,n_a,n_b,pair_contacts,all_contacts,fraction,random_fraction,enrichment"
        )?;
    }
    for p in &frame.pairs {
        let name_a = names.get(p.a).map_or("", String::as_str);
        let name_b = names.get(p.b).map_or("", String::as_str);
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            frame.step,
            frame.time,
            cutoff,
            format_csv_field(name_a),
            format_csv_field(name_b),
            frame.species_counts.get(p.a).copied().unwrap_or(0),
            frame.species_counts.get(p.b).copied().unwrap_or(0),
            p.contacts,
            frame.contacts,
            fmt_opt_f64(p.fraction),
            fmt_opt_f64(p.random_fraction),
            fmt_opt_f64(p.enrichment)
        )?;
    }
    Ok(())
}

/// Writes per-pair contact mixing CSV for a single snapshot with an optional `#` comment header.
pub fn write_mixing_pairs_csv_with_header(
    path: &Path,
    names: &[String],
    cutoff: f64,
    frame: &MixingFrame,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_with_comment(path, comment_header, |out| {
        write_mixing_pairs_rows(out, names, cutoff, frame, true)
    })
}

/// Writes per-pair contact mixing CSV for a single snapshot.
pub fn write_mixing_pairs_csv(
    path: &Path,
    names: &[String],
    cutoff: f64,
    frame: &MixingFrame,
) -> Result<()> {
    write_mixing_pairs_csv_with_header(path, names, cutoff, frame, None)
}

/// Writes per-frame contact mixing summary rows to any writer.
pub fn write_mixing_frames_rows(
    out: &mut impl Write,
    cutoff: f64,
    frames: &[MixingFrame],
    include_header: bool,
) -> Result<()> {
    if include_header {
        writeln!(
            out,
            "step,time,cutoff,particles,contacts,unlike_contacts,unlike_fraction,random_unlike,mixing_ratio,domains,largest_domain"
        )?;
    }
    for f in frames {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{}",
            f.step,
            f.time,
            cutoff,
            f.species_counts.iter().sum::<usize>(),
            f.contacts,
            f.unlike,
            fmt_opt_f64(f.unlike_fraction),
            fmt_opt_f64(f.random_unlike),
            fmt_opt_f64(f.mixing_ratio),
            f.domains,
            f.largest_domain
        )?;
    }
    Ok(())
}

/// Writes per-frame contact mixing summary CSV with an optional `#` comment header.
pub fn write_mixing_frames_csv_with_header(
    path: &Path,
    cutoff: f64,
    frames: &[MixingFrame],
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_with_comment(path, comment_header, |out| {
        write_mixing_frames_rows(out, cutoff, frames, true)
    })
}

/// Writes per-frame contact mixing summary CSV.
pub fn write_mixing_frames_csv(path: &Path, cutoff: f64, frames: &[MixingFrame]) -> Result<()> {
    write_mixing_frames_csv_with_header(path, cutoff, frames, None)
}
