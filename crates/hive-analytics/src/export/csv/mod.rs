mod structure;
#[cfg(test)]
mod tests;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::msd::MsdPoint;
use crate::rdf::RdfResult;
use crate::thermo::ThermoHistory;
use crate::velocity::VelocityHistogram;

use super::{ensure_finite_f32, ensure_finite_f64, ensure_parent_dir};

pub use structure::{
    write_bonds_csv, write_bonds_csv_with_header, write_clusters_csv,
    write_clusters_csv_with_header, write_density_profile_csv,
    write_density_profile_csv_with_header, write_materials_csv, write_materials_csv_with_header,
    write_materials_pairs_csv_with_header, write_order_history_csv,
    write_order_history_csv_with_header, write_structure_factor_csv,
    write_structure_factor_csv_with_header,
};

fn is_formula_trigger(c: char) -> bool {
    matches!(c, '=' | '+' | '-' | '@' | '\t' | '\r')
}

fn needs_formula_neutralization(raw: &str) -> bool {
    raw.chars().next().is_some_and(is_formula_trigger)
        || raw
            .trim_start()
            .chars()
            .next()
            .is_some_and(is_formula_trigger)
}

/// Formats an untrusted CSV text cell or header with spreadsheet formula neutralization
/// and RFC 4180 quoting.
///
/// Any value whose first character or first non-whitespace character is a spreadsheet formula
/// trigger (`=`, `+`, `-`, `@`, `\t`, or `\r`) is prefixed with a single quote (`'`) so
/// spreadsheet software treats it as plain text. If the resulting field contains `,`, `"`,
/// `\n`, or `\r`, it is wrapped in double quotes with internal `"` characters doubled.
pub fn format_csv_field(raw: &str) -> String {
    let neutralized;
    let field = if needs_formula_neutralization(raw) {
        neutralized = format!("'{raw}");
        neutralized.as_str()
    } else {
        raw
    };

    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

/// Sanitizes a CSV column header by stripping quotes, replacing spaces/commas with `_`,
/// and prefixing `col_` if the resulting header would start with a spreadsheet formula trigger.
pub(super) fn sanitize_csv_header(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.trim().chars() {
        if c == '"' || c == '\'' {
            continue;
        } else if c.is_whitespace() || c == ',' {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else if trimmed.starts_with(['=', '+', '-', '@']) {
        format!("col_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

pub(super) fn write_csv_file(
    path: &Path,
    comment_header: Option<&str>,
    write_body: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    if let Some(header) = comment_header {
        for line in header.lines() {
            if line.starts_with('#') {
                writeln!(w, "{line}")?;
            } else {
                writeln!(w, "# {line}")?;
            }
        }
    }
    write_body(&mut w)?;
    w.flush()?;
    Ok(())
}

/// Writes thermodynamic history CSV with an optional `#` comment header (provenance).
///
/// Per-species `<v^2>` columns use sanitized configured species names (`<name>_msqv`),
/// falling back to `species_{s}_msqv` when a name is missing or empty.
pub fn write_thermo_csv_with_header(
    path: &Path,
    history: &ThermoHistory,
    species_names: &[String],
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, pt) in history.points().iter().enumerate() {
        if !pt.time.is_finite() {
            bail!(
                "cannot export thermo CSV: non-finite time ({}) at sample {idx} (step {})",
                pt.time,
                pt.step
            );
        }
        for (name, v) in [
            ("kinetic_energy", pt.kinetic_energy),
            ("potential_energy", pt.potential_energy),
            ("total_energy", pt.total_energy),
            ("temperature", pt.temperature),
            ("msqv", pt.msqv),
            ("pressure", pt.pressure),
        ] {
            if !v.is_finite() {
                bail!(
                    "cannot export thermo CSV: non-finite {name} ({v}) at sample {idx} (step {})",
                    pt.step
                );
            }
        }
        for (s, &v) in pt.per_species_msqv.iter().enumerate() {
            if !v.is_finite() {
                bail!(
                    "cannot export thermo CSV: non-finite species_{s}_msqv ({v}) at sample {idx} (step {})",
                    pt.step
                );
            }
        }
    }

    write_csv_file(path, comment_header, |w| {
        let max_sp = history
            .points()
            .iter()
            .map(|p| p.per_species_msqv.len().max(p.per_species_counts.len()))
            .max()
            .unwrap_or(0);

        let sanitized_names: Vec<String> = (0..max_sp)
            .map(|s| {
                let fallback = format!("species_{s}");
                species_names
                    .get(s)
                    .map(|raw| sanitize_csv_header(raw, &fallback))
                    .unwrap_or(fallback)
            })
            .collect();

        write!(
            w,
            "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure"
        )?;
        for name in &sanitized_names {
            write!(w, ",{name}_msqv")?;
        }
        for name in &sanitized_names {
            write!(w, ",{name}_count")?;
        }
        writeln!(w)?;

        for pt in history.points() {
            write!(
                w,
                "{},{:.8},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                pt.step,
                pt.time,
                pt.kinetic_energy,
                pt.potential_energy,
                pt.total_energy,
                pt.temperature,
                pt.msqv,
                pt.pressure
            )?;
            for s in 0..max_sp {
                let v = pt.per_species_msqv.get(s).copied().unwrap_or(0.0);
                write!(w, ",{v:.6}")?;
            }
            for s in 0..max_sp {
                let c = pt.per_species_counts.get(s).copied().unwrap_or(0);
                write!(w, ",{c}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes thermodynamic time-series history to a CSV file.
///
/// Per-species `<v^2>` columns use sanitized configured species names (`<name>_msqv`),
/// falling back to `species_{s}_msqv` when a name is missing or empty.
pub fn write_thermo_csv(
    path: &Path,
    history: &ThermoHistory,
    species_names: &[String],
) -> Result<()> {
    write_thermo_csv_with_header(path, history, species_names, None)
}

/// Writes the speed histogram CSV with an optional `#` comment header.
pub fn write_velocity_histogram_csv_with_header(
    path: &Path,
    hist: &VelocityHistogram,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "speed_bin,density,maxwell_boltzmann")?;
        let rows = hist
            .bin_centers
            .len()
            .min(hist.densities.len())
            .min(hist.maxwell_boltzmann.len());
        for i in 0..rows {
            writeln!(
                w,
                "{:.6},{:.6},{:.6}",
                hist.bin_centers[i], hist.densities[i], hist.maxwell_boltzmann[i]
            )?;
        }
        Ok(())
    })
}

/// Writes speed distribution histogram and Maxwell-Boltzmann reference curve to CSV.
pub fn write_velocity_csv(path: &Path, hist: &VelocityHistogram) -> Result<()> {
    write_velocity_histogram_csv_with_header(path, hist, None)
}

/// Writes the RDF CSV with an optional `#` comment header.
pub fn write_rdf_csv_with_header(
    path: &Path,
    rdf: &RdfResult,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        write!(w, "r,total_gr")?;
        for (idx, (pair_name, _)) in rdf.pair_gr.iter().enumerate() {
            let fallback = format!("pair_{idx}");
            let header = sanitize_csv_header(pair_name, &fallback);
            write!(w, ",{header}")?;
        }
        writeln!(w)?;

        let rows = rdf.r_bins.len().min(rdf.total_gr.len());
        for i in 0..rows {
            write!(w, "{:.6},{:.6}", rdf.r_bins[i], rdf.total_gr[i])?;
            for (_, vals) in &rdf.pair_gr {
                let v = vals.get(i).copied().unwrap_or(0.0);
                write!(w, ",{v:.6}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes total and per-species-pair radial distribution functions `g(r)` to CSV.
pub fn write_rdf_csv(path: &Path, rdf: &RdfResult) -> Result<()> {
    write_rdf_csv_with_header(path, rdf, None)
}

/// Writes the MSD CSV with an optional `#` comment header.
///
/// Leading columns are `time,msd,diffusion_coeff`, followed by `<species>_msd` and
/// `<species>_diffusion_coeff` for each tracked species.
pub fn write_msd_csv_with_header(
    path: &Path,
    history: &[MsdPoint],
    species_names: &[String],
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, pt) in history.iter().enumerate() {
        ensure_finite_f64(pt.time, &format!("msd[{idx}].time"))?;
        ensure_finite_f32(pt.msd, &format!("msd[{idx}].msd"))?;
        ensure_finite_f32(pt.diffusion_coeff, &format!("msd[{idx}].diffusion_coeff"))?;
        for (s, &v) in pt.per_species_msd.iter().enumerate() {
            ensure_finite_f32(v, &format!("msd[{idx}].per_species_msd[{s}]"))?;
        }
        for (s, &v) in pt.per_species_diffusion.iter().enumerate() {
            ensure_finite_f32(v, &format!("msd[{idx}].per_species_diffusion[{s}]"))?;
        }
    }

    write_csv_file(path, comment_header, |w| {
        let max_sp = history
            .iter()
            .map(|p| p.per_species_msd.len().max(p.per_species_diffusion.len()))
            .max()
            .unwrap_or(0);

        write!(w, "time,msd,diffusion_coeff")?;
        for s in 0..max_sp {
            let fallback = format!("species_{s}");
            let name = species_names
                .get(s)
                .map(|raw| sanitize_csv_header(raw, &fallback))
                .unwrap_or(fallback);
            write!(w, ",{name}_msd,{name}_diffusion_coeff")?;
        }
        writeln!(w)?;

        for pt in history {
            write!(w, "{:.8},{:.6},{:.6}", pt.time, pt.msd, pt.diffusion_coeff)?;
            for s in 0..max_sp {
                let sp_msd = pt.per_species_msd.get(s).copied().unwrap_or(0.0);
                let sp_diff = pt.per_species_diffusion.get(s).copied().unwrap_or(0.0);
                write!(w, ",{sp_msd:.6},{sp_diff:.6}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes mean-squared displacement and Einstein self-diffusion history to CSV.
pub fn write_msd_csv(path: &Path, history: &[MsdPoint], species_names: &[String]) -> Result<()> {
    write_msd_csv_with_header(path, history, species_names, None)
}
