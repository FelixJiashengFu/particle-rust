use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use anyhow::Result;

use crate::stats::StructureFactor;
use crate::velocity::VelocityHistogram;

use super::csv::{sanitize_csv_header, write_csv_file};
use super::{ensure_finite_f32, ensure_finite_f64};

/// Writes the speed histogram CSV with an optional `#` comment header.
///
/// Leading columns are always `speed_bin,density,maxwell_boltzmann`. For multi-species
/// histograms (`hist.per_species.len() > 1`), trailing `<species>_density` and
/// `<species>_maxwell_boltzmann` columns are appended for each species.
pub fn write_velocity_histogram_csv_with_header(
    path: &Path,
    hist: &VelocityHistogram,
    comment_header: Option<&str>,
) -> Result<()> {
    let rows = hist
        .bin_centers
        .len()
        .min(hist.densities.len())
        .min(hist.maxwell_boltzmann.len());
    let include_species = hist.per_species.len() > 1;
    for i in 0..rows {
        ensure_finite_f32(hist.bin_centers[i], &format!("velocity[{i}].bin_center"))?;
        ensure_finite_f32(hist.densities[i], &format!("velocity[{i}].density"))?;
        ensure_finite_f32(
            hist.maxwell_boltzmann[i],
            &format!("velocity[{i}].maxwell_boltzmann"),
        )?;
        if include_species {
            for (s, sp) in hist.per_species.iter().enumerate() {
                if let Some(&v) = sp.densities.get(i) {
                    ensure_finite_f32(v, &format!("velocity[{i}].per_species[{s}].density"))?;
                }
                if let Some(&v) = sp.maxwell_boltzmann.get(i) {
                    ensure_finite_f32(
                        v,
                        &format!("velocity[{i}].per_species[{s}].maxwell_boltzmann"),
                    )?;
                }
            }
        }
    }

    write_csv_file(path, comment_header, |w| {
        write!(w, "speed_bin,density,maxwell_boltzmann")?;
        if include_species {
            for (s, sp) in hist.per_species.iter().enumerate() {
                let fallback = format!("species_{s}");
                let name = sanitize_csv_header(&sp.species_name, &fallback);
                write!(w, ",{name}_density,{name}_maxwell_boltzmann")?;
            }
        }
        writeln!(w)?;

        for i in 0..rows {
            write!(
                w,
                "{:.6},{:.6},{:.6}",
                hist.bin_centers[i], hist.densities[i], hist.maxwell_boltzmann[i]
            )?;
            if include_species {
                for sp in &hist.per_species {
                    let d = sp.densities.get(i).copied().unwrap_or(0.0);
                    let mb = sp.maxwell_boltzmann.get(i).copied().unwrap_or(0.0);
                    write!(w, ",{d:.6},{mb:.6}")?;
                }
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes speed distribution histogram and Maxwell-Boltzmann reference curve to CSV.
pub fn write_velocity_csv(path: &Path, hist: &VelocityHistogram) -> Result<()> {
    write_velocity_histogram_csv_with_header(path, hist, None)
}

/// Writes the structure-factor CSV with an optional `#` comment header.
///
/// Leading columns are always `q,s_q`. For multi-species systems (`pair_sq.len() > 1`),
/// trailing `<pair>_s_q` columns are appended for each species pair.
pub fn write_structure_factor_csv_with_header(
    path: &Path,
    sq: &StructureFactor,
    pair_sq: &BTreeMap<String, StructureFactor>,
    comment_header: Option<&str>,
) -> Result<()> {
    let rows = sq.q.len().min(sq.s.len());
    let include_pairs = pair_sq.len() > 1;
    for i in 0..rows {
        ensure_finite_f64(sq.q[i], &format!("structure_factor[{i}].q"))?;
        ensure_finite_f64(sq.s[i], &format!("structure_factor[{i}].s"))?;
        if include_pairs {
            for (pair_name, psq) in pair_sq {
                if let Some(&v) = psq.s.get(i) {
                    ensure_finite_f64(v, &format!("structure_factor[{i}].{pair_name}"))?;
                }
            }
        }
    }

    write_csv_file(path, comment_header, |w| {
        write!(w, "q,s_q")?;
        if include_pairs {
            for (idx, pair_name) in pair_sq.keys().enumerate() {
                let fallback = format!("pair_{idx}");
                let header = sanitize_csv_header(pair_name, &fallback);
                write!(w, ",{header}_s_q")?;
            }
        }
        writeln!(w)?;

        for i in 0..rows {
            write!(w, "{:.6},{:.6}", sq.q[i], sq.s[i])?;
            if include_pairs {
                for psq in pair_sq.values() {
                    let v = psq.s.get(i).copied().unwrap_or(0.0);
                    write!(w, ",{v:.6}")?;
                }
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes static structure factor `S(q)` to CSV.
pub fn write_structure_factor_csv(path: &Path, sq: &StructureFactor) -> Result<()> {
    write_structure_factor_csv_with_header(path, sq, &BTreeMap::new(), None)
}

/// Writes total and per-pair static structure factor `S(q)` to CSV.
pub fn write_structure_factor_csv_with_pairs(
    path: &Path,
    sq: &StructureFactor,
    pair_sq: &BTreeMap<String, StructureFactor>,
) -> Result<()> {
    write_structure_factor_csv_with_header(path, sq, pair_sq, None)
}
