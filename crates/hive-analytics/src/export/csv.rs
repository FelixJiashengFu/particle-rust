use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::clustering::ClusterResult;
use crate::msd::MsdPoint;
use crate::rdf::RdfResult;
use crate::stats::{DensityProfile, StructureFactor};
use crate::thermo::ThermoHistory;
use crate::velocity::VelocityHistogram;

use super::ensure_parent_dir;

/// Sanitizes a CSV column header by stripping quotes and replacing spaces/commas with `_`.
fn sanitize_csv_header(raw: &str, fallback: &str) -> String {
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
    } else {
        trimmed.to_string()
    }
}

fn write_csv_file(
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

fn validate_thermo_history(history: &ThermoHistory) -> Result<()> {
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
    validate_thermo_history(history)?;

    write_csv_file(path, comment_header, |w| {
        let max_sp = history
            .points()
            .iter()
            .map(|p| p.per_species_msqv.len())
            .max()
            .unwrap_or(0);

        write!(
            w,
            "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure"
        )?;
        for s in 0..max_sp {
            let fallback = format!("species_{s}");
            let name = species_names
                .get(s)
                .map(|raw| sanitize_csv_header(raw, &fallback))
                .unwrap_or(fallback);
            write!(w, ",{name}_msqv")?;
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
pub fn write_msd_csv_with_header(
    path: &Path,
    history: &[MsdPoint],
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "time,msd,diffusion_coeff")?;
        for pt in history {
            writeln!(w, "{:.8},{:.6},{:.6}", pt.time, pt.msd, pt.diffusion_coeff)?;
        }
        Ok(())
    })
}

/// Writes mean-squared displacement and Einstein self-diffusion history to CSV.
pub fn write_msd_csv(path: &Path, history: &[MsdPoint]) -> Result<()> {
    write_msd_csv_with_header(path, history, None)
}

/// Writes the global order-parameter history CSV with an optional `#` comment header.
pub fn write_order_history_csv_with_header(
    path: &Path,
    history: &[[f64; 2]],
    is_3d: bool,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        let col = if is_3d { "q6" } else { "psi6" };
        writeln!(w, "time,{col}")?;
        for &[t, val] in history {
            writeln!(w, "{t:.8},{val:.6}")?;
        }
        Ok(())
    })
}

/// Writes global order parameter time-series (`psi6` in 2D, `q6` in 3D) to CSV.
pub fn write_order_history_csv(path: &Path, history: &[[f64; 2]], is_3d: bool) -> Result<()> {
    write_order_history_csv_with_header(path, history, is_3d, None)
}

/// Writes the structure-factor CSV with an optional `#` comment header.
pub fn write_structure_factor_csv_with_header(
    path: &Path,
    sq: &StructureFactor,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "q,s_q")?;
        let rows = sq.q.len().min(sq.s.len());
        for i in 0..rows {
            writeln!(w, "{:.6},{:.6}", sq.q[i], sq.s[i])?;
        }
        Ok(())
    })
}

/// Writes static structure factor `S(q)` to CSV.
pub fn write_structure_factor_csv(path: &Path, sq: &StructureFactor) -> Result<()> {
    write_structure_factor_csv_with_header(path, sq, None)
}

/// Writes pair-resolved materials morphology slab table CSV with an optional `#` comment header.
/// Snapshot metadata and contact observables are repeated per slab so that a filtered row still
/// identifies the measurement. Undefined values are empty.
pub fn write_materials_csv_with_header(
    path: &Path,
    m: &crate::MaterialMorphology,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |out| {
        let quote = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
        let a = quote(&m.species_a_name);
        let b = quote(&m.species_b_name);
        let coordination_a = m.coordination_a.map(|v| v.to_string()).unwrap_or_default();
        let coordination_b = m.coordination_b.map(|v| v.to_string()).unwrap_or_default();
        let components = m.aggregate_count.map(|v| v.to_string()).unwrap_or_default();
        let largest = m
            .largest_aggregate
            .map(|v| v.to_string())
            .unwrap_or_default();
        let overlap = m.overlap.map(|v| v.to_string()).unwrap_or_default();
        let axis = ["x", "y", "z"][m.options.axis];
        let width = m.axis_length / m.options.bins as f64;
        writeln!(out, "step,time_reduced,dimensions,boundary,species_a_id,species_a,species_b_id,species_b,strict_cutoff_reduced_length,count_a,count_b,unique_pairs,coordination_a_to_b,coordination_b_to_a,aggregate_count,largest_aggregate,slab_overlap,axis,slabs,slab_index,lower_reduced_length,upper_reduced_length,slab_count_a,slab_count_b")?;
        for (i, (na, nb)) in m.bins_a.iter().zip(&m.bins_b).enumerate() {
            let low = m.axis_min + i as f64 * width;
            let high = m.axis_min + (i + 1) as f64 * width;
            writeln!(out, "{},{},{},{:?},{},{a},{},{b},{},{},{},{},{coordination_a},{coordination_b},{components},{largest},{overlap},{axis},{},{i},{low},{high},{na},{nb}",
                m.step, m.sim_time, m.dimensions, m.boundary, m.options.species_a, m.options.species_b,
                m.options.cutoff, m.count_a, m.count_b, m.pair_count, m.options.bins)?;
        }
        Ok(())
    })
}

/// Writes one row per slab. Snapshot metadata and contact observables are repeated
/// so that a filtered row still identifies the measurement. Undefined values are empty.
pub fn write_materials_csv(path: &Path, m: &crate::MaterialMorphology) -> Result<()> {
    write_materials_csv_with_header(path, m, None)
}

/// Writes the density-profile CSV with an optional `#` comment header.
pub fn write_density_profile_csv_with_header(
    path: &Path,
    profile: &DensityProfile,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        write!(w, "position,total_density")?;
        for (idx, (sp_name, _)) in profile.per_species.iter().enumerate() {
            let fallback = format!("species_{idx}");
            let header = sanitize_csv_header(sp_name, &fallback);
            write!(w, ",{header}")?;
        }
        writeln!(w)?;

        let rows = profile.centers.len().min(profile.total.len());
        for i in 0..rows {
            write!(w, "{:.6},{:.6}", profile.centers[i], profile.total[i])?;
            for (_, vals) in &profile.per_species {
                let v = vals.get(i).copied().unwrap_or(0.0);
                write!(w, ",{v:.6}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes slab density profile `rho(x)` (total and per-species) to CSV.
pub fn write_density_profile_csv(path: &Path, profile: &DensityProfile) -> Result<()> {
    write_density_profile_csv_with_header(path, profile, None)
}

/// Writes the per-particle cluster CSV with an optional `#` comment header.
pub fn write_clusters_csv_with_header(
    path: &Path,
    result: &ClusterResult,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "orig_id,cluster_id,cluster_size")?;
        for (orig_id, &cluster_id) in result.assignments_by_orig_id.iter().enumerate() {
            let size = if cluster_id >= 0 {
                result.sizes.get(cluster_id as usize).copied().unwrap_or(0)
            } else {
                0
            };
            writeln!(w, "{orig_id},{cluster_id},{size}")?;
        }
        Ok(())
    })
}

/// Writes per-particle DBSCAN cluster assignments (`orig_id,cluster_id,cluster_size`) to CSV.
pub fn write_clusters_csv(path: &Path, result: &ClusterResult) -> Result<()> {
    write_clusters_csv_with_header(path, result, None)
}
