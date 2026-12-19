use std::io::Write;
use std::path::Path;

use anyhow::{bail, Result};

use crate::bonds::BondAnalysis;
use crate::clustering::ClusterResult;
use crate::export::{ensure_finite_f32, ensure_finite_f64};
use crate::stats::DensityProfile;

use super::{format_csv_field, sanitize_csv_header, write_csv_file};

/// Writes MIC-detected bonds CSV with an optional `#` comment header.
pub fn write_bonds_csv_with_header(
    path: &Path,
    analysis: &BondAnalysis,
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, bond) in analysis.bonds.iter().enumerate() {
        ensure_finite_f32(bond.length, &format!("bonds[{idx}].length"))?;
    }
    write_csv_file(path, comment_header, |w| {
        writeln!(
            w,
            "atom_a,atom_b,orig_id_a,orig_id_b,species_a,species_b,pair,length,style,wraps_periodic"
        )?;
        for bond in &analysis.bonds {
            let style = format!("{:?}", bond.kind).to_ascii_lowercase();
            writeln!(
                w,
                "{},{},{},{},{},{},{},{:.6},{},{}",
                bond.a,
                bond.b,
                bond.orig_id_a,
                bond.orig_id_b,
                format_csv_field(&bond.species_a),
                format_csv_field(&bond.species_b),
                format_csv_field(&bond.pair),
                bond.length,
                style,
                bond.wraps_periodic
            )?;
        }
        Ok(())
    })
}

/// Writes MIC-detected bonds to CSV.
pub fn write_bonds_csv(path: &Path, analysis: &BondAnalysis) -> Result<()> {
    write_bonds_csv_with_header(path, analysis, None)
}

/// Writes the global order-parameter history CSV with an optional `#` comment header.
pub fn write_order_history_csv_with_header(
    path: &Path,
    history: &[[f64; 2]],
    is_3d: bool,
    comment_header: Option<&str>,
) -> Result<()> {
    let col = if is_3d { "q6" } else { "psi6" };
    for (idx, &[t, val]) in history.iter().enumerate() {
        ensure_finite_f64(t, &format!("order_history[{idx}].time"))?;
        ensure_finite_f64(val, &format!("order_history[{idx}].{col}"))?;
    }

    write_csv_file(path, comment_header, |w| {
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

const MATERIALS_AXES: [&str; 3] = ["x", "y", "z"];

fn validate_material_morphology(idx: usize, m: &crate::MaterialMorphology) -> Result<()> {
    if m.options.axis >= MATERIALS_AXES.len() {
        bail!(
            "invalid axis ({}) in materials[{idx}].options.axis (expected 0..{})",
            m.options.axis,
            MATERIALS_AXES.len()
        );
    }
    if m.options.bins == 0 {
        bail!("invalid slab count (0) in materials[{idx}].options.bins (expected > 0)");
    }
    ensure_finite_f64(m.sim_time, &format!("materials[{idx}].sim_time"))?;
    ensure_finite_f32(
        m.options.cutoff,
        &format!("materials[{idx}].options.cutoff"),
    )?;
    ensure_finite_f64(m.axis_min, &format!("materials[{idx}].axis_min"))?;
    ensure_finite_f64(m.axis_length, &format!("materials[{idx}].axis_length"))?;
    if let Some(v) = m.coordination_a {
        ensure_finite_f64(v, &format!("materials[{idx}].coordination_a"))?;
    }
    if let Some(v) = m.coordination_b {
        ensure_finite_f64(v, &format!("materials[{idx}].coordination_b"))?;
    }
    if let Some(v) = m.overlap {
        ensure_finite_f64(v, &format!("materials[{idx}].overlap"))?;
    }
    let width = m.axis_length / m.options.bins as f64;
    ensure_finite_f64(width, &format!("materials[{idx}].slab_width"))?;
    let slabs = m.bins_a.len().min(m.bins_b.len());
    for i in 0..slabs {
        let low = m.axis_min + i as f64 * width;
        let high = m.axis_min + (i + 1) as f64 * width;
        ensure_finite_f64(low, &format!("materials[{idx}].slab[{i}].lower"))?;
        ensure_finite_f64(high, &format!("materials[{idx}].slab[{i}].upper"))?;
    }
    Ok(())
}

/// Writes one or more pair-resolved materials morphology slab tables to CSV with an optional `#`
/// comment header. Snapshot metadata and contact observables are repeated per slab so that a
/// filtered row still identifies the measurement. Undefined values are empty.
pub fn write_materials_pairs_csv_with_header(
    path: &Path,
    morphologies: &[crate::MaterialMorphology],
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, m) in morphologies.iter().enumerate() {
        validate_material_morphology(idx, m)?;
    }

    write_csv_file(path, comment_header, |out| {
        writeln!(out, "step,time_reduced,dimensions,boundary,species_a_id,species_a,species_b_id,species_b,strict_cutoff_reduced_length,count_a,count_b,unique_pairs,coordination_a_to_b,coordination_b_to_a,aggregate_count,largest_aggregate,slab_overlap,axis,slabs,slab_index,lower_reduced_length,upper_reduced_length,slab_count_a,slab_count_b")?;
        for m in morphologies {
            let a = format_csv_field(&m.species_a_name);
            let b = format_csv_field(&m.species_b_name);
            let coordination_a = m.coordination_a.map(|v| v.to_string()).unwrap_or_default();
            let coordination_b = m.coordination_b.map(|v| v.to_string()).unwrap_or_default();
            let components = m.aggregate_count.map(|v| v.to_string()).unwrap_or_default();
            let largest = m
                .largest_aggregate
                .map(|v| v.to_string())
                .unwrap_or_default();
            let overlap = m.overlap.map(|v| v.to_string()).unwrap_or_default();
            let axis = MATERIALS_AXES[m.options.axis];
            let width = m.axis_length / m.options.bins as f64;
            for (i, (na, nb)) in m.bins_a.iter().zip(&m.bins_b).enumerate() {
                let low = m.axis_min + i as f64 * width;
                let high = m.axis_min + (i + 1) as f64 * width;
                writeln!(out, "{},{},{},{:?},{},{a},{},{b},{},{},{},{},{coordination_a},{coordination_b},{components},{largest},{overlap},{axis},{},{i},{low},{high},{na},{nb}",
                    m.step, m.sim_time, m.dimensions, m.boundary, m.options.species_a, m.options.species_b,
                    m.options.cutoff, m.count_a, m.count_b, m.pair_count, m.options.bins)?;
            }
        }
        Ok(())
    })
}

/// Writes pair-resolved materials morphology slab table CSV with an optional `#` comment header.
/// Snapshot metadata and contact observables are repeated per slab so that a filtered row still
/// identifies the measurement. Undefined values are empty.
pub fn write_materials_csv_with_header(
    path: &Path,
    m: &crate::MaterialMorphology,
    comment_header: Option<&str>,
) -> Result<()> {
    write_materials_pairs_csv_with_header(path, std::slice::from_ref(m), comment_header)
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
    let rows = profile.centers.len().min(profile.total.len());
    for i in 0..rows {
        ensure_finite_f64(
            profile.centers[i],
            &format!("density_profile[{i}].position"),
        )?;
        ensure_finite_f64(
            profile.total[i],
            &format!("density_profile[{i}].total_density"),
        )?;
        for (sp_name, vals) in &profile.per_species {
            if let Some(&v) = vals.get(i) {
                ensure_finite_f64(v, &format!("density_profile[{i}].{sp_name}"))?;
            }
        }
    }

    write_csv_file(path, comment_header, |w| {
        write!(w, "position,total_density")?;
        for (idx, (sp_name, _)) in profile.per_species.iter().enumerate() {
            let fallback = format!("species_{idx}");
            let header = sanitize_csv_header(sp_name, &fallback);
            write!(w, ",{header}")?;
        }
        writeln!(w)?;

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
        for (orig_id, cluster_id) in result.assignments() {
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
