//! Post-parse frame reconciliation: box-size fallback, order-metric scalar reconciliation,
//! and shared species metadata backfilling.

use std::sync::Arc;

use anyhow::Result;

use crate::order::OrderMetrics;

use super::header::{parse_f32_finite, OrderColumnFlags, SpeciesMetadataAcc};
use super::lattice::ensure_positive_z_lattice_length;
use super::ExtendedXyzFrame;

pub(super) fn resolve_box_size(
    lattice: Option<[f32; 3]>,
    positions: &[[f32; 3]],
    is_3d: bool,
    frame_no: usize,
    header_line_no: usize,
) -> Result<[f32; 3]> {
    if let Some(l) = lattice {
        if is_3d {
            ensure_positive_z_lattice_length(l[2], frame_no, header_line_no)?;
        }
        Ok([l[0], l[1], if is_3d { l[2] } else { 0.0 }])
    } else if !positions.is_empty() {
        let mut max_p = [10.0f32; 3];
        for p in positions {
            max_p[0] = max_p[0].max(p[0].abs() + 2.0);
            max_p[1] = max_p[1].max(p[1].abs() + 2.0);
            max_p[2] = max_p[2].max(p[2].abs() + 2.0);
        }
        Ok([max_p[0], max_p[1], if is_3d { max_p[2] } else { 0.0 }])
    } else {
        Ok([100.0, 100.0, if is_3d { 100.0 } else { 0.0 }])
    }
}

pub(super) fn reconcile_order_metrics(
    frame: &mut ExtendedXyzFrame,
    kvs: &[(String, String)],
    flags: OrderColumnFlags,
    line_no: usize,
) -> Result<()> {
    let Some(ref mut ord) = frame.order else {
        return Ok(());
    };
    // Local magnitudes cannot reconstruct global phases. Read complete
    // metadata when present, otherwise recompute bounded legacy geometry.
    let mut scalars = [None; 11];
    for (key, value) in kvs {
        if let Some(i) = [
            "Psi4Global",
            "Psi6Global",
            "Q4Global",
            "Q6Global",
            "Psi4LocalMean",
            "Psi6LocalMean",
            "Q4LocalMean",
            "Q6LocalMean",
            "OrderCutoff",
            "OrderQualifiedFraction",
            "OrderMeanNeighbors",
        ]
        .iter()
        .position(|name| key.eq_ignore_ascii_case(name))
        {
            scalars[i] = Some(parse_f32_finite(value, key, line_no)?);
        }
    }
    let all_scalars = scalars.iter().all(Option::is_some);
    frame.order_complete = all_scalars
        && if frame.snapshot.is_3d {
            flags.has_q4 && flags.has_q6
        } else {
            flags.has_psi4 && flags.has_psi6
        };
    let fallback = if all_scalars {
        OrderMetrics::default()
    } else if frame.snapshot.len() <= crate::pipeline::DEFAULT_MAX_HEAVY_PARTICLES {
        crate::order::compute_order_metrics(&frame.snapshot, None)
    } else {
        // Unknown values are excluded from replay histories and trusted caches.
        OrderMetrics {
            psi4_global: f32::NAN,
            psi6_global: f32::NAN,
            q4_global: f32::NAN,
            q6_global: f32::NAN,
            psi4_local_mean: f32::NAN,
            psi6_local_mean: f32::NAN,
            q4_local_mean: f32::NAN,
            q6_local_mean: f32::NAN,
            cutoff_used: f32::NAN,
            qualified_fraction: f32::NAN,
            mean_neighbors: f32::NAN,
            ..Default::default()
        }
    };
    ord.psi4_global = scalars[0].unwrap_or(fallback.psi4_global);
    ord.psi6_global = scalars[1].unwrap_or(fallback.psi6_global);
    ord.q4_global = scalars[2].unwrap_or(fallback.q4_global);
    ord.q6_global = scalars[3].unwrap_or(fallback.q6_global);
    ord.psi4_local_mean = scalars[4].unwrap_or(fallback.psi4_local_mean);
    ord.psi6_local_mean = scalars[5].unwrap_or(fallback.psi6_local_mean);
    ord.q4_local_mean = scalars[6].unwrap_or(fallback.q4_local_mean);
    ord.q6_local_mean = scalars[7].unwrap_or(fallback.q6_local_mean);
    ord.cutoff_used = scalars[8].unwrap_or(fallback.cutoff_used);
    ord.qualified_fraction = scalars[9].unwrap_or(fallback.qualified_fraction);
    ord.mean_neighbors = scalars[10].unwrap_or(fallback.mean_neighbors);
    Ok(())
}

pub(super) fn backfill_species_metadata(
    frames: &mut [ExtendedXyzFrame],
    mut species_meta: SpeciesMetadataAcc,
) {
    if species_meta.species_names.is_empty() {
        species_meta.species_names.push("A".to_string());
    }
    let masses: Vec<f32> = species_meta
        .species_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            species_meta
                .masses_by_name
                .get(name)
                .copied()
                .or_else(|| species_meta.positional_masses.get(i).copied())
                .unwrap_or(1.0)
        })
        .collect();
    let radii: Vec<f32> = species_meta
        .species_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            species_meta
                .radii_by_name
                .get(name)
                .copied()
                .or_else(|| species_meta.positional_radii.get(i).copied())
                .unwrap_or(1.5)
        })
        .collect();
    let names: Arc<[String]> = species_meta.species_names.into();
    let masses: Arc<[f32]> = masses.into();
    let radii: Arc<[f32]> = radii.into();
    for frame in frames {
        frame.snapshot.species_names = Arc::clone(&names);
        frame.snapshot.species_masses = Arc::clone(&masses);
        frame.snapshot.species_radii = Arc::clone(&radii);
    }
}
