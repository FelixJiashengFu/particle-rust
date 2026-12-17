//! Reciprocal section through the origin, expressed in angular wavenumbers.
//! No radial binning, beam form factors, zero mode or intensity interpolation.
use anyhow::{ensure, Result};
use glam::DVec3;
use hive_core::{BoundaryMode, ParticleSnapshot};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

use super::{phases, Mode};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReciprocalPlane {
    pub axes: [usize; 2],
    pub spacing: [f64; 2],
    pub particles: usize,
    pub order: i32,
    /// One sample per ±k pair. Reflect for display, never for averaging.
    pub points: Vec<ReciprocalPoint>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ReciprocalPoint {
    pub index: [i32; 2],
    pub intensity: f64,
}

pub fn reciprocal_plane(
    snapshot: &ParticleSnapshot,
    axes: [usize; 2],
    order: i32,
    species: Option<usize>,
) -> Result<ReciprocalPlane> {
    let d = if snapshot.is_3d { 3 } else { 2 };
    let [a, b] = axes;
    ensure!(
        snapshot.boundary == BoundaryMode::Periodic,
        "A reciprocal section requires periodic boundaries"
    );
    ensure!(
        a != b && a < d && b < d && (1..=64).contains(&order),
        "Invalid plane or order (1–64)"
    );
    ensure!(
        snapshot.len() == snapshot.types.len()
            && species.is_none_or(|s| s < snapshot.species_names.len()),
        "Invalid particle selection"
    );
    let mut cell = DVec3::from_array(snapshot.box_size.map(f64::from));
    if d == 2 {
        cell.z = 1.;
    }
    ensure!(
        cell.is_finite() && cell.min_element() > 0.,
        "Invalid periodic lengths"
    );
    let mut positions = Vec::new();
    for (&p, &kind) in snapshot.positions.iter().zip(&snapshot.types) {
        if species.is_some_and(|s| s != kind as usize) {
            continue;
        }
        let mut r = DVec3::from_array(p.map(f64::from));
        if d == 2 {
            r.z = 0.;
        }
        ensure!(r.is_finite(), "Non-finite particle position");
        positions.push(r % cell);
    }
    let particles = positions.len();
    let count = 2 * (order as usize) * (order as usize + 1);
    ensure!(
        particles > 0 && particles.saturating_mul(count) <= 48_000_000,
        "Empty selection or too many reciprocal samples"
    );
    let spacing = [TAU / cell[a], TAU / cell[b]];
    let mut modes = Vec::with_capacity(count);
    for h in 0..=order {
        for k in -order..=order {
            if h == 0 && k <= 0 {
                continue;
            }
            let mut indices = [0; 3];
            indices[a] = h;
            indices[b] = k;
            let wavevector = DVec3::from_array(indices.map(f64::from)) * (DVec3::splat(TAU) / cell);
            modes.push(Mode {
                indices,
                wavevector,
                magnitude: wavevector.length(),
                s_k: 0.,
            });
        }
    }
    phases::accumulate(&mut modes, &positions, cell);
    let points = modes
        .into_iter()
        .map(|m| ReciprocalPoint {
            index: [m.indices[a], m.indices[b]],
            intensity: m.s_k / particles as f64,
        })
        .collect();
    Ok(ReciprocalPlane {
        axes,
        spacing,
        particles,
        order,
        points,
    })
}
