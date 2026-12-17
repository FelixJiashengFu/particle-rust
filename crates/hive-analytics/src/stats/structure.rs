//! Structural observables derived from `g(r)` and particle snapshots: RDF shell detection,
//! static structure factor `S(q)`, number density, and slab density profiles.

use std::f64::consts::PI;

use hive_core::ParticleSnapshot;
use serde::{Deserialize, Serialize};

use super::special::bessel_j0;

/// The shells of `g(r)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RdfShells {
    pub first_peak_r: f64,
    pub first_peak_g: f64,
    /// The first minimum after the first peak: where the first coordination shell ends.
    pub first_min_r: Option<f64>,
    /// Mean number of neighbours inside `first_min_r` (2D: `2πρ∫ g r dr`, 3D: `4πρ∫ g r² dr`).
    pub coordination: Option<f64>,
}

/// Finds the first shell of `g(r)` for a number density `rho`.
pub fn rdf_shells(r: &[f32], g: &[f32], rho: f64, is_3d: bool) -> Option<RdfShells> {
    if !rho.is_finite() || rho <= 0.0 {
        return None;
    }
    let pts: Vec<(f64, f64)> = r
        .iter()
        .zip(g)
        .map(|(&ri, &gi)| (ri as f64, gi as f64))
        .filter(|(ri, gi)| ri.is_finite() && gi.is_finite())
        .collect();
    let n = pts.len();
    if n < 5 {
        return None;
    }
    // A light 3-point smoothing so noise does not fake a minimum.
    let gs: Vec<f64> = (0..n)
        .map(|i| {
            let a = pts[i.saturating_sub(1)].1;
            let b = pts[i].1;
            let c = pts[(i + 1).min(n - 1)].1;
            (a + 2.0 * b + c) / 4.0
        })
        .collect();
    // The first peak: the first local maximum above 1 that is at least 70 % of the highest.
    let gmax = gs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !gmax.is_finite() || gmax <= 1.0 {
        return None;
    }
    let peak = (1..n - 1)
        .find(|&i| gs[i] >= gs[i - 1] && gs[i] >= gs[i + 1] && gs[i] >= 0.7 * gmax)
        .unwrap_or_else(|| {
            gs.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });
    let min =
        (peak + 1..n - 1).find(|&i| gs[i] <= gs[i - 1] && gs[i] < gs[i + 1] && gs[i] < gs[peak]);
    let coordination = min.and_then(|m| {
        let mut sum = 0.0;
        for i in 1..=m {
            let (r0, g0) = pts[i - 1];
            let (r1, g1) = pts[i];
            let f = |rr: f64, gg: f64| if is_3d { gg * rr * rr } else { gg * rr };
            sum += 0.5 * (f(r0, g0) + f(r1, g1)) * (r1 - r0);
        }
        let coord = rho * if is_3d { 4.0 * PI } else { 2.0 * PI } * sum;
        coord.is_finite().then_some(coord)
    });
    Some(RdfShells {
        first_peak_r: pts[peak].0,
        first_peak_g: pts[peak].1,
        first_min_r: min.map(|m| pts[m].0),
        coordination,
    })
}

/// The static structure factor from `g(r)` by Fourier transform, with a Lorch window against
/// truncation ripples: 3D `S(q) = 1 + 4πρ ∫ r² (g−1) sin(qr)/(qr) dr`,
/// 2D `S(q) = 1 + 2πρ ∫ r (g−1) J₀(qr) dr`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructureFactor {
    pub q: Vec<f64>,
    pub s: Vec<f64>,
    /// Tallest interior local maximum (`q*`, `S(q*)`) at or above the physical low-`q` floor
    /// (`2 * q_min`, falling back to index `1` if the grid stays below that floor), or `None`
    /// when no interior local maximum exists.
    pub peak: Option<(f64, f64)>,
}

pub fn structure_factor(
    r: &[f32],
    g: &[f32],
    rho: f64,
    is_3d: bool,
    q_points: usize,
) -> Option<StructureFactor> {
    if !rho.is_finite() || rho <= 0.0 || q_points < 8 {
        return None;
    }
    let pts: Vec<(f64, f64)> = r
        .iter()
        .zip(g)
        .map(|(&ri, &gi)| (ri as f64, gi as f64))
        .filter(|(ri, gi)| ri.is_finite() && gi.is_finite())
        .collect();
    let n = pts.len();
    if n < 8 {
        return None;
    }
    let dr = (pts[n - 1].0 - pts[0].0) / (n - 1) as f64;
    let r_max = pts[n - 1].0 + 0.5 * dr;
    if !dr.is_finite() || dr <= 0.0 || !r_max.is_finite() || r_max <= 0.0 {
        return None;
    }
    // From the smallest q the window resolves to a little past the resolution limit.
    let q_min = 2.0 * PI / r_max;
    let q_max = (PI / dr).min(40.0);
    if !q_min.is_finite() || !q_max.is_finite() || q_max <= q_min {
        return None;
    }
    let lorch = |rr: f64| {
        let x = PI * rr / r_max;
        if x.abs() < 1e-9 {
            1.0
        } else {
            x.sin() / x
        }
    };
    let mut q = Vec::with_capacity(q_points);
    let mut s = Vec::with_capacity(q_points);
    for k in 0..q_points {
        let qq = q_min + (q_max - q_min) * k as f64 / (q_points - 1) as f64;
        let mut sum = 0.0;
        for &(rr, gi) in &pts {
            let h = gi - 1.0;
            let kernel = if is_3d {
                let x = qq * rr;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                rr * rr * sinc
            } else {
                rr * bessel_j0(qq * rr)
            };
            let term = h * kernel * lorch(rr) * dr;
            if term.is_finite() {
                sum += term;
            }
        }
        let pref = if is_3d { 4.0 * PI } else { 2.0 * PI };
        let sq_val = 1.0 + pref * rho * sum;
        if !sq_val.is_finite() {
            return None;
        }
        q.push(qq);
        s.push(sq_val);
    }
    // Anchor the low-q search floor to the physical resolution limit (2 * q_min) so fine radial
    // grids do not push the search past the first liquid peak, and pick the tallest interior
    // local maximum.
    let q_floor = 2.0 * q_min;
    let start = q
        .iter()
        .position(|&qq| qq >= q_floor)
        .filter(|&i| i < q_points - 1)
        .map_or(1, |i| i.max(1));
    let peak = (start..q_points - 1)
        .filter(|&i| {
            s[i].is_finite()
                && s[i] >= s[i - 1]
                && s[i] >= s[i + 1]
                && (s[i] > s[i - 1] || s[i] > s[i + 1])
        })
        .max_by(|&a, &b| s[a].total_cmp(&s[b]))
        .map(|i| (q[i], s[i]));
    Some(StructureFactor { q, s, peak })
}

/// Number density `N / V` (2D: per area) of a snapshot.
pub fn number_density(snapshot: &ParticleSnapshot) -> f64 {
    let v = crate::spatial::effective_box_volume(snapshot, 1.0) as f64;
    if v > 0.0 {
        snapshot.len() as f64 / v
    } else {
        0.0
    }
}

/// Number density per species in slabs along one axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DensityProfile {
    pub axis: usize,
    pub centers: Vec<f64>,
    pub total: Vec<f64>,
    pub per_species: Vec<(String, Vec<f64>)>,
    /// How unevenly the species are spread across the slabs: 0 for a perfect mix, 1 for
    /// complete separation (mean over slabs of `1 − Σ x_s²`-normalised mixing, inverted).
    pub segregation: f64,
}

const MAX_DENSITY_PROFILE_SPECIES: usize = 256;

/// Slab densities along `axis` (0 = x, 1 = y, 2 = z) in `bins` slabs.
pub fn density_profile(
    snapshot: &ParticleSnapshot,
    axis: usize,
    bins: usize,
) -> Option<DensityProfile> {
    let bins = bins.clamp(4, 400);
    let axis = axis.min(if snapshot.is_3d { 2 } else { 1 });
    let len = snapshot.box_size[axis] as f64;
    if !len.is_finite() || len <= 0.0 || snapshot.is_empty() {
        return None;
    }
    let mut species_ids: Vec<u32> = (0..snapshot.species_names.len().min(u32::MAX as usize))
        .map(|i| i as u32)
        .collect();
    species_ids.extend(snapshot.types.iter().copied());
    if snapshot.types.len() < snapshot.positions.len() || species_ids.is_empty() {
        species_ids.push(0);
    }
    species_ids.sort_unstable();
    species_ids.dedup();
    species_ids.truncate(MAX_DENSITY_PROFILE_SPECIES);
    let species = species_ids.len();

    let mut counts = vec![vec![0usize; bins]; species];
    let mut total_counts = vec![0usize; bins];
    for (i, p) in snapshot.positions.iter().enumerate() {
        let x = p[axis] as f64;
        if !x.is_finite() {
            continue;
        }
        let bin = (((x.rem_euclid(len) / len) * bins as f64).floor() as usize).min(bins - 1);
        total_counts[bin] += 1;
        let ty = snapshot.types.get(i).copied().unwrap_or(0);
        if let Ok(slot) = species_ids.binary_search(&ty) {
            counts[slot][bin] += 1;
        }
    }
    let other: f64 = (0..if snapshot.is_3d { 3 } else { 2 })
        .filter(|&a| a != axis)
        .map(|a| snapshot.box_size[a] as f64)
        .product();
    let slab = len / bins as f64 * other.max(1e-12);
    let centers: Vec<f64> = (0..bins)
        .map(|k| (k as f64 + 0.5) * len / bins as f64)
        .collect();
    let per_species: Vec<(String, Vec<f64>)> = counts
        .iter()
        .enumerate()
        .map(|(slot, c)| {
            let raw_id = species_ids[slot];
            let name = snapshot
                .species_names
                .get(raw_id as usize)
                .cloned()
                .unwrap_or_else(|| format!("S{raw_id}"));
            (name, c.iter().map(|&v| v as f64 / slab).collect())
        })
        .collect();
    let total: Vec<f64> = total_counts.iter().map(|&c| c as f64 / slab).collect();
    // Segregation: compare each slab's composition with the global one.
    let n_total: usize = counts.iter().map(|c| c.iter().sum::<usize>()).sum();
    let segregation = if species < 2 || n_total == 0 {
        0.0
    } else {
        let global: Vec<f64> = counts
            .iter()
            .map(|c| c.iter().sum::<usize>() as f64 / n_total as f64)
            .collect();
        let max_dev = 1.0 - global.iter().map(|x| x * x).sum::<f64>();
        if max_dev <= 1e-12 {
            0.0
        } else {
            let mut acc = 0.0;
            let mut weight = 0.0;
            for k in 0..bins {
                let nk: usize = counts.iter().map(|c| c[k]).sum();
                if nk == 0 {
                    continue;
                }
                // Squared distance of the slab's composition from the global one.
                let dev: f64 = counts
                    .iter()
                    .zip(&global)
                    .map(|(c, g)| (c[k] as f64 / nk as f64 - g).powi(2))
                    .sum();
                acc += dev * nk as f64;
                weight += nk as f64;
            }
            (acc / weight / max_dev).clamp(0.0, 1.0)
        }
    };
    Some(DensityProfile {
        axis,
        centers,
        total,
        per_species,
        segregation,
    })
}
