use std::f64::consts::PI;

use hive_core::{ParticleSnapshot, SimulationConfig};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::spatial::{effective_box_volume, is_finite_pos, SpatialGrid};

const RDF_MAX_CENTER_SAMPLES: usize = 8000;
const RDF_MAX_PAIR_SPECIES: usize = 32;

/// Total and per-pair radial distribution functions `g(r)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RdfResult {
    pub r_bins: Vec<f32>,
    pub total_gr: Vec<f32>,
    pub pair_gr: Vec<(String, Vec<f32>)>,
}

/// Computes total and per-species-pair `g(r)` up to `r_max` using a spatial grid and Rayon.
///
/// Respects Periodic Minimum Image Convention (`snapshot.min_image_delta`), uses exact 2D
/// (`2*pi*r*dr * rho`) and 3D (`(4/3)*pi*(r_hi^3 - r_lo^3) * rho`) shell volumes, and caps
/// sampled reference centers at 8,000 when `N > 8,000` to keep large systems interactive.
#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub fn compute_rdf(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    r_max: f32,
    bins: usize,
) -> RdfResult {
    let n = snapshot.len();
    if n < 2 || bins == 0 || r_max <= 0.0 || !r_max.is_finite() {
        return RdfResult {
            r_bins: Vec::new(),
            total_gr: Vec::new(),
            pair_gr: Vec::new(),
        };
    }

    let configured_species = snapshot.species_names.len().max(config.species_count());
    let mut species_ids: Vec<u32> = (0..configured_species.min(u32::MAX as usize))
        .map(|i| i as u32)
        .collect();
    species_ids.extend(snapshot.types.iter().copied());
    if snapshot.types.len() < n || species_ids.is_empty() {
        species_ids.push(0);
    }
    species_ids.sort_unstable();
    species_ids.dedup();
    species_ids.truncate(RDF_MAX_PAIR_SPECIES);
    let num_species = species_ids.len();

    let num_pairs = num_species * (num_species + 1) / 2;
    if num_pairs.checked_mul(bins).is_none() {
        return RdfResult {
            r_bins: Vec::new(),
            total_gr: Vec::new(),
            pair_gr: Vec::new(),
        };
    }
    let mut probe_bins: Vec<u64> = Vec::new();
    if probe_bins.try_reserve_exact(bins).is_err() {
        return RdfResult {
            r_bins: Vec::new(),
            total_gr: Vec::new(),
            pair_gr: Vec::new(),
        };
    }
    drop(probe_bins);

    let species_names: Vec<String> = species_ids
        .iter()
        .map(|&raw_id| {
            let i = raw_id as usize;
            snapshot
                .species_names
                .get(i)
                .or_else(|| config.particles.get(i).map(|s| &s.name))
                .cloned()
                .unwrap_or_else(|| format!("S{raw_id}"))
        })
        .collect();

    let mut total_species_counts = vec![0usize; num_species];
    for i in 0..n {
        let t = snapshot.types.get(i).copied().unwrap_or(0);
        if let Ok(slot) = species_ids.binary_search(&t) {
            total_species_counts[slot] += 1;
        }
    }

    let use_all_centers = n <= RDF_MAX_CENTER_SAMPLES;
    let centers: Vec<usize> = if use_all_centers {
        (0..n).collect()
    } else {
        (0..RDF_MAX_CENTER_SAMPLES)
            .map(|k| (k * n) / RDF_MAX_CENTER_SAMPLES)
            .collect()
    };

    let mut sampled_species_counts = vec![0usize; num_species];
    let mut valid_centers = 0usize;
    for &idx in &centers {
        if is_finite_pos(snapshot.positions[idx], snapshot.is_3d) {
            valid_centers += 1;
            let t = snapshot.types.get(idx).copied().unwrap_or(0);
            if let Ok(sp) = species_ids.binary_search(&t) {
                sampled_species_counts[sp] += 1;
            }
        }
    }

    let pair_slot = |a: usize, b: usize| -> usize {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        lo * num_species - (lo * (lo.saturating_sub(1))) / 2 + (hi - lo)
    };

    let cell_size = if n < 256 { r_max } else { r_max / 4.0 };
    let grid = SpatialGrid::build(snapshot, None, cell_size);
    let dr = r_max as f64 / bins as f64;
    let r_max_sq = (r_max as f64) * (r_max as f64);
    let pair_weight: u64 = if use_all_centers { 2 } else { 1 };

    let (total_hist, pair_hists) = centers
        .par_iter()
        .fold(
            || (vec![0u64; bins], vec![vec![0u64; bins]; num_pairs]),
            |(mut tot, mut pairs), &i| {
                let pos_i = snapshot.positions[i];
                if !is_finite_pos(pos_i, snapshot.is_3d) {
                    return (tot, pairs);
                }
                let type_i = snapshot.types.get(i).copied().unwrap_or(0);
                let slot_i = species_ids.binary_search(&type_i).ok();
                grid.for_each_candidate_within(pos_i, r_max, |j| {
                    if use_all_centers {
                        if j <= i {
                            return;
                        }
                    } else if j == i {
                        return;
                    }
                    let delta = snapshot.min_image_delta(snapshot.positions[j], pos_i);
                    let d2 = (delta[0] as f64) * (delta[0] as f64)
                        + (delta[1] as f64) * (delta[1] as f64)
                        + if snapshot.is_3d {
                            (delta[2] as f64) * (delta[2] as f64)
                        } else {
                            0.0
                        };
                    if d2 >= r_max_sq || !d2.is_finite() {
                        return;
                    }
                    let r = d2.sqrt();
                    let bin = ((r / dr).floor() as usize).min(bins - 1);
                    tot[bin] += pair_weight;
                    if let Some(si) = slot_i {
                        let type_j = snapshot.types.get(j).copied().unwrap_or(0);
                        if let Ok(sj) = species_ids.binary_search(&type_j) {
                            let slot = pair_slot(si, sj);
                            pairs[slot][bin] += pair_weight;
                        }
                    }
                });
                (tot, pairs)
            },
        )
        .reduce(
            || (vec![0u64; bins], vec![vec![0u64; bins]; num_pairs]),
            |(mut tot_a, mut pairs_a), (tot_b, pairs_b)| {
                for (a, b) in tot_a.iter_mut().zip(tot_b.iter()) {
                    *a += *b;
                }
                for (pa, pb) in pairs_a.iter_mut().zip(pairs_b.iter()) {
                    for (a, b) in pa.iter_mut().zip(pb.iter()) {
                        *a += *b;
                    }
                }
                (tot_a, pairs_a)
            },
        );

    let vol = effective_box_volume(snapshot, config.simulation.size.volume(snapshot.is_3d)) as f64;
    let rho_total = n as f64 / vol.max(1e-9);
    let m_total = valid_centers as f64;

    let mut r_bins = Vec::with_capacity(bins);
    let mut shell_vols = Vec::with_capacity(bins);
    for b in 0..bins {
        let r_lo = b as f64 * dr;
        let r_hi = (b + 1) as f64 * dr;
        let r_mid = 0.5 * (r_lo + r_hi);
        r_bins.push(r_mid as f32);
        let shell = if snapshot.is_3d {
            (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3))
        } else {
            2.0 * PI * r_mid * dr
        };
        shell_vols.push(shell);
    }

    let total_gr: Vec<f32> = (0..bins)
        .map(|b| {
            let expected = m_total * rho_total * shell_vols[b];
            if expected > 1e-12 {
                (total_hist[b] as f64 / expected) as f32
            } else {
                0.0
            }
        })
        .collect();

    let mut pair_gr = Vec::with_capacity(num_pairs);
    for a in 0..num_species {
        for b in a..num_species {
            let slot = pair_slot(a, b);
            let hist = &pair_hists[slot];
            let pair_factor = if a == b {
                (sampled_species_counts[a] as f64) * (total_species_counts[a] as f64)
                    / vol.max(1e-9)
            } else {
                ((sampled_species_counts[a] as f64) * (total_species_counts[b] as f64)
                    + (sampled_species_counts[b] as f64) * (total_species_counts[a] as f64))
                    / vol.max(1e-9)
            };
            let gr: Vec<f32> = (0..bins)
                .map(|bin| {
                    let expected = pair_factor * shell_vols[bin];
                    if expected > 1e-12 {
                        (hist[bin] as f64 / expected) as f32
                    } else {
                        0.0
                    }
                })
                .collect();
            let label = format!("{}-{}", species_names[a], species_names[b]);
            pair_gr.push((label, gr));
        }
    }

    RdfResult {
        r_bins,
        total_gr,
        pair_gr,
    }
}
