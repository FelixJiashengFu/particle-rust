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
pub fn compute_rdf(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    r_max: f32,
    bins: usize,
) -> RdfResult {
    let n = snapshot.len();
    if n < 2 || bins == 0 || r_max <= 0.0 || !r_max.is_finite() {
        return empty_rdf_result();
    }

    let species = RdfSpeciesTable::build(snapshot, config);
    if !can_allocate_rdf_buffers(species.num_pairs(), bins) {
        return empty_rdf_result();
    }

    let sampling = select_rdf_centers(snapshot, &species.ids);
    let cell_size = if n < 256 { r_max } else { r_max / 4.0 };
    let grid = SpatialGrid::build(snapshot, None, cell_size);
    let (total_hist, pair_hists) =
        accumulate_rdf_histograms(snapshot, &grid, &species, &sampling, r_max, bins);

    normalize_rdf_result(
        snapshot,
        config,
        &species,
        &sampling,
        &total_hist,
        &pair_hists,
        r_max,
        bins,
    )
}

fn empty_rdf_result() -> RdfResult {
    RdfResult {
        r_bins: Vec::new(),
        total_gr: Vec::new(),
        pair_gr: Vec::new(),
    }
}

fn can_allocate_rdf_buffers(num_pairs: usize, bins: usize) -> bool {
    if num_pairs.checked_mul(bins).is_none() {
        return false;
    }
    let mut probe_bins: Vec<u64> = Vec::new();
    probe_bins.try_reserve_exact(bins).is_ok()
}

struct RdfSpeciesTable {
    ids: Vec<u32>,
    names: Vec<String>,
    total_counts: Vec<usize>,
}

impl RdfSpeciesTable {
    fn build(snapshot: &ParticleSnapshot, config: &SimulationConfig) -> Self {
        let n = snapshot.len();
        let configured_species = snapshot.species_names.len().max(config.species_count());
        let mut ids: Vec<u32> = (0..configured_species.min(u32::MAX as usize))
            .map(|i| i as u32)
            .collect();
        ids.extend(snapshot.types.iter().copied());
        if snapshot.types.len() < n || ids.is_empty() {
            ids.push(0);
        }
        ids.sort_unstable();
        ids.dedup();
        ids.truncate(RDF_MAX_PAIR_SPECIES);

        let names: Vec<String> = ids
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

        let mut total_counts = vec![0usize; ids.len()];
        for i in 0..n {
            let t = snapshot.types.get(i).copied().unwrap_or(0);
            if let Ok(slot) = ids.binary_search(&t) {
                total_counts[slot] += 1;
            }
        }

        Self {
            ids,
            names,
            total_counts,
        }
    }

    #[inline]
    fn num_species(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    fn num_pairs(&self) -> usize {
        let s = self.ids.len();
        s * (s + 1) / 2
    }

    #[inline]
    fn pair_slot(&self, a: usize, b: usize) -> usize {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        lo * self.ids.len() - (lo * (lo.saturating_sub(1))) / 2 + (hi - lo)
    }
}

struct RdfCenterSampling {
    use_all_centers: bool,
    centers: Vec<usize>,
    valid_centers: usize,
    sampled_species_counts: Vec<usize>,
}

fn select_rdf_centers(snapshot: &ParticleSnapshot, species_ids: &[u32]) -> RdfCenterSampling {
    let n = snapshot.len();
    let use_all_centers = n <= RDF_MAX_CENTER_SAMPLES;
    let centers: Vec<usize> = if use_all_centers {
        (0..n).collect()
    } else {
        (0..RDF_MAX_CENTER_SAMPLES)
            .map(|k| (k * n) / RDF_MAX_CENTER_SAMPLES)
            .collect()
    };

    let mut sampled_species_counts = vec![0usize; species_ids.len()];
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

    RdfCenterSampling {
        use_all_centers,
        centers,
        valid_centers,
        sampled_species_counts,
    }
}

fn accumulate_rdf_histograms(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    species: &RdfSpeciesTable,
    sampling: &RdfCenterSampling,
    r_max: f32,
    bins: usize,
) -> (Vec<u64>, Vec<Vec<u64>>) {
    let num_pairs = species.num_pairs();
    let dr = r_max as f64 / bins as f64;
    let r_max_sq = (r_max as f64) * (r_max as f64);
    let pair_weight: u64 = if sampling.use_all_centers { 2 } else { 1 };

    sampling
        .centers
        .par_iter()
        .fold(
            || (vec![0u64; bins], vec![vec![0u64; bins]; num_pairs]),
            |(mut tot, mut pairs), &i| {
                let pos_i = snapshot.positions[i];
                if !is_finite_pos(pos_i, snapshot.is_3d) {
                    return (tot, pairs);
                }
                let type_i = snapshot.types.get(i).copied().unwrap_or(0);
                let slot_i = species.ids.binary_search(&type_i).ok();
                grid.for_each_candidate_within(pos_i, r_max, |j| {
                    if sampling.use_all_centers {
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
                        if let Ok(sj) = species.ids.binary_search(&type_j) {
                            let slot = species.pair_slot(si, sj);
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
        )
}

#[allow(clippy::too_many_arguments)]
fn normalize_rdf_result(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    species: &RdfSpeciesTable,
    sampling: &RdfCenterSampling,
    total_hist: &[u64],
    pair_hists: &[Vec<u64>],
    r_max: f32,
    bins: usize,
) -> RdfResult {
    let dr = r_max as f64 / bins as f64;
    let vol = effective_box_volume(snapshot, config.simulation.size.volume(snapshot.is_3d)) as f64;
    let rho_total = snapshot.len() as f64 / vol.max(1e-9);
    let m_total = sampling.valid_centers as f64;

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

    let num_species = species.num_species();
    let mut pair_gr = Vec::with_capacity(species.num_pairs());
    for a in 0..num_species {
        for b in a..num_species {
            let slot = species.pair_slot(a, b);
            let hist = &pair_hists[slot];
            let pair_factor = if a == b {
                (sampling.sampled_species_counts[a] as f64) * (species.total_counts[a] as f64)
                    / vol.max(1e-9)
            } else {
                ((sampling.sampled_species_counts[a] as f64) * (species.total_counts[b] as f64)
                    + (sampling.sampled_species_counts[b] as f64)
                        * (species.total_counts[a] as f64))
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
            let label = format!("{}-{}", species.names[a], species.names[b]);
            pair_gr.push((label, gr));
        }
    }

    RdfResult {
        r_bins,
        total_gr,
        pair_gr,
    }
}
