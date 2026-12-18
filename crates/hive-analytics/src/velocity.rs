use std::collections::HashMap;

use hive_core::ParticleSnapshot;
use serde::{Deserialize, Serialize};

const MAX_VELOCITY_SPECIES: usize = 256;

/// Speed distribution histogram for a single species on the shared bin grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeciesVelocityHistogram {
    pub species_name: String,
    pub count: usize,
    pub mass: f32,
    pub densities: Vec<f32>,
    pub maxwell_boltzmann: Vec<f32>,
    pub mean_speed: f32,
    pub rms_speed: f32,
}

/// Speed distribution histogram paired with the theoretical Maxwell-Boltzmann curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VelocityHistogram {
    pub bin_centers: Vec<f32>,
    pub densities: Vec<f32>,
    pub maxwell_boltzmann: Vec<f32>,
    pub mean_speed: f32,
    pub rms_speed: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_species: Vec<SpeciesVelocityHistogram>,
}

#[inline]
fn maxwell_boltzmann_pdf(vc: f64, t_eff: f64, is_3d: bool, sqrt_2_over_pi: f64) -> f64 {
    if t_eff <= 1e-12 {
        return 0.0;
    }
    if is_3d {
        sqrt_2_over_pi * (vc * vc / (t_eff * t_eff.sqrt())) * (-vc * vc / (2.0 * t_eff)).exp()
    } else {
        (vc / t_eff) * (-vc * vc / (2.0 * t_eff)).exp()
    }
}

/// Computes a normalized speed probability density histogram and exact 2D/3D Maxwell-Boltzmann
/// reference curve, plus parallel per-species histograms and mass-specific Maxwell-Boltzmann
/// curves on the shared bin grid.
///
/// For homogeneous unit-mass particles (`m = 1`), the reference reduces exactly to:
/// - 2D: `f(v) = (v / T) * exp(-v^2 / (2 T))`
/// - 3D: `f(v) = sqrt(2 / pi) * (v^2 / T^1.5) * exp(-v^2 / (2 T))`
///
/// For mixed or non-unit species masses, it uses the mass-weighted mixture at kinetic `T`.
fn empty_velocity_histogram() -> VelocityHistogram {
    VelocityHistogram {
        bin_centers: Vec::new(),
        densities: Vec::new(),
        maxwell_boltzmann: Vec::new(),
        mean_speed: 0.0,
        rms_speed: 0.0,
        per_species: Vec::new(),
    }
}

pub fn compute_velocity_histogram(snapshot: &ParticleSnapshot, bins: usize) -> VelocityHistogram {
    let n = snapshot.len();
    if n == 0 || bins == 0 {
        return empty_velocity_histogram();
    }

    let dim = if snapshot.is_3d { 3.0f64 } else { 2.0f64 };
    let max_type = snapshot
        .types
        .iter()
        .copied()
        .max()
        .map_or(0, |t| (t as usize).saturating_add(1));
    let num_species = snapshot
        .species_names
        .len()
        .max(max_type)
        .min(MAX_VELOCITY_SPECIES);

    let mut speeds = Vec::with_capacity(n);
    let mut type_ids = Vec::with_capacity(n);
    let mut sum_v = 0.0f64;
    let mut sum_v2 = 0.0f64;
    let mut sum_ke = 0.0f64;
    let mut max_v = 0.0f64;
    let mut mass_counts: HashMap<u32, usize> = HashMap::new();
    let mut sp_counts = vec![0usize; num_species];
    let mut sp_sum_v = vec![0.0f64; num_species];
    let mut sp_sum_v2 = vec![0.0f64; num_species];

    for i in 0..n {
        let [vx, vy, vz] = snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]);
        let raw_v2 = (vx as f64).powi(2)
            + (vy as f64).powi(2)
            + if snapshot.is_3d {
                (vz as f64).powi(2)
            } else {
                0.0
            };
        let v2 = if raw_v2.is_finite() { raw_v2 } else { 0.0 };
        let v = v2.sqrt();
        let type_id = snapshot.types.get(i).copied().unwrap_or(0) as usize;
        let mass = snapshot
            .species_masses
            .get(type_id)
            .copied()
            .unwrap_or(1.0)
            .max(1e-6);

        speeds.push(v);
        type_ids.push(type_id);
        sum_v += v;
        sum_v2 += v2;
        sum_ke += 0.5 * (mass as f64) * v2;
        if v > max_v {
            max_v = v;
        }
        *mass_counts.entry(mass.to_bits()).or_insert(0) += 1;
        if type_id < num_species {
            sp_counts[type_id] += 1;
            sp_sum_v[type_id] += v;
            sp_sum_v2[type_id] += v2;
        }
    }

    let mean_speed = (sum_v / n as f64) as f32;
    let rms_speed = (sum_v2 / n as f64).sqrt() as f32;
    let temperature = (2.0 * sum_ke) / (dim * n as f64);

    let v_max = if max_v > 1e-8 { max_v * 1.05 } else { 1.0 };
    let dv = v_max / bins as f64;
    let (counts, sp_bin_counts) = bin_speeds(&speeds, &type_ids, bins, num_species, dv);

    let sqrt_2_over_pi = (2.0 / std::f64::consts::PI).sqrt();
    let (bin_centers, densities, maxwell_boltzmann) = build_total_curves(
        &counts,
        n,
        dv,
        temperature,
        snapshot.is_3d,
        sqrt_2_over_pi,
        &mass_counts,
    );

    let per_species = build_per_species_histograms(
        snapshot,
        num_species,
        bins,
        dv,
        temperature,
        sqrt_2_over_pi,
        &sp_counts,
        &sp_sum_v,
        &sp_sum_v2,
        &sp_bin_counts,
    );

    VelocityHistogram {
        bin_centers,
        densities,
        maxwell_boltzmann,
        mean_speed,
        rms_speed,
        per_species,
    }
}

fn bin_speeds(
    speeds: &[f64],
    type_ids: &[usize],
    bins: usize,
    num_species: usize,
    dv: f64,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut counts = vec![0usize; bins];
    let mut sp_bin_counts = vec![vec![0usize; bins]; num_species];
    for (&v, &type_id) in speeds.iter().zip(type_ids.iter()) {
        let idx = ((v / dv).floor() as usize).min(bins - 1);
        counts[idx] += 1;
        if type_id < num_species {
            sp_bin_counts[type_id][idx] += 1;
        }
    }
    (counts, sp_bin_counts)
}

fn build_total_curves(
    counts: &[usize],
    n: usize,
    dv: f64,
    temperature: f64,
    is_3d: bool,
    sqrt_2_over_pi: f64,
    mass_counts: &HashMap<u32, usize>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let bins = counts.len();
    let mut bin_centers = Vec::with_capacity(bins);
    let mut densities = Vec::with_capacity(bins);
    let mut maxwell_boltzmann = Vec::with_capacity(bins);
    let inv_n_dv = 1.0 / (n as f64 * dv);

    for (b, &c) in counts.iter().enumerate() {
        let vc = (b as f64 + 0.5) * dv;
        bin_centers.push(vc as f32);
        densities.push((c as f64 * inv_n_dv) as f32);
        let mb = if temperature <= 1e-12 {
            0.0
        } else {
            mass_counts
                .iter()
                .map(|(&mass_bits, &sp_count)| {
                    let mass = f32::from_bits(mass_bits) as f64;
                    let pdf = maxwell_boltzmann_pdf(vc, temperature / mass, is_3d, sqrt_2_over_pi);
                    (sp_count as f64 / n as f64) * pdf
                })
                .sum()
        };
        maxwell_boltzmann.push(mb as f32);
    }
    (bin_centers, densities, maxwell_boltzmann)
}

#[allow(clippy::too_many_arguments)]
fn build_per_species_histograms(
    snapshot: &ParticleSnapshot,
    num_species: usize,
    bins: usize,
    dv: f64,
    temperature: f64,
    sqrt_2_over_pi: f64,
    sp_counts: &[usize],
    sp_sum_v: &[f64],
    sp_sum_v2: &[f64],
    sp_bin_counts: &[Vec<usize>],
) -> Vec<SpeciesVelocityHistogram> {
    if num_species <= 1 {
        return Vec::new();
    }
    (0..num_species)
        .map(|s| {
            let count = sp_counts[s];
            let mass = snapshot
                .species_masses
                .get(s)
                .copied()
                .unwrap_or(1.0)
                .max(1e-6);
            let species_name = snapshot
                .species_names
                .get(s)
                .filter(|name| !name.trim().is_empty())
                .cloned()
                .unwrap_or_else(|| format!("species_{s}"));
            let sp_mean = if count > 0 {
                (sp_sum_v[s] / count as f64) as f32
            } else {
                0.0
            };
            let sp_rms = if count > 0 {
                (sp_sum_v2[s] / count as f64).sqrt() as f32
            } else {
                0.0
            };
            let inv_sp_dv = if count > 0 {
                1.0 / (count as f64 * dv)
            } else {
                0.0
            };
            let t_eff = if temperature > 1e-12 {
                temperature / (mass as f64)
            } else {
                0.0
            };
            let sp_densities = sp_bin_counts[s]
                .iter()
                .map(|&c| (c as f64 * inv_sp_dv) as f32)
                .collect();
            let sp_mb = (0..bins)
                .map(|b| {
                    let vc = (b as f64 + 0.5) * dv;
                    maxwell_boltzmann_pdf(vc, t_eff, snapshot.is_3d, sqrt_2_over_pi) as f32
                })
                .collect();
            SpeciesVelocityHistogram {
                species_name,
                count,
                mass,
                densities: sp_densities,
                maxwell_boltzmann: sp_mb,
                mean_speed: sp_mean,
                rms_speed: sp_rms,
            }
        })
        .collect()
}
