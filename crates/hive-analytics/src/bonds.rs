use std::collections::BTreeMap;

use hive_core::{BondStyle, BoundaryMode, ParticleSnapshot, ResolvedBondRule, SimulationConfig};
use serde::{Deserialize, Serialize};

use crate::spatial::{is_finite_pos, SpatialGrid};

/// Renderable bond segment between two particles `a` and `b` (snapshot indices).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondSegment {
    pub a: usize,
    pub b: usize,
    pub pos_a: [f32; 3],
    pub pos_b: [f32; 3],
    pub kind: BondStyle,
    pub length: f32,
    pub color: [f32; 4],
    pub radius: f32,
}

/// Individual MIC-detected bond record suitable for tabular export (`bonds.csv`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondRecord {
    pub a: usize,
    pub b: usize,
    pub orig_id_a: u32,
    pub orig_id_b: u32,
    pub species_a: String,
    pub species_b: String,
    pub pair: String,
    pub length: f32,
    pub kind: BondStyle,
    pub wraps_periodic: bool,
}

/// Per-species-pair bond count and bond length statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondPairSummary {
    pub pair: String,
    pub count: usize,
    pub mean_length: f64,
    pub min_length: f64,
    pub max_length: f64,
    pub std_length: f64,
}

/// Complete MIC bond analysis (counts, length statistics, and individual records).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondAnalysis {
    pub total_bonds: usize,
    pub periodic_wrapping_bonds: usize,
    pub mean_length: Option<f64>,
    pub min_length: Option<f64>,
    pub max_length: Option<f64>,
    pub std_length: Option<f64>,
    pub per_pair: Vec<BondPairSummary>,
    pub bonds: Vec<BondRecord>,
}

struct DetectedBond {
    segment: BondSegment,
    type_a: usize,
    type_b: usize,
    wraps_periodic: bool,
}

fn build_pair_rules(
    rules: &[ResolvedBondRule],
    num_species: usize,
) -> (Vec<Vec<&ResolvedBondRule>>, f32) {
    let mut pair_rules: Vec<Vec<&ResolvedBondRule>> = vec![Vec::new(); num_species * num_species];
    let mut max_cutoff = 0.0f32;
    for rule in rules {
        if rule.cutoff <= 0.0 || rule.species_a >= num_species || rule.species_b >= num_species {
            continue;
        }
        max_cutoff = max_cutoff.max(rule.cutoff);
        pair_rules[rule.species_a * num_species + rule.species_b].push(rule);
        if rule.species_a != rule.species_b {
            pair_rules[rule.species_b * num_species + rule.species_a].push(rule);
        }
    }
    (pair_rules, max_cutoff)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_bond_candidate(
    snapshot: &ParticleSnapshot,
    i: usize,
    j: usize,
    pos_a: [f32; 3],
    type_a: usize,
    num_species: usize,
    pair_rules: &[Vec<&ResolvedBondRule>],
    skip_periodic_wrap: bool,
) -> Option<DetectedBond> {
    let pos_b = snapshot.positions[j];
    if !is_finite_pos(pos_b, snapshot.is_3d) {
        return None;
    }
    let type_b = snapshot.types.get(j).copied().unwrap_or(0) as usize;
    if type_b >= num_species {
        return None;
    }
    let candidates = &pair_rules[type_a * num_species + type_b];
    if candidates.is_empty() {
        return None;
    }

    let mic = snapshot.min_image_delta(pos_b, pos_a);
    let dist_sq =
        mic[0] * mic[0] + mic[1] * mic[1] + if snapshot.is_3d { mic[2] * mic[2] } else { 0.0 };
    if dist_sq <= 1e-12 || !dist_sq.is_finite() {
        return None;
    }
    let dist = dist_sq.sqrt();
    let rule = candidates.iter().find(|r| dist <= r.cutoff)?;

    let wraps_periodic = if snapshot.boundary == BoundaryMode::Periodic {
        let raw_dx = pos_b[0] - pos_a[0];
        let raw_dy = pos_b[1] - pos_a[1];
        let raw_dz = if snapshot.is_3d {
            pos_b[2] - pos_a[2]
        } else {
            0.0
        };
        (raw_dx - mic[0]).abs() > 1e-3
            || (raw_dy - mic[1]).abs() > 1e-3
            || (raw_dz - mic[2]).abs() > 1e-3
    } else {
        false
    };

    // Skip drawing bonds that wrap across periodic box edges when rendering.
    if skip_periodic_wrap && wraps_periodic {
        return None;
    }

    let pa = if snapshot.is_3d {
        pos_a
    } else {
        [pos_a[0], pos_a[1], 0.0]
    };
    let pb = if snapshot.is_3d {
        pos_b
    } else {
        [pos_b[0], pos_b[1], 0.0]
    };

    Some(DetectedBond {
        segment: BondSegment {
            a: i,
            b: j,
            pos_a: pa,
            pos_b: pb,
            kind: rule.style,
            length: dist,
            color: rule.color,
            radius: rule.radius,
        },
        type_a,
        type_b,
        wraps_periodic,
    })
}

fn detect_bonds_inner(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    skip_periodic_wrap: bool,
) -> Vec<DetectedBond> {
    let n = snapshot.len();
    if n < 2 {
        return Vec::new();
    }

    let mut rules = config.resolve_bond_rules();
    if rules.is_empty() {
        return Vec::new();
    }
    // Sort ascending by cutoff so the tightest matching bond rule wins when multiple rules share a pair.
    rules.sort_by(|a, b| a.cutoff.total_cmp(&b.cutoff));

    let num_species = snapshot
        .species_names
        .len()
        .max(config.species_count())
        .max(1);
    let (pair_rules, max_cutoff) = build_pair_rules(&rules, num_species);
    if max_cutoff <= 0.0 {
        return Vec::new();
    }

    let grid = SpatialGrid::build(snapshot, None, max_cutoff);
    let mut bonds = Vec::new();

    for i in 0..n {
        let pos_a = snapshot.positions[i];
        if !is_finite_pos(pos_a, snapshot.is_3d) {
            continue;
        }
        let type_a = snapshot.types.get(i).copied().unwrap_or(0) as usize;
        if type_a >= num_species {
            continue;
        }

        grid.for_each_candidate(pos_a, |j| {
            if j <= i {
                return;
            }
            if let Some(bond) = evaluate_bond_candidate(
                snapshot,
                i,
                j,
                pos_a,
                type_a,
                num_species,
                &pair_rules,
                skip_periodic_wrap,
            ) {
                bonds.push(bond);
            }
        });
    }

    bonds
}

/// Detects active bonds matching `config.resolve_bond_rules()`, MIC-aware, omitting segments
/// that wrap across periodic box boundaries so rendered visuals stay clean.
pub fn detect_bonds(snapshot: &ParticleSnapshot, config: &SimulationConfig) -> Vec<BondSegment> {
    detect_bonds_inner(snapshot, config, true)
        .into_iter()
        .map(|b| b.segment)
        .collect()
}

/// Detects all active MIC bonds matching `config.resolve_bond_rules()`, including bonds
/// that cross periodic box boundaries.
pub fn detect_bonds_mic(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
) -> Vec<BondSegment> {
    detect_bonds_inner(snapshot, config, false)
        .into_iter()
        .map(|b| b.segment)
        .collect()
}

fn length_stats(lengths: &[f64]) -> Option<(f64, f64, f64, f64)> {
    let n = lengths.len();
    if n == 0 {
        return None;
    }
    let mean = lengths.iter().sum::<f64>() / n as f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &l in lengths {
        min_v = min_v.min(l);
        max_v = max_v.max(l);
    }
    let std = if n >= 2 {
        let var = lengths.iter().map(|&l| (l - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    Some((mean, min_v, max_v, std))
}

/// Enumerates all MIC bonds (including periodic boundary-crossing bonds) and computes
/// overall and per-pair bond count and length statistics.
pub fn summarize_bonds(snapshot: &ParticleSnapshot, config: &SimulationConfig) -> BondAnalysis {
    let detected = detect_bonds_inner(snapshot, config, false);
    let species_name = |idx: usize| -> String {
        snapshot
            .species_names
            .get(idx)
            .or_else(|| config.particles.get(idx).map(|s| &s.name))
            .cloned()
            .unwrap_or_else(|| format!("S{idx}"))
    };

    let mut all_lengths = Vec::with_capacity(detected.len());
    let mut per_pair_lengths: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut records = Vec::with_capacity(detected.len());
    let mut periodic_wrapping_bonds = 0usize;

    for b in detected {
        if b.wraps_periodic {
            periodic_wrapping_bonds += 1;
        }
        let sp_a = species_name(b.type_a);
        let sp_b = species_name(b.type_b);
        let pair = if b.type_a <= b.type_b {
            format!("{sp_a}-{sp_b}")
        } else {
            format!("{sp_b}-{sp_a}")
        };
        let len_f64 = b.segment.length as f64;
        all_lengths.push(len_f64);
        per_pair_lengths
            .entry(pair.clone())
            .or_default()
            .push(len_f64);

        let orig_id_a = snapshot
            .orig_ids
            .get(b.segment.a)
            .copied()
            .unwrap_or(b.segment.a as u32);
        let orig_id_b = snapshot
            .orig_ids
            .get(b.segment.b)
            .copied()
            .unwrap_or(b.segment.b as u32);

        records.push(BondRecord {
            a: b.segment.a,
            b: b.segment.b,
            orig_id_a,
            orig_id_b,
            species_a: sp_a,
            species_b: sp_b,
            pair,
            length: b.segment.length,
            kind: b.segment.kind,
            wraps_periodic: b.wraps_periodic,
        });
    }

    let (mean_length, min_length, max_length, std_length) = match length_stats(&all_lengths) {
        Some((mean, min_v, max_v, std)) => (Some(mean), Some(min_v), Some(max_v), Some(std)),
        None => (None, None, None, None),
    };

    let per_pair = per_pair_lengths
        .into_iter()
        .filter_map(|(pair, lengths)| {
            let (mean_length, min_length, max_length, std_length) = length_stats(&lengths)?;
            Some(BondPairSummary {
                pair,
                count: lengths.len(),
                mean_length,
                min_length,
                max_length,
                std_length,
            })
        })
        .collect();

    BondAnalysis {
        total_bonds: records.len(),
        periodic_wrapping_bonds,
        mean_length,
        min_length,
        max_length,
        std_length,
        per_pair,
        bonds: records,
    }
}
