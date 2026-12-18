use std::collections::BTreeMap;

use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::rdf::RdfResult;
use crate::spatial::effective_box_volume;
use crate::stats::{rdf_shells, structure_factor, RdfShells, StructureFactor};

struct SpeciesPairCounts {
    vol: f64,
    names_by_id: Vec<String>,
    species_counts: BTreeMap<String, usize>,
}

impl SpeciesPairCounts {
    fn from_snapshot(
        snapshot: &ParticleSnapshot,
        config: Option<&SimulationConfig>,
    ) -> Option<Self> {
        let is_3d = snapshot.is_3d;
        let fallback_vol = config.map_or(1.0, |cfg| cfg.simulation.size.volume(is_3d));
        let vol = effective_box_volume(snapshot, fallback_vol) as f64;
        if !vol.is_finite() || vol <= 0.0 {
            return None;
        }
        let configured_count = config.map_or(0, SimulationConfig::species_count);
        let n_sp = snapshot.species_names.len().max(configured_count);
        let mut names_by_id: Vec<String> = (0..n_sp)
            .map(|i| {
                snapshot
                    .species_names
                    .get(i)
                    .or_else(|| config.and_then(|cfg| cfg.particles.get(i).map(|s| &s.name)))
                    .cloned()
                    .unwrap_or_else(|| format!("S{i}"))
            })
            .collect();
        let mut species_counts: BTreeMap<String, usize> = BTreeMap::new();
        for &t in &snapshot.types {
            let idx = t as usize;
            if idx >= names_by_id.len() {
                names_by_id.resize(idx + 1, String::new());
            }
            if names_by_id[idx].is_empty() {
                names_by_id[idx] = format!("S{idx}");
            }
            *species_counts.entry(names_by_id[idx].clone()).or_insert(0) += 1;
        }
        Some(Self {
            vol,
            names_by_id,
            species_counts,
        })
    }

    /// Resolves `(count_a, count_b)` for a `pair_name` like `"Na-Cl"` (handling hyphenated names).
    fn pair_counts(&self, pair_name: &str) -> (usize, usize) {
        self.names_by_id
            .iter()
            .enumerate()
            .find_map(|(a, name_a)| {
                let rest = pair_name.strip_prefix(name_a)?.strip_prefix('-')?;
                let name_b = self
                    .names_by_id
                    .iter()
                    .skip(a)
                    .find(|name_b| name_b.as_str() == rest)?;
                Some((
                    self.species_counts.get(name_a).copied().unwrap_or(0),
                    self.species_counts.get(name_b).copied().unwrap_or(0),
                ))
            })
            .or_else(|| {
                pair_name.rsplit_once('-').map(|(a, b)| {
                    (
                        self.species_counts.get(a).copied().unwrap_or(0),
                        self.species_counts.get(b).copied().unwrap_or(0),
                    )
                })
            })
            .unwrap_or((0, 0))
    }
}

/// Computes partner-density first coordination shells for each pair curve in `rdf.pair_gr`.
pub fn pair_rdf_shells(
    rdf: &RdfResult,
    snapshot: &ParticleSnapshot,
    config: Option<&SimulationConfig>,
) -> BTreeMap<String, RdfShells> {
    let mut out = BTreeMap::new();
    let Some(table) = SpeciesPairCounts::from_snapshot(snapshot, config) else {
        return out;
    };
    let is_3d = snapshot.is_3d;
    for (pair_name, gr) in &rdf.pair_gr {
        let (_, partner_count) = table.pair_counts(pair_name);
        if partner_count > 0 {
            let rho_b = partner_count as f64 / table.vol;
            if let Some(sh) = rdf_shells(&rdf.r_bins, gr, rho_b, is_3d) {
                out.insert(pair_name.clone(), sh);
            }
        }
    }
    out
}

/// Computes per-pair partial static structure factors `S_ab(q)` from `rdf.pair_gr`
/// using species-specific number density `sqrt(rho_a * rho_b)` without extra neighbor searches.
pub fn pair_structure_factors(
    rdf: &RdfResult,
    snapshot: &ParticleSnapshot,
    config: Option<&SimulationConfig>,
    q_points: usize,
) -> BTreeMap<String, StructureFactor> {
    let mut out = BTreeMap::new();
    let Some(table) = SpeciesPairCounts::from_snapshot(snapshot, config) else {
        return out;
    };
    let is_3d = snapshot.is_3d;
    for (pair_name, gr) in &rdf.pair_gr {
        let (count_a, count_b) = table.pair_counts(pair_name);
        if count_a > 0 && count_b > 0 {
            let rho_ab = ((count_a as f64) * (count_b as f64)).sqrt() / table.vol;
            if let Some(sq) = structure_factor(&rdf.r_bins, gr, rho_ab, is_3d, q_points) {
                out.insert(pair_name.clone(), sq);
            }
        }
    }
    out
}
