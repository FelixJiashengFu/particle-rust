//! Pair-resolved morphology of a single snapshot. Distances are in simulation length units.
use anyhow::{ensure, Result};
use hive_core::{BoundaryMode, ParticleSnapshot};
use serde::{Deserialize, Serialize};

use crate::spatial::{is_finite_pos, SpatialGrid};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MaterialsOptions {
    pub species_a: usize,
    pub species_b: usize,
    pub cutoff: f32,
    pub axis: usize,
    pub bins: usize,
}

impl Default for MaterialsOptions {
    fn default() -> Self {
        Self {
            species_a: 0,
            species_b: 1,
            cutoff: 1.5,
            axis: 1,
            bins: 24,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialMorphology {
    pub options: MaterialsOptions,
    pub step: u64,
    pub sim_time: f64,
    pub species_a_name: String,
    pub species_b_name: String,
    pub boundary: BoundaryMode,
    pub dimensions: usize,
    pub count_a: usize,
    pub count_b: usize,
    pub pair_count: u64,
    pub coordination_a: Option<f64>,
    pub coordination_b: Option<f64>,
    pub aggregate_count: Option<usize>,
    pub largest_aggregate: Option<usize>,
    pub overlap: Option<f64>,
    pub axis_min: f64,
    pub axis_length: f64,
    pub bins_a: Vec<usize>,
    pub bins_b: Vec<usize>,
}

/// Union by size and path compression; contacts are streamed, never stored as a matrix.
pub(crate) struct Components {
    parent: Vec<usize>,
    sizes: Vec<usize>,
    count: usize,
    largest: usize,
}

impl Components {
    pub(crate) fn new(len: usize, active: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            sizes: vec![1; len],
            count: active,
            largest: usize::from(active != 0),
        }
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn size(&mut self, index: usize) -> usize {
        let root = self.root(index);
        self.sizes[root]
    }

    fn root(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            self.parent[index] = self.parent[self.parent[index]];
            index = self.parent[index];
        }
        index
    }

    pub(crate) fn join(&mut self, i: usize, j: usize) {
        let (mut a, mut b) = (self.root(i), self.root(j));
        if a != b {
            if self.sizes[a] < self.sizes[b] {
                std::mem::swap(&mut a, &mut b);
            }
            self.parent[b] = a;
            self.sizes[a] += self.sizes[b];
            self.largest = self.largest.max(self.sizes[a]);
            self.count -= 1;
        }
    }
}

fn validate_materials_inputs(
    snapshot: &ParticleSnapshot,
    options: MaterialsOptions,
) -> Result<usize> {
    let dim = if snapshot.is_3d { 3 } else { 2 };
    ensure!(
        options.cutoff.is_finite() && options.cutoff > 0.0,
        "Contact cutoff must be positive and finite"
    );
    ensure!(
        options.axis < dim && (2..=400).contains(&options.bins),
        "Invalid profile axis or slab count"
    );
    ensure!(
        [options.species_a, options.species_b]
            .iter()
            .all(|&s| s < snapshot.species_names.len()),
        "Unknown selected species"
    );
    ensure!(
        snapshot.types.len() == snapshot.len() && snapshot.sim_time.is_finite(),
        "Incomplete snapshot"
    );
    ensure!(
        snapshot.box_size[..dim]
            .iter()
            .all(|&l| l.is_finite() && l > 0.0),
        "Invalid simulation box"
    );
    Ok(dim)
}

struct SpeciesSelection {
    indices_a: Vec<usize>,
    indices_b: Vec<usize>,
    axis_min: f64,
    axis_max: f64,
}

fn collect_species_indices(
    snapshot: &ParticleSnapshot,
    options: MaterialsOptions,
    periodic: bool,
) -> Result<SpeciesSelection> {
    let mut axis_min = 0.0_f64;
    let mut axis_max = f64::from(snapshot.box_size[options.axis]);
    let mut indices_a = Vec::new();
    let mut indices_b = Vec::new();
    for (i, &kind) in snapshot.types.iter().enumerate() {
        let species = kind as usize;
        if species != options.species_a && species != options.species_b {
            continue;
        }
        let p = snapshot.positions[i];
        ensure!(
            is_finite_pos(p, snapshot.is_3d),
            "Selected particle has a non-finite coordinate"
        );
        if !periodic {
            axis_min = axis_min.min(f64::from(p[options.axis]));
            axis_max = axis_max.max(f64::from(p[options.axis]));
        }
        if species == options.species_a {
            indices_a.push(i);
        }
        if species == options.species_b {
            indices_b.push(i);
        }
    }
    Ok(SpeciesSelection {
        indices_a,
        indices_b,
        axis_min,
        axis_max,
    })
}

fn count_contacts(
    snapshot: &ParticleSnapshot,
    indices_a: &[usize],
    indices_b: &[usize],
    cutoff: f32,
    same: bool,
) -> Result<(u64, Option<Components>)> {
    const MAX_CANDIDATES: u64 = 25_000_000;
    let mut components = same.then(|| Components::new(snapshot.len(), indices_a.len()));
    let grid = SpatialGrid::build(snapshot, Some(indices_b), cutoff);
    let cutoff2 = f64::from(cutoff).powi(2);
    let mut pair_count = 0_u64;
    let mut visits = 0_u64;
    for &i in indices_a {
        let center = snapshot.positions[i];
        grid.for_each_candidate(center, |j| {
            visits += 1;
            if visits > MAX_CANDIDATES || (same && j <= i) {
                return;
            }
            let d = snapshot.min_image_delta(center, snapshot.positions[j]);
            let r2: f64 = d.into_iter().map(|x| f64::from(x).powi(2)).sum();
            if r2 < cutoff2 {
                pair_count += 1;
                if let Some(set) = components.as_mut() {
                    set.join(i, j);
                }
            }
        });
        ensure!(
            visits <= MAX_CANDIDATES,
            "More than 25 million neighbour candidates; reduce the cutoff or select a smaller sample"
        );
    }
    Ok((pair_count, components))
}

fn bin_axis_counts(
    snapshot: &ParticleSnapshot,
    indices: &[usize],
    axis: usize,
    bins: usize,
    axis_min: f64,
    axis_length: f64,
    periodic: bool,
) -> Vec<usize> {
    let mut counts = vec![0_usize; bins];
    for &i in indices {
        let x = f64::from(snapshot.positions[i][axis]);
        let offset = if periodic {
            x.rem_euclid(axis_length)
        } else {
            x - axis_min
        };
        let slot = ((offset / axis_length * bins as f64) as usize).min(bins - 1);
        counts[slot] += 1;
    }
    counts
}

/// Unique contact pairs use a strict cutoff with the snapshot's boundary conditions.
/// For identical species the mean degree is 2*pairs/N and isolated beads count as components.
pub fn materials_morphology(
    snapshot: &ParticleSnapshot,
    options: MaterialsOptions,
) -> Result<MaterialMorphology> {
    let dim = validate_materials_inputs(snapshot, options)?;
    let same = options.species_a == options.species_b;
    let periodic = snapshot.boundary == BoundaryMode::Periodic;
    let sel = collect_species_indices(snapshot, options, periodic)?;
    let count_a = sel.indices_a.len();
    let count_b = sel.indices_b.len();
    let (pair_count, components) = count_contacts(
        snapshot,
        &sel.indices_a,
        &sel.indices_b,
        options.cutoff,
        same,
    )?;

    let axis_length = sel.axis_max - sel.axis_min;
    let bins_a = bin_axis_counts(
        snapshot,
        &sel.indices_a,
        options.axis,
        options.bins,
        sel.axis_min,
        axis_length,
        periodic,
    );
    let bins_b = bin_axis_counts(
        snapshot,
        &sel.indices_b,
        options.axis,
        options.bins,
        sel.axis_min,
        axis_length,
        periodic,
    );
    let overlap = (!same && count_a > 0 && count_b > 0).then(|| {
        bins_a
            .iter()
            .zip(&bins_b)
            .map(|(&a, &b)| (a as f64 / count_a as f64).min(b as f64 / count_b as f64))
            .sum::<f64>()
            .min(1.0)
    });
    let ends = pair_count as f64 * if same { 2.0 } else { 1.0 };
    Ok(MaterialMorphology {
        options,
        step: snapshot.step,
        sim_time: snapshot.sim_time,
        dimensions: dim,
        boundary: snapshot.boundary,
        species_a_name: snapshot.species_names[options.species_a].clone(),
        species_b_name: snapshot.species_names[options.species_b].clone(),
        count_a,
        count_b,
        pair_count,
        coordination_a: (count_a > 0).then_some(ends / count_a as f64),
        coordination_b: (count_b > 0).then_some(ends / count_b as f64),
        aggregate_count: components.as_ref().map(|c| c.count),
        largest_aggregate: components.as_ref().map(|c| c.largest),
        axis_min: sel.axis_min,
        axis_length,
        bins_a,
        bins_b,
        overlap,
    })
}
