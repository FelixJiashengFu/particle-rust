//! Contact mixing and connected same-species domains. The reference shuffles
//! species labels without replacement on a fixed undirected contact graph.
use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use hive_core::{BoundaryMode, ParticleSnapshot, MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};
use rayon::prelude::*;
use serde::Serialize;

use crate::materials::Components;
use crate::replicates::mean_finite;
use crate::spatial::{is_finite_pos, PeriodicGridF64, SpatialGrid};
use crate::trajectory::{minimum_image, Trajectory};

const MAX_CANDIDATES: u64 = 25_000_000;
const MAX_PAIR_ROWS: usize = 500_000;

#[derive(Clone, Debug, Serialize)]
pub struct PairMix {
    pub a: usize,
    pub b: usize,
    pub contacts: u64,
    pub fraction: Option<f64>,
    pub random_fraction: Option<f64>,
    pub enrichment: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct MixingFrame {
    pub step: u64,
    pub time: f64,
    pub contacts: u64,
    pub unlike: u64,
    pub unlike_fraction: Option<f64>,
    pub random_unlike: Option<f64>,
    pub mixing_ratio: Option<f64>,
    pub domains: usize,
    pub largest_domain: usize,
    pub species_counts: Vec<usize>,
    pub largest_by_species: Vec<usize>,
    /// Upper triangle including the diagonal, in (a, b) order.
    pub pairs: Vec<PairMix>,
}

#[derive(Debug, Serialize)]
pub struct MixingSeries {
    pub schema: &'static str,
    pub dimensions: usize,
    pub cutoff: f64,
    pub every: usize,
    pub species: Vec<String>,
    pub frames: Vec<MixingFrame>,
}

fn share(observed: u64, total: u64) -> Option<f64> {
    (total != 0).then_some(observed as f64 / total as f64)
}

fn relative(observed: Option<f64>, expected: Option<f64>) -> Option<f64> {
    Some(observed? / expected.filter(|&v| v > 0.)?)
}

struct Contacts<'a> {
    tags: &'a [u32],
    components: Components,
    counts: Vec<usize>,
    pairs: Vec<u64>,
    total: u64,
    unlike: u64,
    visits: u64,
}

impl<'a> Contacts<'a> {
    fn new(tags: &'a [u32], species: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_SPECIES_COUNT).contains(&species),
            "invalid species count"
        );
        ensure!(
            (1..=MAX_PARTICLE_COUNT as usize).contains(&tags.len()),
            "invalid particle count"
        );
        let mut counts = vec![0; species];
        for &tag in tags {
            ensure!((tag as usize) < species, "unknown species index {tag}");
            counts[tag as usize] += 1;
        }
        Ok(Self {
            tags,
            components: Components::new(tags.len(), tags.len()),
            counts,
            pairs: vec![0; species * species],
            total: 0,
            unlike: 0,
            visits: 0,
        })
    }

    fn consider(&mut self, i: usize, j: usize, close: impl FnOnce() -> bool) {
        if j <= i {
            return;
        }
        self.visits += 1;
        if self.visits > MAX_CANDIDATES || !close() {
            return;
        }
        let a = self.tags[i] as usize;
        let b = self.tags[j] as usize;
        self.pairs[a.min(b) * self.counts.len() + a.max(b)] += 1;
        self.total += 1;
        if a == b {
            self.components.join(i, j);
        } else {
            self.unlike += 1;
        }
    }

    fn check_budget(&self) -> Result<()> {
        ensure!(self.visits<=MAX_CANDIDATES,"mixing exceeded 25 million candidate pairs in one frame; use a smaller cutoff or sample");
        Ok(())
    }

    fn finish(mut self, step: u64, time: f64) -> MixingFrame {
        let k = self.counts.len();
        let mut largest_by_species = vec![0; k];
        for (i, &tag) in self.tags.iter().enumerate() {
            let size = &mut largest_by_species[tag as usize];
            *size = (*size).max(self.components.size(i));
        }
        let n = self.tags.len() as u64;
        let possible = n * (n - 1) / 2;
        let mut cross = 0;
        let mut pairs = Vec::with_capacity(k * (k + 1) / 2);
        for (a, &na) in self.counts.iter().enumerate() {
            for (b, &nb) in self.counts.iter().enumerate().skip(a) {
                let choices = if a == b {
                    na as u64 * na.saturating_sub(1) as u64 / 2
                } else {
                    let choices = na as u64 * nb as u64;
                    cross += choices;
                    choices
                };
                let contacts = self.pairs[a * k + b];
                let fraction = share(contacts, self.total);
                let random_fraction = share(choices, possible);
                pairs.push(PairMix {
                    a,
                    b,
                    contacts,
                    fraction,
                    random_fraction,
                    enrichment: relative(fraction, random_fraction),
                });
            }
        }
        let unlike_fraction = share(self.unlike, self.total);
        let random_unlike = share(cross, possible);
        MixingFrame {
            step,
            time,
            contacts: self.total,
            unlike: self.unlike,
            unlike_fraction,
            random_unlike,
            mixing_ratio: relative(unlike_fraction, random_unlike),
            domains: self.components.count(),
            largest_domain: largest_by_species.iter().copied().max().unwrap_or(0),
            species_counts: self.counts,
            largest_by_species,
            pairs,
        }
    }
}

/// All species contribute to the denominator, even when Studio displays only one pair.
pub fn mixing_snapshot(snap: &ParticleSnapshot, cutoff: f32) -> Result<MixingFrame> {
    let dims = if snap.is_3d { 3 } else { 2 };
    ensure!(
        snap.len() == snap.types.len()
            && snap.sim_time.is_finite()
            && snap.positions.iter().all(|&p| is_finite_pos(p, snap.is_3d)),
        "incomplete or non-finite snapshot"
    );
    ensure!(cutoff.is_finite() && cutoff > 0., "invalid mixing cutoff");
    if snap.boundary == BoundaryMode::Periodic {
        ensure!(
            snap.box_size[..dims]
                .iter()
                .all(|&l| l.is_finite() && l >= 1e-3 && cutoff <= l / 2.),
            "cutoff exceeds half the periodic box"
        );
    }
    let mut acc = Contacts::new(&snap.types, snap.species_names.len())?;
    let grid = SpatialGrid::build(snap, None, cutoff);
    let r2 = f64::from(cutoff).powi(2);
    for (i, &p) in snap.positions.iter().enumerate() {
        grid.for_each_candidate(p, |j| {
            acc.consider(i, j, || {
                snap.min_image_delta(p, snap.positions[j])
                    .into_iter()
                    .map(|v| f64::from(v).powi(2))
                    .sum::<f64>()
                    < r2
            })
        });
        acc.check_budget()?;
    }
    Ok(acc.finish(snap.step, snap.sim_time))
}

/// Analyze every k-th retained frame. The strict trajectory reader preserves
/// stable particle identity across frames and uses f64 for periodic positions.
pub fn mixing_series(tr: &Trajectory, cutoff: f64, every: usize) -> Result<MixingSeries> {
    tr.check_cutoff(cutoff)?;
    ensure!(
        every > 0 && !tr.frames.is_empty(),
        "need frames and a positive sampling stride"
    );
    let mut index = BTreeMap::new();
    for (_, name) in &tr.identities {
        index.insert(name.as_str(), 0u32);
        ensure!(
            index.len() <= MAX_SPECIES_COUNT,
            "too many species for mixing analysis"
        );
    }
    let k = index.len();
    let rows = tr.frames.len().div_ceil(every);
    ensure!(
        rows.saturating_mul(k * (k + 1) / 2) <= MAX_PAIR_ROWS,
        "mixing output exceeds {MAX_PAIR_ROWS} pair rows; narrow the step window or raise --every"
    );
    for (i, id) in index.values_mut().enumerate() {
        *id = i as u32;
    }
    let tags = tr
        .identities
        .iter()
        .map(|(_, s)| index[s.as_str()])
        .collect::<Vec<_>>();
    let all = (0..tags.len()).collect::<Vec<_>>();
    let r2 = cutoff * cutoff;
    ensure!(
        r2.is_finite() && r2 > 0.,
        "cutoff outside supported numeric range"
    );
    let frames = tr
        .frames
        .par_iter()
        .step_by(every)
        .map(|frame| {
            ensure!(
                frame.time.is_finite() && frame.positions.iter().all(|p| p.is_finite()),
                "non-finite trajectory frame"
            );
            let mut acc = Contacts::new(&tags, k)?;
            let grid =
                PeriodicGridF64::build(&frame.positions, &all, tr.cell, tr.dimensions == 3, cutoff);
            for (i, &p) in frame.positions.iter().enumerate() {
                grid.for_each_candidate(p, |j| {
                    acc.consider(i, j, || {
                        minimum_image(p - frame.positions[j], tr.cell).length_squared() < r2
                    })
                });
                acc.check_budget()?;
            }
            Ok(acc.finish(frame.step, frame.time))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(MixingSeries {
        schema: "hive-mixing/1",
        dimensions: tr.dimensions,
        cutoff,
        every,
        species: index.into_keys().map(str::to_owned).collect(),
        frames,
    })
}

/// Scalar summary observables for a mixing time series.
///
/// Equilibrated means discard the leading 20% of retained frames (`frames.len() / 5`, which is 0
/// for fewer than 5 frames) so transient initial mixing does not bias steady-state averages.
pub fn mixing_scalars(frames: &[MixingFrame]) -> BTreeMap<String, Option<f64>> {
    let discard = frames.len() / 5;
    let tail = &frames[discard..];

    let mean_mixing_ratio = mean_finite(&tail.iter().map(|f| f.mixing_ratio).collect::<Vec<_>>());
    let mean_unlike_fraction =
        mean_finite(&tail.iter().map(|f| f.unlike_fraction).collect::<Vec<_>>());
    let mean_largest_domain = mean_finite(
        &tail
            .iter()
            .map(|f| Some(f.largest_domain as f64))
            .collect::<Vec<_>>(),
    );
    let mean_domains = mean_finite(
        &tail
            .iter()
            .map(|f| Some(f.domains as f64))
            .collect::<Vec<_>>(),
    );

    let last = frames.last();
    let final_mixing_ratio = last.and_then(|f| f.mixing_ratio);
    let final_unlike_fraction = last.and_then(|f| f.unlike_fraction);
    let final_largest_domain = last.map(|f| f.largest_domain as f64);

    let mut scalars = BTreeMap::new();
    scalars.insert("mean_mixing_ratio".into(), mean_mixing_ratio);
    scalars.insert("mean_unlike_fraction".into(), mean_unlike_fraction);
    scalars.insert("mean_largest_domain".into(), mean_largest_domain);
    scalars.insert("mean_domains".into(), mean_domains);
    scalars.insert("final_mixing_ratio".into(), final_mixing_ratio);
    scalars.insert("final_unlike_fraction".into(), final_unlike_fraction);
    scalars.insert("final_largest_domain".into(), final_largest_domain);
    scalars
}

#[cfg(test)]
mod tests;
