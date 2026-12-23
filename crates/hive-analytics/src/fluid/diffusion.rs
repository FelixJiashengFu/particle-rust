//! Self-diffusion from displacements over many time origins, and its size correction.

use std::collections::VecDeque;

use anyhow::{ensure, Result};
use hive_core::ParticleSnapshot;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Estimate;
use crate::stats::linear_fit;

/// `ξ` of a periodic cube (Yeh and Hummer, J. Phys. Chem. B 108, 15873, 2004).
const CUBIC_LATTICE_CONSTANT: f64 = 2.837_297;

/// Mean squared displacements per species up to a fixed number of frames, from every frame as a
/// time origin. Only the frames inside the window stay in memory.
pub struct Displacements {
    window: usize,
    species: usize,
    recent: VecDeque<Vec<[f32; 3]>>,
    /// Identity and species of every particle, in the order of the identities.
    particles: Vec<(u32, u32)>,
    /// Summed squares per axis and counts, indexed by `lag·species + type`.
    squares: Vec<[f64; 3]>,
    counts: Vec<u64>,
}

impl Displacements {
    pub fn new(window: usize, species: usize) -> Self {
        let cells = (window + 1) * species;
        Self {
            window,
            species,
            recent: VecDeque::with_capacity(window),
            particles: Vec::new(),
            squares: vec![[0.0; 3]; cells],
            counts: vec![0; cells],
        }
    }

    /// Adds the next equally spaced frame. Particles are matched by `orig_ids`.
    pub fn push(&mut self, frame: &ParticleSnapshot) -> Result<()> {
        let mut order: Vec<usize> = (0..frame.len()).collect();
        order.sort_unstable_by_key(|&i| frame.orig_ids[i]);
        let particles: Vec<(u32, u32)> = order
            .iter()
            .map(|&i| (frame.orig_ids[i], frame.types[i]))
            .collect();
        if self.particles.is_empty() {
            self.particles.clone_from(&particles);
        }
        ensure!(
            self.particles == particles,
            "diffusion needs the same particles in every frame, without reactions"
        );
        ensure!(
            particles.iter().all(|&(_, t)| (t as usize) < self.species),
            "unknown species in the snapshot"
        );
        let positions: Vec<[f32; 3]> = order
            .iter()
            .map(|&i| frame.unwrapped_positions[i])
            .collect();
        let species = self.species;
        for (index, origin) in self.recent.iter().enumerate() {
            let lag = self.recent.len() - index;
            let empty = || vec![([0.0f64; 3], 0u64); species];
            let sums = positions
                .par_iter()
                .zip(origin)
                .zip(&particles)
                .with_min_len(4096)
                .fold(empty, |mut sums, ((now, then), &(_, t))| {
                    let (squares, count) = &mut sums[t as usize];
                    for (k, square) in squares.iter_mut().enumerate() {
                        *square += f64::from(now[k] - then[k]).powi(2);
                    }
                    *count += 1;
                    sums
                })
                .reduce(empty, |a, b| {
                    a.iter()
                        .zip(&b)
                        .map(|(x, y)| (add(x.0, y.0), x.1 + y.1))
                        .collect()
                });
            for (s, (squares, count)) in sums.into_iter().enumerate() {
                let cell = lag * species + s;
                self.squares[cell] = add(self.squares[cell], squares);
                self.counts[cell] += count;
            }
        }
        if self.recent.len() == self.window {
            self.recent.pop_front();
        }
        self.recent.push_back(positions);
        Ok(())
    }

    /// Mean squared displacements of one species along `x`, `y` and `z` at lags `0..=window`.
    pub fn curves(&self, species: usize) -> Vec<[f64; 3]> {
        (0..=self.window)
            .map(|lag| {
                let cell = lag * self.species + species;
                match self.counts[cell] {
                    0 if lag == 0 => [0.0; 3],
                    0 => [f64::NAN; 3],
                    count => self.squares[cell].map(|square| square / count as f64),
                }
            })
            .collect()
    }
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] + b[k])
}

/// Diffusion coefficients along the first `dimensions` axes, from the slope of the second half
/// of the displacement curves. The axes of an isotropic fluid are independent estimates.
pub fn slope_coefficients(
    curves: &[[f64; 3]],
    interval: f64,
    dimensions: usize,
) -> Option<Vec<f64>> {
    slopes(&curves[curves.len() / 2..], interval, dimensions)
}

/// Change of these coefficients from the first to the second half of the fitted part. It is zero
/// once the particles diffuse, and positive while they still remember their velocity.
pub fn slope_growth(curves: &[[f64; 3]], interval: f64, dimensions: usize) -> Option<Vec<f64>> {
    let window = &curves[curves.len() / 2..];
    let middle = window.len() / 2;
    let early = slopes(window.get(..=middle)?, interval, dimensions)?;
    let late = slopes(&window[middle..], interval, dimensions)?;
    Some(late.iter().zip(early).map(|(b, a)| b - a).collect())
}

fn slopes(window: &[[f64; 3]], interval: f64, dimensions: usize) -> Option<Vec<f64>> {
    if window.len() < 3 || window.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    (0..dimensions)
        .map(|axis| {
            let points: Vec<(f64, f64)> = window
                .iter()
                .enumerate()
                .map(|(lag, squares)| (lag as f64 * interval, squares[axis]))
                .collect();
            linear_fit(&points).map(|(slope, _, _)| 0.5 * slope)
        })
        .collect()
}

/// Diffusion of one species in the periodic box, and extrapolated to an infinite system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diffusion {
    pub species: String,
    pub periodic: Estimate,
    /// Change of the slope within the fitted part, see [`slope_growth`].
    pub late_change: Estimate,
    /// `D + ξkT/(6πηL)`, for diffusive motion in cubic boxes only.
    pub infinite: Option<Estimate>,
    pub per_run: Vec<f64>,
}

impl Diffusion {
    /// Whether the slope has settled, within three standard errors or 3 %.
    pub fn is_diffusive(&self) -> bool {
        let change = self.late_change.value.abs();
        change <= 3.0 * self.late_change.sem || change <= 0.03 * self.periodic.value.abs()
    }
}

/// Hydrodynamic correction of a diffusion coefficient in a periodic cube of edge `edge`.
pub fn infinite_size(periodic: Estimate, viscosity: Estimate, kt: f64, edge: f64) -> Estimate {
    let shift = CUBIC_LATTICE_CONSTANT * kt / (6.0 * std::f64::consts::PI * viscosity.value * edge);
    let shift_error = shift * viscosity.sem / viscosity.value;
    Estimate {
        value: periodic.value + shift,
        sem: periodic.sem.hypot(shift_error),
    }
}

#[cfg(test)]
mod tests;
