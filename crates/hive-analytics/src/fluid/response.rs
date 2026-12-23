//! Density, enthalpy and response functions from fluctuations at constant pressure.
//!
//! With `h = U + P₀V` the configurational enthalpy, the isothermal–isobaric ensemble gives
//! `κ_T = Var V/(kT⟨V⟩)`, `α_P = Cov(V, h)/((kT)²⟨V⟩)` and `C_P = dN/2 + Var h/(kT)²`. The momenta
//! are independent of the box, so their exact part `dN/2` replaces the noisy kinetic energy.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use super::Estimate;
use crate::stats::{linear_fit, split_rhat};

/// Instantaneous totals of one configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub volume: f64,
    pub potential: f64,
    pub kinetic: f64,
    pub virial: f64,
}

/// The imposed state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub particles: usize,
    pub dimensions: usize,
    pub temperature: f64,
    pub pressure: f64,
}

/// Averages and response functions of a set of independent runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Response {
    /// `N/⟨V⟩`.
    pub density: Estimate,
    pub potential_per_particle: Estimate,
    pub enthalpy_per_particle: Estimate,
    /// Isothermal compressibility `κ_T`.
    pub compressibility: Estimate,
    /// Isobaric expansion coefficient `α_P`.
    pub expansion: Estimate,
    /// `C_P/(N k_B)`.
    pub heat_capacity: Estimate,
    /// Mean internal pressure. It equals the imposed pressure in a correct run.
    pub internal_pressure: Estimate,
    pub kinetic_temperature: Estimate,
    pub samples: usize,
    /// Jackknife blocks over all runs.
    pub blocks: usize,
    /// Samples per statistically independent volume.
    pub inefficiency: f64,
    /// Independent volumes per run. Errors are too small when there are only a few, and the
    /// estimate itself cannot fall much below five.
    pub independent_per_run: f64,
    /// Split R-hat of the volume across runs, near 1 when they agree.
    pub volume_rhat: Option<f64>,
}

impl Response {
    /// Whether the volumes of the runs differ by no more than chance. With `n` independent volumes
    /// in half a run, chance alone gives `R² ≈ 1 + 1/n`, and hardly ever more than `1 + 4/n`.
    pub fn runs_agree(&self) -> bool {
        let by_chance = (1.0 + 8.0 / self.independent_per_run).sqrt();
        self.volume_rhat.is_none_or(|r| r <= by_chance.max(1.05))
    }
}

/// Fewest samples that make a block.
pub const SAMPLES_PER_BLOCK: usize = 4;
/// Independent volumes that a block should hold.
const VOLUMES_PER_BLOCK: f64 = 5.0;
/// Fewest blocks over all runs that still give a usable error.
const FEWEST_BLOCKS: usize = 8;

const COLUMNS: usize = 4;
const V: usize = 0;
const H: usize = 1;

/// Sums from which every estimate follows, so that a block can be left out by subtraction.
#[derive(Clone, Copy, Default)]
struct Moments {
    n: f64,
    sum: [f64; COLUMNS],
    vv: f64,
    vh: f64,
    hh: f64,
}

impl Moments {
    fn push(&mut self, row: [f64; COLUMNS]) {
        self.n += 1.0;
        for (total, value) in self.sum.iter_mut().zip(row) {
            *total += value;
        }
        self.vv += row[V] * row[V];
        self.vh += row[V] * row[H];
        self.hh += row[H] * row[H];
    }

    fn combine(&self, other: &Self, sign: f64) -> Self {
        Self {
            n: self.n + sign * other.n,
            sum: std::array::from_fn(|k| self.sum[k] + sign * other.sum[k]),
            vv: self.vv + sign * other.vv,
            vh: self.vh + sign * other.vh,
            hh: self.hh + sign * other.hh,
        }
    }
}

/// Number of estimates that follow from the moments.
const ESTIMATES: usize = 7;

/// Blocks of all runs, as deviations from a common origin to keep the second moments accurate.
struct Blocks {
    origin: [f64; COLUMNS],
    moments: Vec<Moments>,
    kinetic: Vec<f64>,
}

impl Blocks {
    fn new(runs: &[Vec<Sample>], state: &State, per_run: usize) -> Self {
        let (n, d) = (state.particles as f64, state.dimensions as f64);
        let row = |s: &Sample| {
            [
                s.volume,
                s.potential + state.pressure * s.volume,
                s.potential,
                (n * state.temperature + s.virial / d) / s.volume,
            ]
        };
        let origin = row(&runs[0][0]);
        let mut blocks = Self {
            origin,
            moments: Vec::new(),
            kinetic: Vec::new(),
        };
        for run in runs {
            let length = run.len() / per_run;
            for block in run[run.len() - length * per_run..].chunks_exact(length) {
                let mut moments = Moments::default();
                for sample in block {
                    let values = row(sample);
                    moments.push(std::array::from_fn(|k| values[k] - origin[k]));
                }
                blocks.moments.push(moments);
                let kinetic = block.iter().map(|s| s.kinetic).sum::<f64>();
                blocks.kinetic.push(kinetic / length as f64);
            }
        }
        blocks
    }

    /// Density, energy, enthalpy, compressibility, expansion, heat capacity and pressure.
    fn evaluate(&self, m: &Moments, state: &State) -> [f64; ESTIMATES] {
        let (n, d, kt) = (
            state.particles as f64,
            state.dimensions as f64,
            state.temperature,
        );
        let mean: [f64; COLUMNS] = std::array::from_fn(|k| m.sum[k] / m.n);
        let covariance = |xy: f64, a: usize, b: usize| xy / m.n - mean[a] * mean[b];
        let volume = self.origin[V] + mean[V];
        [
            n / volume,
            (self.origin[2] + mean[2]) / n,
            (self.origin[H] + mean[H]) / n + 0.5 * d * kt,
            covariance(m.vv, V, V) / (kt * volume),
            covariance(m.vh, V, H) / (kt * kt * volume),
            0.5 * d + covariance(m.hh, H, H) / (n * kt * kt),
            self.origin[3] + mean[3],
        ]
    }

    /// Bias-corrected estimates with errors from leaving out one block at a time.
    fn jackknife(&self, state: &State) -> [Estimate; ESTIMATES] {
        let total = self
            .moments
            .iter()
            .fold(Moments::default(), |sum, block| sum.combine(block, 1.0));
        let full = self.evaluate(&total, state);
        let left_out: Vec<[f64; ESTIMATES]> = self
            .moments
            .iter()
            .map(|block| self.evaluate(&total.combine(block, -1.0), state))
            .collect();
        let g = left_out.len() as f64;
        std::array::from_fn(|k| {
            let mean = left_out.iter().map(|v| v[k]).sum::<f64>() / g;
            let spread: f64 = left_out.iter().map(|v| (v[k] - mean).powi(2)).sum();
            Estimate {
                value: g * full[k] - (g - 1.0) * mean,
                sem: ((g - 1.0) / g * spread).sqrt(),
            }
        })
    }
}

fn check(runs: &[Vec<Sample>], state: &State, blocks_per_run: usize) -> Result<()> {
    ensure!(
        state.particles > 0 && state.temperature > 0.0,
        "the state needs particles and a temperature"
    );
    ensure!(
        runs.len() * blocks_per_run >= 4,
        "at least four blocks are needed for error estimates"
    );
    ensure!(
        runs.iter()
            .all(|run| run.len() >= SAMPLES_PER_BLOCK * blocks_per_run),
        "at least {SAMPLES_PER_BLOCK} samples per block are needed"
    );
    let finite = |s: &Sample| {
        let values = [s.volume, s.potential, s.kinetic, s.virial];
        s.volume > 0.0 && values.iter().all(|v| v.is_finite())
    };
    ensure!(
        runs.iter().flatten().all(finite),
        "samples must be finite with a positive volume"
    );
    Ok(())
}

/// Evaluates runs that sampled the same state. Errors come from leaving out one block of samples
/// at a time. Every run is cut into at most `most_blocks` blocks, and into fewer when the volume
/// changes slowly, because blocks have to be independent of each other.
pub fn response(runs: &[Vec<Sample>], state: State, most_blocks: usize) -> Result<Response> {
    check(runs, &state, most_blocks)?;
    let volumes: Vec<Vec<f64>> = runs
        .iter()
        .map(|run| run.iter().map(|s| s.volume).collect())
        .collect();
    let chains: Vec<&[f64]> = volumes.iter().map(Vec::as_slice).collect();
    let count = runs.len() as f64;
    let inefficiency = volumes.iter().map(|v| inefficiency(v)).sum::<f64>() / count;
    let samples: usize = runs.iter().map(Vec::len).sum();
    let independent_per_run = samples as f64 / (count * inefficiency);
    let fewest = FEWEST_BLOCKS.div_ceil(runs.len()).min(most_blocks);
    let blocks_per_run = (independent_per_run / VOLUMES_PER_BLOCK) as usize;
    let blocks = Blocks::new(runs, &state, blocks_per_run.clamp(fewest, most_blocks));
    let [density, potential, enthalpy, compressibility, expansion, heat_capacity, pressure] =
        blocks.jackknife(&state);
    let degrees = (state.dimensions * state.particles) as f64;
    let temperatures: Vec<f64> = blocks.kinetic.iter().map(|k| 2.0 * k / degrees).collect();
    Ok(Response {
        density,
        potential_per_particle: potential,
        enthalpy_per_particle: enthalpy,
        compressibility,
        expansion,
        heat_capacity,
        internal_pressure: pressure,
        kinetic_temperature: Estimate::of_independent(&temperatures)
            .ok_or_else(|| anyhow::anyhow!("the kinetic energy is not finite"))?,
        samples,
        blocks: blocks.moments.len(),
        inefficiency,
        independent_per_run,
        volume_rhat: split_rhat(&chains).and_then(|r| r.rhat),
    })
}

/// Linear drift of an equally spaced series over its length, in units of its standard error. The
/// error counts the independent samples among the deviations from the fitted line.
pub fn drift_significance(series: &[f64]) -> Option<f64> {
    let points: Vec<(f64, f64)> = series
        .iter()
        .enumerate()
        .map(|(index, &value)| (index as f64, value))
        .collect();
    let (slope, intercept, _) = linear_fit(&points)?;
    let rest: Vec<f64> = points
        .iter()
        .map(|(x, y)| y - (intercept + slope * x))
        .collect();
    let n = series.len() as f64;
    let variance = rest.iter().map(|v| v * v).sum::<f64>() / n;
    let error = (12.0 * variance * inefficiency(&rest) / n).sqrt();
    (error > 0.0).then(|| slope * (n - 1.0) / error)
}

/// Points of a series that enter its autocorrelation. Longer series are averaged in groups first.
const CORRELATION_POINTS: usize = 8192;

/// Correlated samples per independent one, `1 + 2·Σρ(t)`. The sum ends after five correlation
/// times. Unlike the growth of the error under blocking, it also sees a correlation that is as
/// long as the run.
fn inefficiency(series: &[f64]) -> f64 {
    let group = series.len().div_ceil(CORRELATION_POINTS).max(1);
    let mean = series.iter().sum::<f64>() / series.len() as f64;
    let spread = series.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / series.len() as f64;
    let x: Vec<f64> = series
        .chunks_exact(group)
        .map(|chunk| chunk.iter().sum::<f64>() / group as f64 - mean)
        .collect();
    let covariance = |lag: usize| -> f64 {
        let pairs = x.iter().zip(&x[lag..]);
        pairs.map(|(a, b)| a * b).sum::<f64>() / (x.len() - lag) as f64
    };
    let variance = covariance(0);
    if variance <= 0.0 {
        return 1.0;
    }
    let mut time = 0.5;
    for lag in 1..x.len() / 2 {
        time += covariance(lag) / variance;
        if lag as f64 >= 5.0 * time {
            break;
        }
    }
    // The error of the mean is the same for the series and for its groups.
    (2.0 * time * group as f64 * variance / spread).max(1.0)
}

#[cfg(test)]
mod tests;
