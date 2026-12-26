//! Shear viscosity from the Green–Kubo relation, with errors from independent estimates.
//!
//! `η(t) = V/(kT)·∫₀ᵗ ⟨P_xy(0)·P_xy(s)⟩ ds`. In an isotropic fluid every component of the traceless
//! symmetric tensor gives the same integral (Daivis and Evans, J. Chem. Phys. 100, 541, 1994).
//! Written in orthonormal components, five in 3D and two in 2D, these are uncorrelated. Each
//! component of each run is therefore one estimate, and their spread gives the error.

use anyhow::{ensure, Result};
use hive_core::PressureTensor;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Estimate;

/// Independent shear components of the tensor.
const fn component_count(is_3d: bool) -> usize {
    if is_3d {
        5
    } else {
        2
    }
}

/// The tensor written in orthonormal traceless components, whose squares add up to `P:P`. Each
/// has twice the variance of `P_xy`.
fn components(tensor: &PressureTensor, is_3d: bool) -> [f64; 5] {
    let [xx, yy, zz, xy, xz, yz] = tensor.0;
    let root2 = std::f64::consts::SQRT_2;
    if is_3d {
        [
            root2 * xy,
            root2 * xz,
            root2 * yz,
            (xx - yy) / root2,
            (2.0 * zz - xx - yy) / 6f64.sqrt(),
        ]
    } else {
        [root2 * xy, (xx - yy) / root2, 0.0, 0.0, 0.0]
    }
}

/// `⟨P_xy(0)·P_xy(t)⟩` at lags `0..=max_lag`, averaged over time origins, as estimated by each
/// independent component.
pub fn shear_correlations(
    series: &[PressureTensor],
    is_3d: bool,
    max_lag: usize,
) -> Result<Vec<Vec<f64>>> {
    ensure!(
        max_lag >= 2 && series.len() > max_lag.saturating_mul(2),
        "the run holds {} stress samples, too few for a correlation window of {max_lag}",
        series.len()
    );
    let rows: Vec<[f64; 5]> = series.iter().map(|t| components(t, is_3d)).collect();
    ensure!(
        rows.iter().flatten().all(|v| v.is_finite()),
        "the pressure tensor is not finite"
    );
    let lags: Vec<[f64; 5]> = (0..=max_lag)
        .into_par_iter()
        .map(|lag| {
            let origins = rows.len() - lag;
            let mut sums = [0.0; 5];
            for (a, b) in rows[..origins].iter().zip(&rows[lag..]) {
                for (sum, (x, y)) in sums.iter_mut().zip(a.iter().zip(b)) {
                    *sum += x * y;
                }
            }
            sums.map(|sum| sum / (2.0 * origins as f64))
        })
        .collect();
    Ok((0..component_count(is_3d))
        .map(|k| lags.iter().map(|row| row[k]).collect())
        .collect())
}

/// `η(t)` by the trapezoidal rule from a correlation function sampled every `interval`.
pub fn running_integral(correlation: &[f64], interval: f64, volume: f64, kt: f64) -> Vec<f64> {
    let scale = volume / kt * interval;
    let mut total = 0.0;
    std::iter::once(0.0)
        .chain(correlation.windows(2).map(|pair| {
            total += 0.5 * (pair[0] + pair[1]) * scale;
            total
        }))
        .collect()
}

/// Viscosity from a set of independent runs.
///
/// The integral always ends with the correlation window. Ending it where the mean appears to
/// level off looks attractive, but such a limit depends on the noise: for a known correlation
/// function with a slow tail it gave values that were too low with errors that were too small.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Viscosity {
    pub value: Estimate,
    /// Change of the integral over the second half of the window, compatible with zero when the
    /// window is long enough.
    pub late_change: Estimate,
    pub per_run: Vec<f64>,
    pub times: Vec<f64>,
    pub correlation: Vec<f64>,
    /// Mean running integral with its error at every time.
    pub running: Vec<Estimate>,
}

impl Viscosity {
    pub fn is_settled(&self) -> bool {
        self.late_change.value.abs() <= 2.0 * self.late_change.sem
    }
}

/// Combines the correlation functions of independent runs, each with its own temperature.
pub fn viscosity(
    runs: &[Vec<Vec<f64>>],
    temperatures: &[f64],
    interval: f64,
    volume: f64,
) -> Result<Viscosity> {
    let correlations: Vec<&Vec<f64>> = runs.iter().flatten().collect();
    ensure!(
        correlations.len() >= 4 && runs.len() == temperatures.len(),
        "at least four independent estimates are needed for an error"
    );
    let length = correlations[0].len();
    ensure!(
        length >= 3
            && correlations.iter().all(|c| c.len() == length)
            && runs.iter().all(|run| run.len() == runs[0].len()),
        "runs need correlation functions of equal length"
    );
    ensure!(
        interval > 0.0 && volume > 0.0 && temperatures.iter().all(|&t| t > 0.0),
        "interval, volume and temperatures must be positive"
    );
    let integrals: Vec<Vec<f64>> = runs
        .iter()
        .zip(temperatures)
        .flat_map(|(run, &kt)| {
            run.iter()
                .map(move |c| running_integral(c, interval, volume, kt))
        })
        .collect();
    let last = length - 1;
    let across = |f: &dyn Fn(&Vec<f64>) -> f64| -> Vec<f64> { integrals.iter().map(f).collect() };
    let estimate = |values: &[f64]| {
        Estimate::of_independent(values)
            .ok_or_else(|| anyhow::anyhow!("the integral is not finite"))
    };
    let at_end = across(&|run| run[last]);
    let components = correlations.len() / runs.len();
    Ok(Viscosity {
        value: estimate(&at_end)?,
        late_change: estimate(&across(&|run| run[last] - run[last / 2]))?,
        times: (0..length).map(|k| k as f64 * interval).collect(),
        correlation: (0..length)
            .map(|k| correlations.iter().map(|c| c[k]).sum::<f64>() / correlations.len() as f64)
            .collect(),
        running: (0..length)
            .map(|k| estimate(&across(&|run| run[k])))
            .collect::<Result<_>>()?,
        per_run: at_end
            .chunks(components)
            .map(|run| run.iter().sum::<f64>() / components as f64)
            .collect(),
    })
}

#[cfg(test)]
mod tests;
