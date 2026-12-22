//! Binned weighted histogram analysis (WHAM) for one nonperiodic coordinate.
//!
//! All windows must represent the same equilibrium system and temperature
//! with only the static harmonic restraint varying. Every retained observation
//! has weight one. Decorrelation and equilibration checks belong upstream.
//! See Zhu & Hummer (2012), https://doi.org/10.1002/jcc.21989.

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

mod histogram;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Window {
    pub label: String,
    pub center: f64,
    /// Reduced stiffness. The added potential in kBT is kappa * (x-center)^2 / 2.
    pub kappa: f64,
    pub samples: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub min: f64,
    pub max: f64,
    pub bins: usize,
    pub tolerance: f64,
    pub max_iterations: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Bin {
    pub center: f64,
    pub count: usize,
    pub contributing_windows: usize,
    /// Probability mass, not density. Very small masses may underflow to zero.
    pub probability: f64,
    /// -ln(P / P_max), or None only when this bin was never sampled.
    pub free_energy_kbt: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct WindowStats {
    pub label: String,
    pub center: f64,
    pub kappa: f64,
    pub count: usize,
    /// Negative log of the Boltzmann restraint factor averaged over the recovered profile.
    pub offset_kbt: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Overlap {
    pub left: String,
    pub right: String,
    /// Sum of the smaller of each pair of normalized bin masses, in [0,1].
    pub coefficient: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Profile {
    pub bins: Vec<Bin>,
    /// In input order.
    pub windows: Vec<WindowStats>,
    /// Consecutive windows ordered by restraint center.
    pub adjacent_overlap: Vec<Overlap>,
    pub iterations: usize,
    /// Largest absolute change in a reduced window offset in the last iteration.
    pub residual: f64,
    pub bin_width: f64,
}

/// Recover an equal-width, binned probability distribution. Samples must lie
/// in [min, max]. Internal edges belong to the bin on their right. At least
/// two bins must be populated, and every window must be connected to every
/// other through shared occupied bins. Connectivity and numerical convergence
/// alone do not establish adequate sampling.
pub fn solve(windows: &[Window], options: Options) -> Result<Profile> {
    solve_interruptible(windows, options, &std::sync::atomic::AtomicBool::new(false))
}

/// Same estimator as [`solve`], with per-iteration cancellation for interactive jobs.
pub fn solve_interruptible(
    windows: &[Window],
    options: Options,
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<Profile> {
    let mut profile = histogram::build(windows, options)?;
    let occupied: Vec<_> = profile.bins.iter_mut().filter(|b| b.count != 0).collect();
    let log_counts: Vec<_> = occupied.iter().map(|b| (b.count as f64).ln()).collect();
    let mut states = windows
        .iter()
        .map(|w| State::new(w, &occupied))
        .collect::<Result<Vec<_>>>()?;
    let mut log_p = vec![0.0; occupied.len()];
    let mut residual = f64::INFINITY;
    for iteration in 1..=options.max_iterations {
        ensure!(
            !cancelled.load(std::sync::atomic::Ordering::Relaxed),
            "WHAM cancelled"
        );
        update_distribution(&mut log_p, &log_counts, &states)?;
        residual = update_offsets(&mut states, &log_p)?;
        if residual <= options.tolerance {
            let peak = log_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (bin, lp) in occupied.into_iter().zip(log_p) {
                bin.probability = lp.exp();
                bin.free_energy_kbt = Some(peak - lp);
            }
            for (window, state) in profile.windows.iter_mut().zip(states) {
                window.offset_kbt = state.offset + state.shift;
                ensure!(window.offset_kbt.is_finite(), "window offset overflow");
            }
            profile.iterations = iteration;
            profile.residual = residual;
            return Ok(profile);
        }
    }
    bail!(
        "WHAM did not converge in {} iterations (residual {residual:e}, tolerance {:e})",
        options.max_iterations,
        options.tolerance
    )
}

struct State {
    log_n: f64,
    offset: f64,
    shift: f64,
    bias: Vec<f64>,
}

impl State {
    fn new(window: &Window, bins: &[&mut Bin]) -> Result<Self> {
        let mut bias = Vec::with_capacity(bins.len());
        for bin in bins {
            let delta = bin.center - window.center;
            let energy = 0.5 * window.kappa * delta * delta;
            ensure!(
                energy.is_finite(),
                "bias overflow in window {:?}",
                window.label
            );
            bias.push(energy);
        }
        // A constant per window cancels between its offset and restraint.
        // Remove it before iteration, restore it in the reported offsets.
        let shift = bias.iter().copied().fold(f64::INFINITY, f64::min);
        for value in &mut bias {
            *value -= shift;
        }
        Ok(Self {
            log_n: (window.samples.len() as f64).ln(),
            offset: 0.0,
            shift,
            bias,
        })
    }
}

/// All uses have at least one term. Subtract the maximum before exponentiation.
fn log_sum_exp(terms: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = terms.clone().fold(f64::NEG_INFINITY, f64::max);
    max + terms.map(|v| (v - max).exp()).sum::<f64>().ln()
}

fn update_distribution(log_p: &mut [f64], log_counts: &[f64], states: &[State]) -> Result<()> {
    // P_j proportional to H_j / sum_i N_i exp(f_i - B_ij).
    for (j, lp) in log_p.iter_mut().enumerate() {
        let denominator = log_sum_exp(states.iter().map(|s| s.log_n + (s.offset - s.bias[j])));
        *lp = log_counts[j] - denominator;
    }
    // Shift first to preserve the normalizer even for large bias energies.
    let peak = log_p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let norm = log_p.iter().map(|lp| (lp - peak).exp()).sum::<f64>().ln();
    for lp in log_p {
        *lp = (*lp - peak) - norm;
        ensure!(lp.is_finite(), "non-finite WHAM log probability");
    }
    Ok(())
}

fn update_offsets(states: &mut [State], log_p: &[f64]) -> Result<f64> {
    // f_i = -ln(sum_j P_j exp(-B_ij)).
    let mut residual: f64 = 0.0;
    for state in states {
        let new = -log_sum_exp(log_p.iter().zip(&state.bias).map(|(lp, b)| lp - b));
        ensure!(new.is_finite(), "non-finite WHAM window offset");
        residual = residual.max((new - state.offset).abs());
        state.offset = new;
    }
    Ok(residual)
}
