//! Thermodynamic summary statistics (including heat capacity from fluctuations) and
//! Einstein diffusion fits from MSD histories.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::series::{linear_fit, series_stats, SeriesStats};
use crate::msd::MsdPoint;
use crate::thermo::ThermoPoint;

/// Which ensemble the energy fluctuations come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ensemble {
    /// Constant energy: heat capacity from kinetic-energy fluctuations (Lebowitz–Percus–Verlet).
    Nve,
    /// A canonical thermostat (e.g. Langevin): from total-energy fluctuations.
    Nvt,
    /// Constant pressure: energy fluctuations mix heat capacity and compressibility, so no
    /// `C_V` follows from them. [`crate::fluid::response`] evaluates this ensemble.
    Npt,
}

/// The thermodynamic statistics of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermoSummary {
    pub temperature: SeriesStats,
    pub kinetic: SeriesStats,
    pub potential: SeriesStats,
    pub total: SeriesStats,
    pub pressure: SeriesStats,
    pub ensemble: Ensemble,
    /// Heat capacity per particle `C_V / (N k_B)`, when the fluctuations allow one.
    pub cv_per_particle: Option<f64>,
    /// Number density of a run at constant pressure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density: Option<SeriesStats>,
}

/// Statistics of the thermodynamic history: the first `discard` share is treated as
/// equilibration and left out.
pub fn thermo_summary(
    points: &[ThermoPoint],
    n_particles: usize,
    is_3d: bool,
    ensemble: Ensemble,
    discard: f64,
) -> Option<ThermoSummary> {
    let t: Vec<f64> = points.iter().map(|p| p.time).collect();
    let col =
        |f: fn(&ThermoPoint) -> f32| -> Vec<f64> { points.iter().map(|p| f(p) as f64).collect() };
    let temperature = series_stats(&t, &col(|p| p.temperature), discard)?;
    let kinetic = series_stats(&t, &col(|p| p.kinetic_energy), discard)?;
    let potential = series_stats(&t, &col(|p| p.potential_energy), discard)?;
    let total = series_stats(&t, &col(|p| p.total_energy), discard)?;
    let pressure = series_stats(&t, &col(|p| p.pressure), discard)?;
    let n = n_particles as f64;
    let d = if is_3d { 3.0 } else { 2.0 };
    let temp = temperature.mean;
    let cv_per_particle = if n < 1.0 || temp <= 0.0 {
        None
    } else {
        match ensemble {
            Ensemble::Nvt => {
                let cv = total.std.powi(2) / (temp * temp);
                Some(cv / n)
            }
            Ensemble::Nve => {
                // <δK²> = (d N T² / 2)(1 − d N / (2 C_V))  ⇒  C_V/N = (d/2) / (1 − x)
                let x = 2.0 * kinetic.std.powi(2) / (d * n * temp * temp);
                (x < 0.98).then(|| 0.5 * d / (1.0 - x))
            }
            Ensemble::Npt => None,
        }
    }
    .filter(|v| v.is_finite() && *v > 0.0);
    let densities: Option<Vec<f64>> = points.iter().map(|p| p.density(n_particles)).collect();
    let density = densities.and_then(|density| series_stats(&t, &density, discard));
    Some(ThermoSummary {
        temperature,
        kinetic,
        potential,
        total,
        pressure,
        ensemble,
        cv_per_particle,
        density,
    })
}

/// The self-diffusion coefficient from the long-time slope of the MSD (Einstein relation,
/// `MSD = 2 d D t`), and the anomalous exponent `α` of `MSD ∝ t^α` (≈ 2 ballistic, 1
/// diffusive, < 1 caged or glassy).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiffusionFit {
    pub d: f64,
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
    pub alpha: Option<f64>,
    /// Time window of the fit.
    pub t_from: f64,
    pub t_to: f64,
    pub n: usize,
}

/// Fits the MSD after skipping the first `skip` share of its time span (the ballistic part).
pub fn diffusion_fit(history: &[MsdPoint], is_3d: bool, skip: f64) -> Option<DiffusionFit> {
    diffusion_fit_with_origin(history, is_3d, skip, None)
}

fn diffusion_fit_series(
    pts: &[(f64, f64)],
    is_3d: bool,
    skip: f64,
    origin_time: Option<f64>,
) -> Option<DiffusionFit> {
    if pts.len() < 5 {
        return None;
    }
    let t_first = pts[0].0;
    let span = pts[pts.len() - 1].0 - t_first;
    if span <= 0.0 {
        return None;
    }
    let from = t_first + span * skip.clamp(0.0, 0.9);
    let window: Vec<(f64, f64)> = pts.iter().copied().filter(|p| p.0 >= from).collect();
    if window.len() < 3 {
        return None;
    }
    let (slope, intercept, r2) = linear_fit(&window)?;
    let d = slope / (2.0 * if is_3d { 3.0 } else { 2.0 });
    // log–log slope over the same window, relative to the MSD's true origin in time.
    let origin = origin_time
        .filter(|&o| o.is_finite() && o <= t_first)
        .unwrap_or(t_first);
    let logs: Vec<(f64, f64)> = window
        .iter()
        .filter(|(t, m)| *t > origin && *m > 0.0)
        .map(|(t, m)| ((t - origin).ln(), m.ln()))
        .collect();
    let alpha = (logs.len() >= 3)
        .then(|| linear_fit(&logs).map(|f| f.0))
        .flatten();
    Some(DiffusionFit {
        d,
        slope,
        intercept,
        r2,
        alpha,
        t_from: window[0].0,
        t_to: window[window.len() - 1].0,
        n: window.len(),
    })
}

/// Fits the MSD after skipping the first `skip` share of its time span (the ballistic part),
/// using `origin_time` as the MSD reference time `t₀` for the log–log exponent `α` when
/// finite and not after the first retained sample.
pub fn diffusion_fit_with_origin(
    history: &[MsdPoint],
    is_3d: bool,
    skip: f64,
    origin_time: Option<f64>,
) -> Option<DiffusionFit> {
    let pts: Vec<(f64, f64)> = history
        .iter()
        .map(|p| (p.time, p.msd as f64))
        .filter(|(t, m)| t.is_finite() && m.is_finite())
        .collect();
    diffusion_fit_series(&pts, is_3d, skip, origin_time)
}

/// Fits an independent [`DiffusionFit`] for every species present in `history`.
pub fn per_species_diffusion_fits(
    history: &[MsdPoint],
    species_names: &[String],
    is_3d: bool,
    skip: f64,
    origin_time: Option<f64>,
) -> BTreeMap<String, DiffusionFit> {
    let max_sp = history
        .iter()
        .map(|p| p.per_species_msd.len())
        .max()
        .unwrap_or(0);
    let mut fits = BTreeMap::new();
    for s in 0..max_sp {
        let pts: Vec<(f64, f64)> = history
            .iter()
            .filter_map(|p| {
                let m = p.per_species_msd.get(s).copied()? as f64;
                (p.time.is_finite() && m.is_finite()).then_some((p.time, m))
            })
            .collect();
        if let Some(fit) = diffusion_fit_series(&pts, is_3d, skip, origin_time) {
            let name = species_names
                .get(s)
                .filter(|n| !n.trim().is_empty())
                .cloned()
                .unwrap_or_else(|| format!("species_{s}"));
            fits.insert(name, fit);
        }
    }
    fits
}
