//! Statistics on top of the raw observables: means with honest error bars (block averaging),
//! drifts, heat capacity from energy fluctuations, the diffusion coefficient from the slope of
//! the MSD, the structure of `g(r)` (peaks, coordination number), the static structure factor
//! `S(q)` and density profiles. Reduced units with `k_B = 1` throughout.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use hive_core::ParticleSnapshot;
use serde::{Deserialize, Serialize};

use crate::msd::MsdPoint;
use crate::thermo::ThermoPoint;

/// Summary statistics across an ensemble of independent runs (e.g. multiple random seeds).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnsembleStats {
    pub n: usize,
    pub mean: f64,
    /// Sample standard deviation (`None` when `n < 2`).
    pub std: Option<f64>,
    /// Standard error of the mean `std / sqrt(n)` (`None` when `n < 2`).
    pub sem: Option<f64>,
    pub min: f64,
    pub max: f64,
}

/// Computes mean, sample standard deviation, standard error of the mean, min, and max
/// over finite values from independent ensemble runs. Returns `None` if no finite values exist.
/// Returns `std: None` and `sem: None` when `n < 2`.
pub fn ensemble_stats(values: &[f64]) -> Option<EnsembleStats> {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return None;
    }
    let mean = finite.iter().sum::<f64>() / n as f64;
    let (std, sem) = if n >= 2 {
        let var = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        let s = var.sqrt();
        (Some(s), Some(s / (n as f64).sqrt()))
    } else {
        (None, None)
    };
    let (min, max) = finite
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    Some(EnsembleStats {
        n,
        mean,
        std,
        sem,
        min,
        max,
    })
}

/// Welch–Satterthwaite effective degrees of freedom for a two-sample unequal-variance t-test.
/// Returns `None` when either sample has fewer than 2 observations, standard deviations are
/// invalid/negative, or both variances are zero.
pub fn welch_satterthwaite_df(std_a: f64, n_a: usize, std_b: f64, n_b: usize) -> Option<f64> {
    if n_a < 2 || n_b < 2 || !std_a.is_finite() || !std_b.is_finite() || std_a < 0.0 || std_b < 0.0
    {
        return None;
    }
    let va = (std_a * std_a) / (n_a as f64);
    let vb = (std_b * std_b) / (n_b as f64);
    let num = (va + vb).powi(2);
    let den = (va * va) / ((n_a - 1) as f64) + (vb * vb) / ((n_b - 1) as f64);
    if !num.is_finite() || !den.is_finite() || den <= 0.0 {
        return None;
    }
    let df = num / den;
    (df.is_finite() && df > 0.0).then_some(df)
}

/// Lanczos approximation of `ln(Gamma(z))` for `z > 0` (g = 7, 9 coefficients; ~1e-15 accuracy).
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        PI.ln() - (PI * z).sin().ln() - ln_gamma(1.0 - z)
    } else {
        let z = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
    }
}

/// Continued fraction evaluation for the regularized incomplete beta function (modified Lentz).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        // Odd step
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0`, `b > 0`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    let val = if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_cf(a, b, x) / a
    } else {
        1.0 - bt * beta_cf(b, a, 1.0 - x) / b
    };
    val.clamp(0.0, 1.0)
}

/// Two-sided Student-t p-value `P(|T_df| >= |t_stat|)` computed via the regularized incomplete
/// beta function `I_{df / (df + t^2)}(df / 2, 1 / 2)`.
pub fn student_t_two_sided_p_value(t_stat: f64, df: f64) -> Option<f64> {
    if !t_stat.is_finite() || !df.is_finite() || df <= 0.0 {
        return None;
    }
    let t2 = t_stat * t_stat;
    if !t2.is_finite() {
        return Some(0.0);
    }
    let x = df / (df + t2);
    let p = regularized_incomplete_beta(x, 0.5 * df, 0.5);
    p.is_finite().then_some(p.clamp(0.0, 1.0))
}

/// Benjamini–Hochberg FDR-adjusted q-values for an arbitrary slice of optional p-values.
/// `None` (or non-finite / out-of-range) entries are excluded from the family size `m` and
/// remain `None` in the returned vector.
pub fn benjamini_hochberg_fdr(p_values: &[Option<f64>]) -> Vec<Option<f64>> {
    let mut out = vec![None; p_values.len()];
    let mut valid: Vec<(usize, f64)> = p_values
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let v = (*p)?;
            (v.is_finite() && (0.0..=1.0).contains(&v)).then_some((i, v))
        })
        .collect();
    let m = valid.len();
    if m == 0 {
        return out;
    }
    valid.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    let mf = m as f64;
    let mut running_min = 1.0_f64;
    for (pos, &(idx, p)) in valid.iter().enumerate().rev() {
        let rank = (pos + 1) as f64;
        let q = (p * mf / rank).min(1.0);
        running_min = running_min.min(q);
        out[idx] = Some(running_min);
    }
    out
}
/// Strict statistics retain the same optional uncertainty fields as ensemble_stats.
pub type StrictEnsembleStats = EnsembleStats;

pub fn strict_ensemble_stats(values: &[f64]) -> Option<StrictEnsembleStats> {
    if values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    ensemble_stats(values)
}

/// Summary of one time series.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeriesStats {
    /// Samples used (after discarding the equilibration part).
    pub n: usize,
    pub mean: f64,
    /// Standard deviation of the samples.
    pub std: f64,
    /// Standard error of the mean from block averaging (Flyvbjerg–Petersen): correlated
    /// samples make the naive `std / sqrt(n)` far too optimistic.
    pub sem: f64,
    /// Statistical inefficiency `(sem / naive sem)²`: about how many samples make one
    /// independent one (≥ 1).
    pub inefficiency: f64,
    /// Least-squares slope per unit time.
    pub drift: f64,
    /// Standard error of the drift, from the blocked SEM (`SEM·√12 / span`): a drift several
    /// times this is a real trend, not noise. `None` when the time span is non-positive.
    pub drift_err: Option<f64>,
    /// Time spanned by the samples used.
    pub span: f64,
    pub min: f64,
    pub max: f64,
}

/// Mean, spread, blocked standard error and drift of `y(t)` after discarding the first
/// `discard` share of the samples. `None` with fewer than 4 usable samples.
pub fn series_stats(t: &[f64], y: &[f64], discard: f64) -> Option<SeriesStats> {
    let pairs: Vec<(f64, f64)> = t
        .iter()
        .zip(y)
        .map(|(&a, &b)| (a, b))
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .collect();
    let skip = ((pairs.len() as f64) * discard.clamp(0.0, 0.9)).floor() as usize;
    let pairs = &pairs[skip.min(pairs.len())..];
    let n = pairs.len();
    if n < 4 {
        return None;
    }
    let ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let mean = ys.iter().sum::<f64>() / n as f64;
    let var = ys.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    let std = var.sqrt();
    let naive = (var / n as f64).sqrt();
    let sem = blocked_sem(&ys).max(naive);
    let inefficiency = if naive > 0.0 {
        (sem / naive).powi(2)
    } else {
        1.0
    };
    let (slope, _, _) = linear_fit(pairs).unwrap_or((0.0, mean, 0.0));
    let (min, max) = ys
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let span = pairs[n - 1].0 - pairs[0].0;
    let drift_err = if span > 0.0 && span.is_finite() {
        let err = sem * 12f64.sqrt() / span;
        err.is_finite().then_some(err)
    } else {
        None
    };
    Some(SeriesStats {
        n,
        mean,
        std,
        sem,
        inefficiency,
        drift: slope,
        drift_err,
        span,
        min,
        max,
    })
}

/// Flyvbjerg–Petersen blocking: halve the series repeatedly and take the largest error
/// estimate among levels that still meet a block-count threshold with at least two
/// qualifying levels (trying 32, 16, then 8 blocks; very short series fall back to 8).
pub fn blocked_sem(y: &[f64]) -> f64 {
    let mut estimates: Vec<(usize, f64)> = Vec::new();
    let mut level: Vec<f64> = y.to_vec();
    while level.len() >= 8 {
        let n = level.len() as f64;
        let m = level.iter().sum::<f64>() / n;
        let c0 = level.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n;
        estimates.push((level.len(), (c0 / (n - 1.0)).sqrt()));
        level = level
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[a, b]| 0.5 * (a + b))
            .collect();
    }
    let max_with = |blocks: usize, min_levels: usize| {
        let mut count = 0usize;
        let mut best: Option<f64> = None;
        for &(n, e) in &estimates {
            if n >= blocks {
                count += 1;
                best = Some(best.map_or(e, |a| a.max(e)));
            }
        }
        (count >= min_levels).then_some(best).flatten()
    };
    max_with(32, 2)
        .or_else(|| max_with(16, 2))
        .or_else(|| max_with(8, 2))
        .or_else(|| max_with(8, 1))
        .unwrap_or(0.0)
}

/// Ordinary least squares `y = slope·x + intercept`; returns `(slope, intercept, r²)`.
pub fn linear_fit(xy: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = xy.len();
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mx = xy.iter().map(|p| p.0).sum::<f64>() / nf;
    let my = xy.iter().map(|p| p.1).sum::<f64>() / nf;
    let sxx: f64 = xy.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = xy.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let syy: f64 = xy.iter().map(|p| (p.1 - my).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let r2 = if syy > 0.0 {
        (sxy * sxy) / (sxx * syy)
    } else {
        1.0
    };
    Some((slope, intercept, r2))
}

/// Which ensemble the energy fluctuations come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ensemble {
    /// Constant energy: heat capacity from kinetic-energy fluctuations (Lebowitz–Percus–Verlet).
    Nve,
    /// A canonical thermostat (e.g. Langevin): from total-energy fluctuations.
    Nvt,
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
        }
    }
    .filter(|v| v.is_finite() && *v > 0.0);
    Some(ThermoSummary {
        temperature,
        kinetic,
        potential,
        total,
        pressure,
        ensemble,
        cv_per_particle,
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

/// The shells of `g(r)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RdfShells {
    pub first_peak_r: f64,
    pub first_peak_g: f64,
    /// The first minimum after the first peak: where the first coordination shell ends.
    pub first_min_r: Option<f64>,
    /// Mean number of neighbours inside `first_min_r` (2D: `2πρ∫ g r dr`, 3D: `4πρ∫ g r² dr`).
    pub coordination: Option<f64>,
}

/// Finds the first shell of `g(r)` for a number density `rho`.
pub fn rdf_shells(r: &[f32], g: &[f32], rho: f64, is_3d: bool) -> Option<RdfShells> {
    if !rho.is_finite() || rho <= 0.0 {
        return None;
    }
    let pts: Vec<(f64, f64)> = r
        .iter()
        .zip(g)
        .map(|(&ri, &gi)| (ri as f64, gi as f64))
        .filter(|(ri, gi)| ri.is_finite() && gi.is_finite())
        .collect();
    let n = pts.len();
    if n < 5 {
        return None;
    }
    // A light 3-point smoothing so noise does not fake a minimum.
    let gs: Vec<f64> = (0..n)
        .map(|i| {
            let a = pts[i.saturating_sub(1)].1;
            let b = pts[i].1;
            let c = pts[(i + 1).min(n - 1)].1;
            (a + 2.0 * b + c) / 4.0
        })
        .collect();
    // The first peak: the first local maximum above 1 that is at least 70 % of the highest.
    let gmax = gs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !gmax.is_finite() || gmax <= 1.0 {
        return None;
    }
    let peak = (1..n - 1)
        .find(|&i| gs[i] >= gs[i - 1] && gs[i] >= gs[i + 1] && gs[i] >= 0.7 * gmax)
        .unwrap_or_else(|| {
            gs.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });
    let min =
        (peak + 1..n - 1).find(|&i| gs[i] <= gs[i - 1] && gs[i] < gs[i + 1] && gs[i] < gs[peak]);
    let coordination = min.and_then(|m| {
        let mut sum = 0.0;
        for i in 1..=m {
            let (r0, g0) = pts[i - 1];
            let (r1, g1) = pts[i];
            let f = |rr: f64, gg: f64| if is_3d { gg * rr * rr } else { gg * rr };
            sum += 0.5 * (f(r0, g0) + f(r1, g1)) * (r1 - r0);
        }
        let coord = rho * if is_3d { 4.0 * PI } else { 2.0 * PI } * sum;
        coord.is_finite().then_some(coord)
    });
    Some(RdfShells {
        first_peak_r: pts[peak].0,
        first_peak_g: pts[peak].1,
        first_min_r: min.map(|m| pts[m].0),
        coordination,
    })
}

/// Bessel function `J₀(x)` (Abramowitz & Stegun 9.4.1 / 9.4.3; |error| < 1e-7).
pub fn bessel_j0(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 3.0 {
        let y = (x / 3.0).powi(2);
        1.0 + y
            * (-2.249_999_7
                + y * (1.265_620_8
                    + y * (-0.316_386_6
                        + y * (0.044_447_9 + y * (-0.003_944_4 + y * 0.000_210_0)))))
    } else {
        let y = 3.0 / ax;
        let f0 = 0.797_884_56
            + y * (-0.000_000_77
                + y * (-0.005_527_40
                    + y * (-0.000_095_12
                        + y * (0.001_372_37 + y * (-0.000_728_05 + y * 0.000_144_76)))));
        let t0 = ax - std::f64::consts::FRAC_PI_4
            + y * (-0.041_663_97
                + y * (-0.000_039_54
                    + y * (0.002_625_73
                        + y * (-0.000_541_25 + y * (-0.000_293_33 + y * 0.000_135_58)))));
        f0 * t0.cos() / ax.sqrt()
    }
}

/// The static structure factor from `g(r)` by Fourier transform, with a Lorch window against
/// truncation ripples: 3D `S(q) = 1 + 4πρ ∫ r² (g−1) sin(qr)/(qr) dr`,
/// 2D `S(q) = 1 + 2πρ ∫ r (g−1) J₀(qr) dr`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructureFactor {
    pub q: Vec<f64>,
    pub s: Vec<f64>,
    /// Tallest interior local maximum (`q*`, `S(q*)`) at or above the physical low-`q` floor
    /// (`2 * q_min`, falling back to index `1` if the grid stays below that floor), or `None`
    /// when no interior local maximum exists.
    pub peak: Option<(f64, f64)>,
}

pub fn structure_factor(
    r: &[f32],
    g: &[f32],
    rho: f64,
    is_3d: bool,
    q_points: usize,
) -> Option<StructureFactor> {
    if !rho.is_finite() || rho <= 0.0 || q_points < 8 {
        return None;
    }
    let pts: Vec<(f64, f64)> = r
        .iter()
        .zip(g)
        .map(|(&ri, &gi)| (ri as f64, gi as f64))
        .filter(|(ri, gi)| ri.is_finite() && gi.is_finite())
        .collect();
    let n = pts.len();
    if n < 8 {
        return None;
    }
    let dr = (pts[n - 1].0 - pts[0].0) / (n - 1) as f64;
    let r_max = pts[n - 1].0 + 0.5 * dr;
    if !dr.is_finite() || dr <= 0.0 || !r_max.is_finite() || r_max <= 0.0 {
        return None;
    }
    // From the smallest q the window resolves to a little past the resolution limit.
    let q_min = 2.0 * PI / r_max;
    let q_max = (PI / dr).min(40.0);
    if !q_min.is_finite() || !q_max.is_finite() || q_max <= q_min {
        return None;
    }
    let lorch = |rr: f64| {
        let x = PI * rr / r_max;
        if x.abs() < 1e-9 {
            1.0
        } else {
            x.sin() / x
        }
    };
    let mut q = Vec::with_capacity(q_points);
    let mut s = Vec::with_capacity(q_points);
    for k in 0..q_points {
        let qq = q_min + (q_max - q_min) * k as f64 / (q_points - 1) as f64;
        let mut sum = 0.0;
        for &(rr, gi) in &pts {
            let h = gi - 1.0;
            let kernel = if is_3d {
                let x = qq * rr;
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                rr * rr * sinc
            } else {
                rr * bessel_j0(qq * rr)
            };
            let term = h * kernel * lorch(rr) * dr;
            if term.is_finite() {
                sum += term;
            }
        }
        let pref = if is_3d { 4.0 * PI } else { 2.0 * PI };
        let sq_val = 1.0 + pref * rho * sum;
        if !sq_val.is_finite() {
            return None;
        }
        q.push(qq);
        s.push(sq_val);
    }
    // Anchor the low-q search floor to the physical resolution limit (2 * q_min) so fine radial
    // grids do not push the search past the first liquid peak, and pick the tallest interior
    // local maximum.
    let q_floor = 2.0 * q_min;
    let start = q
        .iter()
        .position(|&qq| qq >= q_floor)
        .filter(|&i| i < q_points - 1)
        .map_or(1, |i| i.max(1));
    let peak = (start..q_points - 1)
        .filter(|&i| {
            s[i].is_finite()
                && s[i] >= s[i - 1]
                && s[i] >= s[i + 1]
                && (s[i] > s[i - 1] || s[i] > s[i + 1])
        })
        .max_by(|&a, &b| s[a].total_cmp(&s[b]))
        .map(|i| (q[i], s[i]));
    Some(StructureFactor { q, s, peak })
}

/// Number density `N / V` (2D: per area) of a snapshot.
pub fn number_density(snapshot: &ParticleSnapshot) -> f64 {
    let v = crate::spatial::effective_box_volume(snapshot, 1.0) as f64;
    if v > 0.0 {
        snapshot.len() as f64 / v
    } else {
        0.0
    }
}

/// Number density per species in slabs along one axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DensityProfile {
    pub axis: usize,
    pub centers: Vec<f64>,
    pub total: Vec<f64>,
    pub per_species: Vec<(String, Vec<f64>)>,
    /// How unevenly the species are spread across the slabs: 0 for a perfect mix, 1 for
    /// complete separation (mean over slabs of `1 − Σ x_s²`-normalised mixing, inverted).
    pub segregation: f64,
}

const MAX_DENSITY_PROFILE_SPECIES: usize = 256;

/// Slab densities along `axis` (0 = x, 1 = y, 2 = z) in `bins` slabs.
pub fn density_profile(
    snapshot: &ParticleSnapshot,
    axis: usize,
    bins: usize,
) -> Option<DensityProfile> {
    let bins = bins.clamp(4, 400);
    let axis = axis.min(if snapshot.is_3d { 2 } else { 1 });
    let len = snapshot.box_size[axis] as f64;
    if !len.is_finite() || len <= 0.0 || snapshot.is_empty() {
        return None;
    }
    let mut species_ids: Vec<u32> = (0..snapshot.species_names.len().min(u32::MAX as usize))
        .map(|i| i as u32)
        .collect();
    species_ids.extend(snapshot.types.iter().copied());
    if snapshot.types.len() < snapshot.positions.len() || species_ids.is_empty() {
        species_ids.push(0);
    }
    species_ids.sort_unstable();
    species_ids.dedup();
    species_ids.truncate(MAX_DENSITY_PROFILE_SPECIES);
    let species = species_ids.len();

    let mut counts = vec![vec![0usize; bins]; species];
    let mut total_counts = vec![0usize; bins];
    for (i, p) in snapshot.positions.iter().enumerate() {
        let x = p[axis] as f64;
        if !x.is_finite() {
            continue;
        }
        let bin = (((x.rem_euclid(len) / len) * bins as f64).floor() as usize).min(bins - 1);
        total_counts[bin] += 1;
        let ty = snapshot.types.get(i).copied().unwrap_or(0);
        if let Ok(slot) = species_ids.binary_search(&ty) {
            counts[slot][bin] += 1;
        }
    }
    let other: f64 = (0..if snapshot.is_3d { 3 } else { 2 })
        .filter(|&a| a != axis)
        .map(|a| snapshot.box_size[a] as f64)
        .product();
    let slab = len / bins as f64 * other.max(1e-12);
    let centers: Vec<f64> = (0..bins)
        .map(|k| (k as f64 + 0.5) * len / bins as f64)
        .collect();
    let per_species: Vec<(String, Vec<f64>)> = counts
        .iter()
        .enumerate()
        .map(|(slot, c)| {
            let raw_id = species_ids[slot];
            let name = snapshot
                .species_names
                .get(raw_id as usize)
                .cloned()
                .unwrap_or_else(|| format!("S{raw_id}"));
            (name, c.iter().map(|&v| v as f64 / slab).collect())
        })
        .collect();
    let total: Vec<f64> = total_counts.iter().map(|&c| c as f64 / slab).collect();
    // Segregation: compare each slab's composition with the global one.
    let n_total: usize = counts.iter().map(|c| c.iter().sum::<usize>()).sum();
    let segregation = if species < 2 || n_total == 0 {
        0.0
    } else {
        let global: Vec<f64> = counts
            .iter()
            .map(|c| c.iter().sum::<usize>() as f64 / n_total as f64)
            .collect();
        let max_dev = 1.0 - global.iter().map(|x| x * x).sum::<f64>();
        if max_dev <= 1e-12 {
            0.0
        } else {
            let mut acc = 0.0;
            let mut weight = 0.0;
            for k in 0..bins {
                let nk: usize = counts.iter().map(|c| c[k]).sum();
                if nk == 0 {
                    continue;
                }
                // Squared distance of the slab's composition from the global one.
                let dev: f64 = counts
                    .iter()
                    .zip(&global)
                    .map(|(c, g)| (c[k] as f64 / nk as f64 - g).powi(2))
                    .sum();
                acc += dev * nk as f64;
                weight += nk as f64;
            }
            (acc / weight / max_dev).clamp(0.0, 1.0)
        }
    };
    Some(DensityProfile {
        axis,
        centers,
        total,
        per_species,
        segregation,
    })
}

/// Exact two-sided binomial sign test p-value for `positive` vs `negative` non-zero pairs.
/// Sums exact binomial tails relative to the modal term so all weights stay at most one,
/// even when the central binomial coefficient overflows `f64`.
pub fn sign_test(positive: usize, negative: usize) -> Option<f64> {
    let n = positive + negative;
    if n == 0 {
        return None;
    }
    let cutoff = positive.min(negative);
    let mode = n / 2;
    if cutoff == mode {
        return Some(1.0);
    }
    let mut weight = 1.0;
    let mut total = if n.is_multiple_of(2) { 1.0 } else { 2.0 };
    let mut tail = 0.0;
    for k in (0..mode).rev() {
        weight *= (k + 1) as f64 / (n - k) as f64;
        total += 2.0 * weight;
        if k <= cutoff {
            tail += 2.0 * weight;
        }
    }
    Some(tail / total)
}

/// Step-down Holm–Bonferroni multiple-testing p-value adjustment.
/// `None` and non-finite entries remain `None` and do not count toward the family size `m`.
pub fn holm_bonferroni(p_values: &[Option<f64>]) -> Vec<Option<f64>> {
    let mut out = vec![None; p_values.len()];
    let mut valid: Vec<(usize, f64)> = p_values
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            let v = p?;
            (v.is_finite() && (0.0..=1.0).contains(&v)).then_some((i, v))
        })
        .collect();
    let m = valid.len();
    if m == 0 {
        return out;
    }
    valid.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut running_max = 0.0f64;
    for (rank, &(idx, p)) in valid.iter().enumerate() {
        let adj = (p * (m - rank) as f64).min(1.0);
        running_max = running_max.max(adj);
        out[idx] = Some(running_max);
    }
    out
}

/// Two-sided 95% Student-t critical value `t_{0.975, df}` for `df >= 1`.
pub fn t_critical_95(df: usize) -> Option<f64> {
    const TABLE: [f64; 30] = [
        12.706_204_736_432_095,
        4.302_652_729_911_275,
        3.182_446_305_284_263,
        2.776_445_105_197_799,
        2.570_581_836_614_739_5,
        2.446_911_848_791_680_6,
        2.364_624_251_010_299_3,
        2.306_004_135_033_370_4,
        2.262_157_162_740_991_5,
        2.228_138_851_964_938_5,
        2.200_985_160_082_949,
        2.178_812_829_663_417_7,
        2.160_368_656_461_012_7,
        2.144_786_687_916_927_3,
        2.131_449_545_559_323,
        2.119_905_299_221_011_2,
        2.109_815_577_833_180_6,
        2.100_922_040_240_96,
        2.093_024_054_408_263,
        2.085_963_447_265_836_4,
        2.079_613_844_727_662,
        2.073_873_067_904_014_7,
        2.068_657_610_419_040_6,
        2.063_898_561_628_020_5,
        2.059_538_552_753_294,
        2.055_529_438_642_871,
        2.051_830_516_480_283_3,
        2.048_407_141_795_244,
        2.045_229_642_132_703,
        2.042_272_456_301_237_3,
    ];
    if df == 0 {
        return None;
    }
    if df <= TABLE.len() {
        return Some(TABLE[df - 1]);
    }
    // Cornish–Fisher expansion around z = Φ⁻¹(0.975) for df > 30.
    let v = df as f64;
    let z = 1.959_963_984_540_054;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    Some(
        z + (z3 + z) / (4.0 * v)
            + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * v * v)
            + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * v * v * v),
    )
}

/// Two-sided 95% Student-t confidence interval `[low, high]` for a sample mean of `n` paired
/// observations with standard error `sem`.
pub fn paired_t_ci95(mean: f64, sem: f64, n: usize) -> Option<[f64; 2]> {
    if n < 2 || !mean.is_finite() || !sem.is_finite() || sem < 0.0 {
        return None;
    }
    let t = t_critical_95(n - 1)?;
    let half = t * sem;
    let lo = mean - half;
    let hi = mean + half;
    (lo.is_finite() && hi.is_finite()).then_some([lo, hi])
}

/// Pure-Rust inverse standard normal CDF `Φ⁻¹(p)` (Acklam's rational approximation,
/// relative accuracy better than `1.15e-9` across `(0, 1)`).
fn ndtri(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Split-chain rank-normalized `R-hat` across independent replica trajectories
/// (Vehtari et al. 2021, modeled on `tools/sampling.py`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitRhat {
    pub count: usize,
    pub common_n: usize,
    pub rhat_bulk: Option<f64>,
    pub rhat_folded: Option<f64>,
    pub rhat: Option<f64>,
    pub warnings: Vec<String>,
}

pub const MIN_RHAT_SAMPLES: usize = 8;

/// Split-chain scale ratio after Blom normal scores with average ranks for ties.
fn rank_rhat(halves: &[Vec<f64>]) -> Option<f64> {
    let m = halves.len();
    let n = halves.first()?.len();
    if m < 2 || n < 2 {
        return None;
    }
    if halves.iter().all(|row| row.iter().all(|&v| v == row[0])) {
        return None;
    }
    let total = m * n;
    let mut indexed: Vec<(usize, f64)> = Vec::with_capacity(total);
    for (r, row) in halves.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            indexed.push((r * n + c, v));
        }
    }
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut scores = vec![0.0f64; total];
    let mut i = 0;
    while i < total {
        let mut j = i + 1;
        while j < total && indexed[j].1 == indexed[i].1 {
            j += 1;
        }
        // 1-based average rank for ties: ((i + 1) + j) / 2.0
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        let z = ndtri((avg_rank - 0.375) / (total as f64 + 0.25));
        for &(pos, _) in &indexed[i..j] {
            scores[pos] = z;
        }
        i = j;
    }
    let mut means = Vec::with_capacity(m);
    let mut within_sum = 0.0;
    for r in 0..m {
        let slice = &scores[r * n..(r + 1) * n];
        let mean = slice.iter().sum::<f64>() / n as f64;
        let var = slice.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        means.push(mean);
        within_sum += var;
    }
    let within = within_sum / m as f64;
    if !within.is_finite() || within <= 0.0 {
        return None;
    }
    let grand_mean = means.iter().sum::<f64>() / m as f64;
    let between_var = means.iter().map(|v| (v - grand_mean).powi(2)).sum::<f64>() / (m - 1) as f64;
    let ratio = 1.0 - 1.0 / (n as f64) + between_var / within;
    (ratio.is_finite() && ratio >= 0.0).then(|| ratio.sqrt())
}

/// Computes cross-seed rank-normalized split-chain `R-hat` (bulk and folded) over the
/// common suffix of two or more replica series. Returns `None` when fewer than 2 chains
/// are provided.
pub fn split_rhat(chains: &[&[f64]]) -> Option<SplitRhat> {
    if chains.len() < 2 {
        return None;
    }
    let common_n = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let mut warnings = Vec::new();
    if common_n < MIN_RHAT_SAMPLES {
        warnings.push("short_tail".to_owned());
    }
    let common: Vec<&[f64]> = chains.iter().map(|c| &c[c.len() - common_n..]).collect();
    if common.iter().any(|c| c.iter().any(|v| !v.is_finite())) {
        warnings.push("non_finite".to_owned());
    }
    if common_n > 0
        && common.iter().any(|c| {
            let (lo, hi) = c
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                });
            lo == hi
        })
    {
        warnings.push("constant".to_owned());
    }
    if common_n > 0 {
        'pair: for i in 0..common.len() {
            for j in (i + 1)..common.len() {
                if common[i] == common[j] {
                    warnings.push("identical_series".to_owned());
                    break 'pair;
                }
            }
        }
    }
    if !warnings.is_empty() {
        return Some(SplitRhat {
            count: chains.len(),
            common_n,
            rhat_bulk: None,
            rhat_folded: None,
            rhat: None,
            warnings,
        });
    }
    let half = common_n / 2;
    let mut halves: Vec<Vec<f64>> = Vec::with_capacity(chains.len() * 2);
    for c in &common {
        halves.push(c[..half].to_vec());
    }
    for c in &common {
        halves.push(c[common_n - half..].to_vec());
    }
    let rhat_bulk = rank_rhat(&halves);
    let mut flat: Vec<f64> = halves.iter().flat_map(|h| h.iter().copied()).collect();
    flat.sort_by(f64::total_cmp);
    let median = if flat.len().is_multiple_of(2) {
        0.5 * (flat[flat.len() / 2 - 1] + flat[flat.len() / 2])
    } else {
        flat[flat.len() / 2]
    };
    let folded_halves: Vec<Vec<f64>> = halves
        .iter()
        .map(|h| h.iter().map(|&v| (v - median).abs()).collect())
        .collect();
    let rhat_folded = rank_rhat(&folded_halves);
    let rhat = match (rhat_bulk, rhat_folded) {
        (Some(b), Some(f)) => {
            let max_r = b.max(f);
            if max_r > 1.01 {
                warnings.push("check_replica_agreement".to_owned());
            }
            Some(max_r)
        }
        _ => {
            warnings.push("zero_within_variance".to_owned());
            None
        }
    };
    Some(SplitRhat {
        count: chains.len(),
        common_n,
        rhat_bulk,
        rhat_folded,
        rhat,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic AR(1) series: correlated noise with a known statistical inefficiency.
    fn ar1(n: usize, phi: f64, seed: u64) -> Vec<f64> {
        let mut s = seed;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Sum of uniforms ≈ normal.
            (0..12)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 11) as f64 / (1u64 << 53) as f64
                })
                .sum::<f64>()
                - 6.0
        };
        let mut x = 0.0;
        (0..n)
            .map(|_| {
                x = phi * x + rnd();
                x
            })
            .collect()
    }

    #[test]
    fn blocking_sees_correlations_the_naive_error_misses() {
        let y = ar1(16384, 0.9, 3);
        let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
        let s = series_stats(&t, &y, 0.0).unwrap();
        // For AR(1) the statistical inefficiency is (1+φ)/(1−φ) = 19.
        assert!(
            s.inefficiency > 9.0 && s.inefficiency < 30.0,
            "{}",
            s.inefficiency
        );
        let white = ar1(16384, 0.0, 5);
        let s = series_stats(&t, &white, 0.0).unwrap();
        assert!(s.inefficiency < 1.6, "{}", s.inefficiency);
        assert!(
            s.drift.abs() < 3.0 * s.drift_err.unwrap(),
            "noise is not a trend"
        );
    }

    #[test]
    fn blocking_evaluates_blocked_level_for_32_to_63_samples() {
        for n in [32usize, 41, 48, 63] {
            let y = ar1(n, 0.9, 17);
            let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let s = series_stats(&t, &y, 0.0).unwrap();
            assert_eq!(s.n, n);
            assert!(
                s.inefficiency > 1.2,
                "n={n}: expected multi-level blocking to detect correlation, got inefficiency={}",
                s.inefficiency
            );
        }
        // Boundary checks: n < 8 returns 0.0; n = 8..15 evaluates level 0; n = 16..31 uses threshold 8.
        assert_eq!(blocked_sem(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), 0.0);
        let y10 = ar1(10, 0.9, 17);
        assert!(blocked_sem(&y10) > 0.0);
        let y24 = ar1(24, 0.9, 17);
        let t24: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let s24 = series_stats(&t24, &y24, 0.0).unwrap();
        assert!(s24.inefficiency > 1.2, "n=24: {}", s24.inefficiency);
        let y64 = ar1(64, 0.9, 17);
        let t64: Vec<f64> = (0..64).map(|i| i as f64).collect();
        let s64 = series_stats(&t64, &y64, 0.0).unwrap();
        assert!(s64.inefficiency > 1.2, "n=64: {}", s64.inefficiency);
    }

    #[test]
    fn linear_fit_and_drift_are_exact_on_a_line() {
        let t: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = t.iter().map(|x| 3.0 * x - 1.0).collect();
        let s = series_stats(&t, &y, 0.2).unwrap();
        assert!((s.drift - 3.0).abs() < 1e-9);
        assert!(
            s.drift.abs() > 3.0 * s.drift_err.unwrap(),
            "a line is a trend"
        );
        assert_eq!(s.n, 40);
        let (m, b, r2) = linear_fit(&t.iter().copied().zip(y).collect::<Vec<_>>()).unwrap();
        assert!((m - 3.0).abs() < 1e-12 && (b + 1.0).abs() < 1e-12 && (r2 - 1.0).abs() < 1e-12);
        assert!(series_stats(&t[..3], &[1.0, 2.0, 3.0], 0.0).is_none());
    }

    #[test]
    fn heat_capacity_of_an_ideal_gas_like_history() {
        // NVT with Etot fluctuations σ_E² = (d/2) N T² gives C_V/N = d/2.
        let n = 1000usize;
        let temp = 1.5f64;
        let sigma = (1.5 * n as f64).sqrt() * temp;
        let noise = ar1(4000, 0.0, 9);
        let pts: Vec<ThermoPoint> = noise
            .iter()
            .enumerate()
            .map(|(i, z)| {
                let e = 1500.0 * temp + sigma * z;
                ThermoPoint {
                    step: i as u64,
                    time: i as f64,
                    kinetic_energy: e as f32,
                    potential_energy: 0.0,
                    total_energy: e as f32,
                    temperature: temp as f32,
                    msqv: 0.0,
                    pressure: 1.0,
                    per_species_msqv: vec![],
                    per_species_counts: vec![],
                }
            })
            .collect();
        let s = thermo_summary(&pts, n, true, Ensemble::Nvt, 0.1).unwrap();
        let cv = s.cv_per_particle.unwrap();
        assert!((cv - 1.5).abs() < 0.12, "{cv}");
        // NVE: with K fluctuations that large, C_V is unbounded (x ≈ 1): no estimate.
        let s = thermo_summary(&pts, n, true, Ensemble::Nve, 0.1).unwrap();
        assert!(s.cv_per_particle.is_none());
    }

    #[test]
    fn diffusion_fit_recovers_d_and_the_exponent() {
        // MSD = 6 D t in 3D with D = 0.25.
        let hist: Vec<MsdPoint> = (0..100)
            .map(|i| {
                let t = i as f64 * 0.1;
                MsdPoint {
                    time: t,
                    msd: (6.0 * 0.25 * t) as f32,
                    diffusion_coeff: 0.0,
                    per_species_msd: vec![],
                    per_species_diffusion: vec![],
                }
            })
            .collect();
        let f = diffusion_fit(&hist, true, 0.3).unwrap();
        assert!((f.d - 0.25).abs() < 1e-4, "{}", f.d);
        assert!((f.alpha.unwrap() - 1.0).abs() < 1e-3);
        assert!(f.r2 > 0.9999);
        // Ballistic: MSD ∝ t² gives α ≈ 2.
        let ballistic: Vec<MsdPoint> = (0..100)
            .map(|i| {
                let t = i as f64 * 0.1;
                MsdPoint {
                    time: t,
                    msd: (t * t) as f32,
                    diffusion_coeff: 0.0,
                    per_species_msd: vec![],
                    per_species_diffusion: vec![],
                }
            })
            .collect();
        let f = diffusion_fit(&ballistic, false, 0.3).unwrap();
        assert!((f.alpha.unwrap() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn rdf_shells_and_coordination_of_an_ideal_shell() {
        // g = 0 inside 1, a peak of height 3 around 1.1, a minimum at ~1.5, then 1.
        let r: Vec<f32> = (0..200).map(|i| 0.025 + i as f32 * 0.05).collect();
        let g: Vec<f32> = r
            .iter()
            .map(|&x| {
                if x < 0.95 {
                    0.0
                } else {
                    let x = x as f64;
                    (1.0 + 2.0 * (-(x - 1.1).powi(2) / 0.01).exp()
                        - 0.6 * (-(x - 1.5).powi(2) / 0.01).exp()) as f32
                }
            })
            .collect();
        let shells = rdf_shells(&r, &g, 0.8, true).unwrap();
        assert!((shells.first_peak_r - 1.1).abs() < 0.06, "{shells:?}");
        assert!(
            (shells.first_min_r.unwrap() - 1.5).abs() < 0.08,
            "{shells:?}"
        );
        let c = shells.coordination.unwrap();
        assert!(c > 4.0 && c < 14.0, "{c}");
        assert!(
            rdf_shells(&r, &vec![1.0; r.len()], 0.8, true).is_none(),
            "no structure, no shell"
        );
    }

    #[test]
    fn bessel_j0_matches_known_values() {
        for (x, v) in [
            (0.0, 1.0),
            (1.0, 0.765_197_686_6),
            (2.404_825_557_7, 0.0),
            (5.0, -0.177_596_771_3),
            (10.0, -0.245_935_764_5),
        ] {
            assert!(
                (bessel_j0(x) - v).abs() < 2e-7,
                "J0({x}) = {} vs {v}",
                bessel_j0(x)
            );
        }
    }

    #[test]
    fn structure_factor_of_an_ideal_gas_is_flat_and_of_a_liquid_has_a_peak() {
        let synthetic_liquid = |r: &[f32]| -> Vec<f32> {
            r.iter()
                .map(|&x| {
                    let x = x as f64;
                    if x < 0.9 {
                        0.0
                    } else {
                        (1.0 + 1.6 * (-(x - 0.8) * 1.2).exp() * (2.0 * PI * (x - 1.05) / 1.0).cos())
                            as f32
                    }
                })
                .collect()
        };

        let r: Vec<f32> = (0..300).map(|i| 0.025 + i as f32 * 0.05).collect();
        let liquid = synthetic_liquid(&r);
        let expected_q_star = 2.0 * PI / 1.05;
        for is_3d in [true, false] {
            let flat = structure_factor(&r, &vec![1.0; r.len()], 0.8, is_3d, 64).unwrap();
            assert!(flat.s.iter().all(|s| (s - 1.0).abs() < 1e-9));
            assert_eq!(flat.peak, None, "{is_3d}: ideal gas should have no peak");

            let sq = structure_factor(&r, &liquid, 0.8, is_3d, 160).unwrap();
            let (q_star, s_star) = sq.peak.unwrap();
            // The first peak sits near 2π / (nearest-neighbour distance ≈ 1.05).
            assert!(
                (q_star - expected_q_star).abs() < 0.75,
                "{is_3d}: q* {q_star} not near {expected_q_star}"
            );
            assert!(s_star > 1.3, "{is_3d}: S(q*) {s_star}");
        }

        // Fine radial grid (r_max = 8.0, bins = 120, q_points = 140) where q_max = 40.0
        // previously pushed q[q_points / 6] past the first peak.
        let bins = 120;
        let r_max = 8.0_f32;
        let dr = r_max / bins as f32;
        let fine_r: Vec<f32> = (0..bins).map(|i| (i as f32 + 0.5) * dr).collect();
        let fine_liquid = synthetic_liquid(&fine_r);
        for is_3d in [true, false] {
            let sq = structure_factor(&fine_r, &fine_liquid, 0.8, is_3d, 140).unwrap();
            let (q_star, s_star) = sq.peak.unwrap();
            let q_first = *sq.q.first().unwrap();
            let q_last = *sq.q.last().unwrap();
            assert!(
                q_star > q_first && q_star < q_last,
                "{is_3d}: q* {q_star} clamped to boundary [{q_first}, {q_last}]"
            );
            assert!(
                (q_star - expected_q_star).abs() < 0.75,
                "{is_3d}: fine-grid q* {q_star} not near {expected_q_star}"
            );
            assert!(s_star > 1.3, "{is_3d}: fine-grid S(q*) {s_star}");
        }
    }

    #[test]
    fn structure_factor_falls_back_to_first_interior_index_when_q_range_is_narrow() {
        // Small r_max so q_min = 2π / 0.25 ≈ 25.13 and 2 * q_min > q_max (= 40.0).
        let bins = 32;
        let r_max = 0.25_f32;
        let dr = r_max / bins as f32;
        let r: Vec<f32> = (0..bins).map(|i| (i as f32 + 0.5) * dr).collect();
        let g: Vec<f32> = r
            .iter()
            .map(|&x| (1.0 + (32.0 * x as f64).sin()) as f32)
            .collect();
        let sq = structure_factor(&r, &g, 1.0, true, 32).unwrap();
        let q_first = *sq.q.first().unwrap();
        let q_last = *sq.q.last().unwrap();
        assert!(2.0 * q_first >= q_last);
        let (q_star, _) = sq
            .peak
            .expect("fallback to start = 1 should find interior peak");
        assert!(q_star > q_first && q_star < q_last);
    }

    #[test]
    fn density_profiles_and_segregation() {
        use hive_core::{BoundaryMode, ParticleSnapshot};
        let mut snap = ParticleSnapshot {
            positions: vec![],
            velocities: vec![],
            forces: vec![],
            potential_energies: vec![],
            unwrapped_positions: vec![],
            types: vec![],
            orig_ids: vec![],
            local_counts: vec![],
            cluster_ids: None,
            step: 0,
            sim_time: 0.0,
            box_size: [10.0, 4.0, 1.0],
            is_3d: false,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["A".into(), "B".into()].into(),
            species_masses: vec![1.0, 1.0].into(),
            species_radii: vec![0.5, 0.5].into(),
        };
        // A on the left half, B on the right: fully separated.
        for i in 0..200 {
            let left = i % 2 == 0;
            let x = if left {
                0.1 + (i as f32 * 0.023) % 4.8
            } else {
                5.1 + (i as f32 * 0.023) % 4.8
            };
            snap.positions.push([x, (i as f32 * 0.37) % 4.0, 0.0]);
            snap.types.push(if left { 0 } else { 1 });
        }
        let p = density_profile(&snap, 0, 10).unwrap();
        assert_eq!(p.centers.len(), 10);
        let total: f64 = p.total.iter().sum::<f64>() * (10.0 / 10.0) * 4.0;
        assert!((total - 200.0).abs() < 1e-6, "{total}");
        assert!(p.segregation > 0.95, "{}", p.segregation);
        // Interleaved: well mixed.
        for (i, t) in snap.types.iter_mut().enumerate() {
            *t = (i / 2 % 2) as u32;
        }
        let p = density_profile(&snap, 0, 10).unwrap();
        assert!(p.segregation < 0.1, "{}", p.segregation);
    }

    #[test]
    fn ensemble_stats_handles_empty_single_and_multi_seed() {
        assert!(ensemble_stats(&[]).is_none());
        assert!(ensemble_stats(&[f64::NAN, f64::INFINITY]).is_none());

        let s1 = ensemble_stats(&[4.2]).unwrap();
        assert_eq!(s1.n, 1);
        assert!((s1.mean - 4.2).abs() < 1e-12);
        assert_eq!(s1.std, None);
        assert_eq!(s1.sem, None);

        let s4 = ensemble_stats(&[2.0, 4.0, 4.0, 6.0, f64::NAN]).unwrap();
        assert_eq!(s4.n, 4);
        assert!((s4.mean - 4.0).abs() < 1e-12);
        let expected_std = (8.0f64 / 3.0).sqrt();
        assert!((s4.std.unwrap() - expected_std).abs() < 1e-12);
        assert!((s4.sem.unwrap() - expected_std / 2.0).abs() < 1e-12);
        assert!((s4.min - 2.0).abs() < 1e-12);
        assert!((s4.max - 6.0).abs() < 1e-12);
    }

    #[test]
    fn welch_df_student_t_p_value_and_bh_fdr_match_reference_values() {
        // Equal variance, equal n=3 -> df = 4.0
        let df_eq = welch_satterthwaite_df(2.0, 3, 2.0, 3).unwrap();
        assert!((df_eq - 4.0).abs() < 1e-12, "df_eq={df_eq}");
        // Unequal variance: std_a=1, n_a=2 (va=0.5); std_b=2, n_b=4 (vb=1.0)
        // num = 1.5^2 = 2.25; den = 0.25/1 + 1.0/3 = 7/12; df = 2.25 / (7/12) = 27/7
        let df_uneq = welch_satterthwaite_df(1.0, 2, 2.0, 4).unwrap();
        assert!((df_uneq - 27.0 / 7.0).abs() < 1e-12, "df_uneq={df_uneq}");
        // Single-sided zero variance -> df = n_nonzero - 1
        let df_one_zero = welch_satterthwaite_df(0.0, 3, 1.5, 5).unwrap();
        assert!((df_one_zero - 4.0).abs() < 1e-12);
        // Invalid inputs
        assert!(welch_satterthwaite_df(1.0, 1, 1.0, 3).is_none());
        assert!(welch_satterthwaite_df(0.0, 3, 0.0, 3).is_none());

        // Reference two-sided Student-t p-values (standard statistical tables / SciPy)
        let cases = [
            (0.0, 1.0, 1.0),
            (1.0, 1.0, 0.5),
            (12.706_204_736_432_095, 1.0, 0.05),
            (4.302_652_729_911_275, 2.0, 0.05),
            (2.570_581_836_614_739_5, 5.0, 0.05),
            (2.228_138_851_964_938_5, 10.0, 0.05),
            (3.169_272_667_175_838, 10.0, 0.01),
            (2.042_272_456_301_237_3, 30.0, 0.05),
            (1.962_339_080_826_407_4, 1000.0, 0.05),
            (-2.228_138_851_964_938_5, 10.0, 0.05),
        ];
        for (t, df, expected_p) in cases {
            let p = student_t_two_sided_p_value(t, df).unwrap();
            assert!(
                (p - expected_p).abs() < 1e-10,
                "t={t}, df={df}: got p={p}, expected {expected_p}"
            );
        }
        // Extreme t-statistic: accurate tiny tail at 1e9 (~6e-36 for df=4) and clean 0.0 on overflow
        let p_huge = student_t_two_sided_p_value(1e9, 4.0).unwrap();
        assert!(p_huge > 0.0 && p_huge < 1e-35, "p_huge={p_huge}");
        assert_eq!(student_t_two_sided_p_value(1e200, 4.0), Some(0.0));
        assert!(student_t_two_sided_p_value(f64::NAN, 4.0).is_none());
        assert!(student_t_two_sided_p_value(1.0, 0.0).is_none());

        // Benjamini-Hochberg FDR adjustment (with None preserved and excluded from m)
        let qs = benjamini_hochberg_fdr(&[Some(0.04), None, Some(0.01), Some(0.03), Some(0.20)]);
        // m = 4; sorted p: 0.01 (rank 1), 0.03 (rank 2), 0.04 (rank 3), 0.20 (rank 4)
        // raw q: 0.04, 0.06, 0.053333..., 0.20 -> step-up min: 0.04, 0.053333..., 0.053333..., 0.20
        assert!(qs[1].is_none());
        assert!((qs[2].unwrap() - 0.04).abs() < 1e-12);
        assert!((qs[3].unwrap() - 0.16 / 3.0).abs() < 1e-12);
        assert!((qs[0].unwrap() - 0.16 / 3.0).abs() < 1e-12);
        assert!((qs[4].unwrap() - 0.20).abs() < 1e-12);
    }

    #[test]
    fn strict_ensemble_stats_rejects_non_finite_and_omits_single_seed_sem() {
        assert!(strict_ensemble_stats(&[]).is_none());
        assert!(strict_ensemble_stats(&[1.0, f64::NAN]).is_none());
        assert!(strict_ensemble_stats(&[1.0, f64::INFINITY]).is_none());
        assert!(strict_ensemble_stats(&[1.0, f64::NEG_INFINITY]).is_none());

        let s1 = strict_ensemble_stats(&[4.2]).unwrap();
        assert_eq!(s1.n, 1);
        assert!((s1.mean - 4.2).abs() < 1e-12);
        assert!(s1.std.is_none());
        assert!(s1.sem.is_none());
        assert!((s1.min - 4.2).abs() < 1e-12);
        assert!((s1.max - 4.2).abs() < 1e-12);

        let s3 = strict_ensemble_stats(&[1.0, 3.0, 5.0]).unwrap();
        assert_eq!(s3.n, 3);
        assert!((s3.mean - 3.0).abs() < 1e-12);
        assert!((s3.std.unwrap() - 2.0).abs() < 1e-12);
        assert!((s3.sem.unwrap() - 2.0 / 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn blocked_sem_runs_blocking_on_length_41_correlated_series() {
        let y = ar1(41, 0.9, 17);
        let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
        let s = series_stats(&t, &y, 0.0).unwrap();
        assert_eq!(s.n, 41);
        assert!(
            s.inefficiency > 1.5,
            "expected blocked SEM to exceed naive SEM on n=41 correlated series, got inefficiency={}",
            s.inefficiency
        );
    }

    #[test]
    fn structure_factor_detects_low_q_primary_peak_below_one_sixth_index() {
        // Nearest-neighbour spacing d ≈ 2.61 -> primary diffraction peak near q* ≈ 2π / 2.61 ≈ 2.41.
        // With dr = 0.1 and n = 120, r_max = 12.0, q_min ≈ 0.524, q_max ≈ 31.4, so q[140/6] ≈ 5.6 > 2.41.
        let r: Vec<f32> = (0..120).map(|i| 0.05 + i as f32 * 0.1).collect();
        let d_spacing = 2.6137f64;
        let g: Vec<f32> = r
            .iter()
            .map(|&x| {
                let x = x as f64;
                if x < 2.0 {
                    0.0
                } else {
                    (1.0 + 1.8
                        * (-(x - 2.0) * 0.35).exp()
                        * (2.0 * PI * (x - d_spacing) / d_spacing).cos()) as f32
                }
            })
            .collect();
        let q_points = 140;
        let sq = structure_factor(&r, &g, 0.08, true, q_points).unwrap();
        let (q_star, s_star) = sq.peak.unwrap();
        let old_cutoff_q = sq.q[q_points / 6];
        assert!(
            q_star < old_cutoff_q,
            "expected primary peak q*={q_star} below old cutoff q[q_points/6]={old_cutoff_q}"
        );
        assert!(
            (q_star - 2.0 * PI / d_spacing).abs() < 0.6,
            "expected q* near {:.3}, got {q_star:.3}",
            2.0 * PI / d_spacing
        );
        assert!(s_star > 1.2, "expected S(q*) > 1.2, got {s_star}");
    }

    #[test]
    fn diffusion_fit_with_origin_preserves_alpha_after_ring_buffer_wrap() {
        // Simulate an MSD ring buffer that drained early points (t < 400) while t0 = 0.0.
        let wrapped: Vec<MsdPoint> = (400..500)
            .map(|i| {
                let t = i as f64 * 0.1;
                MsdPoint {
                    time: t,
                    msd: (6.0 * 0.25 * t) as f32,
                    diffusion_coeff: 0.25,
                    per_species_msd: vec![],
                    per_species_diffusion: vec![],
                }
            })
            .collect();
        let with_origin = diffusion_fit_with_origin(&wrapped, true, 0.3, Some(0.0)).unwrap();
        assert!((with_origin.d - 0.25).abs() < 1e-4, "d = {}", with_origin.d);
        assert!(
            (with_origin.alpha.unwrap() - 1.0).abs() < 1e-3,
            "expected alpha ≈ 1.0 with true origin, got {:?}",
            with_origin.alpha
        );

        // Without origin_time, t0 falls back to pts[0].0, depressing alpha.
        let without_origin = diffusion_fit(&wrapped, true, 0.3).unwrap();
        assert!(without_origin.alpha.unwrap() < 0.5);

        // Non-finite or future origin_time safely falls back to pts[0].0.
        let nan_origin = diffusion_fit_with_origin(&wrapped, true, 0.3, Some(f64::NAN)).unwrap();
        let future_origin =
            diffusion_fit_with_origin(&wrapped, true, 0.3, Some(wrapped[0].time + 10.0)).unwrap();
        assert_eq!(nan_origin.alpha, without_origin.alpha);
        assert_eq!(future_origin.alpha, without_origin.alpha);
    }

    #[test]
    fn sign_test_and_holm_bonferroni_and_paired_ci() {
        assert_eq!(sign_test(0, 0), None);
        assert!((sign_test(4, 1).unwrap() - 0.375).abs() < 1e-15);
        assert_eq!(sign_test(0, 3), Some(0.25));
        assert_eq!(sign_test(6, 0), Some(0.03125));
        assert_eq!(sign_test(5000, 5000), Some(1.0));
        assert_eq!(sign_test(0, 1100), Some(0.0));
        assert!((sign_test(600, 400).unwrap() - 2.728_464_156_065_976e-10).abs() < 1e-22);

        let adj = holm_bonferroni(&[Some(0.01), None, Some(0.04), Some(0.03), Some(0.005)]);
        assert!((adj[4].unwrap() - 0.02).abs() < 1e-12);
        assert!((adj[0].unwrap() - 0.03).abs() < 1e-12);
        assert!((adj[3].unwrap() - 0.06).abs() < 1e-12);
        assert!((adj[2].unwrap() - 0.06).abs() < 1e-12);
        assert_eq!(adj[1], None);

        assert!(paired_t_ci95(1.0, 0.2, 1).is_none());
        let [lo, hi] = paired_t_ci95(10.0, 0.5, 3).unwrap();
        let half = 4.302_652_729_911_275 * 0.5;
        assert!((lo - (10.0 - half)).abs() < 1e-12);
        assert!((hi - (10.0 + half)).abs() < 1e-12);
        assert!((t_critical_95(1000).unwrap() - 1.9623).abs() < 1e-3);
    }

    #[test]
    fn split_rhat_distinguishes_mixed_and_diverged_replicas() {
        // Well-mixed stationary chains with different seeds should have R-hat close to 1.0.
        let c1 = ar1(200, 0.2, 11);
        let c2 = ar1(200, 0.2, 29);
        let c3 = ar1(200, 0.2, 47);
        let mixed = split_rhat(&[&c1, &c2, &c3]).unwrap();
        assert!(
            mixed.rhat.unwrap() < 1.05,
            "mixed chains R-hat should be near 1.0, got {:?}",
            mixed.rhat
        );

        // Diverged chains with shifted means should have large R-hat and trigger warning.
        let shifted: Vec<f64> = c2.iter().map(|x| x + 8.0).collect();
        let bad = split_rhat(&[&c1, &shifted, &c3]).unwrap();
        assert!(bad.rhat.unwrap() > 1.2, "got {:?}", bad.rhat);
        assert!(bad.warnings.iter().any(|w| w == "check_replica_agreement"));

        // Short chains and identical chains emit structured warnings.
        let short = split_rhat(&[&c1[..6], &c2[..6]]).unwrap();
        assert!(short.rhat.is_none());
        assert!(short.warnings.iter().any(|w| w == "short_tail"));

        let dup = split_rhat(&[&c1, &c1]).unwrap();
        assert!(dup.rhat.is_none());
        assert!(dup.warnings.iter().any(|w| w == "identical_series"));

        assert!(split_rhat(&[&c1]).is_none());
    }
}
