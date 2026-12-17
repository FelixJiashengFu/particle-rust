//! Time-series statistics: Flyvbjerg–Petersen block averaging, drift estimation, and OLS fits.

use serde::{Deserialize, Serialize};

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
