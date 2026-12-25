//! Time-series statistics: standard errors from block averaging and from autocorrelation, drift
//! estimation, and OLS fits.

use serde::{Deserialize, Serialize};

/// Independent samples below which a standard error is only a rough guess.
pub const MIN_EFFECTIVE_SAMPLES: f64 = 20.0;

/// Summary of one time series.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeriesStats {
    /// Samples used (after discarding the equilibration part).
    pub n: usize,
    pub mean: f64,
    /// Standard deviation of the samples.
    pub std: f64,
    /// Standard error of the mean: the larger one of block averaging (Flyvbjerg–Petersen) and of
    /// the summed autocorrelation. Correlated samples make the naive `std / sqrt(n)` far too
    /// optimistic.
    pub sem: f64,
    /// Statistical inefficiency `(sem / naive sem)²`: about how many samples make one
    /// independent one (≥ 1).
    pub inefficiency: f64,
    /// Least-squares slope per unit time.
    pub drift: f64,
    /// Standard error of the drift, from the scatter around the fitted trend. It is widened when
    /// that scatter holds few independent samples, so that three times this error is the limit
    /// between noise and drift at any length. `None` when the time span is non-positive.
    pub drift_err: Option<f64>,
    /// Time spanned by the samples used.
    pub span: f64,
    pub min: f64,
    pub max: f64,
}

impl SeriesStats {
    /// Statistically independent samples among the `n`.
    pub fn effective_samples(&self) -> f64 {
        self.n as f64 / self.inefficiency.max(1.0)
    }
}

/// Mean, spread, standard error and drift of `y(t)` after discarding the first `discard` share of
/// the samples. `None` with fewer than 4 usable samples.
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
    let correlated = naive * unbiased(inefficiency(&ys), n).sqrt();
    let sem = blocked_sem(&ys).max(correlated);
    let inefficiency = if naive > 0.0 {
        (sem / naive).powi(2)
    } else {
        1.0
    };
    let trend = linear_trend(pairs);
    let (min, max) = ys
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let span = pairs[n - 1].0 - pairs[0].0;
    let drift_err = trend
        .filter(|_| span > 0.0 && span.is_finite())
        .map(|trend| trend.error * few_samples_factor(trend.independent))
        .filter(|err| err.is_finite());
    Some(SeriesStats {
        n,
        mean,
        std,
        sem,
        inefficiency,
        drift: trend.map_or(0.0, |trend| trend.slope),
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

/// Points of a series that enter its autocorrelation. Longer series are averaged in groups first.
const CORRELATION_POINTS: usize = 8192;
/// The autocorrelation is summed over this many correlation times.
const CORRELATION_TIMES: f64 = 5.0;

/// Sum of products of two series of equal length. Independent lanes let the compiler use vector
/// instructions, which matters for a long series that Studio evaluates again at every sample.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    const LANES: usize = 8;
    let (a, a_rest) = a.as_chunks::<LANES>();
    let (b, b_rest) = b.as_chunks::<LANES>();
    let mut sums = [0.0; LANES];
    for (a, b) in a.iter().zip(b) {
        for lane in 0..LANES {
            sums[lane] += a[lane] * b[lane];
        }
    }
    let rest = a_rest.iter().zip(b_rest).map(|(a, b)| a * b);
    sums.into_iter().chain(rest).sum()
}

/// Correlated samples per independent one, `1 + 2·Σρ(t)`. Unlike the growth of the error under
/// blocking, it also sees a correlation that is as long as the run.
pub(crate) fn inefficiency(series: &[f64]) -> f64 {
    let group = series.len().div_ceil(CORRELATION_POINTS).max(1);
    let mean = series.iter().sum::<f64>() / series.len() as f64;
    let spread = series.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / series.len() as f64;
    let x: Vec<f64> = series
        .chunks_exact(group)
        .map(|chunk| chunk.iter().sum::<f64>() / group as f64 - mean)
        .collect();
    let covariance = |lag: usize| {
        let pairs = x.len() - lag;
        dot(&x[..pairs], &x[lag..]) / pairs as f64
    };
    let variance = covariance(0);
    if variance <= 0.0 {
        return 1.0;
    }
    let mut time = 0.5;
    for lag in 1..x.len() / 2 {
        time += covariance(lag) / variance;
        if lag as f64 >= CORRELATION_TIMES * time {
            break;
        }
    }
    // The error of the mean is the same for the series and for its groups.
    (2.0 * time * group as f64 * variance / spread).max(1.0)
}

/// Removes the bias of the inefficiency `g` of `n` samples. The mean of the run itself follows its
/// fluctuations, which lowers every autocorrelation by the squared error of that mean. The sum then
/// falls short by the share of the run that it covers (Wolff, Comput. Phys. Commun. 156, 143,
/// 2004). A run holds at least one independent sample.
fn unbiased(g: f64, n: usize) -> f64 {
    let n = n as f64;
    let covered = CORRELATION_TIMES * (g - 1.0) / n;
    g / (1.0 - covered).max(g / n)
}

/// Deviations of `y` from its least-squares line over `x`.
fn deviations(x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
    let points: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
    let (slope, intercept, _) = linear_fit(&points)?;
    let rest = points
        .iter()
        .map(|(x, y)| y - (intercept + slope * x))
        .collect();
    Some(rest)
}

/// The least-squares trend of a series.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Trend {
    /// Change per unit time.
    pub slope: f64,
    /// Standard error of the slope for equally spaced points.
    pub error: f64,
    /// Independent samples in the noise that gives the error.
    pub independent: f64,
}

/// Widens the error of a trend that rests on `independent` samples of noise, so that chance exceeds
/// three errors about as rarely as three standard deviations. The fitted parabola takes three of the
/// samples. The rest follows Student's t distribution, whose limit this function approximates.
pub(super) fn few_samples_factor(independent: f64) -> f64 {
    (3.0 / (independent - 3.0).max(1.0)).exp()
}

/// Fits a line through `(t, y)` points in time order. The noise is what a parabola leaves over.
/// The raw samples would count the trend itself as noise, and the deviations from the line would
/// count the bend of a relaxation, which levels off, as noise.
pub(crate) fn linear_trend(points: &[(f64, f64)]) -> Option<Trend> {
    let n = points.len() as f64;
    let first = points.first()?.1;
    if points.iter().all(|p| p.1 == first) {
        // Rounding would leave a slope without noise.
        return Some(Trend {
            slope: 0.0,
            error: 0.0,
            independent: n,
        });
    }
    let (slope, _, _) = linear_fit(points)?;
    let middle = points.iter().map(|p| p.0).sum::<f64>() / n;
    let (t, y): (Vec<f64>, Vec<f64>) = points.iter().map(|p| (p.0 - middle, p.1)).unzip();
    let squares: Vec<f64> = t.iter().map(|t| t * t).collect();
    let line = deviations(&t, &y)?;
    let noise = deviations(&deviations(&t, &squares)?, &line).unwrap_or(line);
    // The parabola takes three degrees of freedom.
    let variance = noise.iter().map(|v| v * v).sum::<f64>() / (n - 3.0).max(1.0);
    let independent = n / unbiased(inefficiency(&noise), points.len());
    let span = t.last()? - t[0];
    Some(Trend {
        slope,
        error: (12.0 * variance / independent).sqrt() / span,
        independent,
    })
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
