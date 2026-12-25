//! Ensemble summary statistics, Student-t hypothesis testing, confidence intervals,
//! sign test, and multiple-testing p-value adjustments.

use serde::{Deserialize, Serialize};

use super::special::regularized_incomplete_beta;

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
    /// 95 % Student-t confidence interval of the mean (`None` when `n < 2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ci95: Option<[f64; 2]>,
}

/// Computes mean, sample standard deviation, standard error of the mean, min, max and the 95 %
/// confidence interval over finite values from independent ensemble runs. Returns `None` if no
/// finite values exist. Returns `std`, `sem` and `ci95` as `None` when `n < 2`.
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
        ci95: sem.and_then(|sem| paired_t_ci95(mean, sem, n)),
    })
}

/// Strict statistics retain the same optional uncertainty fields as ensemble_stats.
pub type StrictEnsembleStats = EnsembleStats;

pub fn strict_ensemble_stats(values: &[f64]) -> Option<StrictEnsembleStats> {
    if values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    ensemble_stats(values)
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

/// Two-sided 95% Student-t confidence interval `[low, high]` for a sample mean of `n` independent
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
