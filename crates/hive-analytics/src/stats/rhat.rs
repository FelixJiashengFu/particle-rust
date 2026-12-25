//! Split-chain rank-normalized `R-hat` convergence diagnostic across replica trajectories.

use serde::{Deserialize, Serialize};

use super::special::ndtri;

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

/// Largest `R-hat` that chance explains when every run holds `independent_per_run` independent
/// samples. With `n` of them in half a run, the scatter of the means alone gives `R² ≈ 1 + 1/n`,
/// and hardly ever more than `1 + 4/n`.
pub fn rhat_limit(independent_per_run: f64) -> f64 {
    (1.0 + 8.0 / independent_per_run).sqrt().max(1.05)
}

/// Independent samples of a typical run among runs that hold `effective` each. This harmonic mean
/// belongs to the average squared error of the run means. `None` without runs.
pub fn typical_effective_samples(effective: impl IntoIterator<Item = f64>) -> Option<f64> {
    let (count, inverse) = effective
        .into_iter()
        .fold((0.0, 0.0), |(count, sum), n| (count + 1.0, sum + 1.0 / n));
    (count > 0.0).then_some(count / inverse)
}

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
