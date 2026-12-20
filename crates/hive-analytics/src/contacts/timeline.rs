//! Inverted pair-timeline engine for continuous survival and endpoint autocorrelation.
use anyhow::{ensure, Result};
use rayon::prelude::*;

use super::{checked_ratio, ContactSurvivalRow};

struct ThreadAccum {
    max_lag: usize,
    runs_at_lag: Vec<u64>,
    excess_at_max_lag: u64,
    endpoint: Vec<u64>,
    bits: Vec<u64>,
}

impl ThreadAccum {
    fn new(max_lag: usize) -> Self {
        Self {
            max_lag,
            runs_at_lag: vec![0u64; max_lag + 1],
            excess_at_max_lag: 0,
            endpoint: vec![0u64; max_lag + 1],
            bits: Vec::new(),
        }
    }

    #[inline]
    fn record_run(&mut self, run_len: usize) {
        let max_delta = run_len - 1;
        if max_delta >= self.max_lag {
            self.runs_at_lag[self.max_lag] += 1;
            self.excess_at_max_lag += (max_delta - self.max_lag) as u64;
        } else {
            self.runs_at_lag[max_delta] += 1;
        }
    }

    fn accumulate_chunk(&mut self, chunk: &[(usize, usize, u32)]) {
        let mut start = 0;
        while start < chunk.len() {
            let pair = (chunk[start].0, chunk[start].1);
            let mut end = start + 1;
            while end < chunk.len() && chunk[end].0 == pair.0 && chunk[end].1 == pair.1 {
                end += 1;
            }
            self.accumulate_pair(&chunk[start..end]);
            start = end;
        }
    }

    fn accumulate_pair(&mut self, slice: &[(usize, usize, u32)]) {
        let mut run_len = 1usize;
        for window in slice.windows(2) {
            if window[1].2 == window[0].2 + 1 {
                run_len += 1;
            } else {
                self.record_run(run_len);
                run_len = 1;
            }
        }
        self.record_run(run_len);

        let k = slice.len();
        self.endpoint[0] += k as u64;
        if k <= 1 || self.max_lag == 0 {
            return;
        }
        let min_f = slice[0].2 as usize;
        let max_f = slice[k - 1].2 as usize;
        let pair_max_lag = self.max_lag.min(max_f - min_f);
        let words = (max_f - min_f + 1).div_ceil(64);
        let direct_work = (k as u64).saturating_mul((k - 1) as u64);
        let bitset_work = 2u64
            .saturating_mul(pair_max_lag as u64)
            .saturating_mul(words as u64);
        if direct_work <= bitset_work {
            self.accumulate_endpoint_sparse(slice, pair_max_lag);
        } else {
            self.accumulate_endpoint_bitset(slice, min_f, pair_max_lag, words);
        }
    }

    fn accumulate_endpoint_sparse(&mut self, slice: &[(usize, usize, u32)], pair_max_lag: usize) {
        for (idx, &(_, _, f0)) in slice.iter().enumerate() {
            let f0 = f0 as usize;
            for &(_, _, f1) in &slice[idx + 1..] {
                let lag = f1 as usize - f0;
                if lag > pair_max_lag {
                    break;
                }
                self.endpoint[lag] += 1;
            }
        }
    }

    fn accumulate_endpoint_bitset(
        &mut self,
        slice: &[(usize, usize, u32)],
        min_f: usize,
        pair_max_lag: usize,
        words: usize,
    ) {
        self.bits.clear();
        self.bits.resize(words, 0);
        for &(_, _, frame) in slice {
            let rel = frame as usize - min_f;
            self.bits[rel >> 6] |= 1u64 << (rel & 63);
        }
        for lag in 1..=pair_max_lag {
            let word_shift = lag >> 6;
            let bit_shift = lag & 63;
            let limit = words - word_shift;
            let mut count = 0u64;
            if bit_shift == 0 {
                for w in 0..limit {
                    count += (self.bits[w] & self.bits[w + word_shift]).count_ones() as u64;
                }
            } else {
                let inv_shift = 64 - bit_shift;
                for w in 0..limit - 1 {
                    let shifted = (self.bits[w + word_shift] >> bit_shift)
                        | (self.bits[w + word_shift + 1] << inv_shift);
                    count += (self.bits[w] & shifted).count_ones() as u64;
                }
                let last = limit - 1;
                let shifted = self.bits[last + word_shift] >> bit_shift;
                count += (self.bits[last] & shifted).count_ones() as u64;
            }
            self.endpoint[lag] += count;
        }
    }

    fn merge(&mut self, other: Self) {
        for (a, b) in self.runs_at_lag.iter_mut().zip(other.runs_at_lag) {
            *a += b;
        }
        self.excess_at_max_lag += other.excess_at_max_lag;
        for (a, b) in self.endpoint.iter_mut().zip(other.endpoint) {
            *a += b;
        }
    }

    fn continuous_counts(&self) -> Vec<u64> {
        let mut continuous = vec![0u64; self.max_lag + 1];
        let mut active_runs = self.runs_at_lag[self.max_lag];
        let mut value = active_runs + self.excess_at_max_lag;
        continuous[self.max_lag] = value;
        for lag in (0..self.max_lag).rev() {
            active_runs += self.runs_at_lag[lag];
            value += active_runs;
            continuous[lag] = value;
        }
        continuous
    }
}

#[inline]
fn same_pair(a: (usize, usize, u32), b: (usize, usize, u32)) -> bool {
    a.0 == b.0 && a.1 == b.1
}

fn chunk_bounds(entries: &[(usize, usize, u32)], target_chunks: usize) -> Vec<usize> {
    let n = entries.len();
    let chunks = target_chunks.clamp(1, n);
    let mut bounds = Vec::with_capacity(chunks + 1);
    bounds.push(0);
    for c in 1..chunks {
        let mut idx = (c as u128 * n as u128 / chunks as u128) as usize;
        if idx <= *bounds.last().unwrap() {
            continue;
        }
        while idx < n && same_pair(entries[idx - 1], entries[idx]) {
            idx += 1;
        }
        if idx < n {
            bounds.push(idx);
        }
    }
    bounds.push(n);
    bounds
}

pub(super) fn prefix_counts_from_lens(lens: impl Iterator<Item = usize>) -> Vec<u64> {
    let (lower, _) = lens.size_hint();
    let mut prefix = Vec::with_capacity(lower + 1);
    let mut acc = 0u64;
    prefix.push(0);
    for len in lens {
        acc += len as u64;
        prefix.push(acc);
    }
    prefix
}

pub(super) fn survival_from_entries(
    num_frames: usize,
    prefix_counts: &[u64],
    mut entries: Vec<(usize, usize, u32)>,
    max_lag: usize,
    dt: f64,
) -> Result<Vec<ContactSurvivalRow>> {
    ensure!(
        num_frames > 0 && max_lag < num_frames,
        "invalid lag range for contact history"
    );
    ensure!(
        u32::try_from(num_frames).is_ok(),
        "contact history exceeds supported frame count"
    );

    let (continuous, endpoint) = if entries.is_empty() {
        (vec![0u64; max_lag + 1], vec![0u64; max_lag + 1])
    } else {
        entries.par_sort_unstable();
        let target_chunks = rayon::current_num_threads().saturating_mul(8).max(1);
        let bounds = chunk_bounds(&entries, target_chunks);
        let reduced = (0..bounds.len() - 1)
            .into_par_iter()
            .fold(
                || ThreadAccum::new(max_lag),
                |mut acc, idx| {
                    acc.accumulate_chunk(&entries[bounds[idx]..bounds[idx + 1]]);
                    acc
                },
            )
            .reduce(
                || ThreadAccum::new(max_lag),
                |mut left, right| {
                    left.merge(right);
                    left
                },
            );
        (reduced.continuous_counts(), reduced.endpoint)
    };

    (0..=max_lag)
        .map(|lag| {
            let total = prefix_counts[num_frames - lag];
            let cont = continuous[lag];
            let endp = endpoint[lag];
            Ok(ContactSurvivalRow {
                lag_frames: lag,
                lag_time: lag as f64 * dt,
                origins: num_frames - lag,
                pair_origins: total,
                continuous_pairs: cont,
                endpoint_pairs: endp,
                survival: checked_ratio(cont as f64, total as f64)?,
                endpoint_probability: checked_ratio(endp as f64, total as f64)?,
            })
        })
        .collect()
}
