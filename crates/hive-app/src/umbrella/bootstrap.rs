//! Per-window circular block resampling preserves short-range time correlations.
//! All replicates are aligned at a single original bin on the reported F scale.
use anyhow::{ensure, Context, Result};
use hive_analytics::umbrella::{solve_interruptible, Options, Profile, Window};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Serialize, Debug, PartialEq)]
pub(super) struct Interval {
    pub valid: usize,
    pub lower_kbt: Option<f64>,
    pub upper_kbt: Option<f64>,
}

#[derive(Serialize, Debug, PartialEq)]
pub(super) struct Bootstrap {
    pub requested: u32,
    pub solved_with_reference: usize,
    pub block_size: usize,
    pub seed: u64,
    pub reference_bin: usize,
    pub intervals: Vec<Interval>,
}

pub(super) fn fragile_peak(profile: &Profile) -> bool {
    profile
        .bins
        .iter()
        .any(|b| b.free_energy_kbt == Some(0.0) && (b.count < 20 || b.contributing_windows < 2))
}

fn reference(profile: &Profile) -> Result<usize> {
    // A lone sample can carry enormous weight far beyond the last center.
    // Use maximum raw support for alignment if the peak itself is unreliable.
    if fragile_peak(profile) {
        return profile
            .bins
            .iter()
            .enumerate()
            .max_by_key(|(_, b)| b.count)
            .map(|(i, _)| i)
            .context("empty WHAM profile");
    }
    profile
        .bins
        .iter()
        .position(|b| b.free_energy_kbt == Some(0.0))
        .context("missing WHAM reference bin")
}

fn resample(windows: &[Window], block_size: usize, seed: u64) -> Vec<Window> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut draws = windows.to_owned();
    for (source, draw) in windows.iter().zip(&mut draws) {
        let n = source.samples.len();
        for block in draw.samples.chunks_mut(block_size) {
            let start = rng.gen_range(0..n);
            for (i, x) in block.iter_mut().enumerate() {
                *x = source.samples[(start + i) % n];
            }
        }
    }
    draws
}

fn interval(mut draws: Vec<f64>, requested: u32) -> Interval {
    let valid = draws.len();
    // Suppress poorly supported bins; never fill a gap with zero energy.
    if valid * 10 < requested as usize * 9 {
        return Interval {
            valid,
            lower_kbt: None,
            upper_kbt: None,
        };
    }
    draws.sort_unstable_by(f64::total_cmp);
    let quantile = |p: f64| {
        let h = (valid - 1) as f64 * p;
        let lo = draws[h.floor() as usize];
        let hi = draws[h.ceil() as usize];
        lo * (1.0 - h.fract()) + hi * h.fract()
    };
    Interval {
        valid,
        lower_kbt: Some(quantile(0.025)),
        upper_kbt: Some(quantile(0.975)),
    }
}

pub(super) fn estimate(
    windows: &[Window],
    opt: Options,
    profile: &Profile,
    requested: u32,
    block_size: usize,
    seed: u64,
    cancel: &AtomicBool,
) -> Result<Bootstrap> {
    ensure!(
        block_size > 0 && windows.iter().all(|w| w.samples.len() / block_size >= 4),
        "block size must allow at least four complete blocks per window"
    );
    let reference_bin = reference(profile)?;
    let alignment = profile.bins[reference_bin]
        .free_energy_kbt
        .context("empty reference bin")?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let seeds: Vec<_> = (0..requested).map(|_| rng.r#gen::<u64>()).collect();
    let mut values = vec![Vec::new(); opt.bins];
    let mut solved_with_reference = 0;
    // Bound simultaneous histograms on high-core workstations.
    for batch in seeds.chunks(4) {
        let profiles: Vec<_> = batch
            .par_iter()
            .map(|&seed| solve_interruptible(&resample(windows, block_size, seed), opt, cancel))
            .collect();
        ensure!(!cancel.load(Ordering::Relaxed), "Bootstrap cancelled");
        for draw in profiles.into_iter().flatten() {
            let Some(zero) = draw.bins[reference_bin].free_energy_kbt else {
                continue;
            };
            solved_with_reference += 1;
            for (samples, bin) in values.iter_mut().zip(draw.bins) {
                if let Some(f) = bin.free_energy_kbt {
                    let adjusted = (f - zero) + alignment;
                    ensure!(adjusted.is_finite(), "bootstrap alignment overflow");
                    samples.push(adjusted);
                }
            }
        }
    }
    let intervals = values.into_iter().map(|v| interval(v, requested)).collect();
    Ok(Bootstrap {
        requested,
        solved_with_reference,
        block_size,
        seed,
        reference_bin,
        intervals,
    })
}
