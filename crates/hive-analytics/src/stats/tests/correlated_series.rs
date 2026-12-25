//! Monte Carlo checks on autoregressive series, whose mean has an exactly known variance.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::caveats::is_drift_significant;
use crate::stats::series::few_samples_factor;
use crate::stats::*;

/// Samples of a default run after discarding its first fifth.
const LENGTH: usize = 321;

/// Stationary noise of unit variance whose correlation falls by `1/e` over `time` samples.
pub(super) struct Noise {
    factor: f64,
    rng: ChaCha8Rng,
}

impl Noise {
    pub(super) fn new(time: f64, seed: u64) -> Self {
        Self {
            factor: if time > 0.0 { (-1.0 / time).exp() } else { 0.0 },
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.rng.gen::<f64>()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.rng.gen::<f64>()).cos()
    }

    pub(super) fn series(&mut self, n: usize) -> Vec<f64> {
        let kick = (1.0 - self.factor * self.factor).sqrt();
        let mut value = self.normal();
        (0..n)
            .map(|_| {
                let current = value;
                value = self.factor * value + kick * self.normal();
                current
            })
            .collect()
    }

    /// Exact standard error of the mean of `n` samples.
    fn exact_sem(&self, n: usize) -> f64 {
        let length = n as f64;
        let sum: f64 = (1..n)
            .map(|k| (1.0 - k as f64 / length) * self.factor.powi(k as i32))
            .sum();
        ((1.0 + 2.0 * sum) / length).sqrt()
    }
}

fn stats_of(y: &[f64]) -> SeriesStats {
    let t: Vec<f64> = (0..y.len()).map(|i| i as f64 * 0.1).collect();
    series_stats(&t, y, 0.0).unwrap()
}

/// Reported over exact standard error, and the shares of runs that seem to drift and that hold
/// too few independent samples.
fn trial(time: f64, n: usize, trials: usize) -> [f64; 3] {
    let mut noise = Noise::new(time, 23);
    let mut sums = [0.0; 3];
    for _ in 0..trials {
        let s = stats_of(&noise.series(n));
        sums[0] += s.sem / noise.exact_sem(n);
        sums[1] += f64::from(is_drift_significant(&s));
        sums[2] += f64::from(s.effective_samples() < MIN_EFFECTIVE_SAMPLES);
    }
    sums.map(|sum| sum / trials as f64)
}

/// Blocking alone reports 0.81, 0.55 and 0.33 of the error at 3, 10 and 30 samples of correlation.
/// With it, 7 % and 27 % of the runs seemed to drift at 10 and 30.
#[test]
fn reported_errors_match_the_exact_error_of_a_correlated_mean() {
    // The runs hold 54, 17 and 6 independent samples at correlation times of 3, 10 and 30.
    for (time, most_drifting, expected_few) in [
        (0.0, 0.01, 0.0..=0.0),
        (1.0, 0.01, 0.0..=0.0),
        (3.0, 0.02, 0.0..=0.04),
        (10.0, 0.05, 0.4..=0.7),
        (30.0, 0.11, 0.9..=1.0),
    ] {
        let [ratio, drifting, few] = trial(time, LENGTH, 400);
        assert!(
            (0.93..1.13).contains(&ratio) && drifting <= most_drifting,
            "time {time}: reported/exact {ratio}, {drifting} seem to drift"
        );
        assert!(expected_few.contains(&few), "time {time}: {few}");
    }
    // With two independent samples no error is reliable, and nearly every run says so.
    let [ratio, _, few] = trial(100.0, LENGTH, 400);
    assert!(ratio > 0.6 && few > 0.95, "{ratio}, {few}");
}

#[test]
fn independent_samples_keep_their_plain_error() {
    for n in [16, 64, LENGTH, 4000] {
        let [ratio, drifting, _] = trial(0.0, n, 300);
        assert!((0.97..1.13).contains(&ratio), "{n} samples: {ratio}");
        assert!(drifting <= 0.01, "{n} samples: {drifting}");
    }
}

/// With 4 samples, one degree of freedom is left for the noise around the trend.
#[test]
fn a_few_samples_of_noise_seldom_seem_to_drift() {
    for n in 4..=8 {
        let [_, drifting, _] = trial(0.0, n, 2000);
        assert!(drifting <= 0.015, "{n} samples: {drifting}");
    }
    for freedom in [1.0, 2.0, 5.0, 10.0, 30.0, 300.0] {
        let errors = 3.0 * few_samples_factor(freedom + 3.0);
        let chance = student_t_two_sided_p_value(errors, freedom).unwrap();
        assert!((0.002..0.011).contains(&chance), "{freedom}: {chance}");
    }
}

/// An error from the raw samples grows with the trend, so that up to 20 samples of an exact line
/// passed as noise. Deviations from a straight line hide a relaxation that levels off early.
#[test]
fn trends_are_found_at_any_length() {
    let mut noise = Noise::new(3.0, 5);
    for n in [4, 8, 16, 20, 64, LENGTH] {
        let line: Vec<f64> = (0..n).map(|i| 2.0 - 0.3 * i as f64).collect();
        assert!(is_drift_significant(&stats_of(&line)), "{n} samples");
        assert!(!is_drift_significant(&stats_of(&vec![0.1; n])));
    }
    let relaxing = (0..100).filter(|_| {
        let run = noise.series(LENGTH);
        let y: Vec<f64> = (0..)
            .zip(run)
            .map(|(i, v)| v + 5.0 * (-f64::from(i) / 70.0).exp())
            .collect();
        is_drift_significant(&stats_of(&y))
    });
    assert!(relaxing.count() >= 98);
}

/// Runs of the same state agree, and one shifted run is noticed, whatever the correlation.
#[test]
fn the_rhat_limit_separates_chance_from_disagreement() {
    for (time, shift) in [(0.0, 1.0), (3.0, 1.5), (10.0, 3.0)] {
        let mut noise = Noise::new(time, 31);
        let mut disagree = |shift: f64| {
            let studies = (0..100).filter(|_| {
                let mut runs: Vec<Vec<f64>> = (0..4).map(|_| noise.series(LENGTH)).collect();
                runs[0].iter_mut().for_each(|v| *v += shift);
                let effective = runs.iter().map(|run| stats_of(run).effective_samples());
                let limit = rhat_limit(typical_effective_samples(effective).unwrap());
                let chains: Vec<&[f64]> = runs.iter().map(Vec::as_slice).collect();
                split_rhat(&chains).unwrap().rhat.unwrap() > limit
            });
            studies.count()
        };
        let (false_alarms, found) = (disagree(0.0), disagree(shift));
        assert!(
            false_alarms <= 1 && found >= 95,
            "correlation time {time}: {false_alarms} false alarms, {found} found"
        );
    }
    assert_eq!(rhat_limit(f64::INFINITY), 1.05);
    assert_eq!(rhat_limit(1.0), 3.0);
    let typical = typical_effective_samples([10.0, 30.0]).unwrap();
    assert!((typical - 15.0).abs() < 1e-12);
    assert_eq!(typical_effective_samples([]), None);
}
