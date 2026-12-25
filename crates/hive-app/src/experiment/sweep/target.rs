//! Adds seeds until the 95 % confidence interval of an observable is narrow enough.

use std::str::FromStr;

use hive_analytics::t_critical_95;

use super::*;

/// The interval is not judged with fewer seeds, because their spread is too uncertain.
const MIN_SEEDS: usize = 5;

/// Observable and largest half width of its 95 % confidence interval.
#[derive(Debug, Clone, PartialEq)]
pub struct PrecisionTarget {
    pub(super) metric: String,
    pub(super) half_width: f64,
    /// The half width is a fraction of the mean.
    pub(super) relative: bool,
}

impl FromStr for PrecisionTarget {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let usage = || {
            format!("`{text}` is not of the form METRIC=HALF_WIDTH or METRIC=PERCENT%, for example statistics.thermo.pressure.mean=1%")
        };
        let (metric, value) = text.split_once('=').ok_or_else(usage)?;
        let (number, relative) = match value.trim().strip_suffix('%') {
            Some(percent) => (percent, true),
            None => (value, false),
        };
        let number: f64 = number.trim().parse().map_err(|_| usage())?;
        if metric.trim().is_empty() || !number.is_finite() || number <= 0.0 {
            return Err(usage());
        }
        Ok(Self {
            metric: metric.trim().to_string(),
            half_width: if relative { number / 100.0 } else { number },
            relative,
        })
    }
}

impl PrecisionTarget {
    /// How many seeds a condition should have in total, given the results of its first ones.
    /// `None` if they are enough.
    fn seeds_needed(&self, values: &[f64]) -> Option<usize> {
        let n = values.len();
        if n < MIN_SEEDS {
            return Some(MIN_SEEDS);
        }
        let stats = ensemble_stats(values)?;
        let half_width = t_critical_95(n - 1)? * stats.sem?;
        let allowed = if self.relative {
            self.half_width * stats.mean.abs()
        } else {
            self.half_width
        };
        if half_width <= allowed {
            return None;
        }
        // The estimate itself is uncertain, so that a step at most doubles the number of seeds.
        let estimate = n as f64 * (half_width / allowed).powi(2);
        Some((estimate.ceil().min(2.0 * n as f64) as usize).max(n + 1))
    }

    /// Conditions that miss the target, and the number of seeds that all conditions should have
    /// after the present `seeds`. Every condition gets the same seeds, so that they can still be
    /// compared in pairs. Some runs may have no value, but a condition without any value gets no
    /// further seeds.
    pub(super) fn judge(
        &self,
        conditions: &[(usize, Vec<f64>)],
        seeds: usize,
    ) -> (Vec<usize>, usize) {
        let mut unmet = Vec::new();
        let mut most_missing = 0;
        for (index, values) in conditions {
            if let Some(needed) = self.seeds_needed(values) {
                unmet.push(*index);
                if !values.is_empty() {
                    most_missing = most_missing.max(needed - values.len());
                }
            }
        }
        (unmet, seeds + most_missing)
    }
}

/// Appends new seeds after the largest one until there are `count`.
pub(super) fn extend_seeds(seeds: &mut Vec<u64>, count: usize) -> Result<()> {
    while seeds.len() < count {
        let largest = seeds.iter().copied().max().unwrap_or(0);
        let next = largest
            .checked_add(1)
            .context("no seeds are left above the largest one")?;
        seeds.push(next);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn target(text: &str) -> PrecisionTarget {
        text.parse().expect("valid target")
    }

    #[test]
    fn targets_are_absolute_or_in_percent() {
        let absolute = target("statistics.thermo.pressure.mean=0.02");
        assert_eq!((absolute.half_width, absolute.relative), (0.02, false));
        let relative = target(" a.b = 2.5% ");
        assert_eq!((relative.half_width, relative.relative), (0.025, true));
        assert_eq!(relative.metric, "a.b");
        for bad in ["a.b", "=1", "a=", "a=0", "a=-1", "a=inf", "a=x%"] {
            assert!(bad.parse::<PrecisionTarget>().is_err(), "{bad}");
        }
    }

    #[test]
    fn seeds_are_added_in_steps_and_never_repeat() {
        let t = target("a=0.1");
        assert_eq!(t.seeds_needed(&[1.0, 1.0]), Some(MIN_SEEDS));
        assert_eq!(t.seeds_needed(&[1.0; 5]), None);
        // Standard deviation 1: half width 1.24 with five seeds, far from the target.
        let spread = [0.0, 0.0, 1.0, 2.0, 2.0];
        assert_eq!(t.seeds_needed(&spread), Some(10));
        let (unmet, seeds) = t.judge(&[(0, vec![1.0; 5]), (3, spread.to_vec())], 5);
        assert_eq!((unmet, seeds), (vec![3], 10));
        // Two of five runs have no value in condition 1, and all of them in condition 2.
        let (unmet, seeds) = t.judge(&[(1, vec![1.0; 3]), (2, Vec::new())], 5);
        assert_eq!((unmet, seeds), (vec![1, 2], 7));
        assert_eq!(t.judge(&[(2, Vec::new())], 5), (vec![2], 5));

        let mut seeds = vec![7, 3];
        extend_seeds(&mut seeds, 4).unwrap();
        assert_eq!(seeds, [7, 3, 8, 9]);
        assert!(extend_seeds(&mut vec![u64::MAX], 2).is_err());
    }

    /// Looking at the data to decide when to stop makes intervals a little too narrow. This checks
    /// that the loss stays small.
    #[test]
    fn intervals_still_cover_the_true_value_after_stopping() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut normal = || {
            let radius = (-2.0 * (1.0 - rng.gen::<f64>()).ln()).sqrt();
            radius * (std::f64::consts::TAU * rng.gen::<f64>()).cos()
        };
        for half_width in ["m=0.3", "m=0.6", "m=1.0"] {
            let t = target(half_width);
            let trials = 4000;
            let mut covered = 0;
            for _ in 0..trials {
                let mut values: Vec<f64> = Vec::new();
                while let Some(count) = t.seeds_needed(&values) {
                    while values.len() < count {
                        values.push(normal());
                    }
                }
                let stats = ensemble_stats(&values).unwrap();
                let reach = t_critical_95(values.len() - 1).unwrap() * stats.sem.unwrap();
                covered += usize::from(stats.mean.abs() <= reach);
            }
            let coverage = covered as f64 / trials as f64;
            assert!(coverage > 0.90, "{half_width}: coverage {coverage}");
        }
    }
}
