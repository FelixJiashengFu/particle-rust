//! A measurement is absent when its denominator or local fit is missing.
use super::equilibration::ThermoSample;
use hive_analytics::local::ShellStats;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Metric {
    Coordination,
    MismatchPercent,
    Distance,
    DistanceSd,
    AngleRms,
    ShiftRms,
    D2Min,
    Temperature,
    EnergyPerSite,
}

impl Metric {
    pub const ALL: [Self; 9] = [
        Self::Coordination,
        Self::MismatchPercent,
        Self::Distance,
        Self::DistanceSd,
        Self::AngleRms,
        Self::ShiftRms,
        Self::D2Min,
        Self::Temperature,
        Self::EnergyPerSite,
    ];

    pub fn key(self) -> &'static str {
        match self {
            Self::Coordination => "coordination",
            Self::MismatchPercent => "mismatch_percent",
            Self::Distance => "distance",
            Self::DistanceSd => "distance_sd",
            Self::AngleRms => "angle_rms_deg",
            Self::ShiftRms => "shift_rms",
            Self::D2Min => "d2_min",
            Self::Temperature => "temperature",
            Self::EnergyPerSite => "potential_per_site",
        }
    }

    pub fn value(self, r: &Reading) -> Option<f64> {
        match self {
            Self::Coordination => Some(r.shell.mean_coordination),
            Self::MismatchPercent => r
                .shell
                .mismatches
                .map(|n| 100. * n as f64 / r.shell.centers as f64),
            Self::Distance => r.shell.mean_distance,
            Self::DistanceSd => r.shell.distance_sd,
            Self::AngleRms => r.shell.angle_rms_deg,
            Self::ShiftRms => r.shell.rms_shift,
            Self::D2Min => r.shell.mean_d2_min,
            Self::Temperature => Some(r.temperature),
            Self::EnergyPerSite => Some(r.potential_per_site),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Reading {
    pub step: u64,
    pub time: f64,
    pub temperature: f64,
    pub potential_per_site: f64,
    pub shell: ShellStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trial {
    pub seed: u64,
    pub readings: Vec<Reading>,
    pub thermo_trace: Vec<ThermoSample>,
    pub total_frames: usize,
    pub valid_frames: BTreeMap<String, usize>,
}

impl Trial {
    #[cfg(test)]
    pub fn new(seed: u64, readings: Vec<Reading>) -> Self {
        Self::with_trace(seed, readings, Vec::new())
    }

    pub fn with_trace(seed: u64, readings: Vec<Reading>, thermo_trace: Vec<ThermoSample>) -> Self {
        let total_frames = readings.len();
        let mut valid_frames = BTreeMap::new();
        for m in Metric::ALL {
            let valid = readings
                .iter()
                .filter(|r| m.value(r).is_some_and(f64::is_finite))
                .count();
            valid_frames.insert(m.key().to_owned(), valid);
        }
        Self {
            seed,
            readings,
            thermo_trace,
            total_frames,
            valid_frames,
        }
    }

    pub fn valid_frames_for(&self, metric: Metric) -> usize {
        self.readings
            .iter()
            .filter(|r| metric.value(r).is_some_and(f64::is_finite))
            .count()
    }

    pub fn total_frames(&self) -> usize {
        self.readings.len()
    }

    /// The same number of frames must contribute to every time average.
    pub fn mean(&self, metric: Metric) -> Option<f64> {
        let sum = self
            .readings
            .iter()
            .map(|r| metric.value(r))
            .sum::<Option<f64>>()?;
        (!self.readings.is_empty()).then_some(sum / self.readings.len() as f64)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Estimate {
    pub mean: f64,
    pub sem: Option<f64>,
    pub seeds: usize,
    pub valid_seeds: usize,
    pub total_seeds: usize,
    pub valid_frames: usize,
    pub total_frames: usize,
}

/// Paired comparison statistics against a chosen baseline condition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedTest {
    pub baseline: usize,
    pub estimate: Option<Estimate>,
    pub ci95: Option<[f64; 2]>,
    pub positive: usize,
    pub negative: usize,
    pub ties: usize,
    pub sign_test_p: Option<f64>,
    pub holm_p: Option<f64>,
}

/// Per-condition, per-metric summary that preserves exact valid frame/seed counts even
/// when strict no-imputation causes `stats` to collapse to `None`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricSummary {
    pub metric: Metric,
    pub stats: Option<Estimate>,
    pub valid_seeds: usize,
    pub total_seeds: usize,
    pub valid_frames: usize,
    pub total_frames: usize,
    pub collapse_reason: Option<String>,
    pub paired: PairedTest,
}

/// Uncertainty is across independent seeds, never across successive frames.
/// Strict no-imputation: returns `None` if any seed is missing or non-finite.
pub fn estimate(values: impl Iterator<Item = Option<f64>>) -> Option<Estimate> {
    let data = values.collect::<Option<Vec<_>>>()?;
    let stats = hive_analytics::strict_ensemble_stats(&data)?;
    let (mean, sem, seeds) = (stats.mean, stats.sem, stats.n);
    Some(Estimate {
        mean,
        sem,
        seeds,
        valid_seeds: seeds,
        total_seeds: seeds,
        valid_frames: 0,
        total_frames: 0,
    })
}

pub fn estimate_with_counts(
    values: impl Iterator<Item = Option<f64>>,
    valid_frames: usize,
    total_frames: usize,
) -> Option<Estimate> {
    let mut est = estimate(values)?;
    est.valid_frames = valid_frames;
    est.total_frames = total_frames;
    Some(est)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_imputation_or_pseudoreplication() {
        assert!(estimate([Some(3.), None].into_iter()).is_none());
        assert!(estimate([Some(3.)].into_iter()).unwrap().sem.is_none());
        let e = estimate([Some(1.), Some(3.), Some(5.)].into_iter()).unwrap();
        assert_eq!(e.mean, 3.);
        assert!((e.sem.unwrap() - 2. / 3f64.sqrt()).abs() < 1e-12);
        assert_eq!(e.valid_seeds, 3);
        assert_eq!(e.total_seeds, 3);
    }
}
