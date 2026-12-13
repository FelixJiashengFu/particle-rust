//! A measurement is absent when its denominator or local fit is missing.
use hive_analytics::local::ShellStats;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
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

#[derive(Debug, Clone, Serialize)]
pub struct Reading {
    pub step: u64,
    pub time: f64,
    pub temperature: f64,
    pub potential_per_site: f64,
    pub shell: ShellStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct Trial {
    pub seed: u64,
    pub readings: Vec<Reading>,
}

impl Trial {
    /// The same number of frames must contribute to every time average.
    pub fn mean(&self, metric: Metric) -> Option<f64> {
        let sum = self
            .readings
            .iter()
            .map(|r| metric.value(r))
            .sum::<Option<f64>>()?;
        (!self.readings.is_empty()).then(|| sum / self.readings.len() as f64)
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Estimate {
    pub mean: f64,
    pub sem: Option<f64>,
    pub seeds: usize,
}

/// Uncertainty is across independent seeds, never across successive frames.
pub fn estimate(values: impl Iterator<Item = Option<f64>>) -> Option<Estimate> {
    let data = values.collect::<Option<Vec<_>>>()?;
    let stats = hive_analytics::strict_ensemble_stats(&data)?;
    Some(Estimate {
        mean: stats.mean,
        sem: stats.sem,
        seeds: stats.n,
    })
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
    }
}
