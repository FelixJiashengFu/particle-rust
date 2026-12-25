//! Shared statistical and computational caveat summaries across experiment commands.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::pipeline::ExportCaveats;
use crate::stats::{series_stats, SeriesStats, ThermoSummary};
use crate::thermo::ThermoPoint;

/// Per-observable drift significance flags (`|drift| > 3 * drift_err`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriftSignificance {
    pub temperature: bool,
    pub kinetic: bool,
    pub potential: bool,
    pub total: bool,
    pub pressure: bool,
    /// Runs at constant pressure only, so it is written only when set.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub density: bool,
}

impl DriftSignificance {
    pub fn from_thermo_summary(sum: &ThermoSummary) -> Self {
        Self {
            temperature: is_drift_significant(&sum.temperature),
            kinetic: is_drift_significant(&sum.kinetic),
            potential: is_drift_significant(&sum.potential),
            total: is_drift_significant(&sum.total),
            pressure: is_drift_significant(&sum.pressure),
            density: sum.density.as_ref().is_some_and(is_drift_significant),
        }
    }

    /// The flags of a summary of `points`, or `None` when the test could not have raised one: it
    /// has to recognise the clearest trend there is, a straight line sampled at the same times.
    pub fn tested(sum: &ThermoSummary, points: &[ThermoPoint], discard: f64) -> Option<Self> {
        let flags = Self::from_thermo_summary(sum);
        let times: Vec<f64> = points.iter().map(|point| point.time).collect();
        let line = series_stats(&times, &times, discard);
        let usable = line.is_some_and(|line| is_drift_significant(&line));
        (usable || flags.flagged().next().is_some()).then_some(flags)
    }

    /// Names of the drifting series, in a fixed order.
    pub fn flagged(&self) -> impl Iterator<Item = &'static str> {
        [
            ("temperature", self.temperature),
            ("kinetic", self.kinetic),
            ("potential", self.potential),
            ("total", self.total),
            ("pressure", self.pressure),
            ("density", self.density),
        ]
        .into_iter()
        .filter_map(|(name, drifts)| drifts.then_some(name))
    }
}

/// Returns true when the linear drift exceeds three standard errors (`|drift| > 3 * drift_err`).
pub fn is_drift_significant(st: &SeriesStats) -> bool {
    st.drift.is_finite()
        && st
            .drift_err
            .is_some_and(|err| err.is_finite() && st.drift.abs() > 3.0 * err)
}

/// Per-observable counts of runs exhibiting significant thermodynamic drift.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriftCounts {
    pub temperature: usize,
    pub kinetic: usize,
    pub potential: usize,
    pub total: usize,
    pub pressure: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub density: usize,
}

fn is_zero(count: &usize) -> bool {
    *count == 0
}

impl DriftCounts {
    /// Returns how many of the tracked thermodynamic series have at least one drifting run.
    pub fn series_with_drift(&self) -> usize {
        usize::from(self.temperature > 0)
            + usize::from(self.kinetic > 0)
            + usize::from(self.potential > 0)
            + usize::from(self.total > 0)
            + usize::from(self.pressure > 0)
            + usize::from(self.density > 0)
    }
}

/// Aggregated caveat summary over a collection of run caveat records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaveatsSummary {
    pub total_runs: usize,
    pub canonical_fluctuations: bool,
    pub non_canonical_runs: usize,
    pub non_canonical_reason: Option<String>,
    pub non_canonical_reasons: Vec<String>,
    pub any_drift_significant: bool,
    pub runs_with_drift: usize,
    pub drift_significant_counts: DriftCounts,
    pub drift_significant_series_count: usize,
    pub omitted_observables: Vec<String>,
    pub omitted_reasons: Vec<String>,
    pub missing_caveats_runs: usize,
    /// Runs shaped by the velocity and force caps or by values that are not finite.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub unstable_runs: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub temperature_off_target_runs: usize,
    /// Runs with too few samples for the drift test.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub drift_untested_runs: usize,
    /// Observables with too few independent samples or with replicas that disagree. The caveats
    /// of single runs do not show this, so [`summarize_caveats`] leaves the list empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unconverged_observables: Vec<String>,
}

/// Summarizes an iterator of optional per-run [`ExportCaveats`] into a canonical [`CaveatsSummary`].
///
/// Any `None` entry increments `missing_caveats_runs` and clears `canonical_fluctuations`.
pub fn summarize_caveats<'a>(
    caveats: impl IntoIterator<Item = Option<&'a ExportCaveats>>,
) -> CaveatsSummary {
    let mut total_runs = 0usize;
    let mut non_canonical_runs = 0usize;
    let mut runs_with_drift = 0usize;
    let mut missing_caveats_runs = 0usize;
    let mut unstable_runs = 0usize;
    let mut temperature_off_target_runs = 0usize;
    let mut drift_untested_runs = 0usize;
    let mut drift_counts = DriftCounts::default();
    let mut non_canonical_reasons_set = BTreeSet::new();
    let mut omitted_observables_set = BTreeSet::new();
    let mut omitted_reasons_set = BTreeSet::new();

    for opt_c in caveats {
        total_runs += 1;
        let Some(c) = opt_c else {
            missing_caveats_runs += 1;
            continue;
        };
        if !c.canonical_fluctuations {
            non_canonical_runs += 1;
            if let Some(ref reason) = c.non_canonical_reason {
                non_canonical_reasons_set.insert(reason.clone());
            }
        }
        unstable_runs += usize::from(c.health.instability.is_some());
        temperature_off_target_runs += usize::from(c.health.temperature_off_target);
        drift_untested_runs += usize::from(c.drift_significant.is_none());
        if let Some(d) = c.drift_significant {
            if d.temperature {
                drift_counts.temperature += 1;
            }
            if d.kinetic {
                drift_counts.kinetic += 1;
            }
            if d.potential {
                drift_counts.potential += 1;
            }
            if d.total {
                drift_counts.total += 1;
            }
            if d.pressure {
                drift_counts.pressure += 1;
            }
            if d.density {
                drift_counts.density += 1;
            }
            if d.flagged().next().is_some() {
                runs_with_drift += 1;
            }
        }
        for obs in &c.omitted_observables {
            omitted_observables_set.insert(obs.clone());
        }
        if let Some(ref reason) = c.omitted_reason {
            omitted_reasons_set.insert(reason.clone());
        }
    }

    let non_canonical_reasons: Vec<String> = non_canonical_reasons_set.into_iter().collect();
    let non_canonical_reason = if non_canonical_reasons.is_empty() {
        None
    } else {
        Some(non_canonical_reasons.join("; "))
    };
    let drift_significant_series_count = drift_counts.series_with_drift();
    CaveatsSummary {
        total_runs,
        canonical_fluctuations: total_runs > 0
            && non_canonical_runs == 0
            && missing_caveats_runs == 0,
        non_canonical_runs,
        non_canonical_reason,
        non_canonical_reasons,
        any_drift_significant: runs_with_drift > 0,
        runs_with_drift,
        drift_significant_counts: drift_counts,
        drift_significant_series_count,
        omitted_observables: omitted_observables_set.into_iter().collect(),
        omitted_reasons: omitted_reasons_set.into_iter().collect(),
        missing_caveats_runs,
        unstable_runs,
        temperature_off_target_runs,
        drift_untested_runs,
        unconverged_observables: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::health::{Instability, RunHealth};
    use crate::pipeline::DriftSignificance;
    use crate::stats::{thermo_summary, Ensemble};

    #[test]
    fn summarize_caveats_counts_missing_and_round_trips() {
        let flagged = ExportCaveats {
            canonical_fluctuations: false,
            non_canonical_reason: Some("Berendsen thermostat".to_string()),
            drift_significant: Some(DriftSignificance {
                temperature: true,
                kinetic: false,
                potential: true,
                total: false,
                pressure: false,
                density: false,
            }),
            omitted_reason: Some("particle count exceeded threshold".to_string()),
            omitted_observables: vec!["rdf".to_string(), "sq".to_string()],
            health: Default::default(),
        };
        let clean = ExportCaveats {
            canonical_fluctuations: true,
            non_canonical_reason: None,
            drift_significant: Some(DriftSignificance {
                temperature: false,
                kinetic: false,
                potential: false,
                total: false,
                pressure: false,
                density: false,
            }),
            omitted_reason: None,
            omitted_observables: Vec::new(),
            health: Default::default(),
        };

        let summary = summarize_caveats([Some(&flagged), Some(&clean), None]);
        assert_eq!(summary.total_runs, 3);
        assert!(!summary.canonical_fluctuations);
        assert_eq!(summary.non_canonical_runs, 1);
        assert_eq!(
            summary.non_canonical_reason.as_deref(),
            Some("Berendsen thermostat")
        );
        assert_eq!(summary.non_canonical_reasons, vec!["Berendsen thermostat"]);
        assert!(summary.any_drift_significant);
        assert_eq!(summary.runs_with_drift, 1);
        assert_eq!(summary.drift_significant_series_count, 2);
        assert_eq!(summary.drift_significant_counts.temperature, 1);
        assert_eq!(summary.drift_significant_counts.potential, 1);
        assert_eq!(summary.omitted_observables, vec!["rdf", "sq"]);
        assert_eq!(
            summary.omitted_reasons,
            vec!["particle count exceeded threshold"]
        );
        assert_eq!(summary.missing_caveats_runs, 1);

        let json = serde_json::to_string(&summary).expect("serialize CaveatsSummary");
        let parsed: CaveatsSummary =
            serde_json::from_str(&json).expect("deserialize CaveatsSummary");
        assert_eq!(parsed, summary);
    }

    fn caveats(health: RunHealth, drift: Option<DriftSignificance>) -> ExportCaveats {
        ExportCaveats {
            canonical_fluctuations: true,
            non_canonical_reason: None,
            drift_significant: drift,
            omitted_reason: None,
            omitted_observables: Vec::new(),
            health,
        }
    }

    #[test]
    fn unreliable_runs_are_counted_and_old_files_still_load() {
        let unstable = RunHealth {
            instability: Some(Instability {
                checked: 100,
                capped: 40,
                non_finite: 0,
                first_step: 10,
            }),
            temperature_off_target: true,
        };
        let steady = Some(DriftSignificance::default());
        let healthy = caveats(RunHealth::default(), steady);
        let clean = summarize_caveats([Some(&healthy)]);
        let json = serde_json::to_value(&clean).expect("serialize");
        for name in [
            "unstable_runs",
            "temperature_off_target_runs",
            "drift_untested_runs",
            "unconverged_observables",
        ] {
            assert!(json.get(name).is_none(), "{name} in {json}");
        }
        // A v0.17.0 file has none of the new names.
        let loaded: CaveatsSummary = serde_json::from_value(json).expect("deserialize");
        assert_eq!(loaded, clean);
        let run = serde_json::to_value(&healthy).expect("serialize");
        assert_eq!(run.as_object().map(serde_json::Map::len), Some(5), "{run}");
        assert_eq!(
            serde_json::from_value::<ExportCaveats>(run).expect("deserialize"),
            healthy
        );

        let exploded = caveats(unstable, steady);
        let short = caveats(RunHealth::default(), None);
        let summary = summarize_caveats([Some(&exploded), Some(&healthy), Some(&short), None]);
        assert_eq!(summary.unstable_runs, 1);
        assert_eq!(summary.temperature_off_target_runs, 1);
        assert_eq!(summary.drift_untested_runs, 1);
        assert_eq!(summary.missing_caveats_runs, 1);
        let json = serde_json::to_string(&summary).expect("serialize");
        assert_eq!(
            serde_json::from_str::<CaveatsSummary>(&json).expect("deserialize"),
            summary
        );
    }

    #[test]
    fn a_series_too_short_for_the_drift_test_is_not_called_steady() {
        let points = |samples: u64, slope: f32| -> Vec<ThermoPoint> {
            (0..samples)
                .map(|i| {
                    let value = 1.0 + slope * i as f32 + if i % 2 == 0 { 0.1 } else { -0.1 };
                    ThermoPoint {
                        step: i,
                        time: 0.1 * i as f64,
                        kinetic_energy: value,
                        potential_energy: value,
                        total_energy: value,
                        temperature: value,
                        msqv: value,
                        pressure: value,
                        per_species_msqv: Vec::new(),
                        per_species_counts: Vec::new(),
                        volume: None,
                    }
                })
                .collect()
        };
        let test = |points: &[ThermoPoint]| {
            let summary = thermo_summary(points, 100, true, Ensemble::Nvt, 0.2)?;
            DriftSignificance::tested(&summary, points, 0.2)
        };
        assert_eq!(test(&points(3, 0.0)), None);
        let long = test(&points(400, 0.0)).expect("400 samples are enough");
        assert_eq!(long.flagged().count(), 0);
        let rising = test(&points(400, 1.0)).expect("400 samples are enough");
        assert_eq!(rising.flagged().count(), 5);
        // Whatever the length, a series counts as tested only if a straight line would be found.
        for samples in 5..60 {
            let line = points(samples, 1e6);
            if test(&points(samples, 0.0)).is_some() {
                let found = test(&line).expect("the same times");
                assert_eq!(found.flagged().count(), 5, "{samples} samples");
            }
        }
    }

    #[test]
    fn missing_caveat_clears_canonical_fluctuations() {
        let clean = ExportCaveats {
            canonical_fluctuations: true,
            non_canonical_reason: None,
            drift_significant: None,
            omitted_reason: None,
            omitted_observables: Vec::new(),
            health: Default::default(),
        };
        assert!(summarize_caveats([Some(&clean)]).canonical_fluctuations);
        let with_missing = summarize_caveats([Some(&clean), None]);
        assert!(!with_missing.canonical_fluctuations);
        assert_eq!(with_missing.missing_caveats_runs, 1);
    }
}
