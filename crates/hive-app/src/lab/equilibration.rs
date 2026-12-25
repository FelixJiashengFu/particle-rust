use hive_analytics::{
    is_drift_significant, rhat_limit, series_stats, split_rhat, typical_effective_samples,
    MIN_EFFECTIVE_SAMPLES,
};
use serde::{Deserialize, Serialize};

const MAX_EQUILIBRATED_RHAT: f64 = 1.01;
/// Standard errors beyond which a drift refutes equilibrium. A study tests every observable of every
/// seed, so chance alone often brings one of them past the three errors of a single test.
const CLEAR_DRIFT: f64 = 4.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThermoSample {
    pub step: u64,
    pub time: f64,
    pub temperature: f64,
    pub potential_per_site: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EquilibrationStatus {
    Equilibrated,
    Inconclusive,
    NotEquilibrated,
}

impl EquilibrationStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Equilibrated => "equilibrated",
            Self::Inconclusive => "inconclusive",
            Self::NotEquilibrated => "not_equilibrated",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedEquilibration {
    pub seed: u64,
    pub n: usize,
    pub drift: f64,
    pub drift_err: Option<f64>,
    pub drift_significant: bool,
    pub g: f64,
    pub n_eff: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservableEquilibration {
    pub seeds: Vec<SeedEquilibration>,
    pub max_abs_drift_z: Option<f64>,
    pub any_drift_significant: bool,
    pub mean_g: Option<f64>,
    pub min_n_eff: Option<f64>,
    pub rhat_bulk: Option<f64>,
    pub rhat_folded: Option<f64>,
    pub rhat: Option<f64>,
    pub warnings: Vec<String>,
}

impl ObservableEquilibration {
    fn drifts_clearly(&self) -> bool {
        self.seeds.iter().any(|seed| {
            seed.drift_err
                .is_some_and(|err| seed.drift.abs() > CLEAR_DRIFT * err)
        })
    }

    /// Whether the runs differ by more than chance explains for their independent samples.
    fn runs_disagree(&self) -> bool {
        let typical = typical_effective_samples(self.seeds.iter().map(|seed| seed.n_eff));
        self.rhat
            .zip(typical)
            .is_some_and(|(rhat, n_eff)| rhat > rhat_limit(n_eff))
    }

    /// Whether every run holds enough independent samples and all runs agree closely. Runs that
    /// neither converged nor disagree have too few samples to tell.
    fn converged(&self) -> bool {
        self.min_n_eff.is_some_and(|n| n >= MIN_EFFECTIVE_SAMPLES)
            && self.rhat.is_some_and(|r| r <= MAX_EQUILIBRATED_RHAT)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionEquilibration {
    pub samples_per_seed: usize,
    pub temperature: ObservableEquilibration,
    pub potential_per_site: ObservableEquilibration,
    pub status: EquilibrationStatus,
    pub equilibrated: bool,
    pub warnings: Vec<String>,
}

fn push_unique(warnings: &mut Vec<String>, code: &str) {
    if !warnings.iter().any(|w| w == code) {
        warnings.push(code.to_owned());
    }
}

pub(super) fn compute_observable_equilibration(
    seeds: &[u64],
    traces: &[&[ThermoSample]],
    extract: fn(&ThermoSample) -> f64,
) -> ObservableEquilibration {
    let mut seed_stats = Vec::new();
    let mut warnings = Vec::new();
    let mut max_abs_drift_z: Option<f64> = None;
    let mut any_drift_significant = false;
    let mut g_sum = 0.0;
    let mut min_n_eff: Option<f64> = None;
    let mut value_chains: Vec<Vec<f64>> = Vec::with_capacity(traces.len());

    for (&seed, &trace) in seeds.iter().zip(traces) {
        let times: Vec<f64> = trace.iter().map(|s| s.time).collect();
        let values: Vec<f64> = trace.iter().map(extract).collect();
        if let Some(st) = series_stats(&times, &values, 0.0) {
            let drift_significant = is_drift_significant(&st);
            if drift_significant {
                any_drift_significant = true;
            }
            if let Some(err) = st.drift_err.filter(|&e| e > 0.0 && e.is_finite()) {
                let z = (st.drift / err).abs();
                if z.is_finite() {
                    max_abs_drift_z = Some(max_abs_drift_z.map_or(z, |cur| cur.max(z)));
                }
            }
            let n_eff = st.effective_samples();
            g_sum += st.inefficiency;
            min_n_eff = Some(min_n_eff.map_or(n_eff, |cur| cur.min(n_eff)));
            seed_stats.push(SeedEquilibration {
                seed,
                n: st.n,
                drift: st.drift,
                drift_err: st.drift_err,
                drift_significant,
                g: st.inefficiency,
                n_eff,
            });
        }
        value_chains.push(values);
    }

    if seeds.len() < 2 {
        push_unique(&mut warnings, "single_seed");
    }
    if seed_stats.is_empty() {
        push_unique(&mut warnings, "insufficient_samples");
    }
    if any_drift_significant {
        push_unique(&mut warnings, "significant_drift");
    }
    if min_n_eff.is_some_and(|n| n < MIN_EFFECTIVE_SAMPLES) {
        push_unique(&mut warnings, "low_effective_samples");
    }

    let mean_g = (!seed_stats.is_empty()).then_some(g_sum / seed_stats.len() as f64);
    let chain_refs: Vec<&[f64]> = value_chains.iter().map(Vec::as_slice).collect();
    let (rhat_bulk, rhat_folded, rhat) = if let Some(rh) = split_rhat(&chain_refs) {
        for w in rh.warnings {
            let code = if w == "check_replica_agreement" {
                "high_rhat"
            } else {
                w.as_str()
            };
            push_unique(&mut warnings, code);
        }
        (rh.rhat_bulk, rh.rhat_folded, rh.rhat)
    } else {
        (None, None, None)
    };

    ObservableEquilibration {
        seeds: seed_stats,
        max_abs_drift_z,
        any_drift_significant,
        mean_g,
        min_n_eff,
        rhat_bulk,
        rhat_folded,
        rhat,
        warnings,
    }
}

pub(super) fn compute_equilibration(
    seeds: &[u64],
    traces: &[&[ThermoSample]],
) -> ConditionEquilibration {
    let samples_per_seed = traces.iter().map(|t| t.len()).min().unwrap_or(0);
    let temperature = compute_observable_equilibration(seeds, traces, |s| s.temperature);
    let potential_per_site =
        compute_observable_equilibration(seeds, traces, |s| s.potential_per_site);
    let mut warnings = Vec::new();
    for w in temperature
        .warnings
        .iter()
        .chain(&potential_per_site.warnings)
    {
        push_unique(&mut warnings, w);
    }

    let observables = [&temperature, &potential_per_site];
    // The trend of a handful of samples does not refute equilibrium, just as it does not prove it.
    let decisive = samples_per_seed as f64 >= MIN_EFFECTIVE_SAMPLES;
    let drifting = decisive && observables.iter().any(|o| o.drifts_clearly());
    let status = if drifting || observables.iter().any(|o| o.runs_disagree()) {
        EquilibrationStatus::NotEquilibrated
    } else if observables.iter().all(|o| o.converged()) && warnings.is_empty() {
        EquilibrationStatus::Equilibrated
    } else {
        EquilibrationStatus::Inconclusive
    };
    let equilibrated = status == EquilibrationStatus::Equilibrated;

    ConditionEquilibration {
        samples_per_seed,
        temperature,
        potential_per_site,
        status,
        equilibrated,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_trace(n: usize, seed: u64, drift: f64, offset: f64) -> Vec<ThermoSample> {
        // Deterministic pseudo-random stationary fluctuation using LCG.
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|i| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u1 = ((s >> 33) as f64) / (u32::MAX as f64) - 0.5;
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u2 = ((s >> 33) as f64) / (u32::MAX as f64) - 0.5;
                let step = (i as u64 + 1) * 16;
                let time = step as f64 * 0.01;
                ThermoSample {
                    step,
                    time,
                    temperature: 1.0 + offset + drift * i as f64 + 0.05 * u1,
                    potential_per_site: -2.0 + offset + drift * i as f64 + 0.05 * u2,
                }
            })
            .collect()
    }

    #[test]
    fn stationary_multi_seed_trace_reports_equilibrated() {
        let t1 = make_trace(256, 17, 0.0, 0.0);
        let t2 = make_trace(256, 42, 0.0, 0.0);
        let t3 = make_trace(256, 73, 0.0, 0.0);
        let eq = compute_equilibration(&[17, 42, 73], &[&t1, &t2, &t3]);
        assert_eq!(eq.status, EquilibrationStatus::Equilibrated);
        assert!(eq.equilibrated);
        assert!(
            eq.warnings.is_empty(),
            "unexpected warnings: {:?}",
            eq.warnings
        );
        assert!(eq.temperature.rhat.unwrap() <= 1.01);
        assert!(eq.potential_per_site.rhat.unwrap() <= 1.01);
        assert!(eq.temperature.min_n_eff.unwrap() >= 20.0);
        assert!(eq.potential_per_site.min_n_eff.unwrap() >= 20.0);
    }

    /// Four runs whose values are correlated over three samples, the first one shifted by `shift`.
    /// They hold about 50 independent samples each.
    fn correlated_study(first_seed: u64, shift: f64) -> ConditionEquilibration {
        let traces: Vec<Vec<ThermoSample>> = (0..4)
            .map(|run| {
                let mut trace = make_trace(400, first_seed + run, 0.0, 0.0);
                for i in 1..trace.len() {
                    let last = trace[i - 1];
                    let now = &mut trace[i];
                    now.temperature = 0.72 * last.temperature + 0.28 * now.temperature;
                    now.potential_per_site =
                        0.72 * last.potential_per_site + 0.28 * now.potential_per_site;
                }
                if run == 0 {
                    trace.iter_mut().for_each(|s| s.temperature += shift);
                }
                trace.split_off(79)
            })
            .collect();
        let refs: Vec<&[ThermoSample]> = traces.iter().map(Vec::as_slice).collect();
        compute_equilibration(&[1, 2, 3, 4], &refs)
    }

    #[test]
    fn runs_that_differ_by_chance_are_not_called_unequilibrated() {
        let studies: Vec<ConditionEquilibration> = (0..50)
            .map(|i| correlated_study(100 + 4 * i, 0.0))
            .collect();
        let failed = studies
            .iter()
            .filter(|s| s.status == EquilibrationStatus::NotEquilibrated);
        assert!(failed.count() <= 2);
        let high = |s: &&ConditionEquilibration| s.temperature.rhat.unwrap() > 1.01;
        assert!(studies.iter().filter(high).count() >= 15);
        for study in &studies {
            // The limits of `equilibrated` are as strict as ever.
            assert_eq!(study.equilibrated, study.warnings.is_empty());
            assert_eq!(
                study.warnings.iter().any(|w| w == "high_rhat"),
                study.temperature.rhat.unwrap() > 1.01
                    || study.potential_per_site.rhat.unwrap() > 1.01
            );
        }
        // The noise has a standard deviation of 0.0058.
        for i in 0..20 {
            let study = correlated_study(1000 + 4 * i, 0.01);
            assert_eq!(study.status, EquilibrationStatus::NotEquilibrated);
        }
    }

    #[test]
    fn single_seed_emits_warning_and_is_inconclusive() {
        let t1 = make_trace(256, 17, 0.0, 0.0);
        let eq = compute_equilibration(&[17], &[&t1]);
        assert_eq!(eq.status, EquilibrationStatus::Inconclusive);
        assert!(!eq.equilibrated);
        assert!(eq.warnings.iter().any(|w| w == "single_seed"));
        assert!(eq.temperature.rhat.is_none());
    }

    #[test]
    fn short_trace_below_min_rhat_samples_is_inconclusive() {
        let t1 = make_trace(6, 17, 0.0, 0.0);
        let t2 = make_trace(6, 42, 0.0, 0.0);
        let t3 = make_trace(6, 73, 0.0, 0.0);
        let eq = compute_equilibration(&[17, 42, 73], &[&t1, &t2, &t3]);
        assert_eq!(eq.status, EquilibrationStatus::Inconclusive);
        assert!(!eq.equilibrated);
        assert!(eq.warnings.iter().any(|w| w == "short_tail"));
    }

    #[test]
    fn significant_drift_reports_not_equilibrated() {
        let t1 = make_trace(64, 17, 0.05, 0.0);
        let t2 = make_trace(64, 42, 0.05, 0.0);
        let eq = compute_equilibration(&[17, 42], &[&t1, &t2]);
        assert_eq!(eq.status, EquilibrationStatus::NotEquilibrated);
        assert!(!eq.equilibrated);
        assert!(eq.warnings.iter().any(|w| w == "significant_drift"));
    }

    #[test]
    fn replica_disagreement_high_rhat_reports_not_equilibrated() {
        for n in [12, 128] {
            let t1 = make_trace(n, 17, 0.0, 0.0);
            let t2 = make_trace(n, 42, 0.0, 0.5);
            let eq = compute_equilibration(&[17, 42], &[&t1, &t2]);
            assert_eq!(eq.status, EquilibrationStatus::NotEquilibrated);
            assert!(!eq.equilibrated);
            assert!(eq.warnings.iter().any(|w| w == "high_rhat"));
        }
    }
}
