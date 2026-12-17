use hive_analytics::{is_drift_significant, series_stats, split_rhat, MIN_RHAT_SAMPLES};
use serde::Serialize;

const MIN_EFFECTIVE_SAMPLES: f64 = 20.0;
const MAX_EQUILIBRATED_RHAT: f64 = 1.01;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ThermoSample {
    pub step: u64,
    pub time: f64,
    pub temperature: f64,
    pub potential_per_site: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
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

#[derive(Debug, Clone, Serialize)]
pub struct SeedEquilibration {
    pub seed: u64,
    pub n: usize,
    pub drift: f64,
    pub drift_err: Option<f64>,
    pub drift_significant: bool,
    pub g: f64,
    pub n_eff: f64,
}

#[derive(Debug, Clone, Serialize)]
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

#[derive(Debug, Clone, Serialize)]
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
            let n_eff = st.n as f64 / st.inefficiency.max(1.0);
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

    let mean_g = (!seed_stats.is_empty()).then(|| g_sum / seed_stats.len() as f64);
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

    let has_drift = temperature.any_drift_significant
        || potential_per_site.any_drift_significant
        || warnings.iter().any(|w| w == "significant_drift");
    let has_high_rhat = temperature
        .rhat
        .is_some_and(|r| r.is_finite() && r > MAX_EQUILIBRATED_RHAT)
        || potential_per_site
            .rhat
            .is_some_and(|r| r.is_finite() && r > MAX_EQUILIBRATED_RHAT)
        || warnings.iter().any(|w| w == "high_rhat");

    let status = if has_drift || has_high_rhat {
        EquilibrationStatus::NotEquilibrated
    } else if samples_per_seed >= MIN_RHAT_SAMPLES
        && temperature
            .min_n_eff
            .is_some_and(|n| n.is_finite() && n >= MIN_EFFECTIVE_SAMPLES)
        && potential_per_site
            .min_n_eff
            .is_some_and(|n| n.is_finite() && n >= MIN_EFFECTIVE_SAMPLES)
        && temperature
            .rhat
            .is_some_and(|r| r.is_finite() && r <= MAX_EQUILIBRATED_RHAT)
        && potential_per_site
            .rhat
            .is_some_and(|r| r.is_finite() && r <= MAX_EQUILIBRATED_RHAT)
        && warnings.is_empty()
    {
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
        let t1 = make_trace(128, 17, 0.0, 0.0);
        let t2 = make_trace(128, 42, 0.0, 0.5);
        let eq = compute_equilibration(&[17, 42], &[&t1, &t2]);
        assert_eq!(eq.status, EquilibrationStatus::NotEquilibrated);
        assert!(!eq.equilibrated);
        assert!(eq.warnings.iter().any(|w| w == "high_rhat"));
    }

    #[test]
    fn short_and_single_seed_runs_are_inconclusive_and_traces_are_uniform() {
        use super::super::study::{run, Plan};
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();

        // Short three-seed run: steps=100, discard=50, samples=6 -> inconclusive.
        let mut short_plan = Plan::new(&cfg);
        short_plan.seeds = vec![17, 42, 73];
        short_plan.steps = 100;
        short_plan.discard = 50;
        short_plan.samples = 6;
        short_plan.order = 6;
        let short_study = run(&cfg, short_plan, |_, _| true).unwrap();
        let short_eq = &short_study.conditions[0].equilibration;
        assert!(!short_eq.equilibrated);
        assert_eq!(short_eq.status, EquilibrationStatus::Inconclusive);

        // Single-seed run: steps=600, discard=300, samples=6 -> inconclusive with single_seed.
        let mut single_plan = Plan::new(&cfg);
        single_plan.seeds = vec![17];
        single_plan.steps = 600;
        single_plan.discard = 300;
        single_plan.samples = 6;
        single_plan.order = 6;
        let single_study = run(&cfg, single_plan, |_, _| true).unwrap();
        let single_eq = &single_study.conditions[0].equilibration;
        assert!(!single_eq.equilibrated);
        assert_eq!(single_eq.status, EquilibrationStatus::Inconclusive);
        assert!(single_eq.warnings.iter().any(|w| w == "single_seed"));

        // Strictly uniform step intervals in post-discard thermo_trace.
        for trial in &single_study.conditions[0].trials {
            assert!(trial.thermo_trace.len() >= 8);
            let gaps: Vec<u64> = trial
                .thermo_trace
                .windows(2)
                .map(|w| w[1].step - w[0].step)
                .collect();
            assert!(gaps.iter().all(|&g| g == gaps[0] && g > 0), "gaps={gaps:?}");
            assert!(trial.thermo_trace[0].step > 300);
        }

        // Non-divisible schedule where span % samples > trace_stride must stay uniform and not underflow.
        let mut rem_plan = Plan::new(&cfg);
        rem_plan.seeds = vec![17];
        rem_plan.steps = 40;
        rem_plan.discard = 10;
        rem_plan.samples = 17;
        rem_plan.order = 4;
        let rem_study = run(&cfg, rem_plan, |_, _| true).unwrap();
        let trace = &rem_study.conditions[0].trials[0].thermo_trace;
        assert_eq!(trace.len(), 17);
        assert_eq!(trace[0].step, 24);
        assert_eq!(trace.last().unwrap().step, 40);
        assert!(trace.windows(2).all(|w| w[1].step - w[0].step == 1));
    }
}
