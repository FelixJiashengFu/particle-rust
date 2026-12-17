use super::super::reading::{
    estimate_with_counts, Estimate, Metric, MetricSummary, PairedTest, Trial,
};
use super::{
    Condition, ConditionEquilibration, ExampleOutlier, ObservableEquilibration, Plan,
    PowerDiagnostics, SeedEquilibration, ThermoSample,
};
use hive_analytics::{
    holm_bonferroni, is_drift_significant, local::Probe, paired_t_ci95, series_stats, sign_test,
    split_rhat,
};
use std::collections::BTreeMap;

pub(super) struct PairedTrialSummary {
    pub estimate: Option<Estimate>,
    pub positive: usize,
    pub negative: usize,
    pub ties: usize,
    pub all_valid: bool,
}

pub(super) fn pair_trials(
    trials: &[Trial],
    baseline: &[Trial],
    metric: Metric,
) -> PairedTrialSummary {
    let mut positive = 0usize;
    let mut negative = 0usize;
    let mut ties = 0usize;
    let mut diffs = Vec::with_capacity(trials.len());
    let mut all_valid = trials.len() == baseline.len();

    if all_valid {
        for (a, b) in trials.iter().zip(baseline) {
            if a.seed != b.seed {
                all_valid = false;
                break;
            }
            match (a.mean(metric), b.mean(metric)) {
                (Some(va), Some(vb)) if va.is_finite() && vb.is_finite() => {
                    let d = va - vb;
                    if d > 0.0 {
                        positive += 1;
                    } else if d < 0.0 {
                        negative += 1;
                    } else {
                        ties += 1;
                    }
                    diffs.push(Some(d));
                }
                _ => {
                    all_valid = false;
                    break;
                }
            }
        }
    }

    if !all_valid {
        return PairedTrialSummary {
            estimate: None,
            positive: 0,
            negative: 0,
            ties: 0,
            all_valid: false,
        };
    }

    let (valid_a, total_a) = trial_frame_counts(trials, metric);
    let (valid_b, total_b) = trial_frame_counts(baseline, metric);
    let estimate = estimate_with_counts(
        diffs.into_iter(),
        valid_a.min(valid_b),
        total_a.max(total_b),
    );
    PairedTrialSummary {
        estimate,
        positive,
        negative,
        ties,
        all_valid: true,
    }
}

fn trial_frame_counts(trials: &[Trial], metric: Metric) -> (usize, usize) {
    let valid = trials.iter().map(|t| t.valid_frames_for(metric)).sum();
    let total = trials.iter().map(Trial::total_frames).sum();
    (valid, total)
}

fn push_unique(warnings: &mut Vec<String>, code: &str) {
    if !warnings.iter().any(|w| w == code) {
        warnings.push(code.to_owned());
    }
}

fn compute_observable_equilibration(
    seeds: &[u64],
    traces: &[Vec<ThermoSample>],
    extract: fn(&ThermoSample) -> f64,
) -> ObservableEquilibration {
    let mut seed_stats = Vec::new();
    let mut warnings = Vec::new();
    let mut max_abs_drift_z: Option<f64> = None;
    let mut any_drift_significant = false;
    let mut g_sum = 0.0;
    let mut min_n_eff: Option<f64> = None;
    let mut value_chains: Vec<Vec<f64>> = Vec::with_capacity(traces.len());

    for (&seed, trace) in seeds.iter().zip(traces) {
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

    if seed_stats.is_empty() {
        push_unique(&mut warnings, "insufficient_samples");
    }
    if any_drift_significant {
        push_unique(&mut warnings, "significant_drift");
    }
    if min_n_eff.is_some_and(|n| n < 20.0) {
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
    traces: &[Vec<ThermoSample>],
) -> ConditionEquilibration {
    let samples_per_seed = traces.iter().map(Vec::len).min().unwrap_or(0);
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
    let equilibrated = samples_per_seed >= 4
        && !temperature.any_drift_significant
        && !potential_per_site.any_drift_significant
        && temperature.rhat.is_none_or(|r| r <= 1.01)
        && potential_per_site.rhat.is_none_or(|r| r <= 1.01);
    ConditionEquilibration {
        samples_per_seed,
        temperature,
        potential_per_site,
        equilibrated,
        warnings,
    }
}

pub(crate) fn compute_example_outlier(trials: &[Trial]) -> ExampleOutlier {
    const THRESHOLD: f64 = 2.0;
    let mut per_metric_z = BTreeMap::new();
    let mut checked_metrics = 0usize;
    let mut max_abs_z: Option<f64> = None;
    let mut worst_metric: Option<Metric> = None;

    let last_frame = trials.first().and_then(|t| t.readings.last());
    for metric in Metric::ALL {
        let z = last_frame
            .and_then(|r| metric.value(r))
            .filter(|v| v.is_finite())
            .and_then(|example_val| {
                let means: Vec<f64> = trials
                    .iter()
                    .filter_map(|t| t.mean(metric))
                    .filter(|v| v.is_finite())
                    .collect();
                if means.len() < 2 {
                    return None;
                }
                let mean = means.iter().sum::<f64>() / means.len() as f64;
                let var = means.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                    / (means.len() - 1) as f64;
                let sd = var.sqrt();
                if !sd.is_finite() || sd <= 0.0 {
                    return None;
                }
                let z = (example_val - mean) / sd;
                z.is_finite().then_some(z)
            });
        if let Some(zv) = z {
            checked_metrics += 1;
            let abs_z = zv.abs();
            if max_abs_z.is_none_or(|cur| abs_z > cur) {
                max_abs_z = Some(abs_z);
                worst_metric = Some(metric);
            }
        }
        per_metric_z.insert(metric.key().to_owned(), z);
    }

    ExampleOutlier {
        checked_metrics,
        max_abs_z,
        worst_metric,
        threshold: THRESHOLD,
        is_outlier: max_abs_z.is_some_and(|z| z > THRESHOLD),
        per_metric_z,
    }
}

fn collapse_reason(
    metric: Metric,
    probe: &Probe,
    valid_seeds: usize,
    total_seeds: usize,
    valid_frames: usize,
    total_frames: usize,
) -> Option<String> {
    if total_seeds > 0 && valid_seeds == total_seeds && valid_frames == total_frames {
        return None;
    }
    if metric == Metric::MismatchPercent && probe.target.is_none() {
        return Some("no_target_coordination".to_owned());
    }
    if metric == Metric::AngleRms && probe.angle_deg.is_none() {
        return Some("no_reference_angle".to_owned());
    }
    if valid_frames == 0 {
        return Some("no_valid_fits".to_owned());
    }
    Some(format!(
        "partial_missing_fits ({valid_frames}/{total_frames} frames, {valid_seeds}/{total_seeds} complete seeds)"
    ))
}

fn build_condition_metrics(
    cond: &Condition,
    cond_idx: usize,
    baseline_trials: &[Trial],
    plan: &Plan,
    raw_p_slots: &mut Vec<(usize, &'static str, Option<f64>)>,
) -> BTreeMap<String, MetricSummary> {
    let baseline_idx = plan.baseline;
    let total_seeds = plan.seeds.len();
    let mut map = BTreeMap::new();

    for metric in Metric::ALL {
        let (valid_frames, total_frames) = cond.frame_counts(metric);
        let valid_seeds = cond.valid_seed_count(metric);
        let stats = cond.stats(metric);
        let reason = if stats.is_none() {
            collapse_reason(
                metric,
                &plan.probe,
                valid_seeds,
                total_seeds,
                valid_frames,
                total_frames,
            )
        } else {
            None
        };

        let summary = pair_trials(&cond.trials, baseline_trials, metric);
        let ci95 = summary
            .estimate
            .and_then(|e| paired_t_ci95(e.mean, e.sem?, e.seeds));
        let p = if cond_idx == baseline_idx || !summary.all_valid {
            None
        } else {
            sign_test(summary.positive, summary.negative)
        };
        raw_p_slots.push((cond_idx, metric.key(), p));

        let paired = PairedTest {
            baseline: baseline_idx,
            estimate: summary.estimate,
            ci95,
            positive: summary.positive,
            negative: summary.negative,
            ties: summary.ties,
            sign_test_p: p,
            holm_p: None,
        };

        map.insert(
            metric.key().to_owned(),
            MetricSummary {
                metric,
                stats,
                valid_seeds,
                total_seeds,
                valid_frames,
                total_frames,
                collapse_reason: reason,
                paired,
            },
        );
    }

    map
}

fn build_power_diagnostics(total_seeds: usize, comparisons_tested: usize) -> PowerDiagnostics {
    let low_seed_power = total_seeds < 6;
    let multiple_testing = comparisons_tested > 1;
    let mut warnings = Vec::new();
    if low_seed_power {
        warnings.push("low_seed_power".to_owned());
    }
    if multiple_testing {
        warnings.push("multiple_testing".to_owned());
    }
    PowerDiagnostics {
        seed_count: total_seeds,
        min_sign_test_p: sign_test(total_seeds, 0),
        low_seed_power,
        comparisons_tested,
        multiple_testing,
        warnings,
    }
}

pub(super) fn populate_metrics_and_power(
    conditions: &mut [Condition],
    plan: &Plan,
) -> PowerDiagnostics {
    // Snapshot baseline trials so we can borrow conditions mutably without cloning maps.
    let baseline_trials: Vec<Trial> = conditions[plan.baseline].trials.clone();
    let mut raw_p_slots: Vec<(usize, &'static str, Option<f64>)> = Vec::new();

    for (cond_idx, cond) in conditions.iter_mut().enumerate() {
        cond.metrics =
            build_condition_metrics(cond, cond_idx, &baseline_trials, plan, &mut raw_p_slots);
    }

    let raw_ps: Vec<Option<f64>> = raw_p_slots.iter().map(|&(_, _, p)| p).collect();
    let adjusted = holm_bonferroni(&raw_ps);
    let comparisons_tested = raw_ps.iter().filter(|p| p.is_some()).count();
    for ((cond_idx, key, _), holm_p) in raw_p_slots.into_iter().zip(adjusted) {
        if let Some(summary) = conditions[cond_idx].metrics.get_mut(key) {
            summary.paired.holm_p = holm_p;
        }
    }

    build_power_diagnostics(plan.seeds.len(), comparisons_tested)
}
