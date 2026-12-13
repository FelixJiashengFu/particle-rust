use super::provenance::{ProvenanceInput, StudyProvenance};
use super::reading::{
    estimate_with_counts, Estimate, Metric, MetricSummary, PairedTest, Reading, Trial,
};
use crate::experiment::{apply_param_mutation, validate_finite_values, validate_unique_seeds};
use crate::orchestration::{step_cpu_cancellable, CANCELLABLE_STEP_CHUNK};
use anyhow::{ensure, Context, Result};
use hive_analytics::{
    holm_bonferroni, is_drift_significant,
    local::{local_map, LocalMap, Probe, MAX_LAB_PARTICLES},
    paired_t_ci95,
    scattering::{reciprocal_plane, ReciprocalPlane},
    series_stats, sign_test, split_rhat,
};
use hive_core::{
    ensure_valid_config, find_preset_lab_defaults, serialize_yaml_config, BoundaryMode,
    CpuSimulation, LabMetricDefault, ParticleSnapshot, SimulationConfig, MAX_YAML_BYTES,
};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub parameter: Option<String>,
    pub values: Vec<f32>,
    pub baseline: usize,
    pub seeds: Vec<u64>,
    pub steps: u32,
    /// Discard steps 0..=discard. Samples are equally spaced after this boundary.
    pub discard: u32,
    pub samples: u32,
    pub probe: Probe,
    pub axes: [usize; 2],
    pub order: i32,
    pub scatter_species: Option<usize>,
}

impl Plan {
    pub fn new(cfg: &SimulationConfig) -> Self {
        Self {
            parameter: None,
            values: vec![],
            baseline: 0,
            seeds: vec![17, 42, 73],
            steps: 600,
            discard: 300,
            samples: 6,
            probe: defaults(cfg).0,
            axes: [0, 1],
            order: 32,
            scatter_species: None,
        }
    }

    fn validate(&self, cfg: &SimulationConfig) -> Result<()> {
        let n = cfg.simulation.count as usize;
        ensure!(
            (1..=MAX_LAB_PARTICLES).contains(&n),
            "The laboratory supports 1–{MAX_LAB_PARTICLES} particles"
        );
        ensure!(
            self.parameter.is_some() != self.values.is_empty(),
            "Specify both parameter and values for a scan"
        );
        let condition_count = self.values.len().max(1);
        ensure!(
            self.baseline < condition_count,
            "Baseline condition index {} is out of range (0..{})",
            self.baseline,
            condition_count
        );
        ensure!(
            self.values.len() <= 12 && (1..=16).contains(&self.seeds.len()),
            "Use up to 12 conditions and 1–16 seeds"
        );
        validate_finite_values(&self.values, true, "scan values")?;
        validate_unique_seeds(&self.seeds, 16, "seeds")?;
        ensure!(
            (1..=64).contains(&self.samples)
                && self.steps <= 100_000
                && self.discard < self.steps
                && self.steps - self.discard >= self.samples,
            "Choose 1–64 frames after discard and at most 100000 steps"
        );
        let work = n as u64
            * self.steps as u64
            * self.seeds.len() as u64
            * self.values.len().max(1) as u64;
        ensure!(
            work <= 500_000_000,
            "Reduce the number of steps, conditions or seeds (500 million particle steps maximum)"
        );
        ensure!(
            self.axes[0] < 3
                && self.axes[1] < 3
                && self.axes[0] != self.axes[1]
                && (1..=64).contains(&self.order),
            "Invalid projection"
        );
        ensure!(
            cfg.simulation.three_dimensions || self.axes == [0, 1],
            "Use XY for a 2D system"
        );
        ensure!(
            cfg.reactions.is_empty() && cfg.particles.iter().all(|p| p.def.convert_to.is_none()),
            "Select a fixed-species model for paired comparison"
        );
        ensure_valid_config(cfg)
    }
}

#[derive(Debug, Clone, Copy)]
struct ThermoSample {
    #[allow(dead_code)]
    step: u64,
    time: f64,
    temperature: f64,
    potential_per_site: f64,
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
    pub equilibrated: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExampleOutlier {
    pub checked_metrics: usize,
    pub max_abs_z: Option<f64>,
    pub worst_metric: Option<Metric>,
    pub threshold: f64,
    pub is_outlier: bool,
    pub per_metric_z: BTreeMap<String, Option<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PowerDiagnostics {
    pub seed_count: usize,
    pub min_sign_test_p: Option<f64>,
    pub low_seed_power: bool,
    pub comparisons_tested: usize,
    pub multiple_testing: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Observation {
    pub map: LocalMap,
    pub plane: Option<ReciprocalPlane>,
}
impl Observation {
    pub fn from_snapshot(
        now: &ParticleSnapshot,
        reference: Option<&ParticleSnapshot>,
        plan: &Plan,
    ) -> Result<Self> {
        let map = local_map(now, reference, plan.probe)?;
        Self::with_plane(map, now, plan)
    }
    fn with_plane(map: LocalMap, now: &ParticleSnapshot, plan: &Plan) -> Result<Self> {
        let plane = if now.boundary == BoundaryMode::Periodic {
            Some(reciprocal_plane(
                now,
                plan.axes,
                plan.order,
                plan.scatter_species,
            )?)
        } else {
            None
        };
        Ok(Self { map, plane })
    }
}

#[derive(Debug, Serialize)]
pub struct Condition {
    pub value: Option<f32>,
    pub yaml: String,
    pub trials: Vec<Trial>,
    /// First seed at the last sampled step, never a fictitious averaged structure.
    pub example: Observation,
    pub equilibration: ConditionEquilibration,
    pub example_outlier: ExampleOutlier,
    pub metrics: BTreeMap<String, MetricSummary>,
}

impl Condition {
    pub fn frame_counts(&self, metric: Metric) -> (usize, usize) {
        let valid: usize = self.trials.iter().map(|t| t.valid_frames_for(metric)).sum();
        let total: usize = self.trials.iter().map(Trial::total_frames).sum();
        (valid, total)
    }

    pub fn valid_seed_count(&self, metric: Metric) -> usize {
        self.trials
            .iter()
            .filter(|t| t.mean(metric).is_some_and(f64::is_finite))
            .count()
    }

    pub fn stats(&self, metric: Metric) -> Option<Estimate> {
        let (valid_frames, total_frames) = self.frame_counts(metric);
        estimate_with_counts(
            self.trials.iter().map(|t| t.mean(metric)),
            valid_frames,
            total_frames,
        )
    }

    pub fn paired(&self, baseline: &Condition, metric: Metric) -> Option<Estimate> {
        if baseline.trials.len() != self.trials.len() {
            return None;
        }
        let (valid_a, total_a) = self.frame_counts(metric);
        let (valid_b, total_b) = baseline.frame_counts(metric);
        estimate_with_counts(
            self.trials.iter().zip(&baseline.trials).map(|(a, b)| {
                if a.seed != b.seed {
                    return None;
                }
                Some(a.mean(metric)? - b.mean(metric)?)
            }),
            valid_a.min(valid_b),
            total_a.max(total_b),
        )
    }

    pub fn metric_summary(&self, metric: Metric) -> Option<&MetricSummary> {
        self.metrics.get(metric.key())
    }
}

#[derive(Debug, Serialize)]
pub struct Study {
    pub version: &'static str,
    pub name: String,
    pub provenance: StudyProvenance,
    pub power: PowerDiagnostics,
    pub plan: Plan,
    pub conditions: Vec<Condition>,
}

impl Study {
    /// Maximum of the per-condition seed means, not the largest individual frame.
    pub fn peak_mismatch(&self) -> Option<f64> {
        self.conditions
            .iter()
            .filter_map(|c| c.stats(Metric::MismatchPercent))
            .map(|s| s.mean)
            .filter(|&x| x > 0.)
            .max_by(f64::total_cmp)
    }

    pub fn baseline_condition(&self) -> &Condition {
        &self.conditions[self.plan.baseline]
    }
}

pub fn defaults(cfg: &SimulationConfig) -> (Probe, Metric) {
    let mut probe = Probe {
        center: None,
        neighbor: None,
        cutoff: cfg.bond_rules.first().map_or(1.5, |r| r.cutoff),
        target: None,
        angle_deg: None,
    };
    let Some(preset) = find_preset_lab_defaults(cfg) else {
        return (probe, Metric::Coordination);
    };
    probe.center = cfg.species_index(preset.center);
    probe.neighbor = cfg.species_index(preset.neighbor);
    probe.cutoff = preset.cutoff;
    probe.target = preset.target;
    probe.angle_deg = preset.angle_deg;
    let metric = match preset.metric {
        LabMetricDefault::Coordination => Metric::Coordination,
        LabMetricDefault::Distance => Metric::Distance,
        LabMetricDefault::DistanceSd => Metric::DistanceSd,
        LabMetricDefault::AngleRms => Metric::AngleRms,
    };
    (probe, metric)
}

pub fn scan_config(
    source: &SimulationConfig,
    plan: &Plan,
    index: usize,
) -> Result<SimulationConfig> {
    let mut cfg = source.clone();
    if let Some(path) = &plan.parameter {
        let &val = plan.values.get(index).context("Missing scan value")?;
        let spec = cfg
            .live_params
            .iter()
            .find(|p| p.path == *path)
            .context("Choose an exposed !param path")?;
        ensure!(
            (spec.min..=spec.max).contains(&val),
            "Value outside {}..{} for {path}",
            spec.min,
            spec.max
        );
        apply_param_mutation(&mut cfg, path, val, true, path)?;
    }
    ensure_valid_config(&cfg)?;
    Ok(cfg)
}

fn record_thermo(sim: &CpuSimulation, cfg: &SimulationConfig) -> Result<ThermoSample> {
    let stats = sim.stats();
    let n = cfg.simulation.count as f64;
    let dim = if cfg.simulation.three_dimensions {
        3.0
    } else {
        2.0
    };
    let dof = dim * n;
    let temperature = if dof > 0.0 {
        2.0 * f64::from(stats.sum_ke) / dof
    } else {
        0.0
    };
    let potential_per_site = if n > 0.0 {
        f64::from(stats.sum_pe) / n
    } else {
        0.0
    };
    let time = sim.sim_time();
    let step = sim.step_count();
    ensure!(
        temperature.is_finite()
            && potential_per_site.is_finite()
            && stats.sum_ke.is_finite()
            && stats.sum_pe.is_finite()
            && time.is_finite(),
        "Non-finite thermodynamic scalar at step {step}"
    );
    Ok(ThermoSample {
        step,
        time,
        temperature,
        potential_per_site,
    })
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

fn compute_equilibration(seeds: &[u64], traces: &[Vec<ThermoSample>]) -> ConditionEquilibration {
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

fn populate_metrics_and_power(conditions: &mut [Condition], plan: &Plan) -> PowerDiagnostics {
    let baseline_idx = plan.baseline;
    let total_seeds = plan.seeds.len();
    // Snapshot baseline trials so we can borrow conditions mutably without cloning maps.
    let baseline_trials: Vec<Trial> = conditions[baseline_idx].trials.clone();

    let mut raw_p_slots: Vec<(usize, &'static str, Option<f64>)> = Vec::new();

    for (cond_idx, cond) in conditions.iter_mut().enumerate() {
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

            let paired = {
                let mut positive = 0usize;
                let mut negative = 0usize;
                let mut ties = 0usize;
                let mut all_valid = cond.trials.len() == baseline_trials.len();
                if all_valid {
                    for (a, b) in cond.trials.iter().zip(&baseline_trials) {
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
                            }
                            _ => {
                                all_valid = false;
                                break;
                            }
                        }
                    }
                }
                let est = if all_valid {
                    let (valid_b, total_b) = (
                        baseline_trials
                            .iter()
                            .map(|t| t.valid_frames_for(metric))
                            .sum::<usize>(),
                        baseline_trials
                            .iter()
                            .map(Trial::total_frames)
                            .sum::<usize>(),
                    );
                    estimate_with_counts(
                        cond.trials
                            .iter()
                            .zip(&baseline_trials)
                            .map(|(a, b)| Some(a.mean(metric)? - b.mean(metric)?)),
                        valid_frames.min(valid_b),
                        total_frames.max(total_b),
                    )
                } else {
                    None
                };
                let ci95 = est.and_then(|e| paired_t_ci95(e.mean, e.sem?, e.seeds));
                let p = if cond_idx == baseline_idx || !all_valid {
                    None
                } else {
                    sign_test(positive, negative)
                };
                raw_p_slots.push((cond_idx, metric.key(), p));
                PairedTest {
                    baseline: baseline_idx,
                    estimate: est,
                    ci95,
                    positive: if all_valid { positive } else { 0 },
                    negative: if all_valid { negative } else { 0 },
                    ties: if all_valid { ties } else { 0 },
                    sign_test_p: p,
                    holm_p: None,
                }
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
        cond.metrics = map;
    }

    let raw_ps: Vec<Option<f64>> = raw_p_slots.iter().map(|&(_, _, p)| p).collect();
    let adjusted = holm_bonferroni(&raw_ps);
    let comparisons_tested = raw_ps.iter().filter(|p| p.is_some()).count();
    for ((cond_idx, key, _), holm_p) in raw_p_slots.into_iter().zip(adjusted) {
        if let Some(summary) = conditions[cond_idx].metrics.get_mut(key) {
            summary.paired.holm_p = holm_p;
        }
    }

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

/// Each condition starts from its own configuration with the same seed list.
/// Return false from progress to cancel between small integration batches.
#[cfg(test)]
pub fn run(
    source: &SimulationConfig,
    plan: Plan,
    progress: impl FnMut(u64, u64) -> bool,
) -> Result<Study> {
    run_with_provenance(source, plan, ProvenanceInput::default(), progress)
}

/// Runs a laboratory study and attaches execution provenance metadata.
pub fn run_with_provenance(
    source: &SimulationConfig,
    plan: Plan,
    provenance_input: ProvenanceInput,
    mut progress: impl FnMut(u64, u64) -> bool,
) -> Result<Study> {
    plan.validate(source)?;
    let fallback_yaml = serialize_yaml_config(source)?;
    let provenance = StudyProvenance::build(provenance_input, &fallback_yaml);
    let count = plan.values.len().max(1);
    let total = count as u64 * plan.seeds.len() as u64 * plan.steps as u64;
    let mut done = 0;
    let mut conditions = Vec::with_capacity(count);
    for index in 0..count {
        let cfg = scan_config(source, &plan, index)?;
        let yaml = serialize_yaml_config(&cfg)?;
        ensure!(yaml.len() <= MAX_YAML_BYTES, "Condition YAML is too large");
        let mut trials = Vec::new();
        let mut traces = Vec::with_capacity(plan.seeds.len());
        let mut example = None;
        for (replica, &seed) in plan.seeds.iter().enumerate() {
            ensure!(progress(done, total), "Cancelled");
            let mut sim = CpuSimulation::try_new(&cfg, seed)?;
            let start = sim.snapshot();
            let mut readings = Vec::new();
            let mut post_discard = Vec::new();

            // Advance through the discarded equilibration interval first.
            while sim.step_count() < u64::from(plan.discard) {
                let batch = (plan.discard - sim.step_count() as u32).min(16);
                sim.step(batch);
                done += u64::from(batch);
                ensure!(progress(done, total), "Cancelled");
            }

            for sample in 1..=plan.samples {
                let target = plan.discard + (plan.steps - plan.discard) * sample / plan.samples;
                while sim.step_count() < u64::from(target) {
                    let batch =
                        (target - sim.step_count() as u32).min(CANCELLABLE_STEP_CHUNK as u32);
                    step_cpu_cancellable(
                        &mut sim,
                        u64::from(batch),
                        CANCELLABLE_STEP_CHUNK,
                        &mut done,
                        total,
                        &mut progress,
                    )?;
                    post_discard.push(record_thermo(&sim, &cfg)?);
                }
                let frame = sim.snapshot();
                let stats = sim.stats();
                let thermo = hive_analytics::compute_thermo(&frame, &cfg, stats.sum_virial);
                ensure!(
                    thermo.temperature.is_finite()
                        && thermo.potential_energy.is_finite()
                        && stats.sum_ke.is_finite()
                        && stats.sum_pe.is_finite()
                        && frame.sim_time.is_finite(),
                    "Non-finite observable at step {target}"
                );
                let map = local_map(&frame, Some(&start), plan.probe)?;
                readings.push(Reading {
                    step: frame.step,
                    time: frame.sim_time,
                    temperature: thermo.temperature as f64,
                    potential_per_site: thermo.potential_energy as f64 / frame.len() as f64,
                    shell: map.stats.clone(),
                });
                if replica == 0 && sample == plan.samples {
                    example = Some(Observation::with_plane(map, &frame, &plan)?);
                }
            }
            trials.push(Trial::new(seed, readings));
            traces.push(post_discard);
        }
        let equilibration = compute_equilibration(&plan.seeds, &traces);
        let example_outlier = compute_example_outlier(&trials);
        conditions.push(Condition {
            value: plan.values.get(index).copied(),
            yaml,
            trials,
            example: example.context("Missing final frame")?,
            equilibration,
            example_outlier,
            metrics: BTreeMap::new(),
        });
    }
    let power = populate_metrics_and_power(&mut conditions, &plan);
    Ok(Study {
        version: env!("CARGO_PKG_VERSION"),
        name: source.name.clone(),
        provenance,
        power,
        plan,
        conditions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{find_preset, parse_yaml_config};
    fn setup() -> (SimulationConfig, Plan) {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut p = Plan::new(&cfg);
        p.parameter = Some(cfg.live_params[0].path.clone());
        p.values = vec![4., 65.];
        p.seeds = vec![17, 42];
        p.steps = 8;
        p.discard = 2;
        p.samples = 3;
        p.order = 8;
        (cfg, p)
    }
    #[test]
    fn paired_scan_records_real_sample_steps_and_roundtrips_settings() {
        let (cfg, p) = setup();
        let mut done = 0;
        let result = run(&cfg, p.clone(), |n, total| {
            assert_eq!(total, 32);
            assert!(n >= done);
            done = n;
            true
        })
        .unwrap();
        assert_eq!(done, 32);
        let a = &result.conditions[0];
        let b = &result.conditions[1];
        assert_eq!(
            a.trials[0]
                .readings
                .iter()
                .map(|r| r.step)
                .collect::<Vec<_>>(),
            [4, 6, 8]
        );
        assert_eq!(a.stats(Metric::Coordination).unwrap().mean, 3.);
        assert_eq!(a.example.map.step, 8);
        assert!(a.example.plane.is_some());
        let delta = b.paired(a, Metric::AngleRms).unwrap();
        assert_eq!(delta.seeds, 2);
        assert!(delta.sem.is_some());
        let cfg2 = parse_yaml_config(&b.yaml).unwrap();
        assert_eq!(
            cfg2.get_param_by_path(p.parameter.as_ref().unwrap()),
            Some(65.)
        );
    }
    #[test]
    fn cancellation_duplicates_and_out_of_range_seeds_fail_cleanly() {
        let (cfg, mut p) = setup();
        assert!(run(&cfg, p.clone(), |_, _| false).is_err());
        p.seeds = vec![17, 17];
        assert!(p.validate(&cfg).is_err());
        p.seeds = vec![42];
        p.values = vec![4., 4.];
        assert!(p.validate(&cfg).is_err());
        p.values = vec![10000.];
        assert!(run(&cfg, p.clone(), |_, _| true).is_err());
        p.values = vec![4., 65.];
        p.baseline = 2;
        assert!(p.validate(&cfg).is_err());
    }
    #[test]
    fn three_seed_study_sets_low_seed_power_and_baseline_shifts_deltas() {
        let (cfg, mut p) = setup();
        p.values = vec![4., 28., 65.];
        p.seeds = vec![17, 42, 73];
        p.baseline = 1;
        p.steps = 96;
        p.discard = 32;
        p.samples = 4;
        let study = run(&cfg, p, |_, _| true).unwrap();
        assert!(study.power.low_seed_power);
        assert_eq!(study.power.min_sign_test_p, Some(0.25));
        assert!(study.power.warnings.iter().any(|w| w == "low_seed_power"));
        assert!(study.power.multiple_testing);
        assert_eq!(study.provenance.input_config_sha256.len(), 64);

        // Baseline condition (index 1) has zero paired delta and no sign_test_p.
        let base_m = study.conditions[1]
            .metric_summary(Metric::AngleRms)
            .unwrap();
        assert_eq!(base_m.paired.baseline, 1);
        assert_eq!(base_m.paired.estimate.unwrap().mean, 0.0);
        assert_eq!(base_m.paired.sign_test_p, None);

        // Non-baseline conditions compare against condition 1.
        let c0_m = study.conditions[0]
            .metric_summary(Metric::AngleRms)
            .unwrap();
        let expected_delta = study.conditions[0]
            .paired(&study.conditions[1], Metric::AngleRms)
            .unwrap()
            .mean;
        assert!((c0_m.paired.estimate.unwrap().mean - expected_delta).abs() < 1e-12);
        assert!(c0_m.paired.ci95.is_some());
        assert!(c0_m.paired.sign_test_p.is_some());
        assert!(c0_m.paired.holm_p.is_some());
        assert!(study.conditions[0].equilibration.samples_per_seed >= 4);
    }

    #[test]
    fn partial_missing_d2_min_fits_report_exact_frame_counts_without_imputation() {
        let (cfg, p) = setup();
        let mut study = run(&cfg, p, |_, _| true).unwrap();
        // Simulate a missing d2_min fit on one frame of seed 0 in condition 0.
        study.conditions[0].trials[0].readings[0].shell.mean_d2_min = None;
        let readings = study.conditions[0].trials[0].readings.clone();
        let seed = study.conditions[0].trials[0].seed;
        study.conditions[0].trials[0] = Trial::new(seed, readings);
        populate_metrics_and_power(&mut study.conditions, &study.plan);

        let d2 = study.conditions[0].metric_summary(Metric::D2Min).unwrap();
        assert!(
            d2.stats.is_none(),
            "strict no-imputation must preserve None"
        );
        assert!(d2.valid_frames < d2.total_frames);
        assert_eq!(d2.total_frames, 6);
        assert_eq!(d2.valid_frames, 5);
        assert_eq!(d2.valid_seeds, 1);
        assert_eq!(d2.total_seeds, 2);
        assert!(d2.collapse_reason.is_some());
    }

    #[test]
    fn example_outlier_flags_large_deviation_from_seed_mean() {
        let (cfg, mut p) = setup();
        p.seeds = vec![17, 42, 73];
        let mut study = run(&cfg, p, |_, _| true).unwrap();
        // Force seed 0's final reading temperature far away from the ensemble.
        let last = study.conditions[0].trials[0].readings.last_mut().unwrap();
        last.temperature += 500.0;
        let outlier = compute_example_outlier(&study.conditions[0].trials);
        assert!(outlier.is_outlier);
        assert!(outlier.max_abs_z.unwrap() > 2.0);
    }

    #[test]
    fn defaults_resolve_preset_metadata_and_custom_bond_fallback() {
        let cases = [
            ("15", "Cation", "Anion", 1.65, None, Metric::Coordination),
            ("16", "Cation", "Anion", 1.65, None, Metric::Coordination),
            ("17", "Li", "Site", 2.6, None, Metric::Coordination),
            ("21", "C", "C", 1.85, Some(3), Metric::AngleRms),
            ("22", "Mo", "S", 2.22, Some(6), Metric::DistanceSd),
            ("23", "Pb", "Br", 2.08, Some(6), Metric::DistanceSd),
            ("24", "Cr", "Ni", 2.04, None, Metric::Distance),
            ("25", "Guest", "Link", 1.55, None, Metric::Coordination),
            ("26", "Joint", "Joint", 2.42, Some(4), Metric::DistanceSd),
            ("27", "B", "N", 1.85, Some(3), Metric::AngleRms),
            ("28", "C", "C", 1.85, Some(4), Metric::AngleRms),
            ("29", "Ca", "F", 1.85, Some(8), Metric::DistanceSd),
            ("30", "Ni", "Al", 1.87, Some(8), Metric::DistanceSd),
        ];
        for (id, center, neighbor, cutoff, target, metric) in cases {
            let cfg = parse_yaml_config(find_preset(id).unwrap().yaml).unwrap();
            let (probe, got_metric) = defaults(&cfg);
            assert_eq!(probe.center, cfg.species_index(center), "preset {id}");
            assert_eq!(probe.neighbor, cfg.species_index(neighbor), "preset {id}");
            assert_eq!(probe.cutoff, cutoff, "preset {id}");
            assert_eq!(probe.target, target, "preset {id}");
            assert_eq!(got_metric, metric, "preset {id}");
        }

        // Custom YAML without preset match falls back to bond-rule cutoff and Coordination.
        let custom_yaml = r#"
simulation:
  count: 8
  size:
    width: 10.0
    height: 10.0
particles:
  X:
    mass: 1.0
bond_rules:
  - { pair: "X-X", cutoff: 2.35 }
"#;
        let custom_cfg = parse_yaml_config(custom_yaml).unwrap();
        let (probe, metric) = defaults(&custom_cfg);
        assert_eq!(probe.center, None);
        assert_eq!(probe.neighbor, None);
        assert_eq!(probe.cutoff, 2.35);
        assert_eq!(probe.target, None);
        assert_eq!(probe.angle_deg, None);
        assert_eq!(metric, Metric::Coordination);
    }
}
