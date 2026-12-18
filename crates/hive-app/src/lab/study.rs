use super::equilibration::{compute_equilibration, ConditionEquilibration, ThermoSample};
use super::provenance::{ProvenanceInput, StudyProvenance};
use super::reading::{
    estimate_with_counts, Estimate, Metric, MetricSummary, PairedTest, Reading, Trial,
};
use crate::config_io::{apply_param_mutation, validate_finite_values, validate_unique_seeds};
use crate::orchestration::{step_cpu_cancellable, CANCELLABLE_STEP_CHUNK};
use anyhow::{anyhow, ensure, Context, Result};
pub use hive_analytics::PowerDiagnostics;
use hive_analytics::{
    holm_bonferroni,
    local::{local_map, LocalMap, Probe, MAX_LAB_PARTICLES},
    paired_t_ci95,
    scattering::{reciprocal_plane, ReciprocalPlane},
    sign_test,
};
use hive_core::{
    ensure_valid_config, find_preset_lab_defaults, serialize_yaml_config, BoundaryMode,
    CpuSimulation, LabMetricDefault, ParticleSnapshot, SimulationConfig, MAX_YAML_BYTES,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Condvar, Mutex,
};
use std::{borrow::Cow, collections::BTreeMap};

#[derive(Debug, Clone, Serialize, Deserialize)]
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
            samples: 8,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExampleOutlier {
    pub checked_metrics: usize,
    pub max_abs_z: Option<f64>,
    pub worst_metric: Option<Metric>,
    pub threshold: f64,
    pub is_outlier: bool,
    pub per_metric_z: BTreeMap<String, Option<f64>>,
}

#[derive(Debug, Serialize, Deserialize)]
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

#[derive(Debug, Serialize, Deserialize)]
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

#[derive(Debug, Serialize, Deserialize)]
pub struct Study {
    pub version: Cow<'static, str>,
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

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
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

    PowerDiagnostics::from_counts(total_seeds, comparisons_tested)
}

struct ProgressSignal {
    state: Mutex<(bool, bool)>,
    cvar: Condvar,
}

impl ProgressSignal {
    fn new() -> Self {
        Self {
            state: Mutex::new((false, false)),
            cvar: Condvar::new(),
        }
    }

    fn notify_progress(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 = true;
        self.cvar.notify_one();
    }

    fn mark_finished(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = true;
        self.cvar.notify_one();
    }

    fn wait_next(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !guard.0 && !guard.1 {
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.0 = false;
        guard.1
    }
}

struct FinishGuard<'a>(&'a ProgressSignal);

impl Drop for FinishGuard<'_> {
    fn drop(&mut self) {
        self.0.mark_finished();
    }
}

struct TrialContext<'a> {
    plan: &'a Plan,
    done: &'a AtomicU64,
    stop: &'a AtomicBool,
    signal: &'a ProgressSignal,
}

struct TrialOutput {
    condition_index: usize,
    replica_index: usize,
    trial: Trial,
    example: Option<Observation>,
}

enum TrialError {
    Cancelled,
    Failed(anyhow::Error),
}

fn execute_trial(
    cfg: &SimulationConfig,
    ctx: &TrialContext<'_>,
    condition_index: usize,
    replica_index: usize,
    seed: u64,
) -> std::result::Result<TrialOutput, TrialError> {
    match execute_trial_inner(cfg, ctx, condition_index, replica_index, seed) {
        Ok(out) => Ok(out),
        Err(TrialError::Cancelled) => Err(TrialError::Cancelled),
        Err(TrialError::Failed(err)) => {
            ctx.stop.store(true, Ordering::Release);
            Err(TrialError::Failed(err))
        }
    }
}

/// Returns `(start, stride)` for uniform integer sample spacing after `plan.discard`.
///
/// Sample `0` advances to `start` without recording data, and samples `1..=plan.samples`
/// land at `start + stride * sample` so every consecutive pair has step delta `stride`
/// and the final sample lands on `plan.steps`.
fn sample_schedule(plan: &Plan) -> (u32, u32) {
    let span = plan.steps - plan.discard;
    let stride = span / plan.samples;
    let start = plan.discard + span % plan.samples;
    (start, stride)
}

fn execute_trial_inner(
    cfg: &SimulationConfig,
    ctx: &TrialContext<'_>,
    condition_index: usize,
    replica_index: usize,
    seed: u64,
) -> std::result::Result<TrialOutput, TrialError> {
    if ctx.stop.load(Ordering::Acquire) {
        return Err(TrialError::Cancelled);
    }
    let mut sim = CpuSimulation::try_new(cfg, seed).map_err(TrialError::Failed)?;
    let start = sim.snapshot();
    let plan = ctx.plan;
    let (schedule_start, stride) = sample_schedule(plan);
    let mut readings = Vec::with_capacity(plan.samples as usize);
    let mut example = None;
    // Sample zero advances to the uniform-stride start boundary without recording discarded data.
    let window = u64::from(plan.steps - plan.discard);
    let trace_stride = CANCELLABLE_STEP_CHUNK.min((window / u64::from(plan.samples)).max(1));
    let mut next_trace_step = u64::from(plan.discard) + trace_stride;
    let mut trace = Vec::with_capacity((window / trace_stride) as usize);
    for sample in 0..=plan.samples {
        let target = u64::from(schedule_start + stride * sample);
        while sim.step_count() < target {
            if ctx.stop.load(Ordering::Acquire) {
                return Err(TrialError::Cancelled);
            }
            let cur = sim.step_count();
            let stop_at = if sample != 0 && next_trace_step <= target {
                next_trace_step
            } else {
                target
            };
            let batch = (stop_at - cur).min(CANCELLABLE_STEP_CHUNK);
            let mut local_done = cur;
            step_cpu_cancellable(
                &mut sim,
                batch,
                CANCELLABLE_STEP_CHUNK,
                &mut local_done,
                u64::from(plan.steps),
                |_, _| !ctx.stop.load(Ordering::Acquire),
            )
            .map_err(|_| TrialError::Cancelled)?;
            ctx.done.fetch_add(batch, Ordering::Release);
            ctx.signal.notify_progress();
            if sample != 0 && sim.step_count() == next_trace_step {
                trace.push(record_thermo(&sim, cfg).map_err(TrialError::Failed)?);
                next_trace_step += trace_stride;
            }
        }
        if sample == 0 {
            continue;
        }
        if ctx.stop.load(Ordering::Acquire) {
            return Err(TrialError::Cancelled);
        }
        let frame = sim.snapshot();
        let stats = sim.stats();
        let thermo = hive_analytics::compute_thermo(&frame, cfg, stats.sum_virial);
        if !(thermo.temperature.is_finite()
            && thermo.potential_energy.is_finite()
            && stats.sum_ke.is_finite()
            && stats.sum_pe.is_finite()
            && frame.sim_time.is_finite())
        {
            return Err(TrialError::Failed(anyhow!(
                "Non-finite observable at step {target}"
            )));
        }
        let map = local_map(&frame, Some(&start), plan.probe).map_err(TrialError::Failed)?;
        readings.push(Reading {
            step: frame.step,
            time: frame.sim_time,
            temperature: thermo.temperature as f64,
            potential_per_site: thermo.potential_energy as f64 / frame.len() as f64,
            shell: map.stats.clone(),
        });
        if replica_index == 0 && sample == plan.samples {
            example = Some(Observation::with_plane(map, &frame, plan).map_err(TrialError::Failed)?);
        }
    }
    Ok(TrialOutput {
        condition_index,
        replica_index,
        trial: Trial::with_trace(seed, readings, trace),
        example,
    })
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
#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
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
    let mut prepared = Vec::with_capacity(count);
    for index in 0..count {
        let cfg = scan_config(source, &plan, index)?;
        let yaml = serialize_yaml_config(&cfg)?;
        ensure!(yaml.len() <= MAX_YAML_BYTES, "Condition YAML is too large");
        prepared.push((cfg, yaml));
    }

    let seed_count = plan.seeds.len();
    let total = count as u64 * seed_count as u64 * plan.steps as u64;
    ensure!(progress(0, total), "Cancelled");

    let tasks: Vec<(usize, usize, u64)> = (0..count)
        .flat_map(|condition_index| {
            plan.seeds
                .iter()
                .enumerate()
                .map(move |(replica_index, &seed)| (condition_index, replica_index, seed))
        })
        .collect();

    let done = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let signal = ProgressSignal::new();
    let ctx = TrialContext {
        plan: &plan,
        done: &done,
        stop: &stop,
        signal: &signal,
    };

    // A caller inside a single-worker Rayon pool must not wait for a job queued
    // to its own worker. Keep progress callbacks on that caller, and isolate nested work.
    let nested_pool = if rayon::current_thread_index().is_some() {
        Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(rayon::current_num_threads().min(tasks.len()))
                .build()?,
        )
    } else {
        None
    };
    let mut cancelled_by_progress = false;
    let mut last_reported = 0u64;
    let outcomes = std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let _finish = FinishGuard(&signal);
            let run_trials = || {
                tasks
                    .par_iter()
                    .map(|&(condition_index, replica_index, seed)| {
                        execute_trial(
                            &prepared[condition_index].0,
                            &ctx,
                            condition_index,
                            replica_index,
                            seed,
                        )
                    })
                    .collect::<Vec<_>>()
            };
            match nested_pool {
                Some(ref pool) => pool.install(run_trials),
                None => run_trials(),
            }
        });

        loop {
            let finished = signal.wait_next();
            let current = done.load(Ordering::Acquire);
            if current > last_reported {
                last_reported = current;
                if !cancelled_by_progress && !progress(current, total) {
                    cancelled_by_progress = true;
                    stop.store(true, Ordering::Release);
                }
            }
            if finished {
                break;
            }
        }

        match worker.join() {
            Ok(results) => results,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    });

    let mut trials_by_cond: Vec<Vec<_>> = (0..count)
        .map(|_| (0..seed_count).map(|_| None).collect())
        .collect();
    let mut examples_by_cond: Vec<Option<Observation>> = (0..count).map(|_| None).collect();
    let mut saw_cancelled = false;
    for outcome in outcomes {
        match outcome {
            Ok(out) => {
                trials_by_cond[out.condition_index][out.replica_index] = Some(out.trial);
                if out.replica_index == 0 {
                    examples_by_cond[out.condition_index] = out.example;
                }
            }
            Err(TrialError::Failed(err)) => return Err(err),
            Err(TrialError::Cancelled) => saw_cancelled = true,
        }
    }
    ensure!(!cancelled_by_progress && !saw_cancelled, "Cancelled");

    let mut conditions = Vec::with_capacity(count);
    for (index, ((_cfg, yaml), (trials, example))) in prepared
        .into_iter()
        .zip(trials_by_cond.into_iter().zip(examples_by_cond))
        .enumerate()
    {
        let trials: Vec<Trial> = trials
            .into_iter()
            .map(|t| t.context("Missing trial output"))
            .collect::<Result<Vec<_>>>()?;
        let trace_refs: Vec<&[ThermoSample]> =
            trials.iter().map(|t| t.thermo_trace.as_slice()).collect();
        let equilibration = compute_equilibration(&plan.seeds, &trace_refs);
        let example_outlier = compute_example_outlier(&trials);
        conditions.push(Condition {
            equilibration,
            example_outlier,
            metrics: BTreeMap::new(),
            value: plan.values.get(index).copied(),
            yaml,
            trials,
            example: example.context("Missing final frame")?,
        });
    }
    let power = populate_metrics_and_power(&mut conditions, &plan);
    Ok(Study {
        version: Cow::Borrowed(env!("CARGO_PKG_VERSION")),
        name: source.name.clone(),
        provenance,
        power,
        plan,
        conditions,
    })
}

#[cfg(test)]
mod equilibration_tests;
#[cfg(test)]
mod tests;
