use super::super::equilibration::{compute_equilibration, ThermoSample};
use super::super::provenance::{ProvenanceInput, StudyProvenance};
use super::super::reading::{Reading, Trial};
use super::analysis::{compute_example_outlier, populate_metrics_and_power};
use super::{scan_config, Condition, Observation, Plan, Study};
use crate::orchestration::{step_cpu_cancellable, CANCELLABLE_STEP_CHUNK};
use anyhow::{anyhow, ensure, Context, Result};
use hive_analytics::local::local_map;
use hive_core::{serialize_yaml_config, CpuSimulation, SimulationConfig, MAX_YAML_BYTES};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Condvar, Mutex,
};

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

pub(super) struct ProgressSignal {
    state: Mutex<(bool, bool)>,
    cvar: Condvar,
}

impl ProgressSignal {
    pub(super) fn new() -> Self {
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

pub(super) struct TrialContext<'a> {
    pub(super) plan: &'a Plan,
    pub(super) done: &'a AtomicU64,
    pub(super) stop: &'a AtomicBool,
    pub(super) signal: &'a ProgressSignal,
}

pub(super) struct TrialOutput {
    pub(super) condition_index: usize,
    pub(super) replica_index: usize,
    pub(super) trial: Trial,
    pub(super) example: Option<Observation>,
}

pub(super) enum TrialError {
    Cancelled,
    Failed(anyhow::Error),
}

pub(super) fn execute_trial(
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
pub(super) fn sample_schedule(plan: &Plan) -> (u32, u32) {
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

fn prepare_conditions(
    source: &SimulationConfig,
    plan: &Plan,
) -> Result<Vec<(SimulationConfig, String)>> {
    let count = plan.values.len().max(1);
    let mut prepared = Vec::with_capacity(count);
    for index in 0..count {
        let cfg = scan_config(source, plan, index)?;
        let yaml = serialize_yaml_config(&cfg)?;
        ensure!(yaml.len() <= MAX_YAML_BYTES, "Condition YAML is too large");
        prepared.push((cfg, yaml));
    }
    Ok(prepared)
}

fn execute_trials_parallel(
    prepared: &[(SimulationConfig, String)],
    plan: &Plan,
    total: u64,
    progress: &mut impl FnMut(u64, u64) -> bool,
) -> Result<(Vec<std::result::Result<TrialOutput, TrialError>>, bool)> {
    let count = prepared.len();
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
        plan,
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

    Ok((outcomes, cancelled_by_progress))
}

fn assemble_conditions(
    prepared: Vec<(SimulationConfig, String)>,
    outcomes: Vec<std::result::Result<TrialOutput, TrialError>>,
    plan: &Plan,
    cancelled_by_progress: bool,
) -> Result<Vec<Condition>> {
    let count = prepared.len();
    let seed_count = plan.seeds.len();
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
    Ok(conditions)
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
    let prepared = prepare_conditions(source, &plan)?;

    let total = prepared.len() as u64 * plan.seeds.len() as u64 * plan.steps as u64;
    ensure!(progress(0, total), "Cancelled");

    let (outcomes, cancelled_by_progress) =
        execute_trials_parallel(&prepared, &plan, total, &mut progress)?;
    let mut conditions = assemble_conditions(prepared, outcomes, &plan, cancelled_by_progress)?;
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
