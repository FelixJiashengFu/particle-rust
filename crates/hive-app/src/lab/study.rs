use super::reading::{estimate, Estimate, Metric, Reading, Trial};
use anyhow::{anyhow, ensure, Context, Result};
use hive_analytics::{
    local::{local_map, LocalMap, Probe, MAX_LAB_PARTICLES},
    scattering::{reciprocal_plane, ReciprocalPlane},
};
use hive_core::{
    ensure_valid_config, serialize_yaml_config, BoundaryMode, CpuSimulation, ParticleSnapshot,
    SimulationConfig, MAX_YAML_BYTES,
};
use rayon::prelude::*;
use serde::Serialize;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Condvar, Mutex,
};

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub parameter: Option<String>,
    pub values: Vec<f32>,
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
        ensure!(
            self.values.len() <= 12 && (1..=16).contains(&self.seeds.len()),
            "Use up to 12 conditions and 1–16 seeds"
        );
        ensure!(
            self.values
                .iter()
                .enumerate()
                .all(|(i, x)| x.is_finite() && !self.values[..i].contains(x)),
            "Scan values must be distinct and finite"
        );
        ensure!(
            self.seeds
                .iter()
                .enumerate()
                .all(|(i, x)| !self.seeds[..i].contains(x)),
            "Duplicate seed"
        );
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
}

impl Condition {
    pub fn stats(&self, metric: Metric) -> Option<Estimate> {
        estimate(self.trials.iter().map(|t| t.mean(metric)))
    }
    pub fn paired(&self, baseline: &Condition, metric: Metric) -> Option<Estimate> {
        if baseline.trials.len() != self.trials.len() {
            return None;
        }
        estimate(self.trials.iter().zip(&baseline.trials).map(|(a, b)| {
            if a.seed != b.seed {
                return None;
            }
            Some(a.mean(metric)? - b.mean(metric)?)
        }))
    }
}

#[derive(Debug, Serialize)]
pub struct Study {
    pub version: &'static str,
    pub name: String,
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
}

pub fn defaults(cfg: &SimulationConfig) -> (Probe, Metric) {
    use Metric::*;
    let mut probe = Probe {
        center: None,
        neighbor: None,
        cutoff: cfg.bond_rules.first().map_or(1.5, |r| r.cutoff),
        target: None,
        angle_deg: None,
    };
    let names = cfg.species_names();
    let matches = |a: &str, b: &str| names.iter().any(|x| x == a) && names.iter().any(|x| x == b);
    let (a, b, r, z, angle, metric) = if matches("C", "C") && !cfg.simulation.three_dimensions {
        ("C", "C", 1.85, Some(3), Some(120.), AngleRms)
    } else if matches("Mo", "S") {
        ("Mo", "S", 2.22, Some(6), None, DistanceSd)
    } else if matches("Pb", "Br") {
        ("Pb", "Br", 2.08, Some(6), None, DistanceSd)
    } else if matches("Cr", "Ni") {
        ("Cr", "Ni", 2.04, None, None, Distance)
    } else if matches("Guest", "Link") {
        ("Guest", "Link", 1.55, None, None, Coordination)
    } else if matches("Joint", "Joint") {
        ("Joint", "Joint", 2.42, Some(4), None, DistanceSd)
    } else if matches("B", "N") {
        ("B", "N", 1.85, Some(3), Some(120.), AngleRms)
    } else if matches("C", "C") && cfg.simulation.three_dimensions {
        (
            "C",
            "C",
            1.85,
            Some(4),
            Some((-1.0f64 / 3.).acos().to_degrees()),
            AngleRms,
        )
    } else if matches("Ca", "F") {
        ("Ca", "F", 1.85, Some(8), None, DistanceSd)
    } else if matches("Ni", "Al") {
        ("Ni", "Al", 1.87, Some(8), None, DistanceSd)
    } else if matches("Li", "Site") {
        ("Li", "Site", 2.6, None, None, Coordination)
    } else if matches("Cation", "Anion") {
        ("Cation", "Anion", 1.65, None, None, Coordination)
    } else {
        return (probe, Coordination);
    };
    probe.center = cfg.species_index(a);
    probe.neighbor = cfg.species_index(b);
    probe.target = z;
    probe.angle_deg = angle;
    probe.cutoff = r;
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
        ensure!(
            cfg.set_param_by_path(path, val) && cfg.get_param_by_path(path) == Some(val),
            "Parameter cannot be applied exactly: {path}"
        );
    }
    ensure_valid_config(&cfg)?;
    Ok(cfg)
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
    let mut readings = Vec::with_capacity(plan.samples as usize);
    let mut example = None;
    for sample in 1..=plan.samples {
        let target = plan.discard + (plan.steps - plan.discard) * sample / plan.samples;
        while sim.step_count() < u64::from(target) {
            if ctx.stop.load(Ordering::Acquire) {
                return Err(TrialError::Cancelled);
            }
            let batch = (target - sim.step_count() as u32).min(16);
            sim.step(batch);
            ctx.done.fetch_add(u64::from(batch), Ordering::Release);
            ctx.signal.notify_progress();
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
        trial: Trial { seed, readings },
        example,
    })
}

/// Each condition starts from its own configuration with the same seed list.
/// Return false from progress to cancel between small integration batches.
pub fn run(
    source: &SimulationConfig,
    plan: Plan,
    mut progress: impl FnMut(u64, u64) -> bool,
) -> Result<Study> {
    plan.validate(source)?;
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

    let mut cancelled_by_progress = false;
    let mut last_reported = 0u64;
    let outcomes = std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let _finish = FinishGuard(&signal);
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

    let mut trials_by_cond: Vec<Vec<Option<Trial>>> = (0..count)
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
        let trials = trials
            .into_iter()
            .map(|t| t.context("Missing trial output"))
            .collect::<Result<Vec<_>>>()?;
        conditions.push(Condition {
            value: plan.values.get(index).copied(),
            yaml,
            trials,
            example: example.context("Missing final frame")?,
        });
    }
    Ok(Study {
        version: env!("CARGO_PKG_VERSION"),
        name: source.name.clone(),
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
        assert!(run(&cfg, p, |_, _| true).is_err());
    }

    fn run_sequential_single_thread_reference(source: &SimulationConfig, plan: &Plan) -> Study {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| {
            plan.validate(source).unwrap();
            let count = plan.values.len().max(1);
            let done = AtomicU64::new(0);
            let stop = AtomicBool::new(false);
            let signal = ProgressSignal::new();
            let ctx = TrialContext {
                plan,
                done: &done,
                stop: &stop,
                signal: &signal,
            };
            let mut conditions = Vec::with_capacity(count);
            for index in 0..count {
                let cfg = scan_config(source, plan, index).unwrap();
                let yaml = serialize_yaml_config(&cfg).unwrap();
                let mut trials = Vec::with_capacity(plan.seeds.len());
                let mut example = None;
                for (replica, &seed) in plan.seeds.iter().enumerate() {
                    let out = execute_trial(&cfg, &ctx, index, replica, seed)
                        .ok()
                        .unwrap();
                    if replica == 0 {
                        example = out.example;
                    }
                    trials.push(out.trial);
                }
                conditions.push(Condition {
                    value: plan.values.get(index).copied(),
                    yaml,
                    trials,
                    example: example.unwrap(),
                });
            }
            Study {
                version: env!("CARGO_PKG_VERSION"),
                name: source.name.clone(),
                plan: plan.clone(),
                conditions,
            }
        })
    }

    fn assert_opt_approx(a: Option<f64>, b: Option<f64>, tol: f64, label: &str) {
        match (a, b) {
            (Some(x), Some(y)) => {
                assert!(
                    (x - y).abs() <= tol,
                    "{label}: parallel={x} vs sequential={y} (diff={})",
                    (x - y).abs()
                );
            }
            (None, None) => {}
            _ => panic!("{label}: option mismatch parallel={a:?} vs sequential={b:?}"),
        }
    }

    #[test]
    fn parallel_study_matches_single_threaded_reference() {
        let (cfg, mut p) = setup();
        p.values = vec![4., 25., 50., 65.];
        p.seeds = vec![17, 42, 73];
        p.steps = 32;
        p.discard = 8;
        p.samples = 4;

        let parallel = run(&cfg, p.clone(), |_, _| true).unwrap();
        let sequential = run_sequential_single_thread_reference(&cfg, &p);

        assert_eq!(parallel.conditions.len(), sequential.conditions.len());
        for (ci, (pc, sc)) in parallel
            .conditions
            .iter()
            .zip(&sequential.conditions)
            .enumerate()
        {
            assert_eq!(pc.value, sc.value, "condition {ci} value");
            assert_eq!(pc.yaml, sc.yaml, "condition {ci} yaml");
            assert_eq!(pc.trials.len(), sc.trials.len(), "condition {ci} trials");
            assert_eq!(pc.example.map.step, sc.example.map.step);
            assert_eq!(pc.example.map.sites.len(), sc.example.map.sites.len());
            assert_eq!(pc.example.plane.is_some(), sc.example.plane.is_some());
            if let (Some(pp), Some(sp)) = (&pc.example.plane, &sc.example.plane) {
                assert_eq!(pp.points.len(), sp.points.len());
                for (k, (a, b)) in pp.points.iter().zip(&sp.points).enumerate() {
                    assert_eq!(a.index, b.index, "cond {ci} plane point {k}");
                    assert!(
                        (a.intensity - b.intensity).abs() <= 1e-4,
                        "cond {ci} plane point {k}: {} vs {}",
                        a.intensity,
                        b.intensity
                    );
                }
            }
            for (ti, (pt, st)) in pc.trials.iter().zip(&sc.trials).enumerate() {
                assert_eq!(pt.seed, st.seed, "cond {ci} trial {ti} seed");
                assert_eq!(pt.readings.len(), st.readings.len());
                for (ri, (pr, sr)) in pt.readings.iter().zip(&st.readings).enumerate() {
                    assert_eq!(pr.step, sr.step, "cond {ci} trial {ti} reading {ri} step");
                    assert!((pr.time - sr.time).abs() <= 1e-9);
                    assert_eq!(pr.shell.centers, sr.shell.centers);
                    assert_eq!(pr.shell.fitted, sr.shell.fitted);
                    for metric in Metric::ALL {
                        assert_opt_approx(
                            metric.value(pr),
                            metric.value(sr),
                            1e-4,
                            &format!("cond {ci} trial {ti} reading {ri} {}", metric.key()),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mid_study_cancellation_stops_promptly_and_returns_cancelled() {
        let (cfg, mut p) = setup();
        p.values = vec![4., 25., 50., 65.];
        p.seeds = vec![17, 42, 73, 99];
        p.steps = 160;
        p.discard = 32;
        p.samples = 4;

        let expected_total = 4u64 * 4u64 * 160u64;
        let mut last_done = 0u64;
        let mut callbacks = 0usize;
        let err = run(&cfg, p, |done, total| {
            assert_eq!(total, expected_total);
            assert!(
                done >= last_done,
                "progress regressed: {done} < {last_done}"
            );
            last_done = done;
            callbacks += 1;
            done < 64
        })
        .unwrap_err();

        assert!(
            err.to_string().contains("Cancelled"),
            "unexpected error: {err}"
        );
        assert!(callbacks >= 2, "expected progress updates before cancel");
        assert!(
            last_done < expected_total,
            "cancellation should stop before completing all {expected_total} steps (stopped at {last_done})"
        );
    }
}
