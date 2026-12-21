//! One owned job per laboratory. A single terminal message bounds the queue.
//! Replacing the lab cancels the old generation and drops its receiver.
use super::load::{LoadedStudy, LoadedTrajectory, LoadedYaml};
use super::study::{self, Observation, Plan, Study};
use crate::orchestration::{step_cpu_cancellable, CANCELLABLE_STEP_CHUNK};
use anyhow::{ensure, Result};
use hive_core::{CpuSimulation, ParticleSnapshot, SimulationConfig};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    mpsc, Arc,
};

pub enum Output {
    Frame(Box<Observation>),
    Run(Arc<Study>),
    Saved(Option<PathBuf>),
    LoadedYaml(LoadedYaml),
    LoadedTrajectory(LoadedTrajectory),
    LoadedStudy(LoadedStudy),
}

pub struct Job {
    rx: mpsc::Receiver<Result<Output>>,
    cancel: Arc<AtomicBool>,
    permille: Arc<AtomicU32>,
}

impl Job {
    pub fn spawn(
        ctx: &egui::Context,
        work: impl FnOnce(&dyn Fn(u64, u64) -> bool) -> Result<Output> + Send + 'static,
    ) -> Result<Self> {
        let (tx, rx) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let permille = Arc::new(AtomicU32::new(0));
        let (stop, status, wake) = (cancel.clone(), permille.clone(), ctx.clone());
        std::thread::Builder::new()
            .name("hive-lab".into())
            .spawn(move || {
                let report = |done: u64, total: u64| {
                    let value = (done.saturating_mul(1000) / total.max(1)).min(1000) as u32;
                    status.store(value, Ordering::Relaxed);
                    !stop.load(Ordering::Relaxed)
                };
                let _ = tx.send(work(&report));
                wake.request_repaint();
            })?;
        Ok(Self {
            rx,
            cancel,
            permille,
        })
    }
    pub fn fraction(&self) -> f32 {
        self.permille.load(Ordering::Relaxed) as f32 / 1000.
    }
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
    pub fn poll(&self) -> Option<Result<Output>> {
        match self.rx.try_recv() {
            Ok(msg) => Some(msg),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                Some(Err(anyhow::anyhow!("Lab worker disconnected")))
            }
        }
    }
    #[cfg(test)]
    pub fn from_ready(result: Result<Output>) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        let _ = tx.send(result);
        Self {
            rx,
            cancel: Arc::new(AtomicBool::new(false)),
            permille: Arc::new(AtomicU32::new(1000)),
        }
    }
    #[cfg(test)]
    pub fn from_receiver(rx: mpsc::Receiver<Result<Output>>) -> Self {
        Self {
            rx,
            cancel: Arc::new(AtomicBool::new(false)),
            permille: Arc::new(AtomicU32::new(0)),
        }
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        self.cancel();
    }
}

pub fn preview(
    cfg: &SimulationConfig,
    plan: &Plan,
    seed: u64,
    steps: u32,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Output> {
    ensure!(
        cfg.simulation.count as usize <= hive_analytics::local::MAX_LAB_PARTICLES,
        "Preview limit: 8192 particles"
    );
    let mut sim = CpuSimulation::try_new(cfg, seed)?;
    let initial = sim.snapshot();
    let mut done = 0;
    step_cpu_cancellable(
        &mut sim,
        u64::from(steps),
        CANCELLABLE_STEP_CHUNK,
        &mut done,
        u64::from(steps),
        progress,
    )?;
    Ok(Output::Frame(Box::new(Observation::from_snapshot(
        &sim.snapshot(),
        Some(&initial),
        plan,
    )?)))
}

pub fn captured_observation(
    frame: &ParticleSnapshot,
    reference: Option<&ParticleSnapshot>,
    plan: &Plan,
) -> Result<Observation> {
    if let Some(ref_snap) = reference {
        if let Ok(obs) = Observation::from_snapshot(frame, Some(ref_snap), plan) {
            return Ok(obs);
        }
    }
    Observation::from_snapshot(frame, None, plan)
}

pub fn captured(
    frame: &ParticleSnapshot,
    reference: Option<&ParticleSnapshot>,
    plan: &Plan,
) -> Result<Output> {
    Ok(Output::Frame(Box::new(captured_observation(
        frame, reference, plan,
    )?)))
}

/// Computes a compact per-frame `Reading` (`ShellStats` + thermodynamic values)
/// without retaining `LocalMap` or `ReciprocalPlane`.
pub fn frame_reading(
    frame: &ParticleSnapshot,
    reference: Option<&ParticleSnapshot>,
    probe: hive_analytics::local::Probe,
    thermo: Option<&hive_analytics::ThermoPoint>,
    cfg: &SimulationConfig,
) -> Result<super::reading::Reading> {
    let map = match reference {
        Some(ref_snap) => hive_analytics::local::local_map(frame, Some(ref_snap), probe)
            .or_else(|_| hive_analytics::local::local_map(frame, None, probe))?,
        None => hive_analytics::local::local_map(frame, None, probe)?,
    };
    let (temperature, potential_energy) = match thermo {
        Some(point) => (point.temperature as f64, point.potential_energy as f64),
        None => {
            let computed = hive_analytics::compute_thermo(frame, cfg, 0.0);
            (
                computed.temperature as f64,
                computed.potential_energy as f64,
            )
        }
    };
    let n = frame.len().max(1) as f64;
    Ok(super::reading::Reading {
        step: frame.step,
        time: frame.sim_time,
        temperature,
        potential_per_site: potential_energy / n,
        shell: map.stats,
    })
}

pub fn replay_observation(
    condition_yaml: &str,
    plan: &Plan,
    seed: u64,
    target_step: u64,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Observation> {
    let cfg = hive_core::parse_yaml_config(condition_yaml)?;
    ensure!(
        cfg.simulation.count as usize <= hive_analytics::local::MAX_LAB_PARTICLES,
        "Replay limit: {} particles",
        hive_analytics::local::MAX_LAB_PARTICLES
    );
    let mut sim = CpuSimulation::try_new(&cfg, seed)?;
    let initial = sim.snapshot();
    let mut done = 0;
    step_cpu_cancellable(
        &mut sim,
        target_step,
        CANCELLABLE_STEP_CHUNK,
        &mut done,
        target_step,
        progress,
    )?;
    Observation::from_snapshot(&sim.snapshot(), Some(&initial), plan)
}

pub fn replay(
    condition_yaml: &str,
    plan: &Plan,
    seed: u64,
    target_step: u64,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Output> {
    Ok(Output::Frame(Box::new(replay_observation(
        condition_yaml,
        plan,
        seed,
        target_step,
        progress,
    )?)))
}

pub fn experiment(
    cfg: &SimulationConfig,
    plan: Plan,
    provenance: super::provenance::ProvenanceInput,
    progress: &dyn Fn(u64, u64) -> bool,
) -> Result<Output> {
    Ok(Output::Run(Arc::new(study::run_with_provenance(
        cfg, plan, provenance, progress,
    )?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preview_and_capture_do_not_change_the_source() {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let p = Plan::new(&cfg);
        assert!(preview(&cfg, &p, 7, 20, &|_, _| false).is_err());
        let Output::Frame(x) = preview(&cfg, &p, 7, 20, &|_, _| true).unwrap() else {
            panic!()
        };
        assert_eq!(x.map.step, 20);
        assert_eq!(x.map.reference_step, Some(0));
        let s = CpuSimulation::new(&cfg, 7).snapshot();
        let Output::Frame(y) = captured(&s, None, &p).unwrap() else {
            panic!()
        };
        assert!(y.map.reference_step.is_none());
        assert_eq!(y.map.stats.mismatches, Some(0));
    }

    #[test]
    fn captured_with_reference_populates_deformation_and_falls_back_on_mismatch() {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let plan = Plan::new(&cfg);
        let mut sim = CpuSimulation::new(&cfg, 7);
        let ref_snap = sim.snapshot();
        sim.step(20);
        let live_snap = sim.snapshot();

        let Output::Frame(with_ref) = captured(&live_snap, Some(&ref_snap), &plan).unwrap() else {
            panic!()
        };
        assert_eq!(with_ref.map.step, 20);
        assert_eq!(with_ref.map.reference_step, Some(0));
        assert!(with_ref.map.sites.iter().any(|s| s.shift.is_some()));
        assert!(with_ref.map.sites.iter().any(|s| s.d2_min.is_some()));
        assert!(with_ref.map.sites.iter().any(|s| s.dilation.is_some()));
        assert!(with_ref.map.sites.iter().any(|s| s.lost.is_some()));

        // Incompatible reference (mismatched particle count) gracefully falls back to None.
        let mut bad_ref = ref_snap.clone();
        bad_ref.positions.pop();
        bad_ref.types.pop();
        bad_ref.orig_ids.pop();
        bad_ref.unwrapped_positions.pop();
        let Output::Frame(fallback) = captured(&live_snap, Some(&bad_ref), &plan).unwrap() else {
            panic!()
        };
        assert_eq!(fallback.map.step, 20);
        assert!(fallback.map.reference_step.is_none());
        assert!(fallback.map.sites.iter().all(|s| s.shift.is_none()));
        assert!(fallback.map.sites.iter().all(|s| s.d2_min.is_none()));
    }

    #[test]
    fn replay_first_seed_final_step_matches_condition_example_exactly() {
        let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut plan = Plan::new(&cfg);
        plan.steps = 12;
        plan.discard = 4;
        plan.samples = 2;
        plan.seeds = vec![17, 42];
        plan.order = 6;
        let study = study::run(&cfg, plan, |_, _| true).unwrap();
        let cond = &study.conditions[0];
        let last_step = cond.trials[0].readings.last().unwrap().step;
        let Output::Frame(replayed) = replay(
            &cond.yaml,
            &study.plan,
            cond.trials[0].seed,
            last_step,
            &|_, _| true,
        )
        .unwrap() else {
            panic!("expected replayed frame")
        };
        assert_eq!(replayed.map.step, cond.example.map.step);
        assert_eq!(replayed.map.sites.len(), cond.example.map.sites.len());
        for (a, b) in replayed.map.sites.iter().zip(&cond.example.map.sites) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.position, b.position);
        }
        assert_eq!(
            serde_json::to_value(&replayed.map.stats).unwrap(),
            serde_json::to_value(&cond.example.map.stats).unwrap()
        );

        // Replaying a non-first seed at an earlier step matches that reading's shell stats.
        let mid_reading = &cond.trials[1].readings[0];
        let Output::Frame(mid_obs) = replay(
            &cond.yaml,
            &study.plan,
            cond.trials[1].seed,
            mid_reading.step,
            &|_, _| true,
        )
        .unwrap() else {
            panic!("expected mid-run replayed frame")
        };
        assert_eq!(mid_obs.map.step, mid_reading.step);
        assert_eq!(
            serde_json::to_value(&mid_obs.map.stats).unwrap(),
            serde_json::to_value(&mid_reading.shell).unwrap()
        );
    }
}
