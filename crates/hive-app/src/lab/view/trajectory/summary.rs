//! Cancellable background summary scan over retained trajectory frames.
use super::{Laboratory, TrajectoryState};
use crate::lab::{reading::Reading, study::Observation, worker};
use hive_analytics::{local::Probe, ThermoHistory, ThermoPoint};
use hive_core::{ParticleSnapshot, SimulationConfig};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};

impl TrajectoryState {
    pub fn seed_summary_from_obs(&mut self, idx: usize, obs: &Observation, cfg: &SimulationConfig) {
        let Some(frame) = self.frames.get(idx) else {
            return;
        };
        let Some(slot) = self.summaries.get_mut(idx) else {
            return;
        };
        let (temperature, potential_energy) =
            match lookup_thermo_point(&self.thermo_history, idx, frame.step) {
                Some(pt) => (pt.temperature as f64, pt.potential_energy as f64),
                None => {
                    let pt = hive_analytics::compute_thermo(frame, cfg, 0.0);
                    (pt.temperature as f64, pt.potential_energy as f64)
                }
            };
        let was_none = slot.is_none();
        *slot = Some(Reading {
            step: frame.step,
            time: frame.sim_time,
            temperature,
            potential_per_site: potential_energy / frame.len().max(1) as f64,
            shell: obs.map.stats.clone(),
        });
        if was_none {
            self.summary_done += 1;
        }
    }
}

impl Laboratory {
    pub(in crate::lab::view) fn poll_trajectory_summary(&mut self, ctx: &egui::Context) {
        if !self.trajectory.is_multi_frame() {
            self.trajectory.summary_scan = None;
            return;
        }
        if let Some(scan) = &self.trajectory.summary_scan {
            let mut finished = false;
            for msg in scan.drain() {
                match msg {
                    SummaryScanMsg::Frame { gen, idx, reading } => {
                        if gen == self.trajectory.gen {
                            if let Some(slot) = self.trajectory.summaries.get_mut(idx) {
                                if slot.is_none() {
                                    self.trajectory.summary_done += 1;
                                }
                                *slot = Some(reading);
                            }
                        }
                    }
                    SummaryScanMsg::Finished { gen } => {
                        if gen == scan.gen {
                            finished = true;
                        }
                    }
                }
            }
            if finished || scan.gen != self.trajectory.gen {
                self.trajectory.summary_scan = None;
            }
        }
        if self.trajectory.summary_scan.is_none()
            && self.trajectory.summary_scan_gen != Some(self.trajectory.gen)
        {
            self.ensure_trajectory_summary_scan(ctx);
        }
    }

    pub(in crate::lab::view) fn ensure_trajectory_summary_scan(&mut self, ctx: &egui::Context) {
        if !self.trajectory.is_multi_frame() {
            return;
        }
        let gen = self.trajectory.gen;
        if self.trajectory.summary_scan_gen == Some(gen) {
            return;
        }
        self.trajectory.summary_scan = None;
        let req = SummaryScanRequest {
            gen,
            frames: self.trajectory.frames.clone(),
            reference: self.trajectory.reference_snapshot(),
            probe: self.plan.probe,
            thermo_history: self.trajectory.thermo_history.clone(),
            cfg: self.cfg.clone(),
        };
        if let Ok(job) = SummaryScanJob::spawn(ctx, req) {
            self.trajectory.summary_scan = Some(job);
            self.trajectory.summary_scan_gen = Some(gen);
        }
    }
}

pub(in crate::lab::view) enum SummaryScanMsg {
    Frame {
        gen: u64,
        idx: usize,
        reading: Reading,
    },
    Finished {
        gen: u64,
    },
}

pub(in crate::lab::view) struct SummaryScanJob {
    rx: mpsc::Receiver<SummaryScanMsg>,
    cancel: Arc<AtomicBool>,
    pub gen: u64,
}

pub(in crate::lab::view) struct SummaryScanRequest {
    pub gen: u64,
    pub frames: Vec<Arc<ParticleSnapshot>>,
    pub reference: Option<Arc<ParticleSnapshot>>,
    pub probe: Probe,
    pub thermo_history: ThermoHistory,
    pub cfg: SimulationConfig,
}

impl SummaryScanJob {
    pub fn spawn(ctx: &egui::Context, req: SummaryScanRequest) -> anyhow::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&cancel);
        let wake = ctx.clone();
        let gen = req.gen;
        std::thread::Builder::new()
            .name("hive-lab-traj-scan".into())
            .spawn(move || {
                run_summary_scan(req, &stop, &tx, &wake);
            })?;
        Ok(Self { rx, cancel, gen })
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn drain(&self) -> Vec<SummaryScanMsg> {
        let mut out = Vec::new();
        while let Ok(msg) = self.rx.try_recv() {
            out.push(msg);
        }
        out
    }
}

impl Drop for SummaryScanJob {
    fn drop(&mut self) {
        self.cancel();
    }
}

pub(in crate::lab::view) fn lookup_thermo_point(
    history: &ThermoHistory,
    idx: usize,
    step: u64,
) -> Option<&ThermoPoint> {
    let points = history.points();
    points
        .get(idx)
        .filter(|p| p.step == step)
        .or_else(|| points.iter().find(|p| p.step == step))
}

fn run_summary_scan(
    req: SummaryScanRequest,
    stop: &AtomicBool,
    tx: &mpsc::Sender<SummaryScanMsg>,
    wake: &egui::Context,
) {
    let ref_snap = req.reference.as_deref();
    for (idx, frame) in req.frames.iter().enumerate() {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        let thermo = lookup_thermo_point(&req.thermo_history, idx, frame.step);
        if let Ok(reading) = worker::frame_reading(frame, ref_snap, req.probe, thermo, &req.cfg) {
            if stop.load(Ordering::Relaxed) {
                return;
            }
            if tx
                .send(SummaryScanMsg::Frame {
                    gen: req.gen,
                    idx,
                    reading,
                })
                .is_err()
            {
                return;
            }
            wake.request_repaint();
        }
    }
    if !stop.load(Ordering::Relaxed) {
        let _ = tx.send(SummaryScanMsg::Finished { gen: req.gen });
        wake.request_repaint();
    }
}
