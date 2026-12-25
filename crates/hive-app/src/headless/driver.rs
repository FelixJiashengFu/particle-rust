use super::backend::SimBackend;
use super::checkpoint::{Checkpointer, Sampling};
use super::progress::Progress;
use crate::export_helpers::save_xyz;
use crate::orchestration::rdf_first_shell_cutoff;
use anyhow::Result;
use hive_analytics::{
    compute_order_metrics, compute_thermo, compute_thermo_from_stats, dbscan_clusters,
    ClusterOptions, MsdTracker, OrderCutoffCache, ThermoHistory,
};
use hive_core::{ParticleSnapshot, SimulationConfig};
use std::path::Path;
use std::time::{Duration, Instant};

/// Steps between two looks at the clock. The GPU takes 64 steps at a time anyway.
const SLICE_STEPS: u64 = 64;
/// Time that a GPU may work ahead of the program before its progress is known again.
const SYNC_INTERVAL: Duration = Duration::from_millis(250);

/// Configuration for the shared headless simulation stepping and sampling loop.
pub(crate) struct HeadlessDriverOptions<'a> {
    pub steps: u64,
    pub thermo_every: Option<u64>,
    pub order_every: Option<u64>,
    pub need_thermo: bool,
    pub need_msd: bool,
    pub record_order_history: bool,
    pub max_heavy_particles: usize,
    pub out_xyz: Option<&'a Path>,
    pub xyz_stride: Option<u64>,
    pub xyz_clusters: Option<&'a ClusterOptions>,
}

/// Time-series histories and final state collected by [`drive_headless_simulation`].
pub(crate) struct HeadlessDriverOutput {
    pub final_snap: ParticleSnapshot,
    pub final_virial: f32,
    pub history: ThermoHistory,
    pub msd: MsdTracker,
    pub order_history: Vec<[f64; 2]>,
    pub wall_secs: f64,
    pub last_xyz_step: Option<u64>,
    /// Why no more trajectory frames were written.
    pub xyz_error: Option<anyhow::Error>,
    #[cfg(test)]
    pub order_cutoff_refreshes: usize,
    #[cfg(test)]
    pub full_readbacks: usize,
    #[cfg(test)]
    pub stats_only_readbacks: usize,
}

/// What a run has collected so far. A checkpoint keeps it together with the state of the engine.
pub(super) struct RunRecord {
    pub history: ThermoHistory,
    pub msd: MsdTracker,
    pub order_history: Vec<[f64; 2]>,
    pub order_cache: OrderCutoffCache,
    /// Step of the last trajectory frame.
    pub last_xyz_step: Option<u64>,
    /// Seconds of stepping and sampling.
    pub wall_secs: f64,
}

impl RunRecord {
    fn add_sample(
        &mut self,
        snap: &ParticleSnapshot,
        cfg: &SimulationConfig,
        virial: f32,
        opts: &HeadlessDriverOptions<'_>,
    ) {
        if opts.need_thermo {
            self.history.push(compute_thermo(snap, cfg, virial));
        }
        if opts.need_msd {
            self.msd.sample(snap);
        }
    }

    fn add_order(&mut self, snap: &ParticleSnapshot, opts: &HeadlessDriverOptions<'_>) {
        self.order_cache
            .record_sample(&mut self.order_history, snap, opts.max_heavy_particles);
    }

    /// Appends a frame to the trajectory. The first one creates the file.
    fn add_frame(
        &mut self,
        snap: &ParticleSnapshot,
        cfg: &SimulationConfig,
        opts: &HeadlessDriverOptions<'_>,
    ) -> Result<()> {
        if let Some(path) = opts.out_xyz {
            let append = self.last_xyz_step.is_some();
            save_xyz_frame(path, snap, cfg, opts.xyz_clusters, append)?;
            self.last_xyz_step = Some(snap.step);
        }
        Ok(())
    }
}

/// What surrounds the steps of a `run` from the command line.
pub(super) struct Session {
    pub progress: Progress,
    pub checkpoints: Option<Checkpointer>,
    /// Steps already done and what they gave, for a run that continues.
    pub start: Option<(u64, RunRecord)>,
}

impl Session {
    fn save_if_due(
        &mut self,
        sim: &SimBackend<'_>,
        done_steps: u64,
        finished: bool,
        record: &RunRecord,
    ) -> Result<()> {
        match &mut self.checkpoints {
            Some(checkpoints) if checkpoints.is_due(done_steps, finished) => {
                checkpoints.save(sim, done_steps, record)
            }
            _ => Ok(()),
        }
    }
}

const ORDER_HISTORY_TARGET_SAMPLES: u64 = 64;

pub(super) fn resolve_thermo_stride(
    steps: u64,
    thermo_every: Option<u64>,
    need_thermo: bool,
) -> Option<u64> {
    need_thermo.then(|| {
        thermo_every
            .filter(|&k| k > 0)
            .unwrap_or_else(|| (steps / 400).max(1))
    })
}

fn resolve_order_stride(
    steps: u64,
    order_every: Option<u64>,
    thermo_stride: Option<u64>,
    record_order_history: bool,
) -> Option<u64> {
    record_order_history.then(|| {
        order_every.filter(|&k| k > 0).unwrap_or_else(|| {
            let min_stride = thermo_stride.unwrap_or(1).max(1);
            let target = (steps / ORDER_HISTORY_TARGET_SAMPLES).max(min_stride);
            // Align default order sampling to thermodynamic ticks so it never triggers
            // extra snapshots or GPU readbacks.
            target.div_ceil(min_stride).saturating_mul(min_stride)
        })
    })
}

pub(super) fn expected_thermo_samples(steps: u64, stride: u64) -> usize {
    let stride = stride.max(1);
    let interior = steps / stride;
    let final_extra = u64::from(steps > 0 && !steps.is_multiple_of(stride));
    let total = 1u64.saturating_add(interior).saturating_add(final_extra);
    usize::try_from(total).unwrap_or(usize::MAX)
}

fn next_scheduled_step(
    done_steps: u64,
    steps: u64,
    thermo_stride: Option<u64>,
    order_stride: Option<u64>,
    xyz_stride: Option<u64>,
    checkpoint_stride: Option<u64>,
) -> u64 {
    [thermo_stride, order_stride, xyz_stride, checkpoint_stride]
        .into_iter()
        .flatten()
        .map(|k| done_steps.saturating_add(k - (done_steps % k)))
        .fold(steps, u64::min)
}

fn save_xyz_frame(
    path: &Path,
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    clusters: Option<&ClusterOptions>,
    append: bool,
) -> Result<()> {
    if let Some(opts) = clusters {
        let cutoff = rdf_first_shell_cutoff(snap, cfg, None);
        let ord = compute_order_metrics(snap, cutoff);
        let cl = dbscan_clusters(snap, opts);
        save_xyz(path, snap, cfg, Some(&ord), Some(&cl), append)
    } else {
        save_xyz(path, snap, cfg, None, None, append)
    }
}

pub(super) struct SamplingPlan {
    sample_stride: Option<u64>,
    order_stride: Option<u64>,
    xyz_stride: Option<u64>,
    scalar_fast_path: bool,
    history_cap: usize,
    msd_cap: usize,
}

impl SamplingPlan {
    pub(super) fn new(cfg: &SimulationConfig, opts: &HeadlessDriverOptions<'_>) -> Self {
        let sample_stride = resolve_thermo_stride(
            opts.steps,
            opts.thermo_every,
            opts.need_thermo || opts.need_msd,
        );
        let order_stride = resolve_order_stride(
            opts.steps,
            opts.order_every,
            sample_stride,
            opts.record_order_history,
        );
        let xyz_stride = opts
            .out_xyz
            .is_some()
            .then_some(opts.xyz_stride)
            .flatten()
            .filter(|k| *k > 0);
        let scalar_fast_path = !opts.need_msd
            && !opts.record_order_history
            && xyz_stride.is_none()
            && cfg.species_count() <= 1;
        let history_cap = if opts.need_thermo {
            sample_stride.map_or(1, |k| expected_thermo_samples(opts.steps, k))
        } else {
            1
        };
        let msd_cap = if opts.need_msd {
            sample_stride.map_or(1, |k| expected_thermo_samples(opts.steps, k))
        } else {
            1
        };
        Self {
            sample_stride,
            order_stride,
            xyz_stride,
            scalar_fast_path,
            history_cap,
            msd_cap,
        }
    }

    fn empty_record(&self) -> RunRecord {
        RunRecord {
            history: ThermoHistory::new(self.history_cap),
            msd: MsdTracker::with_capacity(self.msd_cap),
            order_history: Vec::new(),
            order_cache: OrderCutoffCache::new(),
            last_xyz_step: None,
            wall_secs: 0.0,
        }
    }

    /// What is sampled how often, for the identity of the run.
    pub(super) fn describe<'a>(&self, opts: &'a HeadlessDriverOptions<'_>) -> Sampling<'a> {
        Sampling {
            thermo_every: self.sample_stride.filter(|_| opts.need_thermo),
            msd_every: self.sample_stride.filter(|_| opts.need_msd),
            order_every: self.order_stride,
            xyz_every: self.xyz_stride,
            max_heavy_particles: opts.max_heavy_particles,
            xyz_clusters: opts.xyz_clusters,
        }
    }

    /// Warns about a sampling so dense that its results may not fit into the memory. All samples
    /// stay there until the end. The size of one was measured for 1 and for 12 species.
    pub(super) fn memory_warning(
        &self,
        species: usize,
        opts: &HeadlessDriverOptions<'_>,
    ) -> Option<String> {
        const LIMIT: f64 = 1e9;
        let samples = self.history_cap.max(self.msd_cap) as f64;
        let species = species as f64;
        let bytes = if opts.need_msd {
            samples * (600.0 + 35.0 * species)
        } else {
            samples * (140.0 + 11.0 * species)
        };
        (bytes > LIMIT).then(|| {
            format!(
                "the run keeps {samples:.0} samples in memory, which takes about {:.1} GB. A larger --thermo-every needs less.",
                bytes / 1e9
            )
        })
    }

    /// The trajectory, if it receives frames during the run.
    pub(super) fn trajectory<'a>(&self, opts: &HeadlessDriverOptions<'a>) -> Option<&'a Path> {
        opts.out_xyz.filter(|_| self.xyz_stride.is_some())
    }
}

/// Drives a headless CPU or GPU simulation while recording thermodynamics, MSD, order history,
/// and optional periodic Extended XYZ frames.
pub(crate) fn drive_headless_simulation(
    sim: &mut SimBackend<'_>,
    cfg: &SimulationConfig,
    opts: &HeadlessDriverOptions<'_>,
) -> Result<HeadlessDriverOutput> {
    drive(sim, cfg, opts, None)
}

/// Like [`drive_headless_simulation`], with the progress reports, checkpoints and starting point of
/// `session`. The results do not depend on them.
pub(super) fn drive_session(
    sim: &mut SimBackend<'_>,
    cfg: &SimulationConfig,
    opts: &HeadlessDriverOptions<'_>,
    session: Session,
) -> Result<HeadlessDriverOutput> {
    let saved = session.checkpoints.is_some();
    drive(sim, cfg, opts, Some(session)).map_err(|err| {
        if saved {
            err.context("the run stopped. Once this is solved, --resume continues it")
        } else {
            err
        }
    })
}

fn drive(
    sim: &mut SimBackend<'_>,
    cfg: &SimulationConfig,
    opts: &HeadlessDriverOptions<'_>,
    mut session: Option<Session>,
) -> Result<HeadlessDriverOutput> {
    let plan = SamplingPlan::new(cfg, opts);
    let start = session.as_mut().and_then(|session| session.start.take());
    let (mut done_steps, mut record) = start.unwrap_or_else(|| (0, plan.empty_record()));
    let checkpoints = session.as_ref().and_then(|s| s.checkpoints.as_ref());
    let checkpoint_stride = checkpoints.and_then(|checkpoints| checkpoints.every);
    let mut xyz_error = None;
    #[cfg(test)]
    let mut full_readbacks = 0usize;
    #[cfg(test)]
    let mut stats_only_readbacks = 0usize;
    // At most one readback per tick, even when thermo, order, trajectory and
    // final output are due together. Release intermediate snapshots immediately.
    let earlier_secs = record.wall_secs;
    let mut t0 = Instant::now();
    let mut last_sync = t0;
    let (final_snap, final_virial) = loop {
        let finished = done_steps == opts.steps;
        if let Some(session) = &mut session {
            record.wall_secs = earlier_secs + t0.elapsed().as_secs_f64();
            session.save_if_due(sim, done_steps, finished, &record)?;
        }
        let due = |stride: Option<u64>| stride.is_some_and(|k| done_steps.is_multiple_of(k));
        let take_sample = plan.sample_stride.is_some() && (finished || due(plan.sample_stride));
        let take_order = plan.order_stride.is_some() && (finished || due(plan.order_stride));
        let take_xyz = due(plan.xyz_stride) && xyz_error.is_none();
        if plan.scalar_fast_path && take_sample && !finished {
            record.history.push(compute_thermo_from_stats(
                sim.stats()?,
                sim.step_count(),
                sim.sim_time(),
                sim.particle_count(),
                sim.config(),
            ));
            #[cfg(test)]
            {
                stats_only_readbacks += 1;
            }
        } else if finished || take_sample || take_order || take_xyz {
            let (snap, stats) = sim.snapshot_with_stats()?;
            #[cfg(test)]
            {
                full_readbacks += 1;
            }
            // The start may hold overlaps on purpose; only what the run made of it counts.
            if done_steps > 0 {
                record.history.record_health(&snap, cfg);
            }
            if take_sample {
                record.add_sample(&snap, cfg, stats.sum_virial, opts);
            }
            if take_order {
                record.add_order(&snap, opts);
            }
            if take_xyz {
                if let Err(err) = record.add_frame(&snap, cfg, opts) {
                    xyz_error = Some(frame_failure(err, &snap, session.as_ref())?);
                }
            }
            if finished {
                break (snap, stats.sum_virial);
            }
        }
        if done_steps == 0 {
            t0 = Instant::now();
        }
        let target_step = next_scheduled_step(
            done_steps,
            opts.steps,
            plan.sample_stride,
            plan.order_stride,
            plan.xyz_stride,
            checkpoint_stride,
        );
        let limit = session
            .as_ref()
            .map_or(u64::from(u32::MAX), |_| SLICE_STEPS);
        let chunk = (target_step - done_steps).min(limit) as u32;
        sim.step(chunk);
        done_steps += u64::from(chunk);
        if let Some(session) = &mut session {
            if last_sync.elapsed() >= SYNC_INTERVAL {
                sim.wait()?;
                last_sync = Instant::now();
                session.progress.report(done_steps);
            }
        }
    };

    Ok(HeadlessDriverOutput {
        final_snap,
        final_virial,
        history: record.history,
        msd: record.msd,
        order_history: record.order_history,
        wall_secs: earlier_secs + t0.elapsed().as_secs_f64(),
        last_xyz_step: record.last_xyz_step,
        xyz_error,
        #[cfg(test)]
        order_cutoff_refreshes: record.order_cache.cutoff_refreshes(),
        #[cfg(test)]
        full_readbacks,
        #[cfg(test)]
        stats_only_readbacks,
    })
}

/// Decides whether a run goes on without its trajectory after a frame could not be written.
/// It does if everything would be lost otherwise, but not if it can be resumed later, nor in a
/// sweep.
fn frame_failure(
    err: anyhow::Error,
    snap: &ParticleSnapshot,
    session: Option<&Session>,
) -> Result<anyhow::Error> {
    let err = err.context(format!("cannot write the frame of step {}", snap.step));
    if session.is_none_or(|session| session.checkpoints.is_some()) {
        return Err(err);
    }
    eprintln!("Warning: {err:#}. The run goes on without a trajectory.");
    Ok(err)
}
