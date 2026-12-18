//! Dedicated background analytics worker thread with single-slot latest-wins coalescing
//! and a debouncer for interactive analytics slider drags.

use std::any::Any;
use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use hive_analytics::{
    compute_order_metrics_with_options, compute_rdf, compute_thermo, compute_velocity_histogram,
    dbscan_clusters, density_profile, number_density, pair_rdf_shells, pair_structure_factors,
    rdf_shells, structure_factor, ClusterOptions, ClusterResult, DensityProfile, MsdPoint,
    MsdTracker, OrderMetrics, OrderOptions, RdfResult, RdfShells, StructureFactor, ThermoPoint,
    VelocityHistogram,
};
use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu, ParticleSnapshot, SimulationConfig};
use hive_gpu::build_particle_snapshot;

use crate::ui::analytics_tab::DistributionTarget;

/// Particle count threshold above which heavy automatic analytics (RDF, order metrics)
/// are skipped during periodic polls unless explicitly requested.
pub const HEAVY_ANALYTICS_PARTICLE_GUARD: usize = 12_000;

/// Debounce window for continuous slider drags on analytics controls.
pub const SLIDER_DEBOUNCE_WINDOW: Duration = Duration::from_millis(80);

/// Parameters controlling what the worker computes for a snapshot or targeted job.
#[derive(Debug, Clone)]
pub struct AnalyticsJobOptions {
    pub analytics_visible: bool,
    pub velocity_bins: usize,
    pub rdf_r_max: f32,
    pub rdf_bins: usize,
    pub density_axis: usize,
    pub density_bins: usize,
    pub need_order: bool,
    pub dbscan_auto: bool,
    pub dbscan_species: Option<usize>,
    pub dbscan_radius: f32,
    pub dbscan_min_points: usize,
    /// RDF first-shell minimum used as the order-parameter neighbour cutoff (#39).
    pub order_cutoff: Option<f32>,
    /// Explicit user-configured order cutoff radius overriding automatic/RDF estimation.
    pub order_cutoff_override: Option<f32>,
    /// Optional single-species filter for order-parameter computation.
    pub order_species: Option<usize>,
    /// Minimum neighbor count required for a particle to qualify for order metrics.
    pub order_min_neighbors: usize,
}

/// Bitmask of targeted computations requested on an already-cached `ParticleSnapshot`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TargetedFlags {
    pub velocity: bool,
    pub rdf: bool,
    pub density: bool,
    pub order: bool,
    pub clusters: bool,
    pub materials: Option<hive_analytics::MaterialsOptions>,
}

impl TargetedFlags {
    pub fn from_distribution(
        target: DistributionTarget,
        materials: Option<hive_analytics::MaterialsOptions>,
    ) -> Self {
        match target {
            DistributionTarget::Velocity => Self {
                velocity: true,
                ..Default::default()
            },
            DistributionTarget::Rdf => Self {
                rdf: true,
                ..Default::default()
            },
            DistributionTarget::Density => Self {
                density: true,
                ..Default::default()
            },
            DistributionTarget::Materials => Self {
                materials,
                ..Default::default()
            },
            DistributionTarget::All => Self {
                velocity: true,
                rdf: true,
                density: true,
                materials,
                ..Default::default()
            },
        }
    }

    pub fn is_empty(self) -> bool {
        !(self.velocity
            || self.rdf
            || self.density
            || self.order
            || self.clusters
            || self.materials.is_some())
    }

    pub fn merge(self, other: Self) -> Self {
        Self {
            velocity: self.velocity || other.velocity,
            rdf: self.rdf || other.rdf,
            density: self.density || other.density,
            order: self.order || other.order,
            clusters: self.clusters || other.clusters,
            materials: other.materials.or(self.materials),
        }
    }
}

/// Work unit submitted to the background analytics worker.
pub enum AnalyticsJob {
    /// Raw unsorted GPU readback buffers from a periodic poll.
    FullSnapshot {
        sim_epoch: u64,
        step: u64,
        sim_time: f64,
        stats: GpuStatsOut,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        config: SimulationConfig,
        options: AnalyticsJobOptions,
        /// Extra targeted work coalesced onto this snapshot (e.g., slider change).
        extra_targets: TargetedFlags,
    },
    /// Targeted recomputation on the latest cached `ParticleSnapshot` (e.g. slider drag,
    /// Compute Order button, Compute Clusters button, or color mode switch).
    Targeted {
        sim_epoch: u64,
        snapshot: Arc<ParticleSnapshot>,
        config: SimulationConfig,
        options: AnalyticsJobOptions,
        targets: TargetedFlags,
    },
}

impl AnalyticsJob {
    fn sim_epoch(&self) -> u64 {
        match self {
            Self::FullSnapshot { sim_epoch, .. } | Self::Targeted { sim_epoch, .. } => *sim_epoch,
        }
    }

    fn step(&self) -> u64 {
        match self {
            Self::FullSnapshot { step, .. } => *step,
            Self::Targeted { snapshot, .. } => snapshot.step,
        }
    }

    fn materials_requested(&self) -> bool {
        match self {
            Self::FullSnapshot { extra_targets, .. } => extra_targets.materials.is_some(),
            Self::Targeted { targets, .. } => targets.materials.is_some(),
        }
    }
}

/// Precomputed order metrics ready for GPU upload and UI display.
#[derive(Debug, Clone)]
pub struct OrderUploadResult {
    pub order: OrderMetrics,
    pub orig_ids: Vec<u32>,
    pub primary_by_orig_id: Vec<f32>,
    pub sim_time: f64,
    pub is_3d: bool,
}

/// Precomputed RDF + derived coordination shells and structure factor `S(q)`.
#[derive(Debug, Clone)]
pub struct RdfBundle {
    pub rdf: RdfResult,
    pub shells: Option<RdfShells>,
    pub pair_shells: BTreeMap<String, RdfShells>,
    pub structure: Option<StructureFactor>,
    pub pair_structure: BTreeMap<String, StructureFactor>,
}

/// A single snapshot and cutoff underpin both readouts. A failed all-species
/// analysis must not hide a valid, cheaper two-species measurement.
#[derive(Debug, Clone)]
pub struct MixingReadout {
    pub names: Arc<[String]>,
    pub frame: hive_analytics::mixing::MixingFrame,
}

pub type MixingResult = Result<Arc<MixingReadout>, String>;

#[derive(Debug, Clone)]
pub struct MaterialsReadout {
    pub morphology: hive_analytics::MaterialMorphology,
    pub mixing: Option<MixingResult>,
}

pub fn analyze_materials(
    snap: &ParticleSnapshot,
    options: hive_analytics::MaterialsOptions,
) -> Result<MaterialsReadout, String> {
    let morphology =
        hive_analytics::materials_morphology(snap, options).map_err(|e| e.to_string())?;
    let mixing = (snap.species_names.len() > 1).then(|| {
        hive_analytics::mixing::mixing_snapshot(snap, options.cutoff)
            .map(|frame| {
                Arc::new(MixingReadout {
                    names: Arc::clone(&snap.species_names),
                    frame,
                })
            })
            .map_err(|e| e.to_string())
    });
    Ok(MaterialsReadout { morphology, mixing })
}

/// Result emitted by the background analytics worker back to the GUI thread.
#[derive(Debug, Clone)]
pub struct AnalyticsWorkerResult {
    pub sim_epoch: u64,
    pub msd_gen: Option<u64>,
    pub snapshot: Option<Arc<ParticleSnapshot>>,
    pub thermo: Option<(ThermoPoint, u64, usize)>,
    pub msd_point: Option<MsdPoint>,
    pub velocity_hist: Option<VelocityHistogram>,
    pub rdf: Option<RdfBundle>,
    pub density: Option<Option<DensityProfile>>,
    pub order: Option<OrderUploadResult>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<Result<MaterialsReadout, String>>,
}

/// Typed fault emitted when a single analytics job panics inside `worker_loop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyticsJobFault {
    pub sim_epoch: u64,
    pub panic_summary: String,
    pub materials_requested: bool,
}

/// Non-blocking poll outcome returned by [`AnalyticsWorker::try_recv`].
#[derive(Debug, Clone)]
pub enum AnalyticsWorkerPoll {
    /// A job completed normally.
    Result(Box<AnalyticsWorkerResult>),
    /// A job panicked and was isolated; the worker thread remains alive for future jobs.
    JobPanicked(AnalyticsJobFault),
    /// No completed event is currently queued.
    Empty,
    /// The worker channel disconnected because the background thread exited.
    Disconnected,
}

enum WorkerMessage {
    Result(Box<AnalyticsWorkerResult>),
    JobPanicked(AnalyticsJobFault),
}

struct MailboxState {
    pending_job: Option<AnalyticsJob>,
    pending_msd_reset: Option<(u64, u64, Arc<ParticleSnapshot>)>,
    min_epoch: u64,
    min_msd_gen: u64,
    pending_events: usize,
    shutdown: bool,
}

/// Dedicated background analytics worker with single-slot latest-wins job coalescing.
pub struct AnalyticsWorker {
    shared: Arc<(Mutex<MailboxState>, Condvar)>,
    busy: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    result_rx: Receiver<WorkerMessage>,
    handle: Option<JoinHandle<()>>,
}

impl AnalyticsWorker {
    /// Spawns the background analytics worker thread, returning an error if OS thread
    /// creation fails.
    pub fn try_new() -> Result<Self> {
        Self::try_new_with_executor(execute_job)
    }

    fn try_new_with_executor<F>(exec: F) -> Result<Self>
    where
        F: FnMut(AnalyticsJob) -> AnalyticsWorkerResult + Send + 'static,
    {
        let shared = Arc::new((
            Mutex::new(MailboxState {
                pending_job: None,
                pending_msd_reset: None,
                min_epoch: 0,
                min_msd_gen: 0,
                pending_events: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let busy = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let (tx, rx) = mpsc::channel();

        let shared_bg = Arc::clone(&shared);
        let busy_bg = Arc::clone(&busy);
        let alive_bg = Arc::clone(&alive);
        let handle = thread::Builder::new()
            .name("hive-analytics-worker".to_string())
            .spawn(move || worker_loop(shared_bg, busy_bg, alive_bg, tx, exec))
            .context("Failed to spawn hive-analytics-worker thread")?;

        Ok(Self {
            shared,
            busy,
            alive,
            result_rx: rx,
            handle: Some(handle),
        })
    }

    #[cfg(test)]
    fn new() -> Self {
        Self::try_new().expect("failed to spawn hive-analytics-worker thread")
    }

    #[cfg(test)]
    pub(crate) fn with_executor_for_test<F>(exec: F) -> Self
    where
        F: FnMut(AnalyticsJob) -> AnalyticsWorkerResult + Send + 'static,
    {
        Self::try_new_with_executor(exec).expect("spawn test analytics worker")
    }

    #[cfg(test)]
    pub(crate) fn disconnected_for_test() -> Self {
        let shared = Arc::new((
            Mutex::new(MailboxState {
                pending_job: None,
                pending_msd_reset: None,
                min_epoch: 0,
                min_msd_gen: 0,
                pending_events: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let busy = Arc::new(AtomicBool::new(true));
        let alive = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::channel();
        drop(tx);
        Self {
            shared,
            busy,
            alive,
            result_rx: rx,
            handle: None,
        }
    }

    /// Returns true if the background worker thread has exited or disconnected.
    pub fn is_disconnected(&self) -> bool {
        !self.alive.load(Ordering::Acquire)
            || self.handle.as_ref().is_some_and(JoinHandle::is_finished)
    }

    /// Submits a job using single-slot latest-wins coalescing so at most one queued job
    /// and one in-flight job exist in memory at any time.
    pub fn submit(&self, job: AnalyticsJob) {
        if self.is_disconnected() {
            return;
        }
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.shutdown {
            return;
        }
        guard.pending_job = match guard.pending_job.take() {
            None => Some(job),
            Some(existing) => Some(coalesce_jobs(existing, job)),
        };
        cvar.notify_one();
    }

    /// Discards any queued jobs from older simulation epochs and schedules an MSD reference reset
    /// on the worker thread for `sim_epoch` and `msd_gen`.
    pub fn reset_for_epoch(
        &self,
        sim_epoch: u64,
        msd_gen: u64,
        initial_snapshot: Arc<ParticleSnapshot>,
    ) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.min_epoch = sim_epoch;
        guard.min_msd_gen = guard.min_msd_gen.max(msd_gen);
        if guard
            .pending_job
            .as_ref()
            .is_some_and(|j| j.sim_epoch() != sim_epoch)
        {
            guard.pending_job = None;
        }
        guard.pending_msd_reset = Some((sim_epoch, msd_gen, initial_snapshot));
        cvar.notify_one();
    }

    /// Resets the worker's MSD origin without changing the simulation epoch.
    pub fn reset_msd(&self, sim_epoch: u64, msd_gen: u64, snapshot: Arc<ParticleSnapshot>) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.min_msd_gen = guard.min_msd_gen.max(msd_gen);
        guard.pending_msd_reset = Some((sim_epoch, msd_gen, snapshot));
        cvar.notify_one();
    }

    /// Non-blocking poll for the next completed analytics result, job fault, or disconnect.
    pub fn try_recv(&self) -> AnalyticsWorkerPoll {
        let (lock, _) = &*self.shared;
        let mut mailbox = lock.lock().unwrap_or_else(|e| e.into_inner());
        match self.result_rx.try_recv() {
            Ok(event) => {
                mailbox.pending_events -= 1;
                match event {
                    WorkerMessage::Result(result) => AnalyticsWorkerPoll::Result(result),
                    WorkerMessage::JobPanicked(fault) => AnalyticsWorkerPoll::JobPanicked(fault),
                }
            }
            Err(TryRecvError::Empty) => AnalyticsWorkerPoll::Empty,
            Err(TryRecvError::Disconnected) => AnalyticsWorkerPoll::Disconnected,
        }
    }

    /// Covers queued work, an in-flight job, and results published since the UI last drained them.
    pub fn needs_poll(&self) -> bool {
        let (lock, _) = &*self.shared;
        let mailbox = lock.lock().unwrap_or_else(|e| e.into_inner());
        self.is_disconnected() || mailbox.pending_events != 0 || self.has_work(&mailbox)
    }

    fn has_work(&self, mailbox: &MailboxState) -> bool {
        !mailbox.shutdown
            && (self.busy.load(Ordering::Acquire)
                || mailbox.pending_job.is_some()
                || mailbox.pending_msd_reset.is_some())
    }

    #[cfg(test)]
    pub(crate) fn is_busy(&self) -> bool {
        let (lock, _) = &*self.shared;
        let mailbox = lock.lock().unwrap_or_else(|e| e.into_inner());
        !self.is_disconnected() && self.has_work(&mailbox)
    }
}

impl Drop for AnalyticsWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            guard.pending_job = None;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn coalesce_jobs(existing: AnalyticsJob, incoming: AnalyticsJob) -> AnalyticsJob {
    // Newer epoch always replaces older epoch completely.
    if existing.sim_epoch() != incoming.sim_epoch() {
        return if incoming.sim_epoch() >= existing.sim_epoch() {
            incoming
        } else {
            existing
        };
    }

    match incoming {
        AnalyticsJob::FullSnapshot { .. } => coalesce_incoming_full_snapshot(existing, incoming),
        AnalyticsJob::Targeted { .. } => coalesce_incoming_targeted(existing, incoming),
    }
}

fn coalesce_incoming_full_snapshot(existing: AnalyticsJob, incoming: AnalyticsJob) -> AnalyticsJob {
    let AnalyticsJob::FullSnapshot {
        sim_epoch,
        step,
        sim_time,
        stats,
        particles,
        aux,
        config,
        options,
        extra_targets,
    } = incoming
    else {
        return incoming;
    };
    // An older FullSnapshot must never supersede a newer FullSnapshot or Targeted job.
    if step < existing.step() {
        return match existing {
            AnalyticsJob::FullSnapshot {
                sim_epoch,
                step,
                sim_time,
                stats,
                particles,
                aux,
                config,
                options,
                extra_targets: old_targets,
            } => AnalyticsJob::FullSnapshot {
                sim_epoch,
                step,
                sim_time,
                stats,
                particles,
                aux,
                config,
                options,
                extra_targets: old_targets.merge(extra_targets),
            },
            AnalyticsJob::Targeted {
                sim_epoch,
                snapshot,
                config,
                options,
                targets,
            } => AnalyticsJob::Targeted {
                sim_epoch,
                snapshot,
                config,
                options,
                targets: targets.merge(extra_targets),
            },
        };
    }
    let old_targets = match existing {
        AnalyticsJob::FullSnapshot { extra_targets, .. } => extra_targets,
        AnalyticsJob::Targeted { targets, .. } => targets,
    };
    AnalyticsJob::FullSnapshot {
        sim_epoch,
        step,
        sim_time,
        stats,
        particles,
        aux,
        config,
        options,
        extra_targets: old_targets.merge(extra_targets),
    }
}

fn coalesce_incoming_targeted(existing: AnalyticsJob, incoming: AnalyticsJob) -> AnalyticsJob {
    let AnalyticsJob::Targeted {
        sim_epoch,
        snapshot,
        config,
        options,
        targets,
    } = incoming
    else {
        return incoming;
    };
    match existing {
        // Newer Targeted job (e.g. step_once at S+1) supersedes an older queued FullSnapshot (S).
        AnalyticsJob::FullSnapshot {
            step,
            extra_targets,
            ..
        } if snapshot.step > step => AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config,
            options,
            targets: extra_targets.merge(targets),
        },
        // Targeted job at the same or older step than a queued FullSnapshot: keep the FullSnapshot
        // and fold the targeted request + updated slider options into it.
        AnalyticsJob::FullSnapshot {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            extra_targets,
            ..
        } => AnalyticsJob::FullSnapshot {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            config,
            options,
            extra_targets: extra_targets.merge(targets),
        },
        // Two targeted jobs for the same epoch: merge their target flags and keep the newer snapshot.
        AnalyticsJob::Targeted {
            snapshot: old_snap,
            config: old_cfg,
            options: old_opts,
            targets: old_targets,
            ..
        } if snapshot.step < old_snap.step => AnalyticsJob::Targeted {
            sim_epoch,
            snapshot: old_snap,
            config: old_cfg,
            options: old_opts,
            targets: old_targets.merge(targets),
        },
        AnalyticsJob::Targeted {
            targets: old_targets,
            ..
        } => AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config,
            options,
            targets: old_targets.merge(targets),
        },
    }
}

struct BusyGuard<'a> {
    busy: &'a AtomicBool,
}

impl<'a> BusyGuard<'a> {
    fn acquire(busy: &'a AtomicBool) -> Self {
        busy.store(true, Ordering::Release);
        Self { busy }
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.busy.store(false, Ordering::Release);
    }
}

struct ThreadAliveGuard {
    alive: Arc<AtomicBool>,
}

impl Drop for ThreadAliveGuard {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::Release);
    }
}

fn panic_payload_summary(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unexpected panic".to_string()
    }
}

fn sample_worker_msd(
    result: &mut AnalyticsWorkerResult,
    job_epoch: u64,
    min_msd_gen: u64,
    msd_tracker: &mut MsdTracker,
    msd_epoch: &mut Option<u64>,
    msd_gen: &mut u64,
) {
    let Some(snapshot) = &result.snapshot else {
        return;
    };
    if *msd_epoch != Some(job_epoch) {
        msd_tracker.reset(snapshot);
        *msd_epoch = Some(job_epoch);
        *msd_gen = min_msd_gen;
    }
    if snapshot.sim_time >= msd_tracker.origin_time() {
        result.msd_point = Some(msd_tracker.sample(snapshot));
        result.msd_gen = Some(*msd_gen);
    }
}

fn worker_loop<F>(
    shared: Arc<(Mutex<MailboxState>, Condvar)>,
    busy: Arc<AtomicBool>,
    alive: Arc<AtomicBool>,
    tx: Sender<WorkerMessage>,
    mut exec: F,
) where
    F: FnMut(AnalyticsJob) -> AnalyticsWorkerResult,
{
    let _alive_guard = ThreadAliveGuard { alive };
    let mut msd_tracker = MsdTracker::new();
    let mut msd_epoch: Option<u64> = None;
    let mut msd_gen: u64 = 0;

    loop {
        let (job, busy_guard, msd_reset, min_epoch, min_msd_gen) = {
            let (lock, cvar) = &*shared;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !guard.shutdown
                && guard.pending_job.is_none()
                && guard.pending_msd_reset.is_none()
            {
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            if guard.shutdown {
                break;
            }
            let reset = guard.pending_msd_reset.take();
            let job = guard.pending_job.take();
            let min_epoch = guard.min_epoch;
            let min_msd_gen = guard.min_msd_gen;
            let busy_guard = BusyGuard::acquire(&busy);
            (job, busy_guard, reset, min_epoch, min_msd_gen)
        };

        if let Some((epoch, gen, snap)) = msd_reset {
            msd_tracker.reset(&snap);
            msd_epoch = Some(epoch);
            msd_gen = gen;
        }

        let Some(job) = job else {
            continue;
        };

        let job_epoch = job.sim_epoch();
        if job_epoch < min_epoch {
            // `busy_guard` drops here and clears `busy`.
            continue;
        }
        let materials_requested = job.materials_requested();

        let outcome = panic::catch_unwind(AssertUnwindSafe(|| exec(job))).map(|mut result| {
            // Only a completed snapshot job can advance MSD. If a computation panics,
            // keep the reference used by the already-published samples.
            sample_worker_msd(
                &mut result,
                job_epoch,
                min_msd_gen,
                &mut msd_tracker,
                &mut msd_epoch,
                &mut msd_gen,
            );
            result
        });

        // Check validity under the same lock used to observe activity and queued messages.
        let (lock, _) = &*shared;
        let mut mailbox = lock.lock().unwrap_or_else(|e| e.into_inner());
        if mailbox.shutdown || job_epoch < mailbox.min_epoch {
            continue;
        }
        let msg = match outcome {
            Ok(mut res) => {
                if res.msd_gen.is_some_and(|gen| gen < mailbox.min_msd_gen) {
                    res.msd_point = None;
                    res.msd_gen = None;
                }
                WorkerMessage::Result(Box::new(res))
            }
            Err(ref payload) => WorkerMessage::JobPanicked(AnalyticsJobFault {
                sim_epoch: job_epoch,
                panic_summary: panic_payload_summary(payload.as_ref()),
                materials_requested,
            }),
        };
        let sent = tx.send(msg).is_ok();
        if sent {
            mailbox.pending_events += 1;
        }
        drop(busy_guard);
        if !sent {
            break;
        }
    }
}

pub(crate) fn execute_job(job: AnalyticsJob) -> AnalyticsWorkerResult {
    match job {
        AnalyticsJob::FullSnapshot {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            config,
            options,
            extra_targets,
        } => execute_full_snapshot_job(
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            &config,
            &options,
            extra_targets,
        ),
        AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config,
            options,
            targets,
        } => execute_targeted_job(sim_epoch, &snapshot, &config, &options, targets),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_full_snapshot_job(
    sim_epoch: u64,
    step: u64,
    sim_time: f64,
    stats: GpuStatsOut,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    config: &SimulationConfig,
    options: &AnalyticsJobOptions,
    extra_targets: TargetedFlags,
) -> AnalyticsWorkerResult {
    let snap = Arc::new(build_particle_snapshot(
        particles, aux, config, step, sim_time,
    ));
    let point = compute_thermo(&snap, config, stats.sum_virial);
    let within_guard = snap.len() <= HEAVY_ANALYTICS_PARTICLE_GUARD;

    let effective_targets = TargetedFlags {
        velocity: options.analytics_visible || extra_targets.velocity,
        rdf: (options.analytics_visible && within_guard) || extra_targets.rdf,
        density: options.analytics_visible || extra_targets.density,
        order: (options.need_order && within_guard) || extra_targets.order,
        clusters: (options.dbscan_auto && options.analytics_visible && within_guard)
            || extra_targets.clusters,
        materials: extra_targets.materials,
    };

    let mut result = execute_targeted_job(sim_epoch, &snap, config, options, effective_targets);
    result.snapshot = Some(snap);
    result.thermo = Some((point, step, result.snapshot.as_ref().map_or(0, |s| s.len())));
    result
}

fn execute_targeted_job(
    sim_epoch: u64,
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    options: &AnalyticsJobOptions,
    targets: TargetedFlags,
) -> AnalyticsWorkerResult {
    let velocity_hist = targets
        .velocity
        .then(|| compute_velocity_histogram(snapshot, options.velocity_bins.max(8)));
    let rdf = targets
        .rdf
        .then(|| compute_rdf_bundle(snapshot, config, options.rdf_r_max, options.rdf_bins));
    let density = targets
        .density
        .then(|| density_profile(snapshot, options.density_axis, options.density_bins));
    let order = targets.order.then(|| {
        let cutoff = options.order_cutoff_override.or_else(|| {
            options.order_species.is_none().then(|| {
                rdf.as_ref()
                    .and_then(RdfBundle::order_cutoff)
                    .or(options.order_cutoff)
            })?
        });
        compute_order_bundle(snapshot, options, cutoff)
    });
    let clusters = targets
        .clusters
        .then(|| compute_clusters_bundle(snapshot, options));

    AnalyticsWorkerResult {
        sim_epoch,
        msd_gen: None,
        materials: targets
            .materials
            .map(|mat_opts| analyze_materials(snapshot, mat_opts)),
        snapshot: None,
        thermo: None,
        msd_point: None,
        velocity_hist,
        rdf,
        density,
        order,
        clusters,
    }
}

impl RdfBundle {
    /// First-shell minimum radius, if this RDF has a clean first shell.
    fn order_cutoff(&self) -> Option<f32> {
        self.shells
            .and_then(|sh| sh.first_min_r)
            .map(|r| r as f32)
            .filter(|r| r.is_finite() && *r > 0.0)
    }
}

fn compute_rdf_bundle(
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    r_max: f32,
    bins: usize,
) -> RdfBundle {
    let rdf = compute_rdf(snap, cfg, r_max, bins);
    let rho = number_density(snap);
    let shells = rdf_shells(&rdf.r_bins, &rdf.total_gr, rho, snap.is_3d);
    let pair_shells = pair_rdf_shells(&rdf, snap, Some(cfg));
    let structure = structure_factor(&rdf.r_bins, &rdf.total_gr, rho, snap.is_3d, 140);
    let pair_structure = pair_structure_factors(&rdf, snap, Some(cfg), 140);
    RdfBundle {
        rdf,
        shells,
        pair_shells,
        structure,
        pair_structure,
    }
}

fn compute_order_bundle(
    snap: &ParticleSnapshot,
    options: &AnalyticsJobOptions,
    cutoff: Option<f32>,
) -> OrderUploadResult {
    let order = compute_order_metrics_with_options(
        snap,
        &OrderOptions {
            cutoff,
            species_filter: options.order_species.map(|idx| vec![idx as u32]),
            min_neighbors: options.order_min_neighbors.max(1),
        },
    );
    let primary_by_orig_id = order.primary_by_orig_id(snap);
    OrderUploadResult {
        order,
        orig_ids: snap.orig_ids.clone(),
        primary_by_orig_id,
        sim_time: snap.sim_time,
        is_3d: snap.is_3d,
    }
}

fn compute_clusters_bundle(
    snap: &ParticleSnapshot,
    options: &AnalyticsJobOptions,
) -> ClusterResult {
    let filter = options.dbscan_species.map(|idx| vec![idx as u32]);
    dbscan_clusters(
        snap,
        &ClusterOptions {
            species_filter: filter,
            radius: options.dbscan_radius,
            min_points: options.dbscan_min_points,
        },
    )
}

/// Coalesces rapid analytics slider drags and flushes them after `SLIDER_DEBOUNCE_WINDOW`
/// or immediately on drag release.
#[derive(Debug, Default)]
pub struct DistributionDebouncer {
    pending: TargetedFlags,
    last_edit: Option<Instant>,
    window: Duration,
}

impl DistributionDebouncer {
    pub fn new(window: Duration) -> Self {
        Self {
            pending: TargetedFlags::default(),
            last_edit: None,
            window,
        }
    }

    /// Records a debounced slider edit at `now`.
    pub fn schedule(
        &mut self,
        target: DistributionTarget,
        materials: Option<hive_analytics::MaterialsOptions>,
        now: Instant,
    ) {
        self.pending = self
            .pending
            .merge(TargetedFlags::from_distribution(target, materials));
        self.last_edit = Some(now);
    }

    /// Immediately merges `target` with any pending debounced targets and clears the debouncer.
    pub fn flush_now(
        &mut self,
        target: DistributionTarget,
        materials: Option<hive_analytics::MaterialsOptions>,
    ) -> TargetedFlags {
        let out = self
            .pending
            .merge(TargetedFlags::from_distribution(target, materials));
        self.clear();
        out
    }

    /// Returns pending targets if `window` has elapsed since the last edit, clearing them.
    pub fn poll_ready(&mut self, now: Instant) -> Option<TargetedFlags> {
        let last = self.last_edit?;
        if self.pending.is_empty() {
            self.last_edit = None;
            return None;
        }
        if now.saturating_duration_since(last) >= self.window {
            let out = self.pending;
            self.clear();
            Some(out)
        } else {
            None
        }
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty() && self.last_edit.is_some()
    }

    pub fn clear(&mut self) {
        self.pending = TargetedFlags::default();
        self.last_edit = None;
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod watermark_tests;
