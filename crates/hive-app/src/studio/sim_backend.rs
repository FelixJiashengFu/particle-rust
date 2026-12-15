use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use hive_core::{OverrideUpdateError, ParticleSnapshot, RuntimeOverrides, SimulationConfig};
use hive_gpu::{BrushState, GpuSimulation, GpuStatsOut, InspectedParticle, RawSnapshotReadback};

use crate::app_state::StudioState;
use crate::ui::i18n::Msg;

/// Error returned when acquiring the simulation mutex fails due to poisoning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimLockError {
    pub context: &'static str,
}

impl fmt::Display for SimLockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GPU simulation mutex poisoned during {}", self.context)
    }
}

impl std::error::Error for SimLockError {}

/// Lock-safe wrapper around `Arc<Mutex<T>>` that logs and notifies once per poison incident.
pub struct SimMutex<T> {
    inner: Arc<Mutex<T>>,
    poison_logged: Arc<AtomicBool>,
    poison_notified: Arc<AtomicBool>,
}

impl<T> Clone for SimMutex<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            poison_logged: Arc::clone(&self.poison_logged),
            poison_notified: Arc::clone(&self.poison_notified),
        }
    }
}

impl<T> SimMutex<T> {
    pub fn new(inner: T) -> Self {
        Self {
            inner: Arc::new(Mutex::new(inner)),
            poison_logged: Arc::new(AtomicBool::new(false)),
            poison_notified: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Acquires the mutex and runs `f`, returning a typed [`SimLockError`] on poison.
    pub fn with_sim<R>(
        &self,
        context: &'static str,
        f: impl FnOnce(&mut T) -> R,
    ) -> Result<R, SimLockError> {
        match self.inner.lock() {
            Ok(mut guard) => Ok(f(&mut guard)),
            Err(_) => {
                if !self.poison_logged.swap(true, Ordering::AcqRel) {
                    log::error!(
                        "GPU simulation mutex poisoned during {context}; reset or restart the studio"
                    );
                }
                Err(SimLockError { context })
            }
        }
    }

    /// Displays an error toast once per poison incident so the UI is not flooded every frame.
    pub fn report_lock_error(&self, state: &mut StudioState, err: &SimLockError) {
        mark_gpu_fault(state);
        if !self.poison_notified.swap(true, Ordering::AcqRel) {
            let prefix = state
                .chrome
                .lang
                .tr(Msg::SimulationEngineLockPoisonedPleaseResetOr);
            state.set_status(format!("{prefix} ({err})"), true);
        }
    }

    /// Clears a poisoned lock so "Reset simulation" can reinitialise the engine. Returns
    /// whether the lock was poisoned.
    pub fn recover_from_poison(&self) -> bool {
        if !self.inner.is_poisoned() {
            return false;
        }
        self.inner.clear_poison();
        self.poison_logged.store(false, Ordering::Release);
        self.poison_notified.store(false, Ordering::Release);
        log::warn!("Cleared poisoned GPU simulation lock; reinitialising the simulation");
        true
    }

    #[cfg(test)]
    pub fn is_poison_logged(&self) -> bool {
        self.poison_logged.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub fn is_poison_notified(&self) -> bool {
        self.poison_notified.load(Ordering::Acquire)
    }
}

/// Shared lock-safe handle to the live [`GpuSimulation`].
pub type GpuSimHandle = SimMutex<GpuSimulation>;

/// A reload either yields the fresh snapshot and stats, or the reason the new config was
/// rejected (allocation or limit guard); the previous simulation is then left running.
pub type ReloadResult = anyhow::Result<(ParticleSnapshot, GpuStatsOut)>;

/// A synchronous GPU readback: fails (logged) when the buffer cannot be mapped, e.g. after the
/// device was lost. Callers keep their last cached data and report the error.
pub type GpuReadback<T> = anyhow::Result<T>;

/// Unwraps a backend readback, reporting a lock or GPU failure; `None` keeps cached data.
pub fn readback_or_report<T>(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    res: Result<GpuReadback<T>, SimLockError>,
) -> Option<T> {
    match res {
        Ok(Ok(value)) => Some(value),
        Ok(Err(err)) => {
            let prefix = state.chrome.lang.tr(Msg::GpuReadbackFailed);
            state.set_status(format!("{prefix}: {err:#}"), true);
            None
        }
        Err(err) => {
            sim.report_lock_error(state, &err);
            None
        }
    }
}

/// Completed non-blocking GPU readbacks polled once per frame.
pub struct AsyncReadbacks {
    pub snapshot: Option<RawSnapshotReadback>,
    pub particle: Option<InspectedParticle>,
    pub buffer_generation: u64,
    pub sim_epoch: u64,
}

/// Abstraction over the simulation engine used by studio controllers and unit tests.
pub trait SimulationBackend {
    fn step_count(&self) -> Result<u64, SimLockError>;
    fn telemetry_counters(&self) -> Result<(u64, f64, usize), SimLockError>;
    fn step(&self, passes: u32) -> Result<(), SimLockError>;
    /// Steps once and reads back stats and a snapshot; with `with_local_count` the smooth
    /// neighbour counts are computed first so the inspector shows them while paused.
    fn step_once_with_snapshot(
        &self,
        with_local_count: bool,
    ) -> Result<GpuReadback<(GpuStatsOut, ParticleSnapshot)>, SimLockError>;
    /// Computes per-particle neighbour counts on demand if they are stale.
    fn ensure_local_count(&self) -> Result<(), SimLockError>;
    fn update_overrides(
        &self,
        overrides: &RuntimeOverrides,
    ) -> Result<Result<(), OverrideUpdateError>, SimLockError>;
    fn set_brush(&self, brush: BrushState) -> Result<(), SimLockError>;
    fn reload_config(
        &self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        seed: u64,
    ) -> Result<ReloadResult, SimLockError>;
    /// Atomically reloads `config` (with `overrides`) and uploads `snapshot` as the initial frame,
    /// returning the resulting GPU stats. On failure, the active simulation is left untouched.
    fn reload_config_with_snapshot(
        &self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        snapshot: &ParticleSnapshot,
    ) -> Result<anyhow::Result<GpuStatsOut>, SimLockError>;
    fn spawn_particle(
        &self,
        species_idx: usize,
        pos: [f32; 3],
        vel: [f32; 3],
    ) -> Result<u32, SimLockError>;
    /// Writes a recorded frame back onto the GPU (history scrub, trajectory replay, resuming
    /// the live run from a past frame). Bumps the buffer generation, so in-flight readbacks
    /// and worker results from before the upload are discarded.
    fn upload_snapshot(
        &self,
        snapshot: &ParticleSnapshot,
    ) -> Result<anyhow::Result<()>, SimLockError>;
    fn upload_clusters(&self, cluster_by_orig_id: &[i32]) -> Result<(), SimLockError>;
    fn upload_order_params(&self, order_by_orig_id: &[f32]) -> Result<(), SimLockError>;
    fn readback_snapshot(&self) -> Result<GpuReadback<ParticleSnapshot>, SimLockError>;
    /// Snapshot plus, only when `include_stats` is set, the GPU stats readback.
    fn readback_snapshot_with_stats(
        &self,
        include_stats: bool,
    ) -> Result<GpuReadback<(ParticleSnapshot, Option<GpuStatsOut>)>, SimLockError>;
    /// Bumps only on full simulation resets/reloads or snapshot uploads; stale analytics
    /// worker jobs and MSD histories from older epochs are discarded, while buffer growth
    /// during interactive particle spawning keeps the same epoch.
    fn sim_epoch(&self) -> Result<u64, SimLockError>;
    /// Queues a non-blocking full snapshot readback. Returns `true` if one was queued.
    fn request_snapshot_readback(&self) -> Result<bool, SimLockError>;
    /// Queues a non-blocking single-particle readback for the inspector.
    fn request_particle_readback(&self, orig_id: u32) -> Result<bool, SimLockError>;
    /// Polls both staging rings and returns any completed readbacks with the current generation.
    fn poll_async_readbacks(&self) -> Result<AsyncReadbacks, SimLockError>;
    /// True while either staging ring still has a readback in flight.
    fn has_inflight_readbacks(&self) -> Result<bool, SimLockError>;
    fn report_lock_error(&self, state: &mut StudioState, err: &SimLockError);
    /// Clears a poisoned lock before a reset; true if it was poisoned.
    fn recover_from_poison(&self) -> bool;
}

/// A poisoned lock pauses stepping and raises the persistent fault indicator.
pub fn mark_gpu_fault(state: &mut StudioState) {
    state.sim.pause();
    state.runtime.mark_gpu_fault();
}

impl SimulationBackend for GpuSimHandle {
    fn step_count(&self) -> Result<u64, SimLockError> {
        self.with_sim("step_count", |sim| sim.step_count())
    }

    fn telemetry_counters(&self) -> Result<(u64, f64, usize), SimLockError> {
        self.with_sim("telemetry_counters", |sim| {
            (
                sim.step_count(),
                sim.sim_time(),
                sim.particle_count() as usize,
            )
        })
    }

    fn step(&self, passes: u32) -> Result<(), SimLockError> {
        self.with_sim("step", |sim| sim.step(passes))
    }

    fn step_once_with_snapshot(
        &self,
        with_local_count: bool,
    ) -> Result<GpuReadback<(GpuStatsOut, ParticleSnapshot)>, SimLockError> {
        self.with_sim("step_once", |sim| {
            sim.step(1);
            let stats = sim.readback_stats()?;
            if with_local_count {
                sim.ensure_local_count();
            }
            Ok((stats, sim.readback_snapshot()?))
        })
    }

    fn ensure_local_count(&self) -> Result<(), SimLockError> {
        self.with_sim("ensure_local_count", |sim| sim.ensure_local_count())
    }

    fn update_overrides(
        &self,
        overrides: &RuntimeOverrides,
    ) -> Result<Result<(), OverrideUpdateError>, SimLockError> {
        self.with_sim("update_overrides", |sim| sim.update_overrides(overrides))
    }

    fn set_brush(&self, brush: BrushState) -> Result<(), SimLockError> {
        self.with_sim("set_brush", |sim| sim.set_brush(brush))
    }

    fn reload_config(
        &self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        seed: u64,
    ) -> Result<ReloadResult, SimLockError> {
        self.with_sim("reload_config", |sim| {
            sim.reload_config_with_overrides(config, overrides, seed)?;
            Ok((sim.readback_snapshot()?, sim.readback_stats()?))
        })
    }

    fn reload_config_with_snapshot(
        &self,
        config: &SimulationConfig,
        overrides: &RuntimeOverrides,
        snapshot: &ParticleSnapshot,
    ) -> Result<anyhow::Result<GpuStatsOut>, SimLockError> {
        self.with_sim("reload_config_with_snapshot", |sim| {
            sim.reload_config_with_snapshot(config, overrides, snapshot)?;
            sim.readback_stats()
        })
    }

    fn spawn_particle(
        &self,
        species_idx: usize,
        pos: [f32; 3],
        vel: [f32; 3],
    ) -> Result<u32, SimLockError> {
        self.with_sim("spawn_particle", |sim| {
            sim.spawn_particle(species_idx, pos, vel)
        })
    }

    fn upload_snapshot(
        &self,
        snapshot: &ParticleSnapshot,
    ) -> Result<anyhow::Result<()>, SimLockError> {
        self.with_sim("upload_snapshot", |sim| sim.upload_snapshot(snapshot))
    }

    fn upload_clusters(&self, cluster_by_orig_id: &[i32]) -> Result<(), SimLockError> {
        self.with_sim("upload_clusters", |sim| {
            sim.upload_clusters(cluster_by_orig_id)
        })
    }

    fn upload_order_params(&self, order_by_orig_id: &[f32]) -> Result<(), SimLockError> {
        self.with_sim("upload_order_params", |sim| {
            sim.upload_order_params(order_by_orig_id)
        })
    }

    fn readback_snapshot(&self) -> Result<GpuReadback<ParticleSnapshot>, SimLockError> {
        self.with_sim("readback_snapshot", |sim| sim.readback_snapshot())
    }

    fn readback_snapshot_with_stats(
        &self,
        include_stats: bool,
    ) -> Result<GpuReadback<(ParticleSnapshot, Option<GpuStatsOut>)>, SimLockError> {
        self.with_sim("readback_snapshot_with_stats", |sim| {
            let snap = sim.readback_snapshot()?;
            let stats = include_stats.then(|| sim.readback_stats()).transpose()?;
            Ok((snap, stats))
        })
    }

    fn sim_epoch(&self) -> Result<u64, SimLockError> {
        self.with_sim("sim_epoch", |sim| sim.sim_epoch())
    }

    fn request_snapshot_readback(&self) -> Result<bool, SimLockError> {
        self.with_sim("request_snapshot_readback", |sim| {
            sim.request_snapshot_readback()
        })
    }

    fn request_particle_readback(&self, orig_id: u32) -> Result<bool, SimLockError> {
        self.with_sim("request_particle_readback", |sim| {
            sim.request_particle_readback(orig_id)
        })
    }

    fn poll_async_readbacks(&self) -> Result<AsyncReadbacks, SimLockError> {
        self.with_sim("poll_async_readbacks", |sim| AsyncReadbacks {
            snapshot: sim.poll_snapshot_readback(),
            particle: sim.poll_particle_readback(),
            buffer_generation: sim.buffer_generation(),
            sim_epoch: sim.sim_epoch(),
        })
    }

    fn has_inflight_readbacks(&self) -> Result<bool, SimLockError> {
        self.with_sim("has_inflight_readbacks", |sim| {
            sim.has_inflight_snapshot_readback() || sim.has_inflight_particle_readback()
        })
    }

    fn report_lock_error(&self, state: &mut StudioState, err: &SimLockError) {
        SimMutex::report_lock_error(self, state, err);
    }

    fn recover_from_poison(&self) -> bool {
        SimMutex::recover_from_poison(self)
    }
}

#[cfg(test)]
pub mod mock {
    use super::*;

    #[derive(Debug, Default)]
    pub struct MockCallLog {
        pub steps: Vec<u32>,
        pub overrides: Vec<RuntimeOverrides>,
        pub reloads: usize,
        pub snapshot_reloads: usize,
        pub order_uploads: usize,
        pub cluster_uploads: usize,
        pub snapshot_uploads: usize,
        pub spawns: usize,
        pub spawn_positions: Vec<[f32; 3]>,
        pub poison_reports: usize,
    }

    pub struct MockSimBackend {
        inner: Mutex<MockSimInner>,
    }

    struct MockSimInner {
        step: u64,
        sim_time: f64,
        snapshot: ParticleSnapshot,
        stats: GpuStatsOut,
        poisoned: bool,
        readback_fails: bool,
        reload_fails: bool,
        trajectory_reload_fails: bool,
        override_error: Option<OverrideUpdateError>,
        buffer_generation: u64,
        sim_epoch: u64,
        pending_async_snapshot: Option<RawSnapshotReadback>,
        snapshot_requests: usize,
        particle_requests: Vec<u32>,
        log: MockCallLog,
    }

    impl MockSimBackend {
        pub fn new(snapshot: ParticleSnapshot) -> Self {
            Self {
                inner: Mutex::new(MockSimInner {
                    step: snapshot.step,
                    sim_time: snapshot.sim_time,
                    snapshot,
                    stats: GpuStatsOut::default(),
                    poisoned: false,
                    readback_fails: false,
                    reload_fails: false,
                    trajectory_reload_fails: false,
                    override_error: None,
                    buffer_generation: 0,
                    sim_epoch: 0,
                    pending_async_snapshot: None,
                    snapshot_requests: 0,
                    particle_requests: Vec::new(),
                    log: MockCallLog::default(),
                }),
            }
        }

        pub fn with_poisoned(self, poisoned: bool) -> Self {
            self.inner.lock().unwrap().poisoned = poisoned;
            self
        }

        /// Makes synchronous readbacks fail like a lost GPU device would.
        pub fn with_failing_readbacks(self, fails: bool) -> Self {
            self.inner.lock().unwrap().readback_fails = fails;
            self
        }

        /// Makes `reload_config` fail like a GPU limit rejection would.
        pub fn with_failing_reloads(self, fails: bool) -> Self {
            self.inner.lock().unwrap().reload_fails = fails;
            self
        }

        /// Makes `reload_config_with_snapshot` fail like a rejected trajectory upload would.
        pub fn with_failing_trajectory_reloads(self, fails: bool) -> Self {
            self.inner.lock().unwrap().trajectory_reload_fails = fails;
            self
        }

        /// Configures the next `update_overrides` call(s) to fail with a typed engine error.
        pub fn set_override_error(&self, err: Option<OverrideUpdateError>) {
            self.inner.lock().unwrap().override_error = err;
        }

        pub fn snapshot_for_config(
            cfg: &SimulationConfig,
            count: usize,
            step: u64,
        ) -> ParticleSnapshot {
            let is_3d = cfg.simulation.three_dimensions;
            let box_size = cfg.simulation.size.as_array(is_3d);
            let mut positions = Vec::with_capacity(count);
            let mut velocities = Vec::with_capacity(count);
            let mut forces = Vec::with_capacity(count);
            let mut types = Vec::with_capacity(count);
            let mut orig_ids = Vec::with_capacity(count);
            let mut potential_energies = Vec::with_capacity(count);
            let mut local_counts = Vec::with_capacity(count);

            let cols = (count as f32).sqrt().ceil().max(1.0) as usize;
            for i in 0..count {
                let x = (i % cols) as f32 * 2.5 + 2.0;
                let y = (i / cols) as f32 * 2.5 + 2.0;
                let z = if is_3d { (i % 3) as f32 * 2.5 } else { 0.0 };
                positions.push([x, y, z]);
                velocities.push([0.5, -0.25, 0.0]);
                forces.push([0.1, 0.0, 0.0]);
                types.push(0);
                orig_ids.push(i as u32);
                potential_energies.push(-1.0);
                local_counts.push(2.0);
            }

            let species_names = cfg.particles.iter().map(|s| s.name.clone()).collect();
            let species_masses = cfg.particles.iter().map(|s| s.def.mass).collect();
            let species_radii = cfg.particles.iter().map(|s| s.def.radius).collect();

            ParticleSnapshot {
                step,
                sim_time: step as f64 * cfg.simulation.dt as f64,
                box_size,
                is_3d,
                boundary: cfg.simulation.boundary,
                species_names,
                species_masses,
                species_radii,
                unwrapped_positions: positions.clone(),
                positions,
                velocities,
                forces,
                types,
                orig_ids,
                potential_energies,
                local_counts,
                cluster_ids: None,
            }
        }

        pub fn log_snapshot_uploads(&self) -> usize {
            self.inner.lock().unwrap().log.snapshot_uploads
        }

        pub fn spawn_positions(&self) -> Vec<[f32; 3]> {
            self.inner.lock().unwrap().log.spawn_positions.clone()
        }
        pub fn log_snapshot_reloads(&self) -> usize {
            self.inner.lock().unwrap().log.snapshot_reloads
        }

        pub fn readback_requests(&self) -> (usize, Vec<u32>) {
            let g = self.inner.lock().unwrap();
            (g.snapshot_requests, g.particle_requests.clone())
        }

        pub fn log_snapshot(&self) -> (Vec<u32>, usize, usize, usize, usize) {
            let g = self.inner.lock().unwrap();
            (
                g.log.steps.clone(),
                g.log.reloads,
                g.log.order_uploads,
                g.log.cluster_uploads,
                g.log.overrides.len(),
            )
        }

        /// Simulates a GPU buffer reallocation caused by `spawn_particle`: increments
        /// `buffer_generation` without incrementing `sim_epoch` and discards any queued
        /// async snapshot readback.
        pub fn simulate_spawn_reallocation(&self) -> u64 {
            let mut g = self.inner.lock().unwrap();
            g.buffer_generation = g.buffer_generation.wrapping_add(1);
            g.pending_async_snapshot = None;
            g.buffer_generation
        }

        pub fn current_buffer_generation(&self) -> u64 {
            self.inner.lock().unwrap().buffer_generation
        }

        pub fn enqueue_async_snapshot(&self, raw: RawSnapshotReadback) {
            self.inner.lock().unwrap().pending_async_snapshot = Some(raw);
        }
    }

    impl SimulationBackend for MockSimBackend {
        fn step_count(&self) -> Result<u64, SimLockError> {
            let g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "step_count",
                });
            }
            Ok(g.step)
        }

        fn telemetry_counters(&self) -> Result<(u64, f64, usize), SimLockError> {
            let g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "telemetry_counters",
                });
            }
            Ok((g.step, g.sim_time, g.snapshot.len()))
        }

        fn step(&self, passes: u32) -> Result<(), SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError { context: "step" });
            }
            g.step += passes as u64;
            g.sim_time += passes as f64 * 0.0025;
            g.snapshot.step = g.step;
            g.snapshot.sim_time = g.sim_time;
            g.log.steps.push(passes);
            Ok(())
        }

        fn ensure_local_count(&self) -> Result<(), SimLockError> {
            Ok(())
        }

        fn step_once_with_snapshot(
            &self,
            _with_local_count: bool,
        ) -> Result<GpuReadback<(GpuStatsOut, ParticleSnapshot)>, SimLockError> {
            self.step(1)?;
            let stats = self.inner.lock().unwrap().stats;
            Ok(self.readback_snapshot()?.map(|snap| (stats, snap)))
        }

        fn update_overrides(
            &self,
            overrides: &RuntimeOverrides,
        ) -> Result<Result<(), OverrideUpdateError>, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "update_overrides",
                });
            }
            if let Some(err) = g.override_error.clone() {
                return Ok(Err(err));
            }
            g.log.overrides.push(overrides.clone());
            Ok(Ok(()))
        }

        fn set_brush(&self, _brush: BrushState) -> Result<(), SimLockError> {
            let g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "set_brush",
                });
            }
            Ok(())
        }

        fn reload_config(
            &self,
            config: &SimulationConfig,
            overrides: &RuntimeOverrides,
            _seed: u64,
        ) -> Result<ReloadResult, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "reload_config",
                });
            }
            if g.reload_fails {
                return Ok(Err(anyhow::anyhow!("mock GPU reload limit failure")));
            }
            g.step = 0;
            g.sim_time = 0.0;
            g.snapshot = Self::snapshot_for_config(config, 12, 0);
            g.log.overrides.push(overrides.clone());
            g.log.reloads += 1;
            g.buffer_generation += 1;
            g.sim_epoch += 1;
            g.pending_async_snapshot = None;
            Ok(Ok((g.snapshot.clone(), g.stats)))
        }

        fn reload_config_with_snapshot(
            &self,
            _config: &SimulationConfig,
            overrides: &RuntimeOverrides,
            snapshot: &ParticleSnapshot,
        ) -> Result<anyhow::Result<GpuStatsOut>, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "reload_config_with_snapshot",
                });
            }
            if g.reload_fails || g.trajectory_reload_fails {
                return Ok(Err(anyhow::anyhow!("mock GPU trajectory upload failure")));
            }
            g.step = snapshot.step;
            g.sim_time = snapshot.sim_time;
            g.snapshot = snapshot.clone();
            g.log.overrides.push(overrides.clone());
            g.log.snapshot_reloads += 1;
            g.buffer_generation += 1;
            g.sim_epoch += 1;
            g.pending_async_snapshot = None;
            Ok(Ok(g.stats))
        }

        fn spawn_particle(
            &self,
            _species_idx: usize,
            pos: [f32; 3],
            _vel: [f32; 3],
        ) -> Result<u32, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "spawn_particle",
                });
            }
            g.log.spawns += 1;
            g.log.spawn_positions.push(pos);
            Ok(g.snapshot.len() as u32)
        }

        fn upload_snapshot(
            &self,
            snapshot: &ParticleSnapshot,
        ) -> Result<anyhow::Result<()>, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "upload_snapshot",
                });
            }
            g.step = snapshot.step;
            g.sim_time = snapshot.sim_time;
            g.snapshot = snapshot.clone();
            g.buffer_generation += 1;
            g.sim_epoch += 1;
            g.pending_async_snapshot = None;
            g.log.snapshot_uploads += 1;
            Ok(Ok(()))
        }

        fn upload_clusters(&self, _cluster_by_orig_id: &[i32]) -> Result<(), SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "upload_clusters",
                });
            }
            g.log.cluster_uploads += 1;
            Ok(())
        }

        fn upload_order_params(&self, _order_by_orig_id: &[f32]) -> Result<(), SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "upload_order_params",
                });
            }
            g.log.order_uploads += 1;
            Ok(())
        }

        fn readback_snapshot(&self) -> Result<GpuReadback<ParticleSnapshot>, SimLockError> {
            let g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "readback_snapshot",
                });
            }
            if g.readback_fails {
                return Ok(Err(anyhow::anyhow!("mock GPU readback failure")));
            }
            Ok(Ok(g.snapshot.clone()))
        }

        fn readback_snapshot_with_stats(
            &self,
            include_stats: bool,
        ) -> Result<GpuReadback<(ParticleSnapshot, Option<GpuStatsOut>)>, SimLockError> {
            let snap = self.readback_snapshot()?;
            let stats = include_stats.then(|| self.inner.lock().unwrap().stats);
            Ok(snap.map(|snap| (snap, stats)))
        }

        fn sim_epoch(&self) -> Result<u64, SimLockError> {
            let g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "sim_epoch",
                });
            }
            Ok(g.sim_epoch)
        }

        fn request_snapshot_readback(&self) -> Result<bool, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "request_snapshot_readback",
                });
            }
            g.snapshot_requests += 1;
            Ok(true)
        }

        fn request_particle_readback(&self, orig_id: u32) -> Result<bool, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "request_particle_readback",
                });
            }
            g.particle_requests.push(orig_id);
            Ok(true)
        }

        fn poll_async_readbacks(&self) -> Result<AsyncReadbacks, SimLockError> {
            let mut g = self.inner.lock().unwrap();
            if g.poisoned {
                return Err(SimLockError {
                    context: "poll_async_readbacks",
                });
            }
            Ok(AsyncReadbacks {
                snapshot: g.pending_async_snapshot.take(),
                particle: None,
                buffer_generation: g.buffer_generation,
                sim_epoch: g.sim_epoch,
            })
        }

        fn has_inflight_readbacks(&self) -> Result<bool, SimLockError> {
            Ok(false)
        }

        fn report_lock_error(&self, state: &mut StudioState, err: &SimLockError) {
            mark_gpu_fault(state);
            let mut g = self.inner.lock().unwrap();
            if g.log.poison_reports == 0 {
                state.set_status(format!("Mock lock error: {err}"), true);
            }
            g.log.poison_reports += 1;
        }

        fn recover_from_poison(&self) -> bool {
            let mut g = self.inner.lock().unwrap();
            std::mem::replace(&mut g.poisoned, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::i18n::UiLang;
    use hive_core::builtin_presets;

    #[test]
    fn sim_mutex_reports_poison_once_without_toast_spam() {
        let handle = SimMutex::new(42u32);
        let cloned = handle.clone();
        let _ = std::thread::spawn(move || {
            let _ = cloned.with_sim("intentional_panic", |_| {
                panic!("simulated GPU thread panic");
            });
        })
        .join();

        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");

        let err1 = handle
            .with_sim("step", |v| *v)
            .expect_err("poisoned mutex must return SimLockError");
        assert_eq!(err1.context, "step");
        assert!(handle.is_poison_logged());
        handle.report_lock_error(&mut state, &err1);
        assert!(handle.is_poison_notified());
        assert_eq!(state.chrome.toasts.len(), 1);

        // Subsequent lock failures return Err without spamming duplicate toasts.
        let err2 = handle
            .with_sim("readback_snapshot", |v| *v)
            .expect_err("still poisoned");
        handle.report_lock_error(&mut state, &err2);
        assert_eq!(state.chrome.toasts.len(), 1);
    }

    #[test]
    fn failed_preset_reload_preserves_studio_state_and_backend_overrides() {
        use crate::studio::analytics_controller::AnalyticsController;
        use crate::studio::camera_controller::CameraController;
        use crate::studio::input::reload_simulation_from_yaml;
        use crate::studio::sim_backend::mock::MockSimBackend;
        use crate::ui::toasts::ToastKind;

        let preset_a = &builtin_presets()[0];
        let preset_b = &builtin_presets()[1];
        let mut state =
            StudioState::from_yaml(preset_a.yaml, Some(preset_a.id.into()), None, 7, UiLang::En)
                .expect("state");
        state.update_sim_overrides(|s| s.dt = Some(0.0015));

        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 5);
        let sim = MockSimBackend::new(snap.clone()).with_failing_reloads(true);
        let analytics = AnalyticsController::new(&state, snap, Default::default());
        let camera = CameraController::new([20.0, 20.0, 1.0], false);

        let before_preset_id = state.sim.active_preset_id.clone();
        let before_overrides = state.sim.overrides().clone();
        let before_step = sim.step_count().unwrap();

        let mut session = crate::studio::session::StudioSession {
            sim,
            state,
            camera,
            analytics,
            panels: Default::default(),
            io: Default::default(),
            palette: Default::default(),
            help_focus: Default::default(),
        };
        let ok = reload_simulation_from_yaml(
            &mut session,
            preset_b.yaml,
            Some(preset_b.id.into()),
            None,
            true,
        );

        let state = &session.state;
        let sim = &session.sim;
        assert!(!ok, "failed GPU reload must return false");
        assert_eq!(state.sim.active_preset_id, before_preset_id);
        assert_eq!(state.sim.overrides(), &before_overrides);
        assert_eq!(sim.step_count().unwrap(), before_step);
        assert_eq!(
            sim.log_snapshot().1,
            0,
            "failed reload must not commit a reload"
        );
        assert_eq!(
            sim.log_snapshot().4,
            0,
            "failed reload must not mutate live backend overrides"
        );
        assert!(state
            .chrome
            .toasts
            .iter()
            .any(|t| t.kind == ToastKind::Error));
    }
}
