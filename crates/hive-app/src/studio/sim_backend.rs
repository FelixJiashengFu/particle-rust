use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use hive_core::{
    BoxSize, OverrideUpdateError, ParticleSnapshot, RuntimeOverrides, SimulationConfig,
};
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
    /// The box of the engine now.
    pub box_size: BoxSize,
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
    #[allow(dead_code)]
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

impl GpuSimHandle {
    /// Pauses and tells why when the GPU failed. "Reset simulation" recovers unless the device
    /// itself was lost.
    pub fn report_gpu_fault(&self, state: &mut StudioState) {
        if state.runtime.has_gpu_fault() {
            return;
        }
        if let Ok(Some(fault)) = self.with_sim("fault", |sim| sim.fault()) {
            mark_gpu_fault(state);
            let prefix = state.chrome.lang.tr(Msg::GpuReadbackFailed);
            state.set_status(format!("{prefix}: {fault}"), true);
        }
    }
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
            if with_local_count {
                sim.ensure_local_count();
            }
            let (snap, stats) = sim.readback_snapshot_with_stats()?;
            Ok((stats, snap))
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
            sim.readback_snapshot_with_stats()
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
            if include_stats {
                let (snap, stats) = sim.readback_snapshot_with_stats()?;
                Ok((snap, Some(stats)))
            } else {
                Ok((sim.readback_snapshot()?, None))
            }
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
            box_size: sim.config().simulation.size,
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
pub mod mock;

#[cfg(test)]
mod tests;
