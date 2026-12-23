//! History scrubbing, trajectory replay, and resuming the live run from a recorded frame.
//!
//! The ring buffer itself lives in [`AnalyticsController::history`]; these functions move the
//! cursor and put the chosen frame on the GPU (`upload_snapshot`) so the viewport, picking and
//! exports all see it. While replaying, the periodic readback is off (see
//! `AnalyticsController::poll_if_needed`), so recorded frames never leak into the live thermo
//! and MSD series.

#[cfg(test)]
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hive_analytics::compute_thermo;
#[cfg(test)]
use hive_analytics::ConfigMismatchPolicy;
use hive_core::ParticleSnapshot;
#[cfg(test)]
use hive_core::SimulationConfig;

use crate::app_state::StudioState;
use crate::choices::ColorModeChoice;
#[cfg(test)]
use crate::history::PlaybackMode;
use crate::studio::analytics_controller::AnalyticsController;
#[cfg(test)]
use crate::studio::camera_controller::CameraController;
use crate::studio::input::sync_overrides_to_gpu;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::ui::i18n::Msg;
use crate::ui::toasts::ToastKind;

/// Replay advances one buffered frame per tick at 1x speed (about 30 frames per second).
pub const REPLAY_TICK: Duration = Duration::from_millis(33);

/// Effective interval between replay frames for a given speed multiplier.
pub fn replay_tick_interval(speed: f32) -> Duration {
    let clamped = if speed.is_finite() && speed > 0.0 {
        speed.clamp(0.1, 16.0)
    } else {
        1.0
    };
    REPLAY_TICK.div_f32(clamped)
}

/// Shows `snap` on the GPU and refreshes the analytics that follow the frame on screen.
/// Returns whether the frame is now displayed.
fn apply_historical_frame(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    snap: Arc<ParticleSnapshot>,
) -> bool {
    let lang = state.chrome.lang;
    match sim.upload_snapshot(&snap) {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            state.set_status(
                format!("{}: {err:#}", lang.tr(Msg::FailedToShowHistoryFrame)),
                true,
            );
            return false;
        }
        Err(err) => {
            sim.report_lock_error(state, &err);
            return false;
        }
    }
    // Only the temperature follows the scrubbed frame; the thermo series stays untouched so no
    // out-of-order points are appended (the virial is not needed for it).
    analytics.replay_temperature =
        Some(compute_thermo(&snap, state.sim.effective_config(), 0.0).temperature);
    analytics.cache.last_sample_step = snap.step;
    analytics.cache.n_particles = snap.len();
    analytics.inspected_particle = None;
    let n_particles = snap.len();
    analytics.set_cached_snapshot(snap);

    let mut targets = AnalyticsController::step_refresh_targets(state, n_particles);
    if state.visuals.color_mode == ColorModeChoice::Cluster {
        targets = targets.merge(AnalyticsController::cluster_color_targets(n_particles));
    }
    if !AnalyticsController::is_analytics_visible(state) {
        analytics
            .cache
            .clear_stale_distributions(targets.order, targets.clusters);
    }
    analytics.dispatch_step_refresh(state, sim, targets);
    true
}

/// Makes sure the live tip is in the buffer before the cursor leaves it, so nothing run since
/// the last captured frame is lost to "Resume live". Returns false if the tip cannot be read.
fn capture_live_tip(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) -> bool {
    let current = match sim.step_count() {
        Ok(step) => step,
        Err(err) => {
            sim.report_lock_error(state, &err);
            return false;
        }
    };
    if analytics.history.last_step() == Some(current) {
        return true;
    }
    match readback_or_report(state, sim, sim.readback_snapshot()) {
        Some(tip) => {
            analytics.history.push(Arc::new(tip));
            true
        }
        None => false,
    }
}

/// Peeks buffered frame `idx` (clamped to the last frame), uploads it to the GPU, and commits
/// the history cursor (and optional replay mode transition) only if the GPU upload succeeds.
fn transition_to_frame(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    idx: usize,
    enter_replay: bool,
) -> bool {
    let len = analytics.history.len();
    if len == 0 {
        return false;
    }
    let target = idx.min(len - 1);
    let Some(snap) = analytics.history.frame_at(target) else {
        return false;
    };
    if !apply_historical_frame(state, sim, analytics, snap) {
        return false;
    }
    analytics.history.set_cursor(target);
    if enter_replay {
        state.sim.enter_replay();
    }
    true
}

/// Steps one buffered frame back, pausing and entering replay.
pub fn step_back(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    state.sim.pause();
    if AnalyticsController::is_live(state) && !capture_live_tip(state, sim, analytics) {
        return;
    }
    if analytics.history.can_step_back() {
        let target = analytics.history.cursor() - 1;
        transition_to_frame(state, sim, analytics, target, true);
    }
}

/// Steps one buffered frame forward while replaying (the replay's "step once").
pub fn step_forward(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    state.sim.pause();
    if analytics.history.can_step_forward() {
        let target = analytics.history.cursor() + 1;
        transition_to_frame(state, sim, analytics, target, false);
    }
}

/// Jumps to buffered frame `idx` (timeline scrubber), pausing and entering replay.
pub fn seek_to_frame(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    idx: usize,
) {
    state.sim.pause();
    if AnalyticsController::is_live(state) && !capture_live_tip(state, sim, analytics) {
        return;
    }
    transition_to_frame(state, sim, analytics, idx, true);
}

/// Jumps to the buffered frame whose `sim_time` is closest to `target_time`, pausing and
/// entering replay.
pub fn seek_to_time(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    target_time: f64,
) {
    if !target_time.is_finite() {
        return;
    }
    if AnalyticsController::is_live(state) && !capture_live_tip(state, sim, analytics) {
        return;
    }
    if let Some(idx) = analytics.history.nearest_frame_for_time(target_time) {
        seek_to_frame(state, sim, analytics, idx);
    }
}

/// Space: play/pause. A replay that has reached its last frame restarts from the first one.
pub fn toggle_play(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    if state.sim.is_replaying()
        && state.sim.paused
        && !analytics.history.can_step_forward()
        && analytics.history.len() > 1
        && !transition_to_frame(state, sim, analytics, 0, true)
    {
        return;
    }
    state.sim.toggle_paused();
    analytics.last_replay_tick = Instant::now();
}

/// Advances a playing replay by one buffered frame once per speed-scaled [`REPLAY_TICK`];
/// wraps to frame 0 when `replay_loop` is enabled, or pauses at the end otherwise.
pub fn tick_replay(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    if analytics.last_replay_tick.elapsed() < replay_tick_interval(state.sim.replay_speed) {
        return;
    }
    analytics.last_replay_tick = Instant::now();
    let next_idx = if analytics.history.can_step_forward() {
        Some(analytics.history.cursor() + 1)
    } else if state.sim.replay_loop && analytics.history.len() > 1 {
        Some(0)
    } else {
        None
    };
    match next_idx {
        Some(idx) => {
            if !transition_to_frame(state, sim, analytics, idx, false) {
                state.sim.pause();
            }
        }
        None => state.sim.pause(),
    }
}

/// Continues the live GPU run from the frame under the cursor, discarding the frames after it.
pub fn return_to_live(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    let lang = state.chrome.lang;
    if AnalyticsController::is_live(state) {
        if analytics.cache.is_analytics_only_bundle() {
            analytics.cache.bundle = None;
            analytics.cache.clear_thermo();
        }
        state.sim.resume();
        return;
    }
    let Some(snap) = analytics.history.current() else {
        return;
    };
    // The box may be too small for a cutoff changed since the frame was taken. After a seek the
    // configuration usually holds the box of the frame already.
    let configured = state.sim.effective_config();
    let size = snap
        .live_box(configured)
        .unwrap_or(configured.simulation.size);
    if let Err(error) = hive_core::ensure_valid_config(&state.sim.config_in_box(size)) {
        let error = error.to_string();
        state
            .chrome
            .report_override_error(Msg::InvalidLiveParameter, &error);
        return;
    }
    // GPU first: verify the cursor frame is on the GPU (re-uploading if needed) and fetch the
    // simulation epoch before mutating history, analytics caches, or playback mode.
    let on_gpu = match sim.telemetry_counters() {
        Ok((step, _, count)) => step == snap.step && count == snap.len(),
        Err(err) => {
            sim.report_lock_error(state, &err);
            return;
        }
    };
    if !on_gpu && !apply_historical_frame(state, sim, analytics, Arc::clone(&snap)) {
        return;
    }
    let generation = match sim.sim_epoch() {
        Ok(generation) => generation,
        Err(err) => {
            sim.report_lock_error(state, &err);
            return;
        }
    };
    analytics.history.truncate_after_cursor();
    analytics.cache.truncate_thermo_after_step(snap.step);
    analytics.cache.truncate_order_after_time(snap.sim_time);
    analytics.cache.truncate_mixing_after_step(snap.step);
    // The MSD reference restarts at the resumed frame: the worker and the UI series agree on it.
    analytics.cache.reset_msd(&snap);
    analytics.bump_msd_gen();
    analytics.set_cached_snapshot(snap);
    analytics.attach_epoch(generation);
    analytics.replay_temperature = None;
    state.sim.enter_live();
    state.sim.resume();
    sync_overrides_to_gpu(state, sim);
    let (msg, kind) = if state.sim.used_fallback_config || state.sim.is_force_free_config() {
        (Msg::ResumedLiveForceFreeWarning, ToastKind::Error)
    } else {
        (Msg::ResumedLiveSimulationFromFrame, ToastKind::Info)
    };
    state.notify(lang.tr(msg), kind);
}

mod notice;
pub mod trails;
mod trajectory;

pub use trails::ReplayTrailSeedCache;
pub use trajectory::{
    attach_hydrated_trajectory, commit_prepared_trajectory, is_trajectory_path,
    prepare_trajectory_from_path, report_trajectory_load_failed, PreparedTrajectory,
};
#[cfg(test)]
pub use trajectory::{load_trajectory_from_path, trajectory_frames_for_export};

#[cfg(test)]
mod tests;
