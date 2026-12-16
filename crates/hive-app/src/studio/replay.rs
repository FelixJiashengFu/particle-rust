//! History scrubbing, trajectory replay, and resuming the live run from a recorded frame.
//!
//! The ring buffer itself lives in [`AnalyticsController::history`]; these functions move the
//! cursor and put the chosen frame on the GPU (`upload_snapshot`) so the viewport, picking and
//! exports all see it. While replaying, the periodic readback is off (see
//! `AnalyticsController::poll_if_needed`), so recorded frames never leak into the live thermo
//! and MSD series.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hive_analytics::{
    compute_thermo, hydrate_trajectory, read_extended_xyz_frames_with_budget, HydratedTrajectory,
    TrajectoryHydrationOptions,
};
use hive_core::{ParticleSnapshot, RuntimeOverrides};
use hive_gpu::CameraPreset;

use crate::app_state::StudioState;
use crate::choices::ColorModeChoice;
#[cfg(test)]
use crate::history::PlaybackMode;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::input::sync_overrides_to_gpu;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::ui::dock::StudioLayout;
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

/// Largest trajectory file the studio will load into memory.
pub const MAX_TRAJECTORY_BYTES: u64 = hive_analytics::MAX_TRAJECTORY_BYTES;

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
    if let Some(snap) = analytics.history.step_back() {
        state.sim.enter_replay();
        apply_historical_frame(state, sim, analytics, snap);
    }
}

/// Steps one buffered frame forward while replaying (the replay's "step once").
pub fn step_forward(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    state.sim.pause();
    if let Some(snap) = analytics.history.step_forward() {
        apply_historical_frame(state, sim, analytics, snap);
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
    if let Some(snap) = analytics.history.set_cursor(idx) {
        state.sim.enter_replay();
        apply_historical_frame(state, sim, analytics, snap);
    }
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
    {
        seek_to_frame(state, sim, analytics, 0);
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
    match analytics.history.step_forward() {
        Some(snap) => {
            apply_historical_frame(state, sim, analytics, snap);
        }
        None if state.sim.replay_loop && analytics.history.len() > 1 => {
            if let Some(snap) = analytics.history.set_cursor(0) {
                apply_historical_frame(state, sim, analytics, snap);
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
        state.sim.resume();
        return;
    }
    analytics.history.truncate_after_cursor();
    let Some(snap) = analytics.history.current() else {
        return;
    };
    // The GPU normally holds this frame already; re-upload when it does not.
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
    analytics.cache.truncate_thermo_after_step(snap.step);
    analytics.cache.truncate_order_after_time(snap.sim_time);
    // The MSD reference restarts at the resumed frame: the worker and the UI series agree on it.
    analytics.cache.reset_msd(&snap);
    analytics.set_cached_snapshot(snap);
    match sim.sim_epoch() {
        Ok(generation) => analytics.attach_epoch(generation),
        Err(err) => sim.report_lock_error(state, &err),
    }
    analytics.replay_temperature = None;
    state.sim.enter_live();
    state.sim.resume();
    sync_overrides_to_gpu(state, sim);
    state.notify(
        lang.tr(Msg::ResumedLiveSimulationFromFrame),
        ToastKind::Info,
    );
}

/// Parsed trajectory frames, synthesized config, and precomputed multi-frame analytics
/// produced on a background worker thread before committing to the GPU and UI.
pub struct PreparedTrajectory {
    pub path: PathBuf,
    pub hydrated: HydratedTrajectory,
    parsed_bytes: usize,
}

/// Displays a localized trajectory load failure toast without touching the running simulation.
pub fn report_trajectory_load_failed(state: &mut StudioState, detail: &str) {
    let lang = state.chrome.lang;
    state.set_status(
        format!("{}: {detail}", lang.tr(Msg::TrajectoryLoadFailed)),
        true,
    );
}

/// Runs size validation, gzip decompression, Extended XYZ parsing, config synthesis, and
/// multi-frame analytics hydration (thermo, MSD, embedded order history) off the GUI thread.
pub fn prepare_trajectory_from_path(
    path: &Path,
    max_bytes: usize,
    thermo_capacity: usize,
) -> Result<PreparedTrajectory, String> {
    match std::fs::metadata(path) {
        Ok(meta) if !meta.is_file() => {
            return Err(format!("{} is not a regular file", path.display()))
        }
        Ok(meta) if meta.len() > MAX_TRAJECTORY_BYTES => {
            return Err(format!(
                "`{}` exceeds the maximum allowed size of {MAX_TRAJECTORY_BYTES} bytes",
                path.display()
            ));
        }
        Ok(_) => {}
        Err(e) => return Err(format!("{}: {e}", path.display())),
    }
    let parsed_frames =
        read_extended_xyz_frames_with_budget(path, max_bytes).map_err(|e| format!("{e:#}"))?;
    let parsed_bytes = parsed_frames
        .iter()
        .map(hive_analytics::estimate_extended_xyz_frame_bytes)
        .fold(0usize, usize::saturating_add);
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz");
    let hydrated = hydrate_trajectory(
        parsed_frames,
        &TrajectoryHydrationOptions {
            name: Some(name),
            thermo_capacity: Some(thermo_capacity),
            order_history_capacity: Some(1024),
            ..Default::default()
        },
    )
    .map_err(|e| format!("{e:#}"))?;
    Ok(PreparedTrajectory {
        path: path.to_path_buf(),
        hydrated,
        parsed_bytes,
    })
}

/// Commit only a complete, current trajectory. Budget changes while the worker
/// was running must not silently truncate the history after the GPU is changed.
pub fn commit_prepared_trajectory(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    analytics: &mut AnalyticsController,
    layout: Option<&StudioLayout>,
    prepared: PreparedTrajectory,
) -> bool {
    let lang = state.chrome.lang;
    if prepared.parsed_bytes > analytics.history.max_bytes() {
        report_trajectory_load_failed(
            state,
            "Parsed trajectory exceeds budget after history size changed",
        );
        return false;
    }
    let hydrated = prepared.hydrated;
    let frame_count = hydrated.frames.len();
    let mut new_state = match StudioState::from_config(
        hydrated.config.clone(),
        Some(prepared.path.clone()),
        state.sim.seed,
        lang,
    ) {
        Ok(s) => s,
        Err(e) => {
            report_trajectory_load_failed(state, &format!("{e:#}"));
            return false;
        }
    };

    // GPU first: reload config and upload frame zero atomically so a failure leaves
    // both the running simulation and interface state untouched.
    let stats = match sim.reload_config_with_snapshot(
        new_state.sim.effective_config(),
        &RuntimeOverrides::default(),
        &hydrated.frames[0],
    ) {
        Ok(Ok(stats)) => stats,
        Ok(Err(err)) => {
            report_trajectory_load_failed(state, &format!("{err:#}"));
            return false;
        }
        Err(err) => {
            sim.report_lock_error(state, &err);
            return false;
        }
    };
    let sim_epoch = match sim.sim_epoch() {
        Ok(g) => g,
        Err(err) => {
            sim.report_lock_error(state, &err);
            return false;
        }
    };

    state.carry_interface_to(&mut new_state);
    *state = new_state;
    state.tool.reset_for_sim_reset();
    state.runtime.clear_for_reset();

    let first_frame = Arc::clone(&hydrated.frames[0]);
    let first_temperature = hydrated.first_temperature;
    analytics.restart_analytics(state, first_frame, stats, sim_epoch);
    analytics.replay_temperature = Some(first_temperature);
    let frames = analytics.cache.apply_hydrated_trajectory(hydrated);

    analytics.history.load_trajectory(frames);
    analytics.on_color_mode_changed(state, sim);

    camera.frame_camera(state, layout, CameraPreset::AutoFit, false);
    camera.pending_fit = true;
    state.notify(
        format!(
            "{}: {} ({} {})",
            lang.tr(Msg::LoadedTrajectory),
            prepared.path.display(),
            frame_count,
            lang.tr(Msg::Frames)
        ),
        ToastKind::Success,
    );
    true
}

/// Synchronously loads an Extended XYZ trajectory (used by unit tests). Interactive Studio
/// entry points enqueue background loads on `IoWorker` and commit via `commit_prepared_trajectory`.
#[cfg(test)]
pub fn load_trajectory_from_path(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    analytics: &mut AnalyticsController,
    layout: Option<&StudioLayout>,
    path: &Path,
) -> bool {
    match prepare_trajectory_from_path(
        path,
        analytics.history.max_bytes(),
        analytics.cache.thermo_history.capacity(),
    ) {
        Ok(prepared) => commit_prepared_trajectory(state, sim, camera, analytics, layout, prepared),
        Err(detail) => {
            report_trajectory_load_failed(state, &detail);
            false
        }
    }
}

/// Whether `path` names an Extended XYZ file (plain or gzipped, opened as a trajectory rather
/// than as YAML).
pub fn is_trajectory_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    if ext.eq_ignore_ascii_case("xyz") || ext.eq_ignore_ascii_case("extxyz") {
        return true;
    }
    if ext.eq_ignore_ascii_case("gz") {
        return path
            .file_stem()
            .and_then(|stem| Path::new(stem).extension())
            .and_then(|inner| inner.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("xyz") || e.eq_ignore_ascii_case("extxyz"));
    }
    false
}

/// The frames to export as a trajectory: the buffered history, extended by the live tip when
/// the run has advanced past the last captured frame (and the tip is compatible).
/// When `ExportScope::ActiveSelection` is enabled with active filters/brush, each frame is
/// filtered using the unified CPU selection predicate.
pub fn trajectory_frames_for_export(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &AnalyticsController,
) -> Option<Vec<Arc<ParticleSnapshot>>> {
    let mut frames = analytics.history.frames_vec();
    let tip = readback_or_report(state, sim, sim.readback_snapshot())?;
    let extends_history = frames.last().is_some_and(|last| {
        AnalyticsController::is_live(state) && tip.step > last.step && tip.len() == last.len()
    });
    if analytics.history.is_empty() || extends_history {
        frames.push(Arc::new(tip));
    }
    if state.export_uses_active_selection() {
        let need_order = state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            && state.filters.scalar_filter_metric == crate::choices::ColorModeChoice::Order;
        let need_clusters = state.filters.hide_cluster_noise
            || state.filters.isolate_cluster_id.is_some()
            || matches!(
                state.analytics_sim.active_brush,
                Some(crate::app_state::ActivePlotBrush::ClusterSize { .. })
            );
        frames = frames
            .into_iter()
            .map(|frame| {
                let within_guard = frame.len() <= hive_analytics::DEFAULT_MAX_HEAVY_PARTICLES;
                let order = (need_order && within_guard)
                    .then(|| hive_analytics::compute_order_metrics(&frame, None));
                let clusters =
                    (need_clusters && frame.cluster_ids.is_none() && within_guard).then(|| {
                        hive_analytics::dbscan_clusters(
                            &frame,
                            &hive_analytics::ClusterOptions {
                                species_filter: state
                                    .analytics_sim
                                    .dbscan_species
                                    .map(|s| vec![s as u32]),
                                radius: state.analytics_sim.dbscan_radius,
                                min_points: state.analytics_sim.dbscan_min_points,
                            },
                        )
                    });
                let clusters_ref = clusters.as_ref().or_else(|| {
                    analytics
                        .cache
                        .clusters
                        .as_ref()
                        .filter(|_| analytics.cache.last_heavy_step == Some(frame.step))
                });
                let indices = crate::export_helpers::selection_indices_for_snapshot(
                    state,
                    &frame,
                    order.as_ref(),
                    clusters_ref,
                );
                Arc::new(frame.filter_by_indices(&indices))
            })
            .collect();
    }
    Some(frames)
}

#[cfg(test)]
mod tests;
