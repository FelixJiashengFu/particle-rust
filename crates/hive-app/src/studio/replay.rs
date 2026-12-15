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
        Some(compute_thermo(&snap, &state.sim.effective_config, 0.0).temperature);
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
    state.sim.paused = true;
    if AnalyticsController::is_live(state) && !capture_live_tip(state, sim, analytics) {
        return;
    }
    if let Some(snap) = analytics.history.step_back() {
        state.sim.playback_mode = PlaybackMode::Replay;
        apply_historical_frame(state, sim, analytics, snap);
    }
}

/// Steps one buffered frame forward while replaying (the replay's "step once").
pub fn step_forward(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    state.sim.paused = true;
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
    state.sim.paused = true;
    if AnalyticsController::is_live(state) && !capture_live_tip(state, sim, analytics) {
        return;
    }
    if let Some(snap) = analytics.history.set_cursor(idx) {
        state.sim.playback_mode = PlaybackMode::Replay;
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
    if state.sim.playback_mode == PlaybackMode::Replay
        && state.sim.paused
        && !analytics.history.can_step_forward()
        && analytics.history.len() > 1
    {
        seek_to_frame(state, sim, analytics, 0);
    }
    state.sim.paused = !state.sim.paused;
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
        None => state.sim.paused = true,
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
        state.sim.paused = false;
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
    state.sim.playback_mode = PlaybackMode::Live;
    state.sim.paused = false;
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
        &new_state.sim.effective_config,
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
    state.tool.selected_orig_id = None;
    state.runtime.follow_selected = false;
    state.runtime.recording = None;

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
mod tests {
    use super::*;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use hive_core::builtin_presets;

    use crate::ui::i18n::UiLang;

    fn setup() -> (StudioState, MockSimBackend, AnalyticsController) {
        let preset = &builtin_presets()[0];
        let state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En)
                .unwrap();
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 12, 0);
        let sim = MockSimBackend::new(snap.clone());
        let analytics = AnalyticsController::new(&state, snap, Default::default());
        (state, sim, analytics)
    }

    /// Fills the history with frames at steps 0, 50, 100, ... as the live capture would.
    fn push_frames(
        state: &StudioState,
        sim: &MockSimBackend,
        analytics: &mut AnalyticsController,
        count: u64,
    ) {
        for i in 1..count {
            let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 12, i * 50);
            analytics.history.push(Arc::new(snap));
        }
        // The mock engine is at the tip.
        sim.step(((count - 1) * 50) as u32).unwrap();
    }

    #[test]
    fn step_back_pauses_enters_replay_and_uploads_the_previous_frame() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 4);
        assert_eq!(analytics.history.len(), 4);

        step_back(&mut state, &sim, &mut analytics);

        assert!(state.sim.paused);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Replay);
        assert_eq!(analytics.history.cursor(), 2);
        assert_eq!(sim.step_count().unwrap(), 100);
        assert_eq!(sim.log_snapshot_uploads(), 1);
        assert!(analytics.replay_temperature.is_some());
        assert_eq!(analytics.cached_snapshot.as_ref().unwrap().step, 100);
    }

    #[test]
    fn leaving_the_live_tip_captures_it_so_resume_does_not_lose_steps() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 2);
        // The run has advanced 30 steps past the last captured frame.
        sim.step(30).unwrap();
        assert_eq!(analytics.history.last_step(), Some(50));

        seek_to_frame(&mut state, &sim, &mut analytics, 0);

        assert_eq!(analytics.history.last_step(), Some(80), "tip captured");
        assert_eq!(analytics.history.len(), 3);
        assert_eq!(analytics.history.cursor(), 0);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Replay);
    }

    #[test]
    fn return_to_live_truncates_future_frames_and_resumes() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 5);
        seek_to_frame(&mut state, &sim, &mut analytics, 2);
        assert_eq!(analytics.history.len(), 5);

        return_to_live(&mut state, &sim, &mut analytics);

        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert!(!state.sim.paused);
        assert_eq!(
            analytics.history.len(),
            3,
            "frames after the cursor dropped"
        );
        assert_eq!(analytics.history.last_step(), Some(100));
        assert_eq!(sim.step_count().unwrap(), 100);
        assert!(analytics.replay_temperature.is_none());
    }

    #[test]
    fn return_to_live_when_already_live_just_unpauses() {
        let (mut state, sim, mut analytics) = setup();
        state.sim.paused = true;
        return_to_live(&mut state, &sim, &mut analytics);
        assert!(!state.sim.paused);
        assert_eq!(sim.log_snapshot_uploads(), 0);
    }

    #[test]
    fn replay_plays_forward_then_pauses_at_the_last_frame_and_space_restarts_it() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 3);
        seek_to_frame(&mut state, &sim, &mut analytics, 0);
        state.sim.paused = false;

        for _ in 0..2 {
            analytics.last_replay_tick = Instant::now() - REPLAY_TICK;
            tick_replay(&mut state, &sim, &mut analytics);
        }
        assert_eq!(analytics.history.cursor(), 2);
        assert!(!state.sim.paused);

        analytics.last_replay_tick = Instant::now() - REPLAY_TICK;
        tick_replay(&mut state, &sim, &mut analytics);
        assert!(state.sim.paused, "end of the buffer pauses the replay");

        toggle_play(&mut state, &sim, &mut analytics);
        assert_eq!(
            analytics.history.cursor(),
            0,
            "restarts from the first frame"
        );
        assert!(!state.sim.paused);
    }

    #[test]
    fn tick_waits_for_the_replay_interval() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 3);
        seek_to_frame(&mut state, &sim, &mut analytics, 0);
        state.sim.paused = false;
        analytics.last_replay_tick = Instant::now();
        tick_replay(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 0);
    }

    #[test]
    fn replay_does_not_request_periodic_snapshot_readbacks() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 3);
        seek_to_frame(&mut state, &sim, &mut analytics, 1);
        state.sim.paused = false;
        state.timing.frame_count = 2;
        let ctx = egui::Context::default();
        analytics.poll_if_needed(&ctx, &mut state, &sim, 12);
        assert_eq!(sim.readback_requests().0, 0);
    }

    #[test]
    fn failed_gpu_readbacks_keep_cached_data_and_report_an_error() {
        let (mut state, sim, mut analytics) = setup();
        let sim = sim.with_failing_readbacks(true);
        let cached_step = analytics.cached_snapshot.as_ref().unwrap().step;
        let frames_before = analytics.history.len();

        crate::studio::input::step_once(&mut state, &sim, &mut analytics);
        assert_eq!(
            analytics.cached_snapshot.as_ref().unwrap().step,
            cached_step
        );
        assert_eq!(analytics.history.len(), frames_before);
        assert!(state
            .chrome
            .toasts
            .iter()
            .any(|t| t.kind == ToastKind::Error));

        // Leaving the live tip needs a tip readback: on failure nothing changes.
        sim.step(30).unwrap();
        step_back(&mut state, &sim, &mut analytics);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(sim.log_snapshot_uploads(), 0);
    }

    #[test]
    fn a_poisoned_engine_pauses_and_reset_recovers_it() {
        let (mut state, sim, mut analytics) = setup();
        let sim = sim.with_poisoned(true);
        state.sim.paused = false;

        crate::studio::input::step_once(&mut state, &sim, &mut analytics);
        assert!(state.runtime.gpu_fault, "the fault indicator is raised");
        assert!(state.sim.paused, "stepping pauses");

        crate::studio::input::reset_simulation(&mut state, &sim, &mut analytics);
        assert!(
            !state.runtime.gpu_fault,
            "reset clears the poison and the fault"
        );
        assert_eq!(sim.log_snapshot().1, 1, "the engine was reinitialised");
    }

    #[test]
    fn trajectory_paths_are_recognised_case_insensitively() {
        assert!(is_trajectory_path(Path::new("run.xyz")));
        assert!(is_trajectory_path(Path::new("run.EXTXYZ")));
        assert!(is_trajectory_path(Path::new("run.xyz.gz")));
        assert!(is_trajectory_path(Path::new("run.extxyz.gz")));
        assert!(is_trajectory_path(Path::new("run.XYZ.GZ")));
        assert!(is_trajectory_path(Path::new("run.ExtXyz.Gz")));
        assert!(!is_trajectory_path(Path::new("run.gz")));
        assert!(!is_trajectory_path(Path::new("run.tar.gz")));
        assert!(!is_trajectory_path(Path::new("xyz.gz")));
        assert!(!is_trajectory_path(Path::new("run.yml")));
        assert!(!is_trajectory_path(Path::new("xyz")));
    }

    #[test]
    fn export_frames_append_the_live_tip_only_when_it_is_newer_and_compatible() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 2);
        sim.step(30).unwrap();
        let frames = trajectory_frames_for_export(&mut state, &sim, &analytics).unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames.last().unwrap().step, 80);

        // While replaying, the GPU holds a recorded frame: the buffer is exported as it is.
        state.sim.playback_mode = PlaybackMode::Replay;
        let frames = trajectory_frames_for_export(&mut state, &sim, &analytics).unwrap();
        assert_eq!(frames.len(), 2);
    }

    #[test]
    fn loading_a_trajectory_file_shows_its_first_frame_paused_in_replay() {
        let (mut state, sim, mut analytics) = setup();
        state.tool.selected_orig_id = Some(3);
        let cfg = state.sim.effective_config.clone();
        analytics.cache.thermo_history.set_capacity(2);
        let frames: Vec<_> = (0..4)
            .map(|i| {
                let mut snapshot = MockSimBackend::snapshot_for_config(&cfg, 12, i * 10);
                snapshot.velocities.fill([i as f32, 0.0, 0.0]);
                snapshot
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "hive_replay_load_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        hive_analytics::write_extended_xyz_trajectory(&path, &frames, &cfg).unwrap();
        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);

        let ok =
            load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);
        let _ = std::fs::remove_file(&path);

        assert!(ok);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Replay);
        assert!(state.sim.paused);
        assert_eq!(state.sim.active_file_path.as_deref(), Some(path.as_path()));
        assert!(
            state.tool.selected_orig_id.is_none(),
            "selection is cleared"
        );
        assert_eq!(analytics.history.len(), 4);
        assert_eq!(analytics.history.cursor(), 0);
        assert!(analytics.history.is_loaded_from_file());
        assert_eq!(analytics.replay_temperature, Some(0.0));
        assert_eq!(analytics.cache.thermo_history.points()[0].step, 20);
        assert_eq!(
            sim.log_snapshot_reloads(),
            1,
            "direct snapshot config reload invoked once"
        );
        assert_eq!(sim.log_snapshot().1, 0, "random reload_config not called");
        assert_eq!(
            sim.log_snapshot_uploads(),
            0,
            "redundant upload_snapshot not called"
        );
        assert!(camera.pending_fit);

        // Scrubbing then works on the loaded frames, and Resume live branches from the frame.
        seek_to_frame(&mut state, &sim, &mut analytics, 2);
        assert_eq!(sim.step_count().unwrap(), 20);
        return_to_live(&mut state, &sim, &mut analytics);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(analytics.history.len(), 3);
        assert!(!analytics.history.is_loaded_from_file());
    }

    #[test]
    fn a_non_trajectory_file_is_rejected_without_touching_the_run() {
        let (mut state, sim, mut analytics) = setup();
        let path = std::env::temp_dir().join(format!(
            "hive_replay_bad_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        std::fs::write(&path, "99999999999999\nnot a trajectory\n").unwrap();
        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);

        let ok =
            load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);
        let _ = std::fs::remove_file(&path);

        assert!(!ok);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(sim.log_snapshot().1, 0, "no reload");
        assert_eq!(sim.log_snapshot_uploads(), 0);
    }

    #[test]
    fn loading_a_missing_trajectory_leaves_the_run_untouched() {
        let (mut state, sim, mut analytics) = setup();
        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);
        let before = analytics.history.len();
        let ok = load_trajectory_from_path(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            Path::new("/definitely/not/here.xyz"),
        );
        assert!(!ok);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(analytics.history.len(), before);
        assert_eq!(sim.log_snapshot_uploads(), 0);
    }

    #[test]
    fn failed_trajectory_gpu_upload_leaves_studio_and_backend_synchronized() {
        let (mut state, sim, mut analytics) = setup();
        let sim = sim.with_failing_trajectory_reloads(true);
        let cfg = state.sim.effective_config.clone();
        let frames = vec![MockSimBackend::snapshot_for_config(&cfg, 12, 0)];
        let path = std::env::temp_dir().join(format!(
            "hive_replay_gpu_fail_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        hive_analytics::write_extended_xyz_trajectory(&path, &frames, &cfg).unwrap();

        let before_preset = state.sim.active_preset_id.clone();
        let before_file = state.sim.active_file_path.clone();
        let before_step = sim.step_count().unwrap();
        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);

        let ok =
            load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);
        let _ = std::fs::remove_file(&path);

        assert!(!ok, "failed GPU trajectory upload must return false");
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(state.sim.active_preset_id, before_preset);
        assert_eq!(state.sim.active_file_path, before_file);
        assert_eq!(sim.step_count().unwrap(), before_step);
        assert_eq!(
            sim.log_snapshot().1,
            0,
            "failed trajectory upload must not commit a config reload"
        );
        assert_eq!(sim.log_snapshot_uploads(), 0);
        assert!(state
            .chrome
            .toasts
            .iter()
            .any(|t| t.kind == ToastKind::Error));
    }

    #[test]
    fn loading_six_frame_trajectory_hydrates_thermo_msd_and_order_history() {
        let (mut state, sim, mut analytics) = setup();
        let cfg = state.sim.effective_config.clone();
        let path = std::env::temp_dir().join(format!(
            "hive_replay_hydrate_{}_{}.xyz",
            std::process::id(),
            line!()
        ));

        let mut expected_temp0 = 0.0f32;
        for i in 0..6u64 {
            let mut snap = MockSimBackend::snapshot_for_config(&cfg, 12, i * 10);
            snap.sim_time = i as f64 * 0.5;
            for (p_idx, up) in snap.unwrapped_positions.iter_mut().enumerate() {
                // Linear drift in unwrapped coordinates so MSD grows strictly with time.
                let disp = (i as f32) * (0.2 + 0.05 * p_idx as f32);
                up[0] += disp;
                up[1] += disp * 0.5;
            }
            for vel in &mut snap.velocities {
                vel[0] = 0.5 + 0.05 * i as f32;
                vel[1] = -0.3;
            }
            if i == 0 {
                expected_temp0 = compute_thermo(&snap, &cfg, 0.0).temperature;
            }
            let ord = hive_analytics::OrderMetrics {
                psi4_global: 0.4 + 0.02 * i as f32,
                psi6_global: 0.5 + 0.05 * i as f32,
                per_particle_psi4: vec![0.4 + 0.02 * i as f32; snap.len()],
                per_particle_psi6: vec![0.5 + 0.05 * i as f32; snap.len()],
                ..Default::default()
            };
            hive_analytics::write_extended_xyz(&path, &snap, &cfg, Some(&ord), None, i > 0)
                .unwrap();
        }

        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);
        let ok =
            load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);
        let _ = std::fs::remove_file(&path);

        assert!(ok);
        assert_eq!(analytics.cache.thermo_history.len(), 6);
        assert_eq!(analytics.cache.kinetic_only_pressure_through_step, Some(50));
        let export_config = crate::export_helpers::export_config_from_ui(&state, false);
        let provenance = crate::export_helpers::provenance_from_studio(
            &state,
            &export_config,
            "gpu",
            analytics.cache.kinetic_only_pressure_through_step,
        );
        let mut json = serde_json::to_value(&provenance).unwrap();
        assert_eq!(json["kinetic_only_pressure_through_step"], 50);
        json.as_object_mut()
            .unwrap()
            .remove("kinetic_only_pressure_through_step");
        let legacy: hive_analytics::RunProvenance = serde_json::from_value(json).unwrap();
        assert!(serde_json::to_value(legacy)
            .unwrap()
            .get("kinetic_only_pressure_through_step")
            .is_none());
        let msd_len = analytics.cache.msd_tracker.history().len();
        assert!(
            msd_len == 5 || msd_len == 6,
            "expected 5 or 6 MSD points, got {msd_len}"
        );
        let times: Vec<f64> = analytics
            .cache
            .thermo_history
            .points()
            .iter()
            .map(|p| p.time)
            .collect();
        let temps: Vec<f64> = analytics
            .cache
            .thermo_history
            .points()
            .iter()
            .map(|p| p.temperature as f64)
            .collect();
        assert!(
            hive_analytics::series_stats(&times, &temps, 0.2).is_some(),
            "series_stats should return Some for 6-frame trajectory"
        );
        assert!(
            hive_analytics::diffusion_fit_with_origin(
                analytics.cache.msd_tracker.history(),
                state.sim.effective_config.simulation.three_dimensions,
                0.2,
                Some(analytics.cache.msd_tracker.origin_time()),
            )
            .is_some(),
            "diffusion_fit_with_origin should return Some for 6-frame trajectory"
        );
        assert_eq!(analytics.cache.order_history.len(), 6);
        assert!(
            (analytics.replay_temperature.unwrap() - expected_temp0).abs() < 1e-3,
            "replay_temperature should match frame 0"
        );
        analytics.cache.clear_all();
        assert!(analytics.cache.kinetic_only_pressure_through_step.is_none());
    }

    #[test]
    fn backward_scrubbing_keeps_order_history_and_return_to_live_truncates_it() {
        let (mut state, sim, mut analytics) = setup();
        let cfg = state.sim.effective_config.clone();
        analytics.history.clear();
        analytics.cache.order_history.clear();

        for i in 0..5u64 {
            let mut snap = MockSimBackend::snapshot_for_config(&cfg, 12, i * 50);
            snap.sim_time = i as f64 * 1.0;
            let snap = Arc::new(snap);
            analytics.history.push(Arc::clone(&snap));
            let ord = hive_analytics::OrderMetrics {
                psi6_global: 0.2 + 0.1 * i as f32,
                per_particle_psi6: vec![0.2 + 0.1 * i as f32; snap.len()],
                ..Default::default()
            };
            analytics.cache.set_order_precomputed(
                ord,
                snap.orig_ids.clone(),
                snap.sim_time,
                snap.is_3d,
                true,
            );
        }
        sim.step(200).unwrap();
        assert_eq!(analytics.cache.order_history.len(), 5);

        // Scrub backward to frame 2 (sim_time = 2.0).
        seek_to_frame(&mut state, &sim, &mut analytics, 2);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Replay);

        // Simulate targeted order refresh arriving while in Replay mode.
        let earlier_ord = hive_analytics::OrderMetrics {
            psi6_global: 0.42,
            per_particle_psi6: vec![0.42; 12],
            ..Default::default()
        };
        analytics.cache.set_order_precomputed(
            earlier_ord,
            (0..12).collect(),
            2.0,
            false,
            AnalyticsController::is_live(&state),
        );
        assert!(
            (analytics.cache.order.as_ref().unwrap().psi6_global - 0.42).abs() < 1e-6,
            "displayed order metrics should update for the scrubbed frame"
        );
        assert_eq!(
            analytics.cache.order_history.len(),
            5,
            "backward scrubbing in replay must not clear order_history"
        );

        // Resuming live from frame 2 (sim_time = 2.0) truncates future samples.
        return_to_live(&mut state, &sim, &mut analytics);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(analytics.cache.order_history.len(), 3);
        assert!(analytics.cache.order_history.iter().all(|p| p[0] <= 2.0));
    }

    #[test]
    fn scrubbing_replay_frame_refreshes_materials_morphology() {
        let (mut state, sim, mut analytics) = setup();
        state.chrome.panels.inspector.open = true;
        state.chrome.right_tab = crate::app_state::RightTab::Analytics;
        analytics.attach_epoch(sim.sim_epoch().expect("sim_epoch"));

        let snap_10 = Arc::new(MockSimBackend::snapshot_for_config(
            &state.sim.effective_config,
            20,
            10,
        ));
        let snap_20 = Arc::new(MockSimBackend::snapshot_for_config(
            &state.sim.effective_config,
            20,
            20,
        ));
        analytics.history.push(snap_10);
        analytics.history.push(snap_20);

        seek_to_frame(&mut state, &sim, &mut analytics, 1);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            analytics.poll_async_readbacks_and_worker(&mut state, &sim);
            if analytics
                .cache
                .materials
                .as_ref()
                .is_some_and(|m| m.step == 10)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            analytics.cache.materials.as_ref().map(|m| m.step),
            Some(10),
            "scrubbing to historical frame 10 should refresh materials morphology to step 10"
        );
    }

    #[test]
    fn replay_speed_scales_tick_interval_and_loop_wraps_without_pausing() {
        assert_eq!(replay_tick_interval(1.0), REPLAY_TICK);
        assert_eq!(replay_tick_interval(2.0), REPLAY_TICK.div_f32(2.0));
        assert_eq!(replay_tick_interval(0.5), REPLAY_TICK.div_f32(0.5));
        assert_eq!(replay_tick_interval(0.0), REPLAY_TICK);
        assert_eq!(replay_tick_interval(f32::NAN), REPLAY_TICK);

        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 3);
        seek_to_frame(&mut state, &sim, &mut analytics, 0);
        state.sim.paused = false;
        state.sim.replay_speed = 0.5;
        state.sim.replay_loop = true;

        // At 0.5x speed, one base REPLAY_TICK is not enough to advance.
        analytics.last_replay_tick = Instant::now() - REPLAY_TICK;
        tick_replay(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 0);

        // Waiting the scaled interval advances frames 0 -> 1 -> 2.
        let slow_interval = replay_tick_interval(0.5);
        for expected in [1, 2] {
            analytics.last_replay_tick = Instant::now() - slow_interval;
            tick_replay(&mut state, &sim, &mut analytics);
            assert_eq!(analytics.history.cursor(), expected);
            assert!(!state.sim.paused);
        }

        // At the last frame with loop enabled, the next tick wraps to frame 0 without pausing.
        analytics.last_replay_tick = Instant::now() - slow_interval;
        tick_replay(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 0);
        assert!(!state.sim.paused);
        assert_eq!(sim.step_count().unwrap(), 0);
    }

    #[test]
    fn seek_to_time_jumps_to_nearest_buffered_frame_and_updates_active_time() {
        let (mut state, sim, mut analytics) = setup();
        let cfg = state.sim.effective_config.clone();
        for i in 1..=3u64 {
            let mut snap = MockSimBackend::snapshot_for_config(&cfg, 12, i * 50);
            snap.sim_time = i as f64 * 1.0;
            analytics.history.push(Arc::new(snap));
        }
        sim.step(150).unwrap();

        seek_to_time(&mut state, &sim, &mut analytics, 1.85);
        assert!(state.sim.paused);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Replay);
        assert_eq!(analytics.history.cursor(), 2);
        assert_eq!(sim.step_count().unwrap(), 100);
        assert_eq!(analytics.cache.active_sim_time, Some(2.0));
    }

    #[test]
    fn scrubbing_while_analytics_hidden_clears_stale_distributions() {
        let (mut state, sim, mut analytics) = setup();
        state.chrome.panels.inspector.open = false;
        state.chrome.right_tab = crate::app_state::RightTab::Visuals;
        push_frames(&state, &sim, &mut analytics, 3);
        assert!(analytics.cache.velocity_hist.is_some());
        assert!(analytics.cache.density.is_some());

        seek_to_frame(&mut state, &sim, &mut analytics, 1);

        assert!(analytics.cache.velocity_hist.is_none());
        assert!(analytics.cache.rdf.is_none());
        assert!(analytics.cache.density.is_none());
        assert!(analytics.cache.materials.is_none());
        assert!(
            !analytics.cache.thermo_history.is_empty(),
            "trajectory thermo series must remain intact"
        );
    }

    #[test]
    fn trajectory_exceeding_history_budget_is_rejected_without_mutating_run() {
        let (mut state, sim, mut analytics) = setup();
        let cfg = state.sim.effective_config.clone();
        analytics.history.set_max_bytes(4096);
        let before_len = analytics.history.len();

        let path = std::env::temp_dir().join(format!(
            "hive_replay_budget_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        for i in 0..4u64 {
            let snap = MockSimBackend::snapshot_for_config(&cfg, 100, i * 10);
            hive_analytics::write_extended_xyz(&path, &snap, &cfg, None, None, i > 0).unwrap();
        }

        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);
        // A previously accepted file must still be rejected if the user reduced the
        // history budget while the background worker was running.
        let prepared = prepare_trajectory_from_path(&path, 1024 * 1024, 64).unwrap();
        assert!(!commit_prepared_trajectory(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            prepared
        ));
        assert_eq!(sim.log_snapshot_reloads(), 0);
        assert_eq!(analytics.history.len(), before_len);
        let ok =
            load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);
        let _ = std::fs::remove_file(&path);

        assert!(!ok);
        assert_eq!(sim.log_snapshot_reloads(), 0);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(analytics.history.len(), before_len);
        assert_eq!(sim.log_snapshot().1, 0, "no reload on budget failure");
        assert_eq!(sim.log_snapshot_uploads(), 0);
        assert!(
            state
                .chrome
                .toasts
                .iter()
                .any(|t| t.kind == ToastKind::Error && t.text.contains("exceeds budget")),
            "expected budget error toast, got: {:?}",
            state
                .chrome
                .toasts
                .iter()
                .map(|t| (&t.kind, &t.text))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn replay_scrubbing_and_export_share_arc_pointers_with_history() {
        let (mut state, sim, mut analytics) = setup();
        push_frames(&state, &sim, &mut analytics, 4);
        let buffered = analytics.history.frames_vec();
        assert_eq!(buffered.len(), 4);

        // step_back shares Arc pointer with history and cached_snapshot
        step_back(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 2);
        assert!(Arc::ptr_eq(
            analytics.cached_snapshot.as_ref().unwrap(),
            &buffered[2]
        ));
        assert!(Arc::ptr_eq(
            &analytics.history.current().unwrap(),
            &buffered[2]
        ));

        // step_forward shares Arc pointer
        step_forward(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 3);
        assert!(Arc::ptr_eq(
            analytics.cached_snapshot.as_ref().unwrap(),
            &buffered[3]
        ));

        // seek_to_frame shares Arc pointer
        seek_to_frame(&mut state, &sim, &mut analytics, 0);
        assert_eq!(analytics.history.cursor(), 0);
        assert!(Arc::ptr_eq(
            analytics.cached_snapshot.as_ref().unwrap(),
            &buffered[0]
        ));

        // tick_replay shares Arc pointer
        state.sim.paused = false;
        analytics.last_replay_tick = Instant::now() - REPLAY_TICK;
        tick_replay(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 1);
        assert!(Arc::ptr_eq(
            analytics.cached_snapshot.as_ref().unwrap(),
            &buffered[1]
        ));

        // trajectory_frames_for_export shares Arc pointers for all buffered frames
        let exported = trajectory_frames_for_export(&mut state, &sim, &analytics).unwrap();
        assert_eq!(exported.len(), 4);
        for (exp, buf) in exported.iter().zip(&buffered) {
            assert!(Arc::ptr_eq(exp, buf));
        }

        // return_to_live shares Arc pointer with history and cached_snapshot
        return_to_live(&mut state, &sim, &mut analytics);
        assert_eq!(state.sim.playback_mode, PlaybackMode::Live);
        assert!(Arc::ptr_eq(
            analytics.cached_snapshot.as_ref().unwrap(),
            &buffered[1]
        ));
        assert!(Arc::ptr_eq(
            &analytics.history.current().unwrap(),
            &buffered[1]
        ));
    }
}
