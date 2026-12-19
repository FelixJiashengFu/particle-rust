//! Extended XYZ trajectory loading, hydration, GPU-first commit, and export helpers.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use hive_analytics::{
    hydrate_trajectory, read_extended_xyz_frames_with_budget, ConfigMismatchPolicy,
    HydratedTrajectory, TrajectoryHydrationOptions,
};
#[cfg(test)]
use hive_core::ParticleSnapshot;
use hive_core::{RuntimeOverrides, SimulationConfig};
use hive_gpu::CameraPreset;

use crate::app_state::StudioState;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
#[cfg(test)]
use crate::studio::sim_backend::readback_or_report;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::dock::StudioLayout;
use crate::ui::i18n::Msg;
use crate::ui::toasts::ToastKind;

/// Largest trajectory file the studio will load into memory.
pub const MAX_TRAJECTORY_BYTES: u64 = hive_analytics::MAX_TRAJECTORY_BYTES;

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
    config: Option<&SimulationConfig>,
    mismatch_policy: ConfigMismatchPolicy,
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
            config,
            config_mismatch_policy: mismatch_policy,
            thermo_capacity: Some(thermo_capacity),
            order_history_capacity: Some(1024),
            mixing_history_capacity: Some(1024),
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

/// Attaches a hydrated trajectory's frames, analytics series, camera framing, and load notice.
pub fn attach_hydrated_trajectory(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    analytics: &mut AnalyticsController,
    layout: Option<&StudioLayout>,
    path: &Path,
    hydrated: HydratedTrajectory,
) {
    let lang = state.chrome.lang;
    let frame_count = hydrated.frames.len();
    let used_fallback = hydrated.used_fallback_config;
    analytics.replay_temperature = Some(hydrated.first_temperature);
    let frames = analytics.cache.apply_hydrated_trajectory(hydrated);
    analytics.history.load_trajectory(frames);
    analytics.on_color_mode_changed(state, sim);

    camera.frame_camera(state, layout, CameraPreset::AutoFit, false);
    camera.pending_fit = true;
    let summary = format!(
        "{}: {} ({frame_count} {})",
        lang.tr(Msg::LoadedTrajectory),
        path.display(),
        lang.tr(Msg::Frames)
    );
    if used_fallback {
        let warn = format!("{summary} — {}", lang.tr(Msg::TrajectoryFallbackNoForces));
        state.notify(warn, ToastKind::Error);
    } else {
        state.notify(summary, ToastKind::Success);
    }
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
    let mut new_state = match StudioState::from_config(
        hydrated.config.clone(),
        Some(prepared.path.clone()),
        state.sim.seed,
        lang,
    ) {
        Ok(mut s) => {
            s.sim.used_fallback_config = hydrated.used_fallback_config;
            s
        }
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
    analytics.restart_analytics(state, first_frame, stats, sim_epoch);
    attach_hydrated_trajectory(
        state,
        sim,
        camera,
        analytics,
        layout,
        &prepared.path,
        hydrated,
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
    let active_config = (!state.sim.used_fallback_config).then(|| state.sim.effective_config());
    match prepare_trajectory_from_path(
        path,
        analytics.history.max_bytes(),
        analytics.cache.thermo_history.capacity(),
        active_config,
        ConfigMismatchPolicy::FallbackToSynthesized,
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
/// With an active-selection export scope, each frame is filtered by the CPU selection predicate.
#[cfg(test)]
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
        use crate::export_helpers::selection;
        if !selection::can_export(state, frames.iter().map(|f| f.len()).max().unwrap_or(0)) {
            return None;
        }
        frames = frames
            .into_iter()
            .map(|frame| Arc::new(selection::filtered_snapshot(state, &frame)))
            .collect();
    }
    Some(frames)
}
