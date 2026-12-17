use std::path::PathBuf;
use std::sync::Arc;

use hive_analytics::compute_thermo;
use hive_core::{ParticleSnapshot, PresetInfo, RuntimeOverrides};
use hive_gpu::{CameraPreset, GpuStatsOut};

use crate::analytics_worker::TargetedFlags;
use crate::app_state::StudioState;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
use crate::ui::i18n::{preset_text, Msg};
use crate::ui::toasts::ToastKind;

pub fn effective_overrides_for_gpu(state: &StudioState, step: u64) -> RuntimeOverrides {
    state.sim.effective_overrides_for_gpu(step)
}

pub fn sync_overrides_to_gpu(state: &mut StudioState, sim: &dyn SimulationBackend) {
    let step = match sim.step_count() {
        Ok(s) => s,
        Err(err) => {
            sim.report_lock_error(state, &err);
            return;
        }
    };
    let ov = effective_overrides_for_gpu(state, step);
    match sim.update_overrides(&ov) {
        Ok(Ok(())) => {
            state.sim.accept_overrides();
        }
        Ok(Err(err)) => {
            state.rollback_overrides();
            state.report_override_error(Msg::OverrideRejectedByEngine, &err.to_string());
        }
        Err(err) => {
            sim.report_lock_error(state, &err);
        }
    }
}

pub fn reload_simulation_from_yaml<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    yaml: &str,
    preset_id: Option<String>,
    file_path: Option<PathBuf>,
    reset_camera: bool,
) -> bool {
    let state = &mut session.state;
    let sim = &session.sim;
    let camera = &mut session.camera;
    let analytics = &mut session.analytics;
    let layout = session.panels.layout.as_ref();
    let lang = state.chrome.lang;
    match StudioState::from_yaml(yaml, preset_id, file_path, state.sim.seed, lang) {
        Ok(mut new_state) => {
            if !new_state.yaml_can_apply() {
                state.set_status(
                    format!(
                        "{}: {}",
                        lang.tr(Msg::FailedToLoadYaml),
                        invalid_config_message(&new_state)
                    ),
                    true,
                );
                return false;
            }
            // Reload from the new config first: if the GPU rejects it (limits, allocation),
            // the current simulation and interface state stay untouched.
            let (snap, stats) = match sim.reload_config(
                new_state.sim.effective_config(),
                &RuntimeOverrides::default(),
                new_state.sim.seed,
            ) {
                Ok(Ok(snap_stats)) => snap_stats,
                Ok(Err(err)) => {
                    state.set_status(format!("{}: {err:#}", lang.tr(Msg::FailedToLoadYaml)), true);
                    return false;
                }
                Err(err) => {
                    sim.report_lock_error(state, &err);
                    return false;
                }
            };
            state.carry_interface_to(&mut new_state);
            new_state.sim.accept_overrides();
            *state = new_state;
            restart_after_reload(state, sim, analytics, snap, stats);
            if reset_camera {
                camera.frame_camera(state, layout, CameraPreset::AutoFit, false);
                camera.pending_fit = true;
            }
            true
        }
        Err(err) => {
            state.set_status(format!("{}: {err}", lang.tr(Msg::FailedToLoadYaml)), true);
            false
        }
    }
}

/// One-line summary of a config's error-level validation messages.
pub fn invalid_config_message(state: &StudioState) -> String {
    state.yaml.invalid_config_message(state.chrome.lang)
}

/// Restarts analytics on a freshly (re)initialised simulation and moves the worker to the
/// simulation's new epoch so stale readbacks and results are dropped.
fn restart_after_reload(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    snap: ParticleSnapshot,
    stats: GpuStatsOut,
) {
    // A fresh run is live; `restart_analytics` starts its timeline over.
    state.sim.enter_live();
    let sim_epoch = match sim.sim_epoch() {
        Ok(epoch) => epoch,
        Err(err) => {
            sim.report_lock_error(state, &err);
            return;
        }
    };
    analytics.restart_analytics(state, Arc::new(snap), stats, sim_epoch);
}

pub fn load_preset<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    preset: &'static PresetInfo,
) {
    if !reload_simulation_from_yaml(
        session,
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        true,
    ) {
        return;
    }
    let lang = session.state.chrome.lang;
    let title = preset_text(lang, preset.id, preset.name, preset.summary).0;
    session.state.notify(
        format!("{}: {title}", lang.tr(Msg::Loaded)),
        ToastKind::Success,
    );
}

pub fn reset_simulation(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    // Reset is the recovery path from a poisoned engine lock: clear it, then reinitialise.
    sim.recover_from_poison();
    let cfg = state.sim.base_config().clone();
    let ov = effective_overrides_for_gpu(state, 0);
    match sim.reload_config(&cfg, &ov, state.sim.seed) {
        Ok(Err(err)) => {
            let lang = state.chrome.lang;
            state.set_status(format!("{}: {err:#}", lang.tr(Msg::ResetFailed)), true);
            return;
        }
        Ok(Ok((snap, stats))) => {
            state.sim.accept_overrides();
            state.runtime.clear_for_reset();
            let need_order = state.analytics.auto_order && snap.len() <= HEAVY_ANALYTICS_LIMIT;
            restart_after_reload(state, sim, analytics, snap, stats);
            if need_order {
                analytics.dispatch_targeted(
                    state,
                    sim,
                    TargetedFlags {
                        order: true,
                        ..Default::default()
                    },
                );
            }
        }
        Err(err) => {
            sim.report_lock_error(state, &err);
            return;
        }
    }
    let StudioState {
        sim: sim_cfg,
        tool,
        chrome,
        ..
    } = state;
    sim_cfg.annealing_stages_dirty = false;
    tool.reset_for_sim_reset();
    let msg = chrome.lang.tr(Msg::SimulationReset).to_string();
    chrome.set_status(msg, false);
}

pub fn step_once(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    // Replaying: "step" moves one buffered frame forward instead of advancing the GPU run.
    if state.sim.is_replaying() {
        replay::step_forward(state, sim, analytics);
        return;
    }
    let stepped = sim.step_once_with_snapshot(state.tool.selected_orig_id.is_some());
    // A failed readback keeps the last cached snapshot and statistics.
    if let Some((stats, snap)) = readback_or_report(state, sim, stepped) {
        let snap = Arc::new(snap);
        analytics.history.push(Arc::clone(&snap));
        analytics.last_stats = stats;
        analytics.cache.push_thermo(compute_thermo(
            &snap,
            state.sim.effective_config(),
            analytics.last_stats.sum_virial,
        ));
        analytics.cache.sample_msd(&snap);
        analytics.record_committed_step(snap.step);
        // Paused stepping refreshes the distributions, order and auto-DBSCAN as well.
        let targets = AnalyticsController::step_refresh_targets(state, snap.len());
        analytics.set_cached_snapshot(snap);
        analytics.dispatch_step_refresh(state, sim, targets);
    }
}
