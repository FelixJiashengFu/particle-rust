use std::path::PathBuf;
use std::sync::Arc;

use egui::{Key, Modifiers, ViewportCommand};
use hive_analytics::compute_thermo;
use hive_core::{ParticleSnapshot, PresetInfo, RuntimeOverrides, ValidationLevel};
use hive_gpu::{CameraPreset, GpuStatsOut};

use crate::actions::{CameraAction, StudioAction};
use crate::analytics_worker::TargetedFlags;
use crate::app_state::{InteractiveTool, RightTab, SingleKeyShortcutMode, StudioState};
use crate::config_io::read_yaml_file_bounded;
use crate::history::PlaybackMode;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::io_worker::DialogKind;
use crate::studio::panel_controller::PanelEvents;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::studio::viewport_controller::ViewportController;
use crate::ui::analytics_tab::{AnalyticsAction, HEAVY_ANALYTICS_LIMIT};
use crate::ui::i18n::{preset_text, studio_window_title, tool_label, Msg};
use crate::ui::panels::PanelId;
use crate::ui::themes::UiTone;
use crate::ui::toasts::ToastKind;

pub fn effective_overrides_for_gpu(state: &StudioState, step: u64) -> RuntimeOverrides {
    let mut ov = state.sim.overrides.clone();
    if !state.sim.annealing_enabled {
        if ov.sim.target_velocity.is_none() {
            ov.sim.target_velocity = Some(state.sim.base_config.simulation.target_velocity);
        }
        if ov.sim.target_velocity_strength.is_none() {
            ov.sim.target_velocity_strength =
                Some(state.sim.base_config.simulation.target_velocity_strength);
        }
    } else if state.sim.annealing_stages_dirty {
        if let Some((v2, strength, _, _)) = state.sim.effective_config.anneal_target_at_step(step) {
            if ov.sim.target_velocity.is_none() {
                ov.sim.target_velocity = Some(v2);
            }
            if ov.sim.target_velocity_strength.is_none() {
                ov.sim.target_velocity_strength = Some(strength);
            }
        }
    }
    ov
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
            state.sim.accepted_overrides = state.sim.overrides.clone();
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
                &new_state.sim.effective_config,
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
            new_state.sim.accepted_overrides = new_state.sim.overrides.clone();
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
    let errors: Vec<&str> = state
        .yaml
        .validation
        .iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .map(|m| m.message.as_str())
        .collect();
    format!(
        "{} ({}: {}): {}",
        state.chrome.lang.tr(Msg::InvalidSimulationConfig),
        state.chrome.lang.tr(Msg::Errors),
        errors.len(),
        errors.join("; ")
    )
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
    state.sim.playback_mode = PlaybackMode::Live;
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
    let cfg = state.sim.base_config.clone();
    let ov = effective_overrides_for_gpu(state, 0);
    match sim.reload_config(&cfg, &ov, state.sim.seed) {
        Ok(Err(err)) => {
            let lang = state.chrome.lang;
            state.set_status(format!("{}: {err:#}", lang.tr(Msg::ResetFailed)), true);
            return;
        }
        Ok(Ok((snap, stats))) => {
            state.sim.accepted_overrides = state.sim.overrides.clone();
            state.runtime.recording = None;
            state.runtime.gpu_fault = false;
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
    state.sim.annealing_stages_dirty = false;
    state.tool.selected_orig_id = None;
    state.tool.clear_brush_actuation();
    state.runtime.follow_selected = false;
    let msg = state.chrome.lang.tr(Msg::SimulationReset).to_string();
    state.set_status(msg, false);
}

pub fn step_once(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
) {
    // Replaying: "step" moves one buffered frame forward instead of advancing the GPU run.
    if state.sim.playback_mode == PlaybackMode::Replay {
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
            &state.sim.effective_config,
            analytics.last_stats.sum_virial,
        ));
        analytics.cache.sample_msd(&snap);
        let n_particles = snap.len();
        analytics.set_cached_snapshot(snap);
        // Paused stepping refreshes the distributions, order and auto-DBSCAN as well.
        let targets = AnalyticsController::step_refresh_targets(state, n_particles);
        analytics.dispatch_step_refresh(state, sim, targets);
    }
}

/// Selects the previous/next particle (wrapping) and queues a live readback for it.
pub fn cycle_particle(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    delta: i8,
) {
    if analytics
        .cached_snapshot
        .as_ref()
        .is_none_or(|snap| snap.orig_ids.is_empty())
    {
        if let Some(snap) = readback_or_report(state, sim, sim.readback_snapshot()) {
            analytics.set_cached_snapshot(Arc::new(snap));
        }
    }
    let vis = ViewportController::build_visual_options_for_state(
        state,
        1.0,
        None,
        analytics.cache.clusters.as_ref(),
    );
    let next = analytics.cached_snapshot.as_ref().and_then(|snap| {
        let clusters = analytics
            .cache
            .clusters
            .as_ref()
            .map(|c| c.assignments_by_orig_id.as_slice());
        let visible_ids: Vec<u32> = snap
            .orig_ids
            .iter()
            .enumerate()
            .filter_map(|(i, &oid)| {
                let order_val = analytics.cache.order_value_for(oid);
                vis.is_particle_visible_with_clusters(snap, i, order_val, clusters)
                    .then_some(oid)
            })
            .collect();
        cycle_particle_id(&visible_ids, state.tool.selected_orig_id, delta)
    });
    if next != state.tool.selected_orig_id {
        state.runtime.follow_selected = false;
        analytics.inspected_particle = None;
    }
    state.tool.selected_orig_id = next;
    if let Some(oid) = next {
        analytics.request_particle_readback(state, sim, oid);
    }
}

/// The panel that keyboard resize steps act on: the front panel if open, else the other one.
fn active_resize_panel(state: &StudioState, front_panel: PanelId) -> Option<PanelId> {
    if state.chrome.panels.get(front_panel).open {
        Some(front_panel)
    } else if state.chrome.panels.get(front_panel.other()).open {
        Some(front_panel.other())
    } else {
        None
    }
}

/// Steps through `orig_ids` with wrap-around from `current`.
fn cycle_particle_id(orig_ids: &[u32], current: Option<u32>, delta: i8) -> Option<u32> {
    if orig_ids.is_empty() || delta == 0 {
        return current.filter(|id| orig_ids.contains(id));
    }
    let len = orig_ids.len() as isize;
    let next_idx = match current.and_then(|id| orig_ids.iter().position(|&o| o == id)) {
        Some(idx) => (idx as isize + delta as isize).rem_euclid(len) as usize,
        None => {
            if delta > 0 {
                0
            } else {
                orig_ids.len() - 1
            }
        }
    };
    orig_ids.get(next_idx).copied()
}

/// Drag-and-drop and keyboard shortcuts.
pub fn process_global_inputs<B: SimulationBackend>(
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
) -> StudioAction {
    let lang = session.state.chrome.lang;
    let dropped: Vec<PathBuf> = ctx.input(|i| {
        i.raw
            .dropped_files
            .iter()
            .map(|f| f.path().to_path_buf())
            .collect()
    });
    if let Some(path) = dropped.into_iter().find(|p| {
        replay::is_trajectory_path(p)
            || p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("yml") || e.eq_ignore_ascii_case("yaml"))
    }) {
        if replay::is_trajectory_path(&path) {
            session
                .io
                .enqueue_trajectory_load(path, ctx, &mut session.state, &session.analytics);
        } else {
            match read_yaml_file_bounded(&path) {
                Ok(text) => {
                    if reload_simulation_from_yaml(session, &text, None, Some(path.clone()), true) {
                        session.io.invalidate_trajectory_loads();
                        session.state.notify(
                            format!("{}: {}", lang.tr(Msg::LoadedDropped), path.display()),
                            ToastKind::Success,
                        );
                    }
                }
                Err(e) => session
                    .state
                    .set_status(format!("{}: {e}", lang.tr(Msg::DropReadFailed)), true),
            }
        }
    }

    // Command shortcuts work even while a text field has focus and in every shortcut mode.
    let cmd = ctx.input_mut(match_command_shortcut);
    if !cmd.is_none() {
        return cmd;
    }
    if ctx.text_edit_focused() || session.palette.open {
        return StudioAction::None;
    }
    if session.state.runtime.help_open {
        let mode = session.state.chrome.single_key_shortcuts;
        let close_help = ctx.input(|i| matches_help_toggle(i, mode));
        return if close_help {
            StudioAction::ToggleHelp
        } else {
            StudioAction::None
        };
    }
    // A focused widget owns Space/Enter (buttons/toggles) and unmodified/Shift arrows (sliders).
    let widget_focused = ctx.memory(|m| m.focused().is_some());
    let mode = session.state.chrome.single_key_shortcuts;
    let is_3d = session
        .state
        .sim
        .effective_config
        .simulation
        .three_dimensions;
    let active_tool = session.state.tool.active_tool;
    let resize_target = active_resize_panel(&session.state, session.panels.front_panel);
    ctx.input(|i| {
        // Character keys go through the mode-aware matcher (WCAG 2.1.4) first, so in
        // `RequireAlt` mode Alt+<key> means the single-key shortcut.
        let single = match_single_key_shortcut(i, mode, widget_focused);
        if !single.is_none() {
            return single;
        }
        match_navigation_shortcut(i, is_3d, active_tool, widget_focused, resize_target)
    })
}

/// Non-character and modifier-based command shortcuts that remain active in every mode.
fn match_command_shortcut(i: &mut egui::InputState) -> StudioAction {
    if i.consume_key(Modifiers::COMMAND, Key::K) {
        StudioAction::OpenPalette
    } else if i.consume_key(Modifiers::COMMAND, Key::L) {
        StudioAction::OpenLab
    } else if i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::S) {
        StudioAction::SaveStudioScreenshot
    } else if i.consume_key(Modifiers::COMMAND, Key::S) {
        StudioAction::SaveYaml
    } else if i.consume_key(Modifiers::COMMAND, Key::O) {
        StudioAction::OpenYaml
    } else if i.consume_key(Modifiers::NONE, Key::F1) {
        StudioAction::ToggleHelp
    } else {
        StudioAction::None
    }
}

/// Arrow-key camera/reticle steps, roll, Enter brush actuation, and Alt-based panel resizing:
/// not character keys, so they stay active in every single-key shortcut mode.
fn match_navigation_shortcut(
    i: &egui::InputState,
    is_3d: bool,
    active_tool: InteractiveTool,
    widget_focused: bool,
    resize_target: Option<PanelId>,
) -> StudioAction {
    let shift_alt_only =
        i.modifiers.shift && i.modifiers.alt && !i.modifiers.ctrl && !i.modifiers.mac_cmd;
    if shift_alt_only {
        if i.key_pressed(Key::ArrowLeft) {
            return StudioAction::Camera(CameraAction::RollStep(-1));
        } else if i.key_pressed(Key::ArrowRight) {
            return StudioAction::Camera(CameraAction::RollStep(1));
        }
    }
    let alt_only =
        i.modifiers.alt && !i.modifiers.ctrl && !i.modifiers.shift && !i.modifiers.mac_cmd;
    if alt_only {
        if i.key_pressed(Key::ArrowLeft) {
            return resize_target.map_or(StudioAction::None, |id| {
                StudioAction::ResizePanel(id, -1, 0)
            });
        } else if i.key_pressed(Key::ArrowRight) {
            return resize_target
                .map_or(StudioAction::None, |id| StudioAction::ResizePanel(id, 1, 0));
        } else if i.key_pressed(Key::ArrowUp) {
            return resize_target
                .map_or(StudioAction::None, |id| StudioAction::ResizePanel(id, 0, 1));
        } else if i.key_pressed(Key::ArrowDown) {
            return resize_target.map_or(StudioAction::None, |id| {
                StudioAction::ResizePanel(id, 0, -1)
            });
        } else if i.key_pressed(Key::Comma) {
            return StudioAction::AdjustSplit(-1);
        } else if i.key_pressed(Key::Period) {
            return StudioAction::AdjustSplit(1);
        }
    }
    if widget_focused {
        return StudioAction::None;
    }
    if active_tool.is_brush() && i.key_pressed(Key::Enter) {
        if i.modifiers.shift_only() {
            return StudioAction::ToggleBrushLatch;
        } else if i.modifiers.is_none() {
            return StudioAction::ApplyBrushOnce;
        }
    }
    let arrow = if i.key_pressed(Key::ArrowLeft) {
        Some((-1, 0))
    } else if i.key_pressed(Key::ArrowRight) {
        Some((1, 0))
    } else if i.key_pressed(Key::ArrowUp) {
        Some((0, 1))
    } else if i.key_pressed(Key::ArrowDown) {
        Some((0, -1))
    } else {
        None
    };
    match arrow {
        Some((dx, dy)) if i.modifiers.shift_only() => {
            StudioAction::Camera(CameraAction::PanStep(dx, dy))
        }
        Some((dx, dy)) if i.modifiers.is_none() => {
            if active_tool.is_brush() {
                StudioAction::MoveBrushReticle(dx, dy)
            } else {
                StudioAction::Camera(if is_3d {
                    CameraAction::OrbitStep(dx, dy)
                } else {
                    CameraAction::PanStep(dx, dy)
                })
            }
        }
        _ => StudioAction::None,
    }
}

/// Mode-aware `?` help toggle matcher shared by open and closed states (WCAG 2.1.4).
fn matches_help_toggle(i: &egui::InputState, mode: SingleKeyShortcutMode) -> bool {
    match mode {
        SingleKeyShortcutMode::Enabled => {
            let no_other_mods = i.modifiers.matches_exact(Modifiers::NONE)
                || i.modifiers.matches_exact(Modifiers::SHIFT);
            no_other_mods
                && (i.key_pressed(Key::Questionmark)
                    || (i.modifiers.matches_exact(Modifiers::SHIFT) && i.key_pressed(Key::Slash))
                    || i.events
                        .iter()
                        .any(|e| matches!(e, egui::Event::Text(t) if t == "?")))
        }
        SingleKeyShortcutMode::RequireAlt => {
            let alt_only = i.modifiers.matches_exact(Modifiers::ALT);
            let alt_shift = i.modifiers.matches_exact(Modifiers::ALT | Modifiers::SHIFT);
            ((alt_only || alt_shift) && i.key_pressed(Key::Questionmark))
                || (alt_shift && i.key_pressed(Key::Slash))
        }
        SingleKeyShortcutMode::Disabled => false,
    }
}

/// Shared mode-aware matcher for all single-character shortcuts
/// (`1`-`8`, `?`, `Space`, `R`, `.`, `F`, `A`, `G`, `T`, `[`, `]`, `N`, `⇧N`, `+`, `-`).
fn match_single_key_shortcut(
    i: &egui::InputState,
    mode: SingleKeyShortcutMode,
    space_taken: bool,
) -> StudioAction {
    if mode == SingleKeyShortcutMode::Disabled {
        return StudioAction::None;
    }
    let required = match mode {
        SingleKeyShortcutMode::Enabled => Modifiers::NONE,
        SingleKeyShortcutMode::RequireAlt => Modifiers::ALT,
        SingleKeyShortcutMode::Disabled => unreachable!(),
    };
    let matches_key = |key: Key| i.modifiers.matches_exact(required) && i.key_pressed(key);
    let matches_shift_key =
        |key: Key| i.modifiers.matches_exact(required | Modifiers::SHIFT) && i.key_pressed(key);
    // `+` usually needs Shift, so zoom keys only require the mode's Alt and no Ctrl/Cmd.
    let zoom_mods_ok = !i.modifiers.ctrl && !i.modifiers.mac_cmd && i.modifiers.alt == required.alt;

    let tool_keys = [
        (Key::Num1, InteractiveTool::Orbit),
        (Key::Num2, InteractiveTool::Inspect),
        (Key::Num3, InteractiveTool::Attract),
        (Key::Num4, InteractiveTool::Repel),
        (Key::Num5, InteractiveTool::Vortex),
        (Key::Num6, InteractiveTool::Heat),
        (Key::Num7, InteractiveTool::Freeze),
        (Key::Num8, InteractiveTool::Spawn),
    ];
    if let Some(tool) = tool_keys
        .into_iter()
        .find_map(|(k, t)| matches_key(k).then_some(t))
    {
        return StudioAction::SetTool(tool);
    }

    let help = matches_help_toggle(i, mode);

    if help {
        StudioAction::ToggleHelp
    } else if matches_key(Key::Space) && !(mode == SingleKeyShortcutMode::Enabled && space_taken) {
        StudioAction::TogglePlay
    } else if matches_key(Key::R) {
        StudioAction::ResetSim
    } else if mode == SingleKeyShortcutMode::Enabled && matches_key(Key::Period) {
        // Alt+`.` stays "adjust split" in RequireAlt mode, so single-step is Enabled-only.
        StudioAction::StepOnce
    } else if mode == SingleKeyShortcutMode::Enabled && matches_key(Key::Comma) {
        // Alt+`,` stays "adjust split" in RequireAlt mode, so step-back is Enabled-only.
        StudioAction::StepBack
    } else if matches_key(Key::F) {
        StudioAction::Camera(CameraAction::Fit)
    } else if matches_key(Key::O) {
        StudioAction::Camera(CameraAction::ToggleOrthographic)
    } else if matches_key(Key::A) {
        StudioAction::ToggleAutoRotate
    } else if matches_key(Key::G) {
        StudioAction::ToggleFollow
    } else if matches_key(Key::T) {
        StudioAction::ToggleTone
    } else if matches_key(Key::OpenBracket) {
        StudioAction::ToggleLeft
    } else if matches_key(Key::CloseBracket) {
        StudioAction::ToggleRight
    } else if matches_key(Key::N) {
        StudioAction::CycleParticle(1)
    } else if matches_shift_key(Key::N) {
        StudioAction::CycleParticle(-1)
    } else if zoom_mods_ok && (i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals)) {
        StudioAction::Camera(CameraAction::ZoomStep(1))
    } else if zoom_mods_ok && i.key_pressed(Key::Minus) {
        StudioAction::Camera(CameraAction::ZoomStep(-1))
    } else {
        StudioAction::None
    }
}

pub fn apply_action<B: SimulationBackend>(
    ctx: &egui::Context,
    action: StudioAction,
    session: &mut StudioSession<B>,
) {
    match action {
        StudioAction::None => {}
        StudioAction::SetReplaySpeed(_)
        | StudioAction::ToggleReplayLoop
        | StudioAction::SetCaptureStride(_)
        | StudioAction::SetHistoryMaxBytes(_)
        | StudioAction::TogglePlay
        | StudioAction::StepOnce
        | StudioAction::StepBack
        | StudioAction::SeekFrame(_)
        | StudioAction::ReturnToLive
        | StudioAction::CycleParticle(_)
        | StudioAction::ResetSim
        | StudioAction::PassesChanged
        | StudioAction::SelectPreset(_) => apply_playback_action(action, session),
        StudioAction::OpenYaml
        | StudioAction::OpenTrajectory
        | StudioAction::SaveYaml
        | StudioAction::SavePng
        | StudioAction::SaveStudioScreenshot
        | StudioAction::ExportXyz
        | StudioAction::ExportCsv
        | StudioAction::ExportJson
        | StudioAction::ExportBundle
        | StudioAction::ExportTrajectoryXyz
        | StudioAction::ToggleRecording => apply_file_io_action(ctx, action, session),
        StudioAction::SetTool(_)
        | StudioAction::MoveBrushReticle(_, _)
        | StudioAction::CenterBrushReticle
        | StudioAction::ApplyBrushOnce
        | StudioAction::ToggleBrushLatch => apply_brush_action(ctx, action, session),
        StudioAction::ToggleLeft
        | StudioAction::ToggleRight
        | StudioAction::OpenPalette
        | StudioAction::ToggleHelp
        | StudioAction::OpenLab
        | StudioAction::OpenAppearance
        | StudioAction::ApplyLayout(_)
        | StudioAction::DockPanel(_, _)
        | StudioAction::ResizePanel(_, _, _)
        | StudioAction::ResetPanelSize(_)
        | StudioAction::AdjustSplit(_)
        | StudioAction::ResetSplit => apply_panel_layout_action(ctx, action, session),
        StudioAction::Camera(_)
        | StudioAction::ToggleLanguage
        | StudioAction::ToggleAutoRotate
        | StudioAction::ToggleFollow
        | StudioAction::ToggleTransparency
        | StudioAction::SetColorMode(_)
        | StudioAction::SetTheme(_)
        | StudioAction::ToggleTone
        | StudioAction::SetSingleKeyShortcutMode(_)
        | StudioAction::CycleSingleKeyShortcutMode => {
            apply_appearance_and_misc_action(ctx, action, session);
        }
    }
}

fn apply_playback_action<B: SimulationBackend>(
    action: StudioAction,
    session: &mut StudioSession<B>,
) {
    match action {
        StudioAction::SetReplaySpeed(speed) => {
            if speed.is_finite() && speed > 0.0 {
                session.state.sim.replay_speed = speed.clamp(0.1, 16.0);
            }
        }
        StudioAction::ToggleReplayLoop => {
            session.state.sim.replay_loop = !session.state.sim.replay_loop;
        }
        StudioAction::SetCaptureStride(stride) => {
            session.analytics.history.set_stride(stride);
        }
        StudioAction::SetHistoryMaxBytes(max_bytes) => {
            session.analytics.history.set_max_bytes(max_bytes);
        }
        StudioAction::TogglePlay => {
            replay::toggle_play(&mut session.state, &session.sim, &mut session.analytics)
        }
        StudioAction::StepOnce => {
            step_once(&mut session.state, &session.sim, &mut session.analytics)
        }
        StudioAction::StepBack => {
            replay::step_back(&mut session.state, &session.sim, &mut session.analytics)
        }
        StudioAction::SeekFrame(idx) => replay::seek_to_frame(
            &mut session.state,
            &session.sim,
            &mut session.analytics,
            idx,
        ),
        StudioAction::ReturnToLive => {
            replay::return_to_live(&mut session.state, &session.sim, &mut session.analytics)
        }
        StudioAction::CycleParticle(delta) => cycle_particle(
            &mut session.state,
            &session.sim,
            &mut session.analytics,
            delta,
        ),
        StudioAction::ResetSim => {
            reset_simulation(&mut session.state, &session.sim, &mut session.analytics);
            session.io.invalidate_trajectory_loads();
        }
        StudioAction::PassesChanged => sync_overrides_to_gpu(&mut session.state, &session.sim),
        StudioAction::SelectPreset(p) => {
            load_preset(session, p);
            session.io.invalidate_trajectory_loads();
        }
        _ => {}
    }
}

fn apply_file_io_action<B: SimulationBackend>(
    ctx: &egui::Context,
    action: StudioAction,
    session: &mut StudioSession<B>,
) {
    let lang = session.state.chrome.lang;
    let dialog_kind = match action {
        StudioAction::OpenYaml => Some(DialogKind::OpenYaml),
        StudioAction::OpenTrajectory => Some(DialogKind::OpenTrajectory),
        StudioAction::SaveYaml => Some(DialogKind::SaveYaml),
        StudioAction::SavePng => Some(DialogKind::SavePng),
        StudioAction::SaveStudioScreenshot => Some(DialogKind::SaveStudioScreenshot),
        StudioAction::ExportXyz => Some(DialogKind::ExportXyz),
        StudioAction::ExportCsv => Some(DialogKind::ExportCsv),
        StudioAction::ExportJson => Some(DialogKind::ExportJson),
        StudioAction::ExportBundle => Some(DialogKind::ExportBundle),
        StudioAction::ExportTrajectoryXyz => Some(DialogKind::ExportTrajectoryXyz),
        StudioAction::ToggleRecording => {
            session.io.toggle_recording(&mut session.state, ctx);
            None
        }
        _ => None,
    };
    if let Some(kind) = dialog_kind {
        session.io.open_dialog(kind, ctx, lang);
    }
}

fn apply_brush_action<B: SimulationBackend>(
    ctx: &egui::Context,
    action: StudioAction,
    session: &mut StudioSession<B>,
) {
    let lang = session.state.chrome.lang;
    match action {
        StudioAction::SetTool(t) => {
            if t != session.state.tool.active_tool {
                session.state.tool.clear_brush_actuation();
            }
            session.state.tool.active_tool = t;
        }
        StudioAction::MoveBrushReticle(dx, dy) => {
            const BRUSH_RETICLE_STEP_UV: f32 = 0.05;
            session.state.tool.brush_cursor_uv[0] = (session.state.tool.brush_cursor_uv[0]
                + f32::from(dx) * BRUSH_RETICLE_STEP_UV)
                .clamp(0.0, 1.0);
            session.state.tool.brush_cursor_uv[1] = (session.state.tool.brush_cursor_uv[1]
                - f32::from(dy) * BRUSH_RETICLE_STEP_UV)
                .clamp(0.0, 1.0);
            ctx.request_repaint();
        }
        StudioAction::CenterBrushReticle => {
            session.state.tool.brush_cursor_uv = [0.5, 0.5];
            ctx.request_repaint();
        }
        StudioAction::ApplyBrushOnce => {
            const FORCE_BRUSH_PULSE_FRAMES: u8 = 6;
            if session.state.tool.active_tool.is_brush() {
                if session.state.tool.active_tool == InteractiveTool::Spawn {
                    session.state.tool.brush_pulse_frames = 1;
                } else {
                    session.state.tool.brush_pulse_frames = session
                        .state
                        .tool
                        .brush_pulse_frames
                        .max(FORCE_BRUSH_PULSE_FRAMES);
                }
                ctx.request_repaint();
            }
        }
        StudioAction::ToggleBrushLatch => {
            if session.state.tool.active_tool.is_brush()
                && session.state.tool.active_tool != InteractiveTool::Spawn
            {
                session.state.tool.brush_latched = !session.state.tool.brush_latched;
                let status = if session.state.tool.brush_latched {
                    lang.tr(Msg::BrushHeld)
                } else {
                    lang.tr(Msg::BrushReleased)
                };
                session.state.notify(
                    format!(
                        "{}: {status}",
                        tool_label(lang, session.state.tool.active_tool)
                    ),
                    ToastKind::Info,
                );
                ctx.request_repaint();
            } else {
                session.state.tool.brush_latched = false;
            }
        }
        _ => {}
    }
}

fn apply_panel_layout_action<B: SimulationBackend>(
    ctx: &egui::Context,
    action: StudioAction,
    session: &mut StudioSession<B>,
) {
    let layout = session.panels.layout;
    match action {
        StudioAction::ToggleLeft => session.state.chrome.panels.toggle(PanelId::Workbench),
        StudioAction::ToggleRight => {
            session.state.chrome.panels.toggle(PanelId::Inspector);
            session
                .analytics
                .refresh_if_stale(&mut session.state, &session.sim);
        }
        StudioAction::OpenPalette => {
            if session.palette.open {
                session.palette.close(ctx);
            } else {
                session.state.tool.clear_brush_actuation();
                if session.state.runtime.help_open {
                    session.state.runtime.help_open = false;
                    session.help_focus.on_close(ctx);
                }
                session.palette.open(ctx);
            }
        }
        StudioAction::ToggleHelp => {
            if session.state.runtime.help_open {
                session.state.runtime.help_open = false;
                session.help_focus.on_close(ctx);
            } else {
                session.state.tool.clear_brush_actuation();
                if session.palette.open {
                    session.palette.close(ctx);
                }
                session.state.runtime.help_open = true;
                session.help_focus.on_open(ctx);
            }
        }
        StudioAction::OpenLab => {
            session.state.tool.clear_brush_actuation();
            if session.state.runtime.recording.is_some() {
                session.io.stop_recording(&mut session.state);
            }
            session.state.runtime.lab_open = true;
            ctx.request_repaint();
        }
        StudioAction::OpenAppearance => {
            let p = session.state.chrome.panels.get_mut(PanelId::Inspector);
            let was_open = p.open;
            p.open = true;
            session.panels.front_panel = PanelId::Inspector;
            if was_open && session.state.chrome.right_tab == RightTab::Appearance {
                session.state.chrome.right_tab = RightTab::Visuals;
            } else {
                session.state.chrome.right_tab = RightTab::Appearance;
            }
        }
        StudioAction::ApplyLayout(preset) => {
            session.state.chrome.panels.apply_preset(preset);
            session.panels.clear_drag();
            session
                .analytics
                .refresh_if_stale(&mut session.state, &session.sim);
        }
        StudioAction::DockPanel(id, side) => {
            if let Some(layout) = layout {
                session
                    .panels
                    .dock_panel(&mut session.state, id, side, &layout);
            } else {
                session.state.chrome.panels.dock(id, side, None);
            }
            session.panels.front_panel = id;
        }
        StudioAction::ResizePanel(id, dw, dh) => {
            session.state.chrome.panels.resize_step(id, dw, dh);
        }
        StudioAction::ResetPanelSize(id) => {
            session.state.chrome.panels.reset_panel_size(id);
        }
        StudioAction::AdjustSplit(delta) => {
            session.state.chrome.panels.adjust_split(delta);
        }
        StudioAction::ResetSplit => {
            session.state.chrome.panels.reset_split();
        }
        _ => {}
    }
}

fn apply_appearance_and_misc_action<B: SimulationBackend>(
    ctx: &egui::Context,
    action: StudioAction,
    session: &mut StudioSession<B>,
) {
    let lang = session.state.chrome.lang;
    let layout = session.panels.layout;
    match action {
        StudioAction::Camera(cam) => {
            session
                .camera
                .handle_camera_action(&mut session.state, layout.as_ref(), cam);
        }
        StudioAction::ToggleLanguage => {
            session.state.chrome.lang = session.state.chrome.lang.toggle();
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(session.state.chrome.lang).to_string(),
            ));
        }
        StudioAction::ToggleAutoRotate => {
            session.state.chrome.auto_rotate = !session.state.chrome.auto_rotate;
            if session.state.chrome.auto_rotate
                && !session
                    .state
                    .sim
                    .effective_config
                    .simulation
                    .three_dimensions
            {
                session
                    .state
                    .notify(lang.tr(Msg::AutoRotateTurns3dScenesOnly), ToastKind::Info);
            }
        }
        StudioAction::ToggleFollow => {
            if session.state.tool.selected_orig_id.is_some() {
                session.state.runtime.follow_selected = !session.state.runtime.follow_selected;
            } else {
                session.state.runtime.follow_selected = false;
                session
                    .state
                    .notify(lang.tr(Msg::ClickAParticleFirst), ToastKind::Info);
            }
        }
        StudioAction::ToggleTransparency => {
            session.state.chrome.glass.transparency = !session.state.chrome.glass.transparency;
        }
        StudioAction::SetColorMode(mode) => {
            session.state.visuals.color_mode = mode;
            session
                .analytics
                .on_color_mode_changed(&mut session.state, &session.sim);
        }
        StudioAction::SetTheme(t) => {
            session.state.appearance.theme_id = t.id.to_string();
            session.state.notify(
                format!("{}: {}", lang.tr(Msg::Theme), t.name(lang)),
                ToastKind::Info,
            );
        }
        StudioAction::ToggleTone => {
            session.state.appearance.tone = if session.state.appearance.is_dark() {
                UiTone::Light
            } else {
                UiTone::Dark
            };
        }
        StudioAction::SetSingleKeyShortcutMode(mode) => {
            session.state.chrome.single_key_shortcuts = mode;
            session.state.notify(
                format!("{}: {}", lang.tr(Msg::SingleKeyShortcuts), mode.label(lang)),
                ToastKind::Info,
            );
        }
        StudioAction::CycleSingleKeyShortcutMode => {
            let next = session.state.chrome.single_key_shortcuts.cycle();
            session.state.chrome.single_key_shortcuts = next;
            session.state.notify(
                format!("{}: {}", lang.tr(Msg::SingleKeyShortcuts), next.label(lang)),
                ToastKind::Info,
            );
        }
        _ => {}
    }
}

pub fn apply_panel_events<B: SimulationBackend>(
    ctx: &egui::Context,
    events: PanelEvents,
    session: &mut StudioSession<B>,
) {
    if let Some(p) = events.load_preset {
        load_preset(session, p);
        session.io.invalidate_trajectory_loads();
    }
    if events.sync_overrides {
        sync_overrides_to_gpu(&mut session.state, &session.sim);
    }
    if events.hot_reload_yaml && session.state.yaml_can_apply() {
        let yaml = session.state.yaml.text.clone();
        let file = session.state.sim.active_file_path.clone();
        let reloaded = reload_simulation_from_yaml(session, &yaml, None, file, false);
        if reloaded {
            session.io.invalidate_trajectory_loads();
            let msg = session
                .state
                .chrome
                .lang
                .tr(Msg::HotReloadedYamlConfiguration)
                .to_string();
            session.state.notify(msg, ToastKind::Success);
        }
    }
    if events.open_yaml_dialog {
        session
            .io
            .open_dialog(DialogKind::OpenYaml, ctx, session.state.chrome.lang);
    }
    if events.save_yaml_dialog {
        session
            .io
            .open_dialog(DialogKind::SaveYaml, ctx, session.state.chrome.lang);
    }
    if events.color_mode_changed {
        session
            .analytics
            .on_color_mode_changed(&mut session.state, &session.sim);
    }
    let state = &mut session.state;
    let sim = &session.sim;
    let analytics = &mut session.analytics;
    let io = &mut session.io;
    if events.filter_needs_clusters || events.filter_needs_order {
        analytics.on_filter_analytics_needed(
            state,
            sim,
            events.filter_needs_clusters,
            events.filter_needs_order,
        );
    }
    if events.analytics_became_visible {
        analytics.refresh_if_stale(state, sim);
    }
    match events.analytics_action {
        AnalyticsAction::SeekTime(time) => replay::seek_to_time(state, sim, analytics, time),
        other => {
            if let Some(kind) = analytics.handle_analytics_action(state, sim, other) {
                if io.open_dialog(kind, ctx, state.chrome.lang)
                    && kind == DialogKind::ExportMaterialsCsv
                {
                    io.materials_to_export = analytics.cache.materials.clone();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::choices::ColorModeChoice;
    use crate::studio::camera_controller::CameraController;
    use crate::studio::io_worker::IoWorker;
    use crate::studio::panel_controller::PanelController;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;
    use crate::ui::palette::{ModalFocusState, PaletteState};
    use hive_core::builtin_presets;
    use hive_gpu::GpuStatsOut;

    fn make_harness() -> StudioSession<MockSimBackend> {
        let preset = &builtin_presets()[0];
        let state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::En,
        )
        .expect("state");
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 10, 0);
        let sim = MockSimBackend::new(snap.clone());
        let is_3d = state.sim.effective_config.simulation.three_dimensions;
        let box_arr = state.sim.effective_config.simulation.size.as_array(is_3d);
        let camera = CameraController::new(box_arr, is_3d);
        let panels = PanelController::default();
        let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let io = IoWorker::new();
        let palette = PaletteState::default();
        let help_focus = ModalFocusState::default();
        StudioSession {
            sim,
            state,
            camera,
            panels,
            analytics,
            io,
            palette,
            help_focus,
        }
    }

    #[test]
    fn cycle_particle_id_wraps_forward_and_backward() {
        let ids = [10, 20, 30];
        assert_eq!(cycle_particle_id(&[], None, 1), None);
        assert_eq!(cycle_particle_id(&ids, None, 1), Some(10));
        assert_eq!(cycle_particle_id(&ids, None, -1), Some(30));
        assert_eq!(cycle_particle_id(&ids, Some(10), 1), Some(20));
        assert_eq!(cycle_particle_id(&ids, Some(30), 1), Some(10));
        assert_eq!(cycle_particle_id(&ids, Some(10), -1), Some(30));
        // Stale id not in snapshot resets cleanly to first/last.
        assert_eq!(cycle_particle_id(&ids, Some(999), 1), Some(10));
        assert_eq!(cycle_particle_id(&ids, Some(999), -1), Some(30));
    }

    #[test]
    fn cycle_particle_visits_only_visible_particles_and_returns_none_when_all_filtered() {
        let StudioSession {
            mut state,
            sim,
            mut analytics,
            ..
        } = make_harness();
        let snap = ParticleSnapshot {
            step: 0,
            sim_time: 0.0,
            box_size: [100.0, 100.0, 100.0],
            is_3d: true,
            boundary: hive_core::BoundaryMode::Periodic,
            positions: vec![[10.0, 10.0, 10.0], [20.0, 10.0, 10.0], [80.0, 10.0, 10.0]],
            unwrapped_positions: vec![[10.0, 10.0, 10.0], [20.0, 10.0, 10.0], [80.0, 10.0, 10.0]],
            velocities: vec![[1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            forces: vec![[0.0; 3]; 3],
            potential_energies: vec![0.0; 3],
            local_counts: vec![0.0; 3],
            types: vec![0, 0, 1],
            orig_ids: vec![100, 200, 300],
            species_names: vec!["A".into(), "B".into()].into(),
            species_radii: vec![1.0, 1.0].into(),
            species_masses: vec![1.0, 1.0].into(),
            cluster_ids: Some(vec![0, 1, u32::MAX]),
        };
        analytics.set_cached_snapshot(Arc::new(snap));

        // Hide species 1 (300) and filter speed to [3.0, 7.0] (hides 100) -> only 200 is visible.
        state.filters.species_visibility_mask &= !(1u64 << 1);
        state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Hide;
        state.filters.scalar_filter_metric = ColorModeChoice::Speed;
        state.filters.scalar_filter_min = 3.0;
        state.filters.scalar_filter_max = 7.0;

        cycle_particle(&mut state, &sim, &mut analytics, 1);
        assert_eq!(state.tool.selected_orig_id, Some(200));
        cycle_particle(&mut state, &sim, &mut analytics, 1);
        assert_eq!(state.tool.selected_orig_id, Some(200));

        // Filter out all particles -> returns None.
        state.filters.isolate_cluster_id = Some(99);
        cycle_particle(&mut state, &sim, &mut analytics, 1);
        assert_eq!(state.tool.selected_orig_id, None);
    }

    #[test]
    fn apply_action_dispatches_play_step_tool_and_color_mode() {
        let ctx = egui::Context::default();
        let mut session = make_harness();

        assert!(!session.state.sim.paused);
        apply_action(&ctx, StudioAction::TogglePlay, &mut session);
        assert!(session.state.sim.paused);

        apply_action(&ctx, StudioAction::StepOnce, &mut session);
        apply_action(
            &ctx,
            StudioAction::SetTool(InteractiveTool::Vortex),
            &mut session,
        );
        apply_action(
            &ctx,
            StudioAction::SetColorMode(ColorModeChoice::Order),
            &mut session,
        );

        assert_eq!(session.state.tool.active_tool, InteractiveTool::Vortex);
        assert_eq!(session.state.visuals.color_mode, ColorModeChoice::Order);
        // Order colouring is computed on the background worker and uploaded once it lands.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while session.sim.log_snapshot().2 == 0 && std::time::Instant::now() < deadline {
            session
                .analytics
                .poll_async_readbacks_and_worker(&mut session.state, &session.sim);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let (steps, _, order_uploads, _, _) = session.sim.log_snapshot();
        assert_eq!(steps, vec![1]);
        assert_eq!(order_uploads, 1);
    }

    #[test]
    fn reload_yaml_and_reset_simulation_work_without_gpu() {
        let ctx = egui::Context::default();
        let mut session = make_harness();

        // Reload valid preset YAML carries interface state and reloads backend.
        session.state.chrome.panels.workbench.width = 333.0;
        session.state.filters.range_lock = true;
        session.state.filters.species_visibility_mask = 1;
        let next_preset = &builtin_presets()[1];
        reload_simulation_from_yaml(
            &mut session,
            next_preset.yaml,
            Some(next_preset.id.to_string()),
            None,
            true,
        );
        assert_eq!(
            session.state.sim.active_preset_id.as_deref(),
            Some(next_preset.id)
        );
        assert_eq!(session.state.chrome.panels.workbench.width, 333.0);
        assert!(!session.state.filters.range_lock);
        assert_eq!(session.state.filters.species_visibility_mask, u64::MAX);
        assert!(session.camera.pending_fit);

        // Reload invalid YAML leaves state intact and reports error toast.
        let toasts_before = session.state.chrome.toasts.len();
        reload_simulation_from_yaml(&mut session, "not: [valid: yaml", None, None, false);
        assert_eq!(session.state.chrome.toasts.len(), toasts_before + 1);
        assert_eq!(
            session.state.sim.active_preset_id.as_deref(),
            Some(next_preset.id)
        );

        // Reset clears selection and reloads backend.
        session.state.tool.selected_orig_id = Some(3);
        session.state.runtime.follow_selected = true;
        apply_action(&ctx, StudioAction::ResetSim, &mut session);
        assert!(session.state.tool.selected_orig_id.is_none());
        assert!(!session.state.runtime.follow_selected);
        let (_, reloads, _, _, _) = session.sim.log_snapshot();
        assert_eq!(reloads, 2);
    }

    #[test]
    fn failed_preset_reload_preserves_the_displayed_simulation() {
        let mut session = make_harness();
        session.sim = session.sim.with_poisoned(true);
        let previous = session.state.sim.active_preset_id.clone();
        load_preset(&mut session, &builtin_presets()[1]);
        assert_eq!(session.state.sim.active_preset_id, previous);
        assert!(session.state.runtime.gpu_fault);
        assert!(session
            .state
            .chrome
            .toasts
            .iter()
            .all(|toast| toast.kind != ToastKind::Success));
    }

    #[test]
    fn poisoned_backend_reports_error_toast_and_reset_recovers() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 6, 0);
        let sim = MockSimBackend::new(snap.clone()).with_poisoned(true);
        let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());

        step_once(&mut state, &sim, &mut analytics);
        assert!(
            state
                .chrome
                .toasts
                .iter()
                .any(|t| t.kind == ToastKind::Error),
            "expected an error toast when backend reports lock poison"
        );
        assert!(state.runtime.gpu_fault);

        // Reset is the recovery path: it clears the poison and reinitialises the engine.
        reset_simulation(&mut state, &sim, &mut analytics);
        assert!(!state.runtime.gpu_fault);
        assert!(sim.step_count().is_ok());
    }

    fn key_raw_input(key: Key, modifiers: Modifiers) -> (egui::RawInput, Modifiers) {
        (
            egui::RawInput {
                events: vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                }],
                ..Default::default()
            },
            modifiers,
        )
    }

    fn run_single_key(
        (raw, modifiers): (egui::RawInput, Modifiers),
        mode: SingleKeyShortcutMode,
        space_taken: bool,
    ) -> StudioAction {
        let ctx = egui::Context::default();
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let action = ctx.input(|i| match_single_key_shortcut(i, mode, space_taken));
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        action
    }

    fn run_command_key((raw, modifiers): (egui::RawInput, Modifiers)) -> StudioAction {
        let ctx = egui::Context::default();
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let action = ctx.input_mut(match_command_shortcut);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        action
    }

    fn action_discriminant(action: StudioAction) -> &'static str {
        match action {
            StudioAction::None => "None",
            StudioAction::TogglePlay => "TogglePlay",
            StudioAction::StepOnce => "StepOnce",
            StudioAction::StepBack => "StepBack",
            StudioAction::ResetSim => "ResetSim",
            StudioAction::SetTool(InteractiveTool::Orbit) => "Tool1",
            StudioAction::SetTool(InteractiveTool::Inspect) => "Tool2",
            StudioAction::SetTool(InteractiveTool::Attract) => "Tool3",
            StudioAction::SetTool(InteractiveTool::Repel) => "Tool4",
            StudioAction::SetTool(InteractiveTool::Vortex) => "Tool5",
            StudioAction::SetTool(InteractiveTool::Heat) => "Tool6",
            StudioAction::SetTool(InteractiveTool::Freeze) => "Tool7",
            StudioAction::SetTool(InteractiveTool::Spawn) => "Tool8",
            StudioAction::ToggleHelp => "ToggleHelp",
            StudioAction::Camera(CameraAction::Fit) => "Fit",
            StudioAction::ToggleAutoRotate => "ToggleAutoRotate",
            StudioAction::ToggleFollow => "ToggleFollow",
            StudioAction::ToggleTone => "ToggleTone",
            StudioAction::ToggleLeft => "ToggleLeft",
            StudioAction::ToggleRight => "ToggleRight",
            StudioAction::OpenPalette => "OpenPalette",
            StudioAction::OpenLab => "OpenLab",
            StudioAction::OpenYaml => "OpenYaml",
            StudioAction::SaveYaml => "SaveYaml",
            StudioAction::SaveStudioScreenshot => "SaveStudioScreenshot",
            _ => "Other",
        }
    }

    #[test]
    fn comma_steps_back_only_in_enabled_mode_and_leaves_alt_comma_to_the_split_adjust() {
        let comma = |mods| key_raw_input(Key::Comma, mods);
        assert_eq!(
            action_discriminant(run_single_key(
                comma(Modifiers::NONE),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "StepBack"
        );
        for extra in [Modifiers::CTRL, Modifiers::SHIFT] {
            assert_eq!(
                action_discriminant(run_single_key(
                    comma(extra),
                    SingleKeyShortcutMode::Enabled,
                    false
                )),
                "None"
            );
        }
        // RequireAlt: Alt+, is the existing "adjust split" shortcut; it must not be shadowed.
        assert_eq!(
            action_discriminant(run_single_key(
                comma(Modifiers::ALT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                comma(Modifiers::NONE),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None"
        );
    }

    #[test]
    fn period_steps_once_only_in_enabled_mode_and_leaves_alt_period_to_the_split_adjust() {
        let period = |mods| key_raw_input(Key::Period, mods);
        assert_eq!(
            action_discriminant(run_single_key(
                period(Modifiers::NONE),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "StepOnce"
        );
        for extra in [Modifiers::CTRL, Modifiers::SHIFT] {
            assert_eq!(
                action_discriminant(run_single_key(
                    period(extra),
                    SingleKeyShortcutMode::Enabled,
                    false
                )),
                "None"
            );
        }
        // RequireAlt: Alt+. is the existing "adjust split" shortcut; it must not be shadowed.
        assert_eq!(
            action_discriminant(run_single_key(
                period(Modifiers::ALT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                period(Modifiers::NONE),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None"
        );
    }

    #[test]
    fn all_18_single_key_shortcuts_respect_mode_and_exact_modifiers() {
        let bindings: [(Key, &str); 16] = [
            (Key::Num1, "Tool1"),
            (Key::Num2, "Tool2"),
            (Key::Num3, "Tool3"),
            (Key::Num4, "Tool4"),
            (Key::Num5, "Tool5"),
            (Key::Num6, "Tool6"),
            (Key::Num7, "Tool7"),
            (Key::Num8, "Tool8"),
            (Key::Space, "TogglePlay"),
            (Key::R, "ResetSim"),
            (Key::F, "Fit"),
            (Key::A, "ToggleAutoRotate"),
            (Key::G, "ToggleFollow"),
            (Key::T, "ToggleTone"),
            (Key::OpenBracket, "ToggleLeft"),
            (Key::CloseBracket, "ToggleRight"),
        ];

        for (key, expected) in bindings {
            // Enabled: unmodified fires; Alt / Ctrl / Shift do not.
            assert_eq!(
                action_discriminant(run_single_key(
                    key_raw_input(key, Modifiers::NONE),
                    SingleKeyShortcutMode::Enabled,
                    false
                )),
                expected,
                "{key:?} should fire in Enabled mode"
            );
            for extra in [Modifiers::ALT, Modifiers::CTRL, Modifiers::SHIFT] {
                assert_eq!(
                    action_discriminant(run_single_key(
                        key_raw_input(key, extra),
                        SingleKeyShortcutMode::Enabled,
                        false
                    )),
                    "None",
                    "{key:?} with {extra:?} must not fire in Enabled mode"
                );
            }

            // RequireAlt: Alt fires; unmodified / Ctrl+Alt / Alt+Shift do not.
            assert_eq!(
                action_discriminant(run_single_key(
                    key_raw_input(key, Modifiers::ALT),
                    SingleKeyShortcutMode::RequireAlt,
                    false
                )),
                expected,
                "Alt+{key:?} should fire in RequireAlt mode"
            );
            for wrong in [
                Modifiers::NONE,
                Modifiers::CTRL,
                Modifiers::ALT | Modifiers::CTRL,
                Modifiers::ALT | Modifiers::SHIFT,
            ] {
                assert_eq!(
                    action_discriminant(run_single_key(
                        key_raw_input(key, wrong),
                        SingleKeyShortcutMode::RequireAlt,
                        false
                    )),
                    "None",
                    "{key:?} with {wrong:?} must not fire in RequireAlt mode"
                );
            }

            // Disabled: neither unmodified nor Alt fires.
            assert_eq!(
                action_discriminant(run_single_key(
                    key_raw_input(key, Modifiers::NONE),
                    SingleKeyShortcutMode::Disabled,
                    false
                )),
                "None",
                "{key:?} must not fire in Disabled mode"
            );
            assert_eq!(
                action_discriminant(run_single_key(
                    key_raw_input(key, Modifiers::ALT),
                    SingleKeyShortcutMode::Disabled,
                    false
                )),
                "None",
                "Alt+{key:?} must not fire in Disabled mode"
            );
        }

        // Focused button suppresses Space in Enabled mode, but not Alt+Space in RequireAlt.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Space, Modifiers::NONE),
                SingleKeyShortcutMode::Enabled,
                true
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Space, Modifiers::ALT),
                SingleKeyShortcutMode::RequireAlt,
                true
            )),
            "TogglePlay"
        );
    }

    #[test]
    fn question_mark_shortcut_handles_shift_and_modifiers_across_modes() {
        let text_question = |modifiers: Modifiers| {
            (
                egui::RawInput {
                    events: vec![egui::Event::Text("?".to_string())],
                    ..Default::default()
                },
                modifiers,
            )
        };

        // Enabled: plain/shifted ? works; Ctrl+? and Alt+? do not.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Questionmark, Modifiers::SHIFT),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "ToggleHelp"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Slash, Modifiers::SHIFT),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "ToggleHelp"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                text_question(Modifiers::SHIFT),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "ToggleHelp"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                text_question(Modifiers::CTRL),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Questionmark, Modifiers::ALT),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "None"
        );

        // RequireAlt: Alt+? and Alt+Shift+/ work without Event::Text("?"); plain ? and Alt+/ do not.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Questionmark, Modifiers::ALT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "ToggleHelp"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Questionmark, Modifiers::ALT | Modifiers::SHIFT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "ToggleHelp"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Slash, Modifiers::ALT | Modifiers::SHIFT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "ToggleHelp"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Slash, Modifiers::ALT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                text_question(Modifiers::SHIFT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            "None"
        );

        // Disabled: none of the ? combinations fire.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Questionmark, Modifiers::SHIFT),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Questionmark, Modifiers::ALT),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(Key::Slash, Modifiers::ALT | Modifiers::SHIFT),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None"
        );
    }

    #[test]
    fn command_shortcuts_remain_active_regardless_of_single_key_mode() {
        assert_eq!(
            action_discriminant(run_command_key(key_raw_input(Key::L, Modifiers::COMMAND))),
            "OpenLab"
        );
        assert_eq!(
            action_discriminant(run_command_key(key_raw_input(Key::K, Modifiers::COMMAND))),
            "OpenPalette"
        );
        assert_eq!(
            action_discriminant(run_command_key(key_raw_input(Key::O, Modifiers::COMMAND))),
            "OpenYaml"
        );
        assert_eq!(
            action_discriminant(run_command_key(key_raw_input(Key::S, Modifiers::COMMAND))),
            "SaveYaml"
        );
        assert_eq!(
            action_discriminant(run_command_key(key_raw_input(
                Key::S,
                Modifiers::COMMAND | Modifiers::SHIFT
            ))),
            "SaveStudioScreenshot"
        );
        assert_eq!(
            action_discriminant(run_command_key(key_raw_input(Key::F1, Modifiers::NONE))),
            "ToggleHelp"
        );
    }

    #[test]
    fn focused_slider_consumes_arrows_without_moving_camera_while_alt_arrows_resize_panel() {
        let ctx = egui::Context::default();
        let mut session = make_harness();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 800.0));
        let mut slider_val = 5.0_f32;
        let mut slider_id = None;

        // Frame 0: render a slider and focus it.
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    let resp = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0));
                    resp.request_focus();
                    slider_id = Some(resp.id);
                });
            },
        );
        out.textures_delta.clear();
        let slider_id = slider_id.unwrap();
        assert_eq!(ctx.memory(|m| m.focused()), Some(slider_id));

        // While the slider holds focus, unmodified and Shift arrows return None (no camera move)
        // in both 3D and 2D modes, while the slider itself still receives the arrow keys.
        let initial_val = slider_val;
        for is_3d in [true, false] {
            session
                .state
                .sim
                .effective_config
                .simulation
                .three_dimensions = is_3d;
            for (key, mods) in [
                (Key::ArrowRight, Modifiers::NONE),
                (Key::ArrowLeft, Modifiers::NONE),
                (Key::ArrowUp, Modifiers::NONE),
                (Key::ArrowDown, Modifiers::NONE),
                (Key::ArrowRight, Modifiers::SHIFT),
            ] {
                let (mut raw, modifiers) = key_raw_input(key, mods);
                raw.screen_rect = Some(screen);
                let mut action = StudioAction::None;
                let mut out = ctx.run_ui(raw, |ui| {
                    ui.ctx().input_mut(|i| i.modifiers = modifiers);
                    action = process_global_inputs(ui.ctx(), &mut session);
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0));
                    });
                });
                out.textures_delta.clear();
                assert!(
                    action.is_none(),
                    "focused slider must suppress camera shortcut for {key:?} ({mods:?}) in 3d={is_3d}, got {}",
                    action_discriminant(action)
                );
            }
        }
        assert_ne!(
            slider_val, initial_val,
            "focused slider should have adjusted its value from arrow keys"
        );

        // Alt+Arrow still resizes the active panel even when a widget holds focus.
        let (mut raw, modifiers) = key_raw_input(Key::ArrowRight, Modifiers::ALT);
        raw.screen_rect = Some(screen);
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let resize_action = process_global_inputs(&ctx, &mut session);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        assert!(
            matches!(
                resize_action,
                StudioAction::ResizePanel(PanelId::Inspector, 1, 0)
            ),
            "expected Alt+ArrowRight to resize active panel, got {}",
            action_discriminant(resize_action)
        );

        // Once focus leaves the slider, arrow keys resume camera orbit/pan.
        ctx.memory_mut(|m| m.surrender_focus(slider_id));
        session
            .state
            .sim
            .effective_config
            .simulation
            .three_dimensions = true;
        let (mut raw, modifiers) = key_raw_input(Key::ArrowRight, Modifiers::NONE);
        raw.screen_rect = Some(screen);
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let orbit_action = process_global_inputs(&ctx, &mut session);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        assert!(
            matches!(
                orbit_action,
                StudioAction::Camera(CameraAction::OrbitStep(1, 0))
            ),
            "expected unfocused ArrowRight to orbit 3D camera, got {}",
            action_discriminant(orbit_action)
        );
    }

    #[test]
    fn help_open_question_mark_respects_single_key_shortcut_mode() {
        let ctx = egui::Context::default();
        let mut session = make_harness();
        session.state.runtime.help_open = true;

        let run_help_input = |session: &mut StudioSession<MockSimBackend>,
                              raw: egui::RawInput,
                              modifiers: Modifiers|
         -> StudioAction {
            ctx.begin_pass(raw);
            ctx.input_mut(|i| i.modifiers = modifiers);
            let action = process_global_inputs(&ctx, session);
            let mut out = ctx.end_pass();
            out.textures_delta.clear();
            action
        };

        let bare_question = || {
            (
                egui::RawInput {
                    events: vec![egui::Event::Text("?".to_string())],
                    ..Default::default()
                },
                Modifiers::SHIFT,
            )
        };

        // Enabled: bare `?` closes help, `Alt+?` does not.
        session.state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Enabled;
        let (raw, mods) = bare_question();
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "ToggleHelp"
        );
        let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "None"
        );

        // RequireAlt: bare `?` does not close help; `Alt+?` and `F1` do.
        session.state.chrome.single_key_shortcuts = SingleKeyShortcutMode::RequireAlt;
        let (raw, mods) = bare_question();
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "None"
        );
        let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "ToggleHelp"
        );
        let (raw, mods) = key_raw_input(Key::F1, Modifiers::NONE);
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "ToggleHelp"
        );

        // Disabled: neither bare `?` nor `Alt+?` closes help; `F1` still does.
        session.state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Disabled;
        let (raw, mods) = bare_question();
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "None"
        );
        let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "None"
        );
        let (raw, mods) = key_raw_input(Key::F1, Modifiers::NONE);
        assert_eq!(
            action_discriminant(run_help_input(&mut session, raw, mods)),
            "ToggleHelp"
        );
    }

    #[test]
    fn sync_overrides_rolls_back_on_gpu_limit_error_and_recovers_on_next_valid_edit() {
        use crate::export_helpers::{export_config_from_ui, provenance_from_studio};
        use crate::studio::sim_backend::mock::MockSimBackend;
        use crate::ui::i18n::UiLang;
        use hive_core::{builtin_presets, serialize_yaml_config, OverrideUpdateError};

        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::En,
        )
        .unwrap();
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 8, 0);
        let sim = MockSimBackend::new(snap);

        // 1. Commit and sync a valid override: engine accepts it and snapshot advances.
        assert!(state.update_sim_overrides(|s| s.dt = Some(0.005)));
        sync_overrides_to_gpu(&mut state, &sim);
        assert_eq!(state.sim.accepted_overrides.sim.dt, Some(0.005));
        assert!((state.sim.effective_config.simulation.dt - 0.005).abs() < 1e-6);

        // 2. Next override passes Studio validation but fails GPU prefix-sum limit.
        sim.set_override_error(Some(OverrideUpdateError::GpuLimitExceeded(
            "prefix-sum cell limit exceeded".into(),
        )));
        assert!(state.set_param_override("simulation.minGridSize", 0.5));
        sync_overrides_to_gpu(&mut state, &sim);

        // Studio must roll back overrides and effective_config to the last accepted snapshot.
        assert!(!state.has_param_override("simulation.minGridSize"));
        assert_eq!(state.sim.overrides, state.sim.accepted_overrides);
        assert_eq!(state.sim.overrides.sim.dt, Some(0.005));
        assert!((state.sim.effective_config.simulation.dt - 0.005).abs() < 1e-6);
        assert_eq!(
            state.sim.effective_config.simulation.min_grid_size,
            state.sim.base_config.simulation.min_grid_size
        );

        // Localized error toast is displayed.
        assert_eq!(state.chrome.toasts.len(), 1);
        assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
        assert!(state.chrome.toasts[0]
            .text
            .starts_with(UiLang::En.tr(Msg::OverrideRejectedByEngine)));
        assert!(state.chrome.toasts[0]
            .text
            .contains("prefix-sum cell limit exceeded"));

        // Exported provenance and YAML match the active engine configuration.
        let export_cfg = export_config_from_ui(&state, false);
        let prov = provenance_from_studio(&state, &export_cfg, "gpu", None);
        assert_eq!(prov.overrides, state.sim.accepted_overrides);
        assert!((prov.dt - 0.005).abs() < 1e-6);
        let exported_yaml = serialize_yaml_config(&state.sim.effective_config).unwrap();
        let reparsed = hive_core::parse_yaml_config(&exported_yaml).unwrap();
        assert!((reparsed.simulation.dt - 0.005).abs() < 1e-6);
        assert!(
            (reparsed.simulation.min_grid_size - state.sim.base_config.simulation.min_grid_size)
                .abs()
                < 1e-6
        );

        // 3. Subsequent valid edit succeeds without lockout.
        sim.set_override_error(None);
        assert!(state.update_sim_overrides(|s| s.dt = Some(0.006)));
        sync_overrides_to_gpu(&mut state, &sim);
        assert_eq!(state.sim.accepted_overrides.sim.dt, Some(0.006));
        assert!((state.sim.effective_config.simulation.dt - 0.006).abs() < 1e-6);
    }

    #[test]
    fn reset_and_reload_refresh_accepted_overrides_snapshot() {
        use crate::studio::sim_backend::mock::MockSimBackend;
        use crate::ui::i18n::UiLang;
        use hive_core::{builtin_presets, OverrideUpdateError};

        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::En,
        )
        .unwrap();
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 8, 0);
        let is_3d = state.sim.effective_config.simulation.three_dimensions;
        let box_arr = state.sim.effective_config.simulation.size.as_array(is_3d);
        let camera = CameraController::new(box_arr, is_3d);
        let analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
        let sim = MockSimBackend::new(snap);

        assert!(state.update_sim_overrides(|s| s.dt = Some(0.007)));
        sync_overrides_to_gpu(&mut state, &sim);
        assert_eq!(state.sim.accepted_overrides.sim.dt, Some(0.007));

        // A rejected reset must preserve the last engine-accepted configuration.
        sim.set_override_error(Some(OverrideUpdateError::GpuLimitExceeded("limit".into())));
        state.reset_all_overrides();
        sync_overrides_to_gpu(&mut state, &sim);
        assert_eq!(state.sim.overrides.sim.dt, Some(0.007));
        assert_eq!(state.sim.accepted_overrides.sim.dt, Some(0.007));

        sim.set_override_error(None);
        state.reset_all_overrides();
        sync_overrides_to_gpu(&mut state, &sim);
        assert!(state.sim.accepted_overrides.is_empty());

        // A subsequent engine error rolls back to empty overrides, not the old 0.007.
        sim.set_override_error(Some(OverrideUpdateError::GpuLimitExceeded("limit".into())));
        assert!(state.update_sim_overrides(|s| s.dt = Some(0.009)));
        sync_overrides_to_gpu(&mut state, &sim);
        assert!(state.sim.overrides.is_empty());
        assert!(
            (state.sim.effective_config.simulation.dt - state.sim.base_config.simulation.dt).abs()
                < 1e-6
        );

        // Reloading from YAML resets accepted_overrides to empty as well.
        sim.set_override_error(None);
        assert!(state.update_sim_overrides(|s| s.dt = Some(0.008)));
        sync_overrides_to_gpu(&mut state, &sim);
        assert_eq!(state.sim.accepted_overrides.sim.dt, Some(0.008));

        let mut session = StudioSession {
            sim,
            state,
            camera,
            analytics,
            panels: Default::default(),
            io: Default::default(),
            palette: Default::default(),
            help_focus: Default::default(),
        };
        let reloaded = reload_simulation_from_yaml(
            &mut session,
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            false,
        );
        assert!(reloaded);
        let state = &session.state;
        assert!(state.sim.overrides.is_empty());
        assert!(state.sim.accepted_overrides.is_empty());
    }

    fn run_nav_key(
        (raw, modifiers): (egui::RawInput, Modifiers),
        is_3d: bool,
        active_tool: InteractiveTool,
        widget_focused: bool,
    ) -> StudioAction {
        let ctx = egui::Context::default();
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let action = ctx.input(|i| {
            match_navigation_shortcut(
                i,
                is_3d,
                active_tool,
                widget_focused,
                Some(PanelId::Workbench),
            )
        });
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        action
    }

    #[test]
    fn navigation_shortcuts_bind_roll_and_brush_reticle_across_modes() {
        // Shift+Alt+ArrowLeft/Right roll the camera regardless of active tool or focus.
        let shift_alt = Modifiers::SHIFT | Modifiers::ALT;
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowLeft, shift_alt),
                true,
                InteractiveTool::Orbit,
                false
            ),
            StudioAction::Camera(CameraAction::RollStep(-1))
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowRight, shift_alt),
                true,
                InteractiveTool::Attract,
                true
            ),
            StudioAction::Camera(CameraAction::RollStep(1))
        ));

        // With a brush tool active, unmodified arrows move the reticle; Shift+arrows still pan.
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowLeft, Modifiers::NONE),
                true,
                InteractiveTool::Attract,
                false
            ),
            StudioAction::MoveBrushReticle(-1, 0)
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowUp, Modifiers::NONE),
                true,
                InteractiveTool::Spawn,
                false
            ),
            StudioAction::MoveBrushReticle(0, 1)
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowRight, Modifiers::SHIFT),
                true,
                InteractiveTool::Attract,
                false
            ),
            StudioAction::Camera(CameraAction::PanStep(1, 0))
        ));

        // With Orbit active, unmodified arrows still orbit in 3D and pan in 2D.
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowRight, Modifiers::NONE),
                true,
                InteractiveTool::Orbit,
                false
            ),
            StudioAction::Camera(CameraAction::OrbitStep(1, 0))
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::ArrowRight, Modifiers::NONE),
                false,
                InteractiveTool::Orbit,
                false
            ),
            StudioAction::Camera(CameraAction::PanStep(1, 0))
        ));

        // Enter / Shift+Enter fire only when a brush tool is active and no widget has focus.
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::Enter, Modifiers::NONE),
                true,
                InteractiveTool::Attract,
                false
            ),
            StudioAction::ApplyBrushOnce
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::Enter, Modifiers::SHIFT),
                true,
                InteractiveTool::Attract,
                false
            ),
            StudioAction::ToggleBrushLatch
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::Enter, Modifiers::NONE),
                true,
                InteractiveTool::Attract,
                true
            ),
            StudioAction::None
        ));
        assert!(matches!(
            run_nav_key(
                key_raw_input(Key::Enter, Modifiers::NONE),
                true,
                InteractiveTool::Orbit,
                false
            ),
            StudioAction::None
        ));

        // Shift+Alt+Arrows and Enter remain active in all SingleKeyShortcutMode settings.
        let ctx = egui::Context::default();
        let mut session = make_harness();
        session.state.tool.active_tool = InteractiveTool::Attract;
        for mode in SingleKeyShortcutMode::ALL {
            session.state.chrome.single_key_shortcuts = mode;
            let (raw, mods) = key_raw_input(Key::ArrowRight, shift_alt);
            ctx.begin_pass(raw);
            ctx.input_mut(|i| i.modifiers = mods);
            let act = process_global_inputs(&ctx, &mut session);
            let mut out = ctx.end_pass();
            out.textures_delta.clear();
            assert!(
                matches!(act, StudioAction::Camera(CameraAction::RollStep(1))),
                "Shift+Alt+ArrowRight must roll in mode {mode:?}"
            );

            let (raw, mods) = key_raw_input(Key::Enter, Modifiers::NONE);
            ctx.begin_pass(raw);
            ctx.input_mut(|i| i.modifiers = mods);
            let act = process_global_inputs(&ctx, &mut session);
            let mut out = ctx.end_pass();
            out.textures_delta.clear();
            assert!(
                matches!(act, StudioAction::ApplyBrushOnce),
                "Enter must apply brush in mode {mode:?}"
            );
        }
    }

    #[test]
    fn brush_reticle_actions_and_state_safety_clears_latch() {
        let ctx = egui::Context::default();
        let mut session = make_harness();
        assert_eq!(session.state.tool.brush_cursor_uv, [0.5, 0.5]);
        apply_action(
            &ctx,
            StudioAction::SetTool(InteractiveTool::Attract),
            &mut session,
        );
        apply_action(&ctx, StudioAction::MoveBrushReticle(2, 1), &mut session);
        assert!((session.state.tool.brush_cursor_uv[0] - 0.60).abs() < 1e-5);
        assert!((session.state.tool.brush_cursor_uv[1] - 0.45).abs() < 1e-5);

        apply_action(&ctx, StudioAction::CenterBrushReticle, &mut session);
        assert_eq!(session.state.tool.brush_cursor_uv, [0.5, 0.5]);

        // Pulse and latch on force brush.
        apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
        assert!(session.state.tool.brush_pulse_frames > 0);

        let toasts_before = session.state.chrome.toasts.len();
        apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
        assert!(session.state.tool.brush_latched);
        assert_eq!(session.state.chrome.toasts.len(), toasts_before + 1);

        // Switching to Orbit clears latch and pulse.
        apply_action(
            &ctx,
            StudioAction::SetTool(InteractiveTool::Orbit),
            &mut session,
        );
        assert!(!session.state.tool.brush_latched);
        assert_eq!(session.state.tool.brush_pulse_frames, 0);

        // Opening command palette clears latch and pulse.
        apply_action(
            &ctx,
            StudioAction::SetTool(InteractiveTool::Vortex),
            &mut session,
        );
        apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
        apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
        assert!(session.state.tool.brush_latched);
        apply_action(&ctx, StudioAction::OpenPalette, &mut session);
        assert!(session.palette.open);
        assert!(!session.state.tool.brush_latched);
        assert_eq!(session.state.tool.brush_pulse_frames, 0);
        // Close palette again.
        apply_action(&ctx, StudioAction::OpenPalette, &mut session);
        assert!(!session.palette.open);

        // Resetting simulation clears latch and pulse.
        apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
        apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
        assert!(session.state.tool.brush_latched);
        apply_action(&ctx, StudioAction::ResetSim, &mut session);
        assert!(!session.state.tool.brush_latched);
        assert_eq!(session.state.tool.brush_pulse_frames, 0);

        // Spawn tool pulses for 1 frame and cannot latch.
        apply_action(
            &ctx,
            StudioAction::SetTool(InteractiveTool::Spawn),
            &mut session,
        );
        apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
        assert_eq!(session.state.tool.brush_pulse_frames, 1);
        apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
        assert!(!session.state.tool.brush_latched);
    }
}
