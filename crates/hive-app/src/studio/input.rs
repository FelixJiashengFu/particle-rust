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
use crate::studio::camera_controller::CameraController;
use crate::studio::io_worker::{DialogKind, IoWorker};
use crate::studio::panel_controller::{PanelController, PanelEvents};
use crate::studio::replay;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::studio::viewport_controller::ViewportController;
use crate::ui::analytics_tab::{AnalyticsAction, HEAVY_ANALYTICS_LIMIT};
use crate::ui::dock::StudioLayout;
use crate::ui::i18n::{preset_text, studio_window_title, tool_label, Msg};
use crate::ui::palette::{ModalFocusState, PaletteState};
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
    if let Err(err) = sim.update_overrides(&ov) {
        sim.report_lock_error(state, &err);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn reload_simulation_from_yaml(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    analytics: &mut AnalyticsController,
    layout: Option<&StudioLayout>,
    yaml: &str,
    preset_id: Option<String>,
    file_path: Option<PathBuf>,
    reset_camera: bool,
) -> bool {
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
/// simulation's new buffer generation so stale readbacks and results are dropped.
fn restart_after_reload(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &mut AnalyticsController,
    snap: ParticleSnapshot,
    stats: GpuStatsOut,
) {
    // A fresh run is live; `restart_analytics` starts its timeline over.
    state.sim.playback_mode = PlaybackMode::Live;
    let generation = match sim.buffer_generation() {
        Ok(g) => g,
        Err(err) => {
            sim.report_lock_error(state, &err);
            return;
        }
    };
    analytics.restart_analytics(state, Arc::new(snap), stats, generation);
}

pub fn load_preset(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    analytics: &mut AnalyticsController,
    layout: Option<&StudioLayout>,
    preset: &'static PresetInfo,
) {
    if !reload_simulation_from_yaml(
        state,
        sim,
        camera,
        analytics,
        layout,
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        true,
    ) {
        return;
    }
    let lang = state.chrome.lang;
    let title = preset_text(lang, preset.id, preset.name, preset.summary).0;
    state.notify(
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
            state.chrome.recording = None;
            state.chrome.gpu_fault = false;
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
    state.chrome.follow_selected = false;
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
        analytics.history.push(snap.clone());
        analytics.last_stats = stats;
        analytics.cache.push_thermo(compute_thermo(
            &snap,
            &state.sim.effective_config,
            analytics.last_stats.sum_virial,
        ));
        analytics.cache.sample_msd(&snap);
        let n_particles = snap.len();
        analytics.set_cached_snapshot(Arc::new(snap));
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
        state.chrome.follow_selected = false;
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
#[allow(clippy::too_many_arguments)]
pub fn process_global_inputs(
    ctx: &egui::Context,
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    analytics: &mut AnalyticsController,
    layout: Option<&StudioLayout>,
    palette_open: bool,
    front_panel: PanelId,
) -> StudioAction {
    let lang = state.chrome.lang;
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
            // Reports its own success / failure toast.
            replay::load_trajectory_from_path(state, sim, camera, analytics, layout, &path);
        } else {
            match read_yaml_file_bounded(&path) {
                Ok(text) => {
                    if reload_simulation_from_yaml(
                        state,
                        sim,
                        camera,
                        analytics,
                        layout,
                        &text,
                        None,
                        Some(path.clone()),
                        true,
                    ) {
                        state.notify(
                            format!("{}: {}", lang.tr(Msg::LoadedDropped), path.display()),
                            ToastKind::Success,
                        );
                    }
                }
                Err(e) => state.set_status(format!("{}: {e}", lang.tr(Msg::DropReadFailed)), true),
            }
        }
    }

    // Command shortcuts work even while a text field has focus and in every shortcut mode.
    let cmd = ctx.input_mut(match_command_shortcut);
    if !cmd.is_none() {
        return cmd;
    }
    if ctx.text_edit_focused() || palette_open {
        return StudioAction::None;
    }
    if state.chrome.help_open {
        let mode = state.chrome.single_key_shortcuts;
        let close_help = ctx.input(|i| matches_help_toggle(i, mode));
        return if close_help {
            StudioAction::ToggleHelp
        } else {
            StudioAction::None
        };
    }
    // A focused widget owns Space/Enter (buttons/toggles) and unmodified/Shift arrows (sliders).
    let widget_focused = ctx.memory(|m| m.focused().is_some());
    let mode = state.chrome.single_key_shortcuts;
    let is_3d = state.sim.effective_config.simulation.three_dimensions;
    let active_tool = state.tool.active_tool;
    let resize_target = active_resize_panel(state, front_panel);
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
    } else if matches_key(Key::Period) {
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

#[allow(clippy::too_many_arguments)]
pub fn apply_action(
    ctx: &egui::Context,
    action: StudioAction,
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    panels: &mut PanelController,
    analytics: &mut AnalyticsController,
    io: &mut IoWorker,
    palette: &mut PaletteState,
    help_focus: &mut ModalFocusState,
) {
    let lang = state.chrome.lang;
    let layout = panels.layout;
    match action {
        StudioAction::None => {}
        StudioAction::TogglePlay => replay::toggle_play(state, sim, analytics),
        StudioAction::StepOnce => step_once(state, sim, analytics),
        StudioAction::StepBack => replay::step_back(state, sim, analytics),
        StudioAction::SeekFrame(idx) => replay::seek_to_frame(state, sim, analytics, idx),
        StudioAction::ReturnToLive => replay::return_to_live(state, sim, analytics),
        StudioAction::SetReplaySpeed(speed) => {
            if speed.is_finite() && speed > 0.0 {
                state.sim.replay_speed = speed.clamp(0.1, 16.0);
            }
        }
        StudioAction::ToggleReplayLoop => {
            state.sim.replay_loop = !state.sim.replay_loop;
        }
        StudioAction::SetCaptureStride(stride) => {
            analytics.history.set_stride(stride);
        }
        StudioAction::SetHistoryMaxBytes(max_bytes) => {
            analytics.history.set_max_bytes(max_bytes);
        }
        StudioAction::CycleParticle(delta) => cycle_particle(state, sim, analytics, delta),
        StudioAction::ResetSim => reset_simulation(state, sim, analytics),
        StudioAction::PassesChanged => sync_overrides_to_gpu(state, sim),
        StudioAction::SelectPreset(p) => {
            load_preset(state, sim, camera, analytics, layout.as_ref(), p)
        }
        StudioAction::OpenYaml => {
            io.open_dialog(DialogKind::OpenYaml, ctx, state.chrome.lang);
        }
        StudioAction::OpenTrajectory => {
            io.open_dialog(DialogKind::OpenTrajectory, ctx, state.chrome.lang);
        }
        StudioAction::SaveYaml => {
            io.open_dialog(DialogKind::SaveYaml, ctx, state.chrome.lang);
        }
        StudioAction::SavePng => {
            io.open_dialog(DialogKind::SavePng, ctx, state.chrome.lang);
        }
        StudioAction::SaveStudioScreenshot => {
            io.open_dialog(DialogKind::SaveStudioScreenshot, ctx, state.chrome.lang);
        }
        StudioAction::ExportXyz => {
            io.open_dialog(DialogKind::ExportXyz, ctx, state.chrome.lang);
        }
        StudioAction::ExportCsv => {
            io.open_dialog(DialogKind::ExportCsv, ctx, state.chrome.lang);
        }
        StudioAction::ExportJson => {
            io.open_dialog(DialogKind::ExportJson, ctx, state.chrome.lang);
        }
        StudioAction::ExportBundle => {
            io.open_dialog(DialogKind::ExportBundle, ctx, state.chrome.lang);
        }
        StudioAction::ExportTrajectoryXyz => {
            io.open_dialog(DialogKind::ExportTrajectoryXyz, ctx, state.chrome.lang);
        }
        StudioAction::Camera(cam) => camera.handle_camera_action(state, layout.as_ref(), cam),
        StudioAction::ToggleLanguage => {
            state.chrome.lang = state.chrome.lang.toggle();
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(state.chrome.lang).to_string(),
            ));
        }
        StudioAction::ToggleLeft => state.chrome.panels.toggle(PanelId::Workbench),
        StudioAction::ToggleRight => {
            state.chrome.panels.toggle(PanelId::Inspector);
            analytics.refresh_if_stale(state, sim);
        }
        StudioAction::SetTool(t) => {
            if t != state.tool.active_tool {
                state.tool.clear_brush_actuation();
            }
            state.tool.active_tool = t;
        }
        StudioAction::MoveBrushReticle(dx, dy) => {
            const BRUSH_RETICLE_STEP_UV: f32 = 0.05;
            state.tool.brush_cursor_uv[0] = (state.tool.brush_cursor_uv[0]
                + f32::from(dx) * BRUSH_RETICLE_STEP_UV)
                .clamp(0.0, 1.0);
            state.tool.brush_cursor_uv[1] = (state.tool.brush_cursor_uv[1]
                - f32::from(dy) * BRUSH_RETICLE_STEP_UV)
                .clamp(0.0, 1.0);
            ctx.request_repaint();
        }
        StudioAction::CenterBrushReticle => {
            state.tool.brush_cursor_uv = [0.5, 0.5];
            ctx.request_repaint();
        }
        StudioAction::ApplyBrushOnce => {
            const FORCE_BRUSH_PULSE_FRAMES: u8 = 6;
            if state.tool.active_tool.is_brush() {
                if state.tool.active_tool == InteractiveTool::Spawn {
                    state.tool.brush_pulse_frames = 1;
                } else {
                    state.tool.brush_pulse_frames =
                        state.tool.brush_pulse_frames.max(FORCE_BRUSH_PULSE_FRAMES);
                }
                ctx.request_repaint();
            }
        }
        StudioAction::ToggleBrushLatch => {
            if state.tool.active_tool.is_brush() && state.tool.active_tool != InteractiveTool::Spawn
            {
                state.tool.brush_latched = !state.tool.brush_latched;
                let status = if state.tool.brush_latched {
                    lang.tr(Msg::BrushHeld)
                } else {
                    lang.tr(Msg::BrushReleased)
                };
                state.notify(
                    format!("{}: {status}", tool_label(lang, state.tool.active_tool)),
                    ToastKind::Info,
                );
                ctx.request_repaint();
            } else {
                state.tool.brush_latched = false;
            }
        }
        StudioAction::ToggleAutoRotate => {
            state.chrome.auto_rotate = !state.chrome.auto_rotate;
            if state.chrome.auto_rotate && !state.sim.effective_config.simulation.three_dimensions {
                state.notify(lang.tr(Msg::AutoRotateTurns3dScenesOnly), ToastKind::Info);
            }
        }
        StudioAction::ToggleFollow => {
            if state.tool.selected_orig_id.is_some() {
                state.chrome.follow_selected = !state.chrome.follow_selected;
            } else {
                state.chrome.follow_selected = false;
                state.notify(lang.tr(Msg::ClickAParticleFirst), ToastKind::Info);
            }
        }
        StudioAction::ToggleRecording => io.toggle_recording(state, ctx),
        StudioAction::OpenPalette => {
            if palette.open {
                palette.close(ctx);
            } else {
                state.tool.clear_brush_actuation();
                if state.chrome.help_open {
                    state.chrome.help_open = false;
                    help_focus.on_close(ctx);
                }
                palette.open(ctx);
            }
        }
        StudioAction::ToggleHelp => {
            if state.chrome.help_open {
                state.chrome.help_open = false;
                help_focus.on_close(ctx);
            } else {
                state.tool.clear_brush_actuation();
                if palette.open {
                    palette.close(ctx);
                }
                state.chrome.help_open = true;
                help_focus.on_open(ctx);
            }
        }
        StudioAction::ToggleTransparency => {
            state.chrome.glass.transparency = !state.chrome.glass.transparency;
        }
        StudioAction::SetColorMode(mode) => {
            state.visuals.color_mode = mode;
            analytics.on_color_mode_changed(state, sim);
        }
        StudioAction::OpenLab => {
            state.tool.clear_brush_actuation();
            state.chrome.lab_open = true;
            ctx.request_repaint();
        }
        StudioAction::OpenAppearance => {
            let p = state.chrome.panels.get_mut(PanelId::Inspector);
            let was_open = p.open;
            p.open = true;
            panels.front_panel = PanelId::Inspector;
            if was_open && state.chrome.right_tab == RightTab::Appearance {
                state.chrome.right_tab = RightTab::Visuals;
            } else {
                state.chrome.right_tab = RightTab::Appearance;
            }
        }
        StudioAction::SetTheme(t) => {
            state.appearance.theme_id = t.id.to_string();
            state.notify(
                format!("{}: {}", lang.tr(Msg::Theme), t.name(lang)),
                ToastKind::Info,
            );
        }
        StudioAction::ToggleTone => {
            state.appearance.tone = if state.appearance.is_dark() {
                UiTone::Light
            } else {
                UiTone::Dark
            };
        }
        StudioAction::ApplyLayout(preset) => {
            state.chrome.panels.apply_preset(preset);
            panels.clear_drag();
            analytics.refresh_if_stale(state, sim);
        }
        StudioAction::DockPanel(id, side) => {
            if let Some(layout) = layout {
                panels.dock_panel(state, id, side, &layout);
            } else {
                state.chrome.panels.dock(id, side, None);
            }
            panels.front_panel = id;
        }
        StudioAction::ResizePanel(id, dw, dh) => {
            state.chrome.panels.resize_step(id, dw, dh);
        }
        StudioAction::ResetPanelSize(id) => {
            state.chrome.panels.reset_panel_size(id);
        }
        StudioAction::AdjustSplit(delta) => {
            state.chrome.panels.adjust_split(delta);
        }
        StudioAction::SetSingleKeyShortcutMode(mode) => {
            state.chrome.single_key_shortcuts = mode;
            state.notify(
                format!("{}: {}", lang.tr(Msg::SingleKeyShortcuts), mode.label(lang)),
                ToastKind::Info,
            );
        }
        StudioAction::CycleSingleKeyShortcutMode => {
            let next = state.chrome.single_key_shortcuts.cycle();
            state.chrome.single_key_shortcuts = next;
            state.notify(
                format!("{}: {}", lang.tr(Msg::SingleKeyShortcuts), next.label(lang)),
                ToastKind::Info,
            );
        }
        StudioAction::ResetSplit => {
            state.chrome.panels.reset_split();
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_panel_events(
    ctx: &egui::Context,
    events: PanelEvents,
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    camera: &mut CameraController,
    panels: &PanelController,
    analytics: &mut AnalyticsController,
    io: &mut IoWorker,
) {
    let layout = panels.layout;
    if let Some(p) = events.load_preset {
        load_preset(state, sim, camera, analytics, layout.as_ref(), p);
    }
    if events.sync_overrides {
        sync_overrides_to_gpu(state, sim);
    }
    if events.hot_reload_yaml && state.yaml_can_apply() {
        let yaml = state.yaml.text.clone();
        let file = state.sim.active_file_path.clone();
        let reloaded = reload_simulation_from_yaml(
            state,
            sim,
            camera,
            analytics,
            layout.as_ref(),
            &yaml,
            None,
            file,
            false,
        );
        if reloaded {
            let msg = state
                .chrome
                .lang
                .tr(Msg::HotReloadedYamlConfiguration)
                .to_string();
            state.notify(msg, ToastKind::Success);
        }
    }
    if events.open_yaml_dialog {
        io.open_dialog(DialogKind::OpenYaml, ctx, state.chrome.lang);
    }
    if events.save_yaml_dialog {
        io.open_dialog(DialogKind::SaveYaml, ctx, state.chrome.lang);
    }
    if events.color_mode_changed {
        analytics.on_color_mode_changed(state, sim);
    }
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
    use crate::cli::ColorModeChoice;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;
    use hive_core::builtin_presets;
    use hive_gpu::GpuStatsOut;

    fn make_harness() -> (
        egui::Context,
        StudioState,
        MockSimBackend,
        CameraController,
        PanelController,
        AnalyticsController,
        IoWorker,
        PaletteState,
        ModalFocusState,
    ) {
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
        (
            egui::Context::default(),
            state,
            sim,
            camera,
            panels,
            analytics,
            io,
            palette,
            help_focus,
        )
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
        let (_, mut state, sim, _, _, mut analytics, _, _, _) = make_harness();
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
        state.visuals.species_visibility_mask &= !(1u64 << 1);
        state.visuals.scalar_filter_mode = hive_gpu::ScalarFilterMode::Hide;
        state.visuals.scalar_filter_metric = ColorModeChoice::Speed;
        state.visuals.scalar_filter_min = 3.0;
        state.visuals.scalar_filter_max = 7.0;

        cycle_particle(&mut state, &sim, &mut analytics, 1);
        assert_eq!(state.tool.selected_orig_id, Some(200));
        cycle_particle(&mut state, &sim, &mut analytics, 1);
        assert_eq!(state.tool.selected_orig_id, Some(200));

        // Filter out all particles -> returns None.
        state.visuals.isolate_cluster_id = Some(99);
        cycle_particle(&mut state, &sim, &mut analytics, 1);
        assert_eq!(state.tool.selected_orig_id, None);
    }

    #[test]
    fn apply_action_dispatches_play_step_tool_and_color_mode() {
        let (
            ctx,
            mut state,
            sim,
            mut camera,
            mut panels,
            mut analytics,
            mut io,
            mut palette,
            mut help_focus,
        ) = make_harness();

        assert!(!state.sim.paused);
        apply_action(
            &ctx,
            StudioAction::TogglePlay,
            &mut state,
            &sim,
            &mut camera,
            &mut panels,
            &mut analytics,
            &mut io,
            &mut palette,
            &mut help_focus,
        );
        assert!(state.sim.paused);

        apply_action(
            &ctx,
            StudioAction::StepOnce,
            &mut state,
            &sim,
            &mut camera,
            &mut panels,
            &mut analytics,
            &mut io,
            &mut palette,
            &mut help_focus,
        );
        apply_action(
            &ctx,
            StudioAction::SetTool(InteractiveTool::Vortex),
            &mut state,
            &sim,
            &mut camera,
            &mut panels,
            &mut analytics,
            &mut io,
            &mut palette,
            &mut help_focus,
        );
        apply_action(
            &ctx,
            StudioAction::SetColorMode(ColorModeChoice::Order),
            &mut state,
            &sim,
            &mut camera,
            &mut panels,
            &mut analytics,
            &mut io,
            &mut palette,
            &mut help_focus,
        );

        assert_eq!(state.tool.active_tool, InteractiveTool::Vortex);
        assert_eq!(state.visuals.color_mode, ColorModeChoice::Order);
        // Order colouring is computed on the background worker and uploaded once it lands.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while sim.log_snapshot().2 == 0 && std::time::Instant::now() < deadline {
            analytics.poll_async_readbacks_and_worker(&mut state, &sim);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let (steps, _, order_uploads, _, _) = sim.log_snapshot();
        assert_eq!(steps, vec![1]);
        assert_eq!(order_uploads, 1);
    }

    #[test]
    fn reload_yaml_and_reset_simulation_work_without_gpu() {
        let (
            ctx,
            mut state,
            sim,
            mut camera,
            mut panels,
            mut analytics,
            mut io,
            mut palette,
            mut help_focus,
        ) = make_harness();

        // Reload valid preset YAML carries interface state and reloads backend.
        state.chrome.panels.workbench.width = 333.0;
        let next_preset = &builtin_presets()[1];
        reload_simulation_from_yaml(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            next_preset.yaml,
            Some(next_preset.id.to_string()),
            None,
            true,
        );
        assert_eq!(state.sim.active_preset_id.as_deref(), Some(next_preset.id));
        assert_eq!(state.chrome.panels.workbench.width, 333.0);
        assert!(camera.pending_fit);

        // Reload invalid YAML leaves state intact and reports error toast.
        let toasts_before = state.chrome.toasts.len();
        reload_simulation_from_yaml(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            "not: [valid: yaml",
            None,
            None,
            false,
        );
        assert_eq!(state.chrome.toasts.len(), toasts_before + 1);
        assert_eq!(state.sim.active_preset_id.as_deref(), Some(next_preset.id));

        // Reset clears selection and reloads backend.
        state.tool.selected_orig_id = Some(3);
        state.chrome.follow_selected = true;
        apply_action(
            &ctx,
            StudioAction::ResetSim,
            &mut state,
            &sim,
            &mut camera,
            &mut panels,
            &mut analytics,
            &mut io,
            &mut palette,
            &mut help_focus,
        );
        assert!(state.tool.selected_orig_id.is_none());
        assert!(!state.chrome.follow_selected);
        let (_, reloads, _, _, _) = sim.log_snapshot();
        assert_eq!(reloads, 2);
    }

    #[test]
    fn failed_preset_reload_preserves_the_displayed_simulation() {
        let (_, mut state, sim, mut camera, _, mut analytics, ..) = make_harness();
        let sim = sim.with_poisoned(true);
        let previous = state.sim.active_preset_id.clone();
        load_preset(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            &builtin_presets()[1],
        );
        assert_eq!(state.sim.active_preset_id, previous);
        assert!(state.chrome.gpu_fault);
        assert!(state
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
        assert!(state.chrome.gpu_fault);

        // Reset is the recovery path: it clears the poison and reinitialises the engine.
        reset_simulation(&mut state, &sim, &mut analytics);
        assert!(!state.chrome.gpu_fault);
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
    fn all_18_single_key_shortcuts_respect_mode_and_exact_modifiers() {
        let bindings: [(Key, &str); 17] = [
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
            (Key::Period, "StepOnce"),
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
        let (ctx, mut state, sim, mut camera, panels, mut analytics, ..) = make_harness();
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
            state.sim.effective_config.simulation.three_dimensions = is_3d;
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
                    action = process_global_inputs(
                        ui.ctx(),
                        &mut state,
                        &sim,
                        &mut camera,
                        &mut analytics,
                        None,
                        false,
                        panels.front_panel,
                    );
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
        let resize_action = process_global_inputs(
            &ctx,
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            false,
            panels.front_panel,
        );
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
        state.sim.effective_config.simulation.three_dimensions = true;
        let (mut raw, modifiers) = key_raw_input(Key::ArrowRight, Modifiers::NONE);
        raw.screen_rect = Some(screen);
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let orbit_action = process_global_inputs(
            &ctx,
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            false,
            panels.front_panel,
        );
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
        let (ctx, mut state, sim, mut camera, panels, mut analytics, ..) = make_harness();
        state.chrome.help_open = true;

        let mut run_help_input =
            |state: &mut StudioState, raw: egui::RawInput, modifiers: Modifiers| -> StudioAction {
                ctx.begin_pass(raw);
                ctx.input_mut(|i| i.modifiers = modifiers);
                let action = process_global_inputs(
                    &ctx,
                    state,
                    &sim,
                    &mut camera,
                    &mut analytics,
                    None,
                    false,
                    panels.front_panel,
                );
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
        state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Enabled;
        let (raw, mods) = bare_question();
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "ToggleHelp"
        );
        let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "None"
        );

        // RequireAlt: bare `?` does not close help; `Alt+?` and `F1` do.
        state.chrome.single_key_shortcuts = SingleKeyShortcutMode::RequireAlt;
        let (raw, mods) = bare_question();
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "None"
        );
        let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "ToggleHelp"
        );
        let (raw, mods) = key_raw_input(Key::F1, Modifiers::NONE);
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "ToggleHelp"
        );

        // Disabled: neither bare `?` nor `Alt+?` closes help; `F1` still does.
        state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Disabled;
        let (raw, mods) = bare_question();
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "None"
        );
        let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "None"
        );
        let (raw, mods) = key_raw_input(Key::F1, Modifiers::NONE);
        assert_eq!(
            action_discriminant(run_help_input(&mut state, raw, mods)),
            "ToggleHelp"
        );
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
        let (ctx, mut state, sim, mut camera, panels, mut analytics, _, _, _) = make_harness();
        state.tool.active_tool = InteractiveTool::Attract;
        for mode in SingleKeyShortcutMode::ALL {
            state.chrome.single_key_shortcuts = mode;
            let (raw, mods) = key_raw_input(Key::ArrowRight, shift_alt);
            ctx.begin_pass(raw);
            ctx.input_mut(|i| i.modifiers = mods);
            let act = process_global_inputs(
                &ctx,
                &mut state,
                &sim,
                &mut camera,
                &mut analytics,
                panels.layout.as_ref(),
                false,
                panels.front_panel,
            );
            let mut out = ctx.end_pass();
            out.textures_delta.clear();
            assert!(
                matches!(act, StudioAction::Camera(CameraAction::RollStep(1))),
                "Shift+Alt+ArrowRight must roll in mode {mode:?}"
            );

            let (raw, mods) = key_raw_input(Key::Enter, Modifiers::NONE);
            ctx.begin_pass(raw);
            ctx.input_mut(|i| i.modifiers = mods);
            let act = process_global_inputs(
                &ctx,
                &mut state,
                &sim,
                &mut camera,
                &mut analytics,
                panels.layout.as_ref(),
                false,
                panels.front_panel,
            );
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
        let (
            ctx,
            mut state,
            sim,
            mut camera,
            mut panels,
            mut analytics,
            mut io,
            mut palette,
            mut help_focus,
        ) = make_harness();

        let mut dispatch =
            |action: StudioAction, state: &mut StudioState, palette: &mut PaletteState| {
                apply_action(
                    &ctx,
                    action,
                    state,
                    &sim,
                    &mut camera,
                    &mut panels,
                    &mut analytics,
                    &mut io,
                    palette,
                    &mut help_focus,
                );
            };

        assert_eq!(state.tool.brush_cursor_uv, [0.5, 0.5]);
        dispatch(
            StudioAction::SetTool(InteractiveTool::Attract),
            &mut state,
            &mut palette,
        );
        dispatch(
            StudioAction::MoveBrushReticle(2, 1),
            &mut state,
            &mut palette,
        );
        assert!((state.tool.brush_cursor_uv[0] - 0.60).abs() < 1e-5);
        assert!((state.tool.brush_cursor_uv[1] - 0.45).abs() < 1e-5);

        dispatch(StudioAction::CenterBrushReticle, &mut state, &mut palette);
        assert_eq!(state.tool.brush_cursor_uv, [0.5, 0.5]);

        // Pulse and latch on force brush.
        dispatch(StudioAction::ApplyBrushOnce, &mut state, &mut palette);
        assert!(state.tool.brush_pulse_frames > 0);

        let toasts_before = state.chrome.toasts.len();
        dispatch(StudioAction::ToggleBrushLatch, &mut state, &mut palette);
        assert!(state.tool.brush_latched);
        assert_eq!(state.chrome.toasts.len(), toasts_before + 1);

        // Switching to Orbit clears latch and pulse.
        dispatch(
            StudioAction::SetTool(InteractiveTool::Orbit),
            &mut state,
            &mut palette,
        );
        assert!(!state.tool.brush_latched);
        assert_eq!(state.tool.brush_pulse_frames, 0);

        // Opening command palette clears latch and pulse.
        dispatch(
            StudioAction::SetTool(InteractiveTool::Vortex),
            &mut state,
            &mut palette,
        );
        dispatch(StudioAction::ToggleBrushLatch, &mut state, &mut palette);
        dispatch(StudioAction::ApplyBrushOnce, &mut state, &mut palette);
        assert!(state.tool.brush_latched);
        dispatch(StudioAction::OpenPalette, &mut state, &mut palette);
        assert!(palette.open);
        assert!(!state.tool.brush_latched);
        assert_eq!(state.tool.brush_pulse_frames, 0);
        // Close palette again.
        dispatch(StudioAction::OpenPalette, &mut state, &mut palette);
        assert!(!palette.open);

        // Resetting simulation clears latch and pulse.
        dispatch(StudioAction::ToggleBrushLatch, &mut state, &mut palette);
        dispatch(StudioAction::ApplyBrushOnce, &mut state, &mut palette);
        assert!(state.tool.brush_latched);
        dispatch(StudioAction::ResetSim, &mut state, &mut palette);
        assert!(!state.tool.brush_latched);
        assert_eq!(state.tool.brush_pulse_frames, 0);

        // Spawn tool pulses for 1 frame and cannot latch.
        dispatch(
            StudioAction::SetTool(InteractiveTool::Spawn),
            &mut state,
            &mut palette,
        );
        dispatch(StudioAction::ApplyBrushOnce, &mut state, &mut palette);
        assert_eq!(state.tool.brush_pulse_frames, 1);
        dispatch(StudioAction::ToggleBrushLatch, &mut state, &mut palette);
        assert!(!state.tool.brush_latched);
    }
}
