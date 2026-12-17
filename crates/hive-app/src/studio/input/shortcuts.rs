use std::path::PathBuf;
use std::sync::Arc;

use egui::{Key, Modifiers};

use crate::actions::{CameraAction, StudioAction};
use crate::app_state::{InteractiveTool, SingleKeyShortcutMode, StudioState, UiChromeState};
use crate::config_io::read_yaml_file_bounded;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::studio::viewport_controller::ViewportController;
use crate::ui::i18n::Msg;
use crate::ui::panels::PanelId;
use crate::ui::toasts::ToastKind;

use super::reload::reload_simulation_from_yaml;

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
    {
        let StudioState { tool, runtime, .. } = state;
        if next != tool.selected_orig_id {
            runtime.follow_selected = false;
            analytics.inspected_particle = None;
        }
        tool.selected_orig_id = next;
    }
    if let Some(oid) = next {
        analytics.request_particle_readback(state, sim, oid);
    }
}

/// The panel that keyboard resize steps act on: the front panel if open, else the other one.
fn active_resize_panel(chrome: &UiChromeState, front_panel: PanelId) -> Option<PanelId> {
    if chrome.panels.get(front_panel).open {
        Some(front_panel)
    } else if chrome.panels.get(front_panel.other()).open {
        Some(front_panel.other())
    } else {
        None
    }
}

/// Steps through `orig_ids` with wrap-around from `current`.
pub(super) fn cycle_particle_id(orig_ids: &[u32], current: Option<u32>, delta: i8) -> Option<u32> {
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
        .effective_config()
        .simulation
        .three_dimensions;
    let active_tool = session.state.tool.active_tool;
    let resize_target = active_resize_panel(&session.state.chrome, session.panels.front_panel);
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
pub(super) fn match_command_shortcut(i: &mut egui::InputState) -> StudioAction {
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
pub(super) fn match_navigation_shortcut(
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
pub(super) fn match_single_key_shortcut(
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
