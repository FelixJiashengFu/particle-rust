use egui::ViewportCommand;

use crate::actions::StudioAction;
use crate::app_state::{RightTab, StudioState};
use crate::studio::io_worker::DialogKind;
use crate::studio::panel_controller::PanelEvents;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::{studio_window_title, tool_label, Msg};
use crate::ui::panels::PanelId;
use crate::ui::themes::UiTone;
use crate::ui::toasts::ToastKind;

use super::reload::{
    load_preset, reload_simulation_from_yaml, reset_simulation, step_once, sync_overrides_to_gpu,
};
use super::shortcuts::cycle_particle;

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
            session.state.sim.set_replay_speed(speed);
        }
        StudioAction::ToggleReplayLoop => {
            session.state.sim.toggle_replay_loop();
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
            session.state.tool.select_tool(t);
        }
        StudioAction::MoveBrushReticle(dx, dy) => {
            session.state.tool.nudge_brush_reticle(dx, dy);
            ctx.request_repaint();
        }
        StudioAction::CenterBrushReticle => {
            session.state.tool.center_brush_reticle();
            ctx.request_repaint();
        }
        StudioAction::ApplyBrushOnce => {
            if session.state.tool.trigger_brush_pulse() {
                ctx.request_repaint();
            }
        }
        StudioAction::ToggleBrushLatch => {
            if let Some(latched) = session.state.tool.toggle_brush_latch() {
                let status = if latched {
                    lang.tr(Msg::BrushHeld)
                } else {
                    lang.tr(Msg::BrushReleased)
                };
                let tool = session.state.tool.active_tool;
                session.state.notify(
                    format!("{}: {status}", tool_label(lang, tool)),
                    ToastKind::Info,
                );
                ctx.request_repaint();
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
                let StudioState { tool, runtime, .. } = &mut session.state;
                tool.clear_brush_actuation();
                if runtime.help_open {
                    runtime.help_open = false;
                    session.help_focus.on_close(ctx);
                }
                session.palette.open(ctx);
            }
        }
        StudioAction::ToggleHelp => {
            let StudioState { tool, runtime, .. } = &mut session.state;
            if runtime.help_open {
                runtime.help_open = false;
                session.help_focus.on_close(ctx);
            } else {
                tool.clear_brush_actuation();
                if session.palette.open {
                    session.palette.close(ctx);
                }
                runtime.help_open = true;
                session.help_focus.on_open(ctx);
            }
        }
        StudioAction::OpenLab => {
            session.state.tool.clear_brush_actuation();
            if session.state.runtime.is_recording() {
                session.io.stop_recording(&mut session.state);
            }
            let runtime = &mut session.state.runtime;
            runtime.lab_open = true;
            ctx.request_repaint();
        }
        StudioAction::OpenAppearance => {
            let chrome = &mut session.state.chrome;
            let p = chrome.panels.get_mut(PanelId::Inspector);
            let was_open = p.open;
            p.open = true;
            session.panels.front_panel = PanelId::Inspector;
            if was_open && chrome.right_tab == RightTab::Appearance {
                chrome.right_tab = RightTab::Visuals;
            } else {
                chrome.right_tab = RightTab::Appearance;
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
                    .dock_panel(&mut session.state.chrome, id, side, &layout);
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
                    .effective_config()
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
            let chrome = &mut session.state.chrome;
            chrome.single_key_shortcuts = mode;
            chrome.notify(
                format!("{}: {}", lang.tr(Msg::SingleKeyShortcuts), mode.label(lang)),
                ToastKind::Info,
            );
        }
        StudioAction::CycleSingleKeyShortcutMode => {
            let chrome = &mut session.state.chrome;
            let next = chrome.single_key_shortcuts.cycle();
            chrome.single_key_shortcuts = next;
            chrome.notify(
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
