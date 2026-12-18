mod actions_and_reload;
mod navigation_and_overrides;
mod shortcuts;

use egui::{Key, Modifiers};
use hive_core::builtin_presets;
use hive_gpu::GpuStatsOut;

use crate::actions::{CameraAction, StudioAction};
use crate::app_state::{InteractiveTool, SingleKeyShortcutMode, StudioState};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::io_worker::IoWorker;
use crate::studio::panel_controller::PanelController;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::UiLang;
use crate::ui::palette::{ModalFocusState, PaletteState};
use crate::ui::panels::PanelId;

use super::shortcuts::{
    match_command_shortcut, match_navigation_shortcut, match_single_key_shortcut,
};

pub(super) fn make_harness() -> StudioSession<MockSimBackend> {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 10, 0);
    let sim = MockSimBackend::new(snap.clone());
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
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

pub(super) fn key_raw_input(key: Key, modifiers: Modifiers) -> (egui::RawInput, Modifiers) {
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

pub(super) fn run_single_key(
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

pub(super) fn run_command_key((raw, modifiers): (egui::RawInput, Modifiers)) -> StudioAction {
    let ctx = egui::Context::default();
    ctx.begin_pass(raw);
    ctx.input_mut(|i| i.modifiers = modifiers);
    let action = ctx.input_mut(match_command_shortcut);
    let mut out = ctx.end_pass();
    out.textures_delta.clear();
    action
}

pub(super) fn action_discriminant(action: StudioAction) -> &'static str {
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
        StudioAction::OpenZao => "OpenZao",
        StudioAction::OpenYaml => "OpenYaml",
        StudioAction::SaveYaml => "SaveYaml",
        StudioAction::SaveStudioScreenshot => "SaveStudioScreenshot",
        _ => "Other",
    }
}

pub(super) fn run_nav_key(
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
