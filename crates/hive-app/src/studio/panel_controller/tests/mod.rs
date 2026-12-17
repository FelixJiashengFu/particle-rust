mod chrome;
mod overlays_and_layout;

use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect};
use hive_core::builtin_presets;
use hive_gpu::GpuStatsOut;

use crate::app_state::StudioState;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::UiLang;

pub(super) const SCREEN: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1280.0, 800.0));

pub(super) fn make_state() -> StudioState {
    let preset = &builtin_presets()[0];
    StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 42, UiLang::En)
        .expect("built-in preset YAML should parse")
}

pub(super) fn make_analytics(state: &StudioState) -> AnalyticsController {
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 10, 0);
    AnalyticsController::new(state, snap, GpuStatsOut::default())
}

pub(super) fn raw_input_at(time: f64, events: Vec<Event>) -> RawInput {
    RawInput {
        screen_rect: Some(SCREEN),
        time: Some(time),
        predicted_dt: 1.0 / 60.0,
        events,
        ..Default::default()
    }
}

pub(super) fn run_ui_headless(
    ctx: &egui::Context,
    input: RawInput,
    run: impl FnMut(&mut egui::Ui),
) {
    let mut out = ctx.run_ui(input, run);
    out.textures_delta.clear();
}

pub(super) fn escape_event() -> Event {
    Event::Key {
        key: Key::Escape,
        physical_key: Some(Key::Escape),
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }
}
