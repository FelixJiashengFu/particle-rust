mod focus_and_trapping;
mod focus_ring_and_live_status;
mod search_and_shortcuts;

use egui::{Key, Modifiers, Rect};
use hive_core::builtin_presets;

use crate::app_state::StudioState;
use crate::ui::i18n::UiLang;

pub(super) fn test_state(lang: UiLang) -> StudioState {
    let preset = &builtin_presets()[0];
    StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap()
}

pub(super) fn key_event(key: Key, modifiers: Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

pub(super) fn raw_input_with(screen: Rect, events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(screen),
        events,
        ..Default::default()
    }
}

pub(super) fn run_ui_frame(
    ctx: &egui::Context,
    screen: Rect,
    events: Vec<egui::Event>,
    f: impl FnMut(&mut egui::Ui),
) -> egui::FullOutput {
    let mut out = ctx.run_ui(raw_input_with(screen, events), f);
    out.textures_delta.clear();
    out
}
