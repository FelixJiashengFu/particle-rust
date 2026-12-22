use crate::actions::StudioAction;
use egui::{Key, Modifiers};

/// Non-character and modifier-based command shortcuts that remain active in every mode.
pub(super) fn match_command_shortcut(i: &mut egui::InputState) -> StudioAction {
    let (cmd, shift) = (Modifiers::COMMAND, Modifiers::COMMAND | Modifiers::SHIFT);
    [
        (cmd, Key::K, StudioAction::OpenPalette),
        (cmd, Key::L, StudioAction::OpenLab),
        (shift, Key::Z, StudioAction::OpenZao),
        (shift, Key::E, StudioAction::OpenEnergy),
        (shift, Key::D, StudioAction::OpenDeepmd),
        (shift, Key::U, StudioAction::OpenUmbrella),
        (shift, Key::S, StudioAction::SaveStudioScreenshot),
        (cmd, Key::S, StudioAction::SaveYaml),
        (cmd, Key::O, StudioAction::OpenYaml),
        (Modifiers::NONE, Key::F1, StudioAction::ToggleHelp),
    ]
    .into_iter()
    .find_map(|(m, k, a)| i.consume_key(m, k).then_some(a))
    .unwrap_or(StudioAction::None)
}
