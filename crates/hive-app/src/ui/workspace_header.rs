//! Shared top header bar and Workbench launchers for full-screen workspaces.

use egui::{Align, Button, Layout, RichText, Role, Ui};

use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::accent;

/// Configuration for the shared full-screen workspace header bar.
pub struct WorkspaceHeaderConfig<'a> {
    pub title: &'a str,
    pub back_enabled: bool,
    pub right_note: Option<&'a str>,
}

/// Renders the shared full-screen workspace header bar: brand mark, workspace heading,
/// optional center controls, right-aligned return button, language toggle, and optional note.
/// Returns `true` if the user clicked the return-to-Studio button.
pub fn show_workspace_header(
    ui: &mut Ui,
    lang: &mut UiLang,
    config: WorkspaceHeaderConfig<'_>,
    add_center: impl FnOnce(&mut Ui),
) -> bool {
    show_workspace_header_with_focus(ui, lang, config, false, add_center)
}

/// Like [`show_workspace_header`], optionally moving initial keyboard focus to the return button.
pub fn show_workspace_header_with_focus(
    ui: &mut Ui,
    lang: &mut UiLang,
    config: WorkspaceHeaderConfig<'_>,
    focus_back: bool,
    add_center: impl FnOnce(&mut Ui),
) -> bool {
    let mut back = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new("Particle/Dance")
                .size(20.0)
                .strong()
                .color(accent())
                .extra_letter_spacing(2.0),
        );
        ui.add_space(10.0);
        ui.heading(config.title);
        add_center(ui);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let back_resp = ui.add_enabled(config.back_enabled, Button::new(lang.tr(Msg::LabBack)));
            if focus_back && config.back_enabled {
                back_resp.request_focus();
            }
            if back_resp.clicked() {
                back = true;
            }
            let lang_resp = ui.button(lang.toggle_label());
            glass::a11y_label(
                &lang_resp,
                Role::Button,
                format!("{} ({})", UiLang::SWITCH_HINT, lang.toggle_label()),
            );
            glass::accessible_popover_text(ui, &lang_resp, UiLang::SWITCH_HINT);
            if lang_resp.clicked() {
                *lang = lang.toggle();
            }
            if let Some(note) = config.right_note {
                ui.weak(note);
            }
        });
    });
    back
}

/// Workbench launchers use the same actions as the keyboard and command palette.
pub fn launchers(ui: &mut Ui, lang: UiLang) -> Option<crate::actions::StudioAction> {
    use crate::actions::StudioAction;
    for (label, key, action) in [
        (
            Msg::LabName,
            if cfg!(target_os = "macos") {
                "⌘ L"
            } else {
                "Ctrl L"
            },
            StudioAction::OpenLab,
        ),
        (
            Msg::EnergyLab,
            crate::energy::SHORTCUT,
            StudioAction::OpenEnergy,
        ),
        (
            Msg::UmbrellaLab,
            crate::umbrella::SHORTCUT,
            StudioAction::OpenUmbrella,
        ),
        (
            Msg::DeepmdLab,
            crate::deepmd::SHORTCUT,
            StudioAction::OpenDeepmd,
        ),
        (
            Msg::ZaoOpen,
            if cfg!(target_os = "macos") {
                "⇧⌘ Z"
            } else {
                "Ctrl+Shift+Z"
            },
            StudioAction::OpenZao,
        ),
    ] {
        let mut button =
            egui::Button::new(format!("{}     {key}", lang.tr(label))).corner_radius(9.);
        if matches!(action, StudioAction::OpenLab) {
            button = button.fill(crate::ui::theme::accent_dim());
        }
        if ui.add_sized([ui.available_width(), 30.], button).clicked() {
            return Some(action);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_renders_brand_title_and_controls_in_all_locales() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        for mut lang in UiLang::ALL {
            let current = lang;
            let mut back = false;
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                back = show_workspace_header(
                    ui,
                    &mut lang,
                    WorkspaceHeaderConfig {
                        title: current.tr(Msg::ZaoOpen),
                        back_enabled: true,
                        right_note: Some(current.tr(Msg::LabUnits)),
                    },
                    |_| {},
                );
            });
            out.textures_delta.clear();
            assert!(!back);
            let update = out
                .platform_output
                .accesskit_update
                .expect("accesskit update");
            let has_text = |text: &str| {
                update
                    .nodes
                    .iter()
                    .any(|(_, n)| n.label() == Some(text) || n.value() == Some(text))
            };
            assert!(has_text("Particle/Dance"));
            assert!(has_text(lang.tr(Msg::ZaoOpen)));
            assert!(has_text(lang.tr(Msg::LabBack)));
            let expected_lang = format!("{} ({})", UiLang::SWITCH_HINT, lang.toggle_label());
            assert!(has_text(&expected_lang));
            assert!(has_text(lang.tr(Msg::LabUnits)));
        }
    }
}
