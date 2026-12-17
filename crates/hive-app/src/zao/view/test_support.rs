//! Test-only conveniences for driving the ZAO panel without a Studio focus state.
use super::Panel;
use crate::ui::{i18n::UiLang, palette::ModalFocusState};
use egui::Ui;

impl Panel {
    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang) -> bool {
        let mut focus = ModalFocusState::default();
        self.show_with_focus(ui, lang, &mut focus)
    }
}
