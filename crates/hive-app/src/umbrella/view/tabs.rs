use super::*;
use crate::landscape::Action;
use egui::{Button, RichText};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tab {
    Wham,
    Landscape,
    Tools,
}

impl Panel {
    pub(super) fn show_surface(&mut self, ui: &mut Ui, l: UiLang) {
        match self.surface.show(ui, l) {
            None => return,
            Some(Action::Import) => self.tools.choose_trajectory(),
            Some(Action::Benchmark) => self.tools.choose_check(),
            Some(Action::Frames) => self.tools.choose_frames(),
        }
        self.tab = Tab::Tools;
        ui.ctx().request_repaint();
    }
    pub(super) fn tabs(&mut self, ui: &mut Ui, l: UiLang) {
        let busy = self.busy();
        ui.horizontal_wrapped(|ui| {
            let title = tr(
                l,
                "WHAM profiles",
                "WHAM 自由能曲线",
                "Profils WHAM",
                "WHAM-Profile",
                "Профілі WHAM",
            );
            let tools = tr(
                l,
                "Sampling & validation",
                "采样与验证",
                "Échantillonnage et validation",
                "Sampling und Validierung",
                "Вибірка та перевірка",
            );
            let landscape = tr(
                l,
                "2D landscape",
                "二维自由能图",
                "Paysage 2D",
                "2D-Landschaft",
                "2D-ландшафт",
            );
            for (tab, name) in [
                (Tab::Wham, title),
                (Tab::Landscape, landscape),
                (Tab::Tools, tools),
            ] {
                if ui
                    .add_enabled(
                        !busy,
                        Button::selectable(tab == self.tab, RichText::new(name).strong())
                            .min_size(egui::vec2(120., 33.)),
                    )
                    .clicked()
                {
                    self.tab = tab;
                }
            }
            if let Some(task) = &self.worker {
                ui.spinner();
                if task.cancellable && ui.button(l.tr(Msg::LabStop)).clicked() {
                    task.cancel.store(true, Ordering::Relaxed);
                }
            }
            if self.tab == Tab::Wham && !self.current() && self.study.is_some() {
                ui.colored_label(theme::amber(), l.tr(Msg::EnergyPending));
            }
        });
        if let Some(e) = self.error.as_ref().filter(|_| self.tab != Tab::Landscape) {
            ui.colored_label(theme::rose(), e);
        }
        ui.add_space(9.);
    }
}
