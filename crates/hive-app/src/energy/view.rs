use super::{analyze, export, Mode, Settings};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme::*,
    themes::{color32, pal},
    workspace_header::{show_workspace_header_with_focus, WorkspaceHeaderConfig},
};
use anyhow::Result;
use egui::{Align, Button, Layout, RichText, Ui};
use serde_json::Value;
use std::{
    path::PathBuf,
    sync::{mpsc, Arc},
    time::Duration,
};

mod messages;
mod plot;
mod results;

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Dialog {
    Load,
    Export,
}

enum Outcome {
    Study(Arc<Value>),
    Saved(PathBuf),
}

pub struct Panel {
    mode: Mode,
    source: Option<PathBuf>,
    settings: Settings,
    applied: Settings,
    dialogs: AsyncDialogRunner<Dialog>,
    task: Option<mpsc::Receiver<Result<Outcome>>>,
    result: Option<Arc<Value>>,
    error: Option<String>,
    saved: Option<PathBuf>,
    display: results::Display,
    editing: bool,
}

impl Panel {
    pub fn new(mode: Mode, path: Option<PathBuf>, ctx: &egui::Context) -> Self {
        let mut panel = Self {
            mode,
            source: path,
            settings: Settings::default(),
            applied: Settings::default(),
            dialogs: AsyncDialogRunner::new(),
            task: None,
            result: None,
            error: None,
            saved: None,
            display: results::Display::default(),
            editing: false,
        };
        panel.run(ctx);
        panel
    }

    pub fn busy(&self) -> bool {
        self.task.is_some() || self.dialogs.has_active()
    }

    fn spawn(
        &mut self,
        ctx: &egui::Context,
        job: impl FnOnce() -> Result<Outcome> + Send + 'static,
    ) {
        let wake = ctx.clone();
        let (tx, rx) = mpsc::channel();
        self.error = None;
        self.saved = None;
        match std::thread::Builder::new()
            .name("energy-analysis".to_string())
            .spawn(move || {
                let _ = tx.send(job());
                wake.request_repaint();
            }) {
            Ok(_) => self.task = Some(rx),
            Err(err) => self.error = Some(err.to_string()),
        }
    }

    fn run(&mut self, ctx: &egui::Context) {
        self.result = None;
        self.display = results::Display::default();
        let (mode, path, settings) = (self.mode, self.source.clone(), self.settings);
        self.spawn(ctx, move || {
            let result = analyze(mode, path.as_deref(), settings, UiLang::En)?;
            Ok(Outcome::Study(Arc::new(result)))
        });
    }

    fn load(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.settings.synthetic = false;
        self.source = Some(path);
        self.run(ctx);
    }

    fn export(&mut self, folder: PathBuf, lang: UiLang, ctx: &egui::Context) {
        let Some(result) = self.result.clone() else {
            return;
        };
        let mode = self.mode;
        self.spawn(ctx, move || {
            let path = export::export_new(&folder, mode, &result, lang)?;
            Ok(Outcome::Saved(path.join("index.html")))
        });
    }

    fn poll(&mut self, ctx: &egui::Context, lang: UiLang) {
        if let Some(task) = &self.task {
            match task.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.error = Some("Analysis interrupted".into())
                }
                Ok(Err(e)) => self.error = Some(format!("{e:#}")),
                Ok(Ok(Outcome::Saved(path))) => self.saved = Some(path),
                Ok(Ok(Outcome::Study(data))) => {
                    self.applied = self.settings;
                    self.display = results::Display::for_data(self.mode, &data);
                    self.result = Some(data);
                }
            }
            self.task = None;
        }
        for result in self.dialogs.poll() {
            match result {
                DialogResult::Selected {
                    key: Dialog::Load,
                    path,
                } => self.load(path, ctx),
                DialogResult::Selected {
                    key: Dialog::Export,
                    path,
                } => self.export(path, lang, ctx),
                DialogResult::Cancelled(_) => {}
            }
        }
        if !self.busy() {
            let files = ctx.input(|i| i.raw.dropped_files.clone());
            if !files.is_empty() {
                if let [file] = files.as_slice() {
                    self.load(file.path().to_path_buf(), ctx);
                } else {
                    self.error = Some(lang.tr(Msg::EnergyDrop).to_owned());
                }
            }
        }
    }

    fn dialog(&mut self, ui: &Ui, key: Dialog) {
        let spec = match key {
            Dialog::Load => FileDialogSpec::pick_file().with_filter("CSV", &["csv"]),
            Dialog::Export => FileDialogSpec::pick_folder(),
        };
        if !self.dialogs.open(key, spec, ui.ctx()) {
            self.error = Some("Could not open file picker".to_owned());
        }
    }

    fn tabs(&mut self, ui: &mut Ui, lang: UiLang) {
        ui.horizontal_wrapped(|ui| {
            for mode in Mode::ALL {
                let active = self.mode == mode;
                let btn = Button::selectable(
                    active,
                    RichText::new(lang.tr(mode.title())).size(15.).strong(),
                )
                .min_size(egui::vec2(142., 35.))
                .corner_radius(8.);
                if ui.add(btn).clicked() && !active {
                    *self = Self::new(mode, None, ui.ctx());
                }
            }
        });
    }

    fn source_controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(6.);
        if let Some(path) = &self.source {
            let response = ui.label(
                RichText::new(path.file_name().unwrap_or_default().to_string_lossy()).strong(),
            );
            crate::ui::glass::accessible_popover_text(ui, &response, &path.display().to_string());
            ui.checkbox(&mut self.settings.synthetic, l.tr(Msg::EnergyMark));
        } else {
            pill_badge(ui, l.tr(Msg::EnergySample), amber(), amber_dim());
        }
        ui.add_space(6.);
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.dialog(ui, Dialog::Load);
            }
            if ui.button(l.tr(Msg::EnergyExample)).clicked() {
                *self = Self::new(self.mode, None, ui.ctx());
            }
        });
        ui.weak(l.tr(Msg::EnergyDrop));
        ui.add_space(6.);
        ui.collapsing(l.tr(Msg::EnergyColumns), |ui| {
            for key in self.mode.headers().split(',') {
                let optional = Some(key) == self.mode.optional();
                ui.monospace(if optional {
                    format!("{key}  ({})", l.tr(Msg::EnergyOptional))
                } else {
                    key.to_owned()
                });
            }
        });
    }

    fn parameters(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(5.);
        let s = &mut self.settings;
        let note = match self.mode {
            Mode::Hydrogen => {
                parameter(
                    ui,
                    l.tr(Msg::EnergyStack),
                    egui::DragValue::new(&mut s.cells).range(1..=u32::MAX),
                );
                Msg::EnergyHInfo
            }
            Mode::Her => {
                ui.strong("ΔG = ΔE + ΔZPE − TΔS + ΔG(other)");
                Msg::EnergySiteInfo
            }
            Mode::Battery => {
                parameter(
                    ui,
                    l.tr(Msg::EnergyLimit),
                    egui::DragValue::new(&mut s.eol_pct)
                        .speed(0.1)
                        .range(0.001..=99.999),
                );
                ui.checkbox(&mut s.project, l.tr(Msg::EnergyProject));
                Msg::EnergyCellInfo
            }
            Mode::Transport => {
                parameter(
                    ui,
                    l.tr(Msg::EnergyFirst),
                    egui::DragValue::new(&mut s.start).speed(0.01),
                );
                parameter(
                    ui,
                    l.tr(Msg::EnergyLast),
                    egui::DragValue::new(&mut s.stop).speed(0.01),
                );
                Msg::EnergyIonInfo
            }
        };
        ui.add_space(5.);
        ui.label(RichText::new(l.tr(note)).size(13.).color(text_secondary()));
        ui.add_space(8.);
        if ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong()).fill(accent_dim()),
            )
            .clicked()
        {
            self.run(ui.ctx());
        }
    }

    fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        let enabled = !self.busy();
        ui.add_enabled_ui(enabled, |ui| {
            card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.source_controls(ui, l);
            });
            ui.add_space(9.);
            card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.parameters(ui, l);
            });
            ui.add_space(10.);
            let ready = self.result.is_some() && self.settings == self.applied && !self.busy();
            let export = Button::new(l.tr(Msg::EnergyExport))
                .min_size(egui::vec2(ui.available_width(), 32.));
            if ui.add_enabled(ready, export).clicked() {
                self.dialog(ui, Dialog::Export);
            }
        });
        if let Some(path) = &self.saved {
            ui.label(RichText::new(path.display().to_string()).color(emerald()));
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
        if let Some(err) = &self.error {
            ui.colored_label(rose(), err);
        }
    }

    fn body(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.busy(), |ui| self.tabs(ui, l));
        ui.add_space(12.);
        let h = ui.available_height();
        ui.horizontal_top(|ui| {
            let width = (ui.available_width() * 0.25).clamp(264., 346.);
            ui.allocate_ui_with_layout(egui::vec2(width, h), Layout::top_down(Align::Min), |ui| {
                ui.set_width(width);
                egui::ScrollArea::vertical()
                    .id_salt("energy-controls")
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.controls(ui, l));
            });
            ui.add_space(9.);
            ui.allocate_ui_with_layout(ui.available_size(), Layout::top_down(Align::Min), |ui| {
                ui.set_width(ui.available_width());
                if self.busy() {
                    ui.spinner();
                }
                if self.applied != self.settings && self.result.is_some() {
                    ui.colored_label(amber(), l.tr(Msg::EnergyPending));
                } else if let Some(result) = &self.result {
                    self.display.show(ui, l, self.mode, result);
                } else if self.error.is_some() {
                    ui.heading(l.tr(Msg::EnergyColumns));
                    ui.label(self.mode.headers().replace(',', ", "));
                }
            });
        });
    }

    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang, focus: &mut ModalFocusState) -> bool {
        let ctx = ui.ctx().clone();
        self.poll(&ctx, *lang);
        let mut back = false;
        let text_active = self.editing || ctx.text_edit_focused();
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(18),
            )
            .show(ui, |ui| {
                let title = lang.tr(Msg::EnergyLab);
                back = show_workspace_header_with_focus(
                    ui,
                    lang,
                    WorkspaceHeaderConfig {
                        title,
                        back_enabled: !self.busy(),
                        right_note: None,
                    },
                    !self.busy() && focus.take_pending(),
                    |_| {},
                );
                ui.add_space(6.);
                ui.separator();
                ui.add_space(8.);
                self.body(ui, *lang);
            });
        self.editing = ctx.text_edit_focused();
        if self.busy() {
            ctx.request_repaint_after(Duration::from_millis(80));
            return false;
        }
        back || (!self.editing
            && !text_active
            && !egui::Popup::is_any_open(&ctx)
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)))
    }
}

fn parameter(ui: &mut Ui, label: &str, control: egui::DragValue<'_>) {
    ui.horizontal_wrapped(|ui| {
        let id = ui.label(label).id;
        ui.add(control).labelled_by(id);
    });
}

#[cfg(test)]
mod tests;
