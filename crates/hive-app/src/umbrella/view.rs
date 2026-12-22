//! Studio's free-energy workspace. The native path never requires a Python installation.
mod controls;
mod study;
#[cfg(test)]
mod tests;

use super::{
    results::Results,
    tools::{Event, Tools},
    tr,
};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme,
    themes::{color32, pal},
    workspace_header::{show_workspace_header_with_focus, WorkspaceHeaderConfig},
};
use anyhow::Result;
use egui::{Align, Button, Layout, RichText, Ui};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};
use study::{Checks, Dataset, Settings, Source, Study};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Picker {
    Import,
    Export,
}

enum Outcome {
    Loaded(Arc<Dataset>),
    Ready(Arc<Study>),
    Exported(PathBuf),
}

struct Worker {
    rx: mpsc::Receiver<Result<Outcome>>,
    cancel: Arc<AtomicBool>,
    cancellable: bool,
}

pub struct Panel {
    data: Option<Arc<Dataset>>,
    study: Option<Arc<Study>>,
    draft: Settings,
    checks: Checks,
    results: Results,
    tools: Tools,
    advanced: bool,
    dialogs: AsyncDialogRunner<Picker>,
    worker: Option<Worker>,
    error: Option<String>,
    saved: Option<PathBuf>,
    editing: bool,
    first: bool,
}

impl Drop for Panel {
    fn drop(&mut self) {
        if let Some(w) = &self.worker {
            w.cancel.store(true, Ordering::Relaxed);
        }
    }
}

impl Panel {
    pub fn new() -> Self {
        Self {
            data: None,
            study: None,
            draft: Settings::default(),
            checks: Checks::default(),
            results: Results::new(),
            tools: Tools::new(),
            advanced: false,
            dialogs: AsyncDialogRunner::new(),
            worker: None,
            error: None,
            saved: None,
            editing: false,
            first: true,
        }
    }
    pub fn busy(&self) -> bool {
        self.worker.is_some() || self.dialogs.has_active() || self.tools.busy()
    }
    fn current(&self) -> bool {
        self.study
            .as_ref()
            .is_some_and(|s| s.settings == self.draft)
    }
    fn spawn(
        &mut self,
        ctx: &egui::Context,
        cancellable: bool,
        job: impl FnOnce(&AtomicBool) -> Result<Outcome> + Send + 'static,
    ) {
        let wake = ctx.clone();
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        self.saved = None;
        self.error = None;
        match std::thread::Builder::new()
            .name("umbrella-analysis".into())
            .spawn(move || {
                let _ = tx.send(job(&flag));
                wake.request_repaint();
            }) {
            Ok(_) => {
                self.worker = Some(Worker {
                    rx,
                    cancel,
                    cancellable,
                })
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }
    fn load(&mut self, ctx: &egui::Context, source: Source) {
        self.first = false;
        self.advanced = false;
        self.spawn(ctx, false, move |_| {
            Ok(Outcome::Loaded(Arc::new(Dataset::load(source)?)))
        });
    }
    fn analyze(&mut self, ctx: &egui::Context) {
        let Some(data) = self.data.clone() else {
            return;
        };
        let settings = self.draft;
        self.spawn(ctx, true, move |cancel| {
            Ok(Outcome::Ready(Arc::new(data.analyze(settings, cancel)?)))
        });
    }
    fn export(&mut self, ctx: &egui::Context, folder: PathBuf) {
        if !self.current() {
            return;
        }
        let (Some(dataset), Some(study)) = (self.data.clone(), self.study.clone()) else {
            return;
        };
        let checks = self.checks.clone();
        self.spawn(ctx, false, move |_| {
            Ok(Outcome::Exported(study::save(
                &folder, &dataset, &study, &checks,
            )?))
        });
    }
    fn poll_native(&mut self, ctx: &egui::Context, l: UiLang) {
        let Some(job) = &self.worker else { return };
        let result = match job.rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => {
                Err(anyhow::anyhow!("WHAM worker interrupted"))
            }
        };
        let cancelled = job.cancel.load(Ordering::Relaxed);
        self.worker = None;
        if cancelled {
            self.error = Some(l.tr(Msg::LabJobCancelled).into());
            return;
        }
        match result {
            Err(e) => self.error = Some(format!("{e:#}")),
            Ok(Outcome::Exported(path)) => self.saved = Some(path),
            Ok(Outcome::Loaded(data)) => {
                self.draft = data.settings;
                self.data = Some(data);
                self.study = None;
                self.checks = Checks::default();
                self.analyze(ctx);
            }
            Ok(Outcome::Ready(study)) => {
                self.results = Results::new();
                self.study = Some(study);
                self.checks = Checks::default();
            }
        }
    }

    fn poll(&mut self, ctx: &egui::Context, l: UiLang) {
        if self.first {
            self.load(ctx, Source::Well);
        }
        self.poll_native(ctx, l);
        if let Some(event) = self.tools.poll(ctx) {
            match event {
                Event::Csv(path) => self.load(ctx, Source::File(path)),
                Event::Thinned(path) => {
                    // Preserve the exact grid used by PyMBAR. The original
                    // sidecar remains tied to the unthinned input.
                    let settings = self.draft;
                    self.advanced = false;
                    self.spawn(ctx, false, move |_| {
                        let mut data = Dataset::load(Source::File(path))?;
                        data.settings = Settings {
                            bootstrap: false,
                            ..settings
                        };
                        Ok(Outcome::Loaded(Arc::new(data)))
                    });
                }
                Event::Mbar(ref path) | Event::Benchmark(ref path) => {
                    let exact = matches!(event, Event::Benchmark(_));
                    if let Some(study) = &self.study {
                        self.error = self
                            .checks
                            .attach(study, path, exact)
                            .err()
                            .map(|e| format!("{e:#}"));
                        self.saved = None;
                        self.advanced = false;
                    }
                }
            }
        }
        for result in self.dialogs.poll() {
            match result {
                DialogResult::Selected {
                    key: Picker::Import,
                    path,
                } => self.load(ctx, Source::File(path)),
                DialogResult::Selected {
                    key: Picker::Export,
                    path,
                } => self.export(ctx, path),
                DialogResult::Cancelled(_) => {}
            }
        }
        if !self.busy() && !self.advanced {
            let files = ctx.input(|i| i.raw.dropped_files.clone());
            match files.as_slice() {
                [] => {}
                [f] if f
                    .path()
                    .extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("csv")) =>
                {
                    self.load(ctx, Source::File(f.path().to_path_buf()));
                }
                _ => self.error = Some(l.tr(Msg::EnergyDrop).to_owned()),
            }
        }
    }

    fn browse(&mut self, ui: &Ui, kind: Picker) {
        let spec = match kind {
            Picker::Import => FileDialogSpec::pick_file().with_filter("CSV", &["csv"]),
            Picker::Export => FileDialogSpec::pick_folder(),
        };
        if !self.dialogs.open(kind, spec, ui.ctx()) {
            self.error = Some("File dialog unavailable".into());
        }
    }

    fn tabs(&mut self, ui: &mut Ui, l: UiLang) {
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
            for (advanced, name) in [(false, title), (true, tools)] {
                if ui
                    .add_enabled(
                        !busy,
                        Button::selectable(advanced == self.advanced, RichText::new(name).strong())
                            .min_size(egui::vec2(120., 33.)),
                    )
                    .clicked()
                {
                    self.advanced = advanced;
                }
            }
            if let Some(task) = &self.worker {
                ui.spinner();
                if task.cancellable && ui.button(l.tr(Msg::LabStop)).clicked() {
                    task.cancel.store(true, Ordering::Relaxed);
                }
            }
            if !self.current() && self.study.is_some() {
                ui.colored_label(theme::amber(), l.tr(Msg::EnergyPending));
            }
        });
        if let Some(e) = &self.error {
            ui.colored_label(theme::rose(), e);
        }
        ui.add_space(9.);
    }

    fn chart(&mut self, ui: &mut Ui, l: UiLang) {
        if let Some(s) = &self.study {
            self.results.show(
                ui,
                l,
                &s.profile,
                self.checks.mbar.as_deref(),
                self.checks.analytic.as_deref(),
            );
        } else if self.worker.is_some() {
            ui.centered_and_justified(|ui| {
                ui.spinner();
            });
        } else {
            ui.heading(l.tr(Msg::EnergyInput));
            ui.monospace("window,step,cv,center,kappa");
            ui.label("U / kBT = ½ κ (CV − center)²");
        }
    }

    fn body(&mut self, ui: &mut Ui, l: UiLang) {
        self.tabs(ui, l);
        if self.advanced {
            egui::ScrollArea::vertical()
                .id_salt("umbrella-tools")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let input = self.data.as_ref().map(|d| d.csv.as_path());
                    let profile = self
                        .study
                        .as_ref()
                        .filter(|s| s.settings == self.draft)
                        .map(|s| s.path.as_path());
                    let s = self.draft;
                    if let Some(data) = &self.data {
                        self.source_label(ui, l, &data.source);
                        ui.add_space(6.);
                    }
                    self.tools
                        .show(ui, l, input, profile, (s.min, s.max, s.bins));
                });
        } else if ui.available_width() < 850. {
            egui::ScrollArea::vertical()
                .id_salt("umbrella-stacked")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    self.controls(ui, l);
                    ui.add_space(10.);
                    self.chart(ui, l);
                });
        } else {
            let h = ui.available_height();
            ui.horizontal_top(|ui| {
                let width = (ui.available_width() * 0.24).clamp(260., 328.);
                ui.allocate_ui_with_layout(
                    egui::vec2(width, h),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(width);
                        egui::ScrollArea::vertical()
                            .id_salt("umbrella-sidebar")
                            .auto_shrink([false, false])
                            .show(ui, |ui| self.controls(ui, l));
                    },
                );
                ui.add_space(9.);
                ui.allocate_ui_with_layout(
                    ui.available_size(),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(ui.available_width());
                        egui::ScrollArea::vertical()
                            .id_salt("umbrella-results")
                            .auto_shrink([false, false])
                            .show(ui, |ui| self.chart(ui, l));
                    },
                );
            });
        }
    }
    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang, focus: &mut ModalFocusState) -> bool {
        let ctx = ui.ctx().clone();
        self.poll(&ctx, *lang);
        let editing = self.editing || ctx.text_edit_focused();
        let mut back = false;
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(16),
            )
            .show(ui, |ui| {
                let title = lang.tr(Msg::UmbrellaLab);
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
                ui.add_space(5.);
                ui.separator();
                ui.add_space(7.);
                self.body(ui, *lang);
            });
        self.editing = ctx.text_edit_focused();
        if self.busy() {
            ctx.request_repaint_after(Duration::from_millis(60));
            return false;
        }
        back || (!self.editing
            && !editing
            && !egui::Popup::is_any_open(&ctx)
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)))
    }
}
