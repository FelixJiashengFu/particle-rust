//! A two-coordinate study owns an immutable data snapshot and a profile file
//! bound to its current settings. External checks never run on unapplied edits.
mod controls;
mod map;
mod summary;
#[cfg(test)]
mod tests;
use super::{export, Series, Settings, Study};
use crate::{
    ui::{
        file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
        i18n::{Msg, UiLang},
        theme,
    },
    umbrella::tr,
};
use anyhow::{ensure, Result};
use egui::{Align, Layout, Ui};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
};
use tempfile::TempDir;

pub(crate) enum Action {
    Import,
    Benchmark,
    Frames,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Picker {
    Csv,
    Folder,
}

struct Active {
    study: Study,
    _dir: TempDir,
    profile: PathBuf,
}

impl Active {
    fn calculate(data: Arc<Series>, settings: Settings, cancel: &AtomicBool) -> Result<Self> {
        let study = Study::new(data, settings, cancel)?;
        let dir = tempfile::tempdir()?;
        let profile = dir.path().join("landscape.json");
        fs::write(&profile, export::json(&study)?)?;
        Ok(Self {
            study,
            _dir: dir,
            profile,
        })
    }
}

enum Outcome {
    Loaded(Arc<Series>),
    Ready(Arc<Active>),
    Saved(PathBuf),
}
struct Worker {
    rx: mpsc::Receiver<Result<Outcome>>,
    cancel: Arc<AtomicBool>,
    cancellable: bool,
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(crate) struct Page {
    started: bool,
    source: Option<Arc<Series>>,
    draft: Option<Settings>,
    active: Option<Arc<Active>>,
    check: Option<Arc<Value>>,
    chart: map::Map,
    jobs: Option<Worker>,
    dialogs: AsyncDialogRunner<Picker>,
    saved: Option<PathBuf>,
    error: Option<String>,
    next: Option<Action>,
}

impl Page {
    pub(crate) fn tool_source(&self, ui: &mut Ui, l: UiLang) {
        if let Some(data) = &self.source {
            let source = data.metadata["source"].as_str().unwrap_or("CSV");
            let title = tr(
                l,
                "2D input",
                "二维数据源",
                "Source 2D",
                "2D-Daten",
                "Дані 2D",
            );
            ui.weak(format!(
                "{title} · {source} · N = {}",
                data.observations.len()
            ));
        }
    }
    pub fn busy(&self) -> bool {
        self.jobs.is_some() || self.dialogs.has_active()
    }

    pub fn profile(&self) -> Option<&Path> {
        let a = self.active.as_ref()?;
        (Some(a.study.settings) == self.draft && !self.busy()).then_some(a.profile.as_path())
    }

    fn spawn(
        &mut self,
        ctx: &egui::Context,
        cancellable: bool,
        f: impl FnOnce(&AtomicBool) -> Result<Outcome> + Send + 'static,
    ) {
        let wake = ctx.clone();
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        self.error = None;
        self.saved = None;
        match std::thread::Builder::new()
            .name("landscape".into())
            .spawn(move || {
                let _ = tx.send(f(&flag));
                wake.request_repaint();
            }) {
            Ok(_) => {
                self.jobs = Some(Worker {
                    rx,
                    cancel,
                    cancellable,
                })
            }
            Err(err) => self.error = Some(err.to_string()),
        }
    }

    pub fn load(&mut self, ctx: &egui::Context, path: Option<PathBuf>) {
        self.started = true;
        self.spawn(ctx, false, move |_| {
            Ok(Outcome::Loaded(Arc::new(Series::load(path.as_deref())?)))
        });
    }

    fn analyze(&mut self, ctx: &egui::Context) {
        if let (Some(data), Some(settings)) = (self.source.clone(), self.draft) {
            self.spawn(ctx, true, move |cancel| {
                Ok(Outcome::Ready(Arc::new(Active::calculate(
                    data, settings, cancel,
                )?)))
            });
        }
    }

    fn attach_checked(&mut self, path: &Path) -> Result<()> {
        let Some(profile) = self.profile() else {
            anyhow::bail!("Apply settings before checking the result");
        };
        let check: Value =
            serde_json::from_slice(&super::input::read_limited(path, 32 * 1024 * 1024)?)?;
        ensure!(
            check["schema"] == "particle-landscape-benchmark/1"
                && check["profile_sha256"] == crate::study_bundle::sha256_file(profile)?
                && check["passed"].is_boolean(),
            "Benchmark does not match the current profile"
        );
        self.check = Some(Arc::new(check));
        self.saved = None;
        Ok(())
    }

    pub fn attach(&mut self, path: &Path) {
        self.error = self.attach_checked(path).err().map(|e| format!("{e:#}"));
    }

    fn save(&mut self, ctx: &egui::Context, parent: PathBuf) {
        if self.profile().is_none() {
            return;
        }
        if let Some(a) = self.active.clone() {
            let check = self.check.clone();
            self.spawn(ctx, false, move |_| {
                Ok(Outcome::Saved(export::save_new(
                    &a.study,
                    &parent,
                    check.as_deref(),
                )?))
            });
        }
    }

    fn poll_worker(&mut self, ctx: &egui::Context) {
        let Some(worker) = &self.jobs else { return };
        let value = match worker.rx.try_recv() {
            Ok(v) => v,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(mpsc::TryRecvError::Disconnected) => Err(anyhow::anyhow!("Worker interrupted")),
        };
        let cancelled = worker.cancel.load(Ordering::Relaxed);
        self.jobs = None;
        if cancelled {
            return;
        }
        match value {
            Ok(Outcome::Loaded(data)) => {
                self.draft = Some(Settings::initial(&data));
                self.source = Some(data);
                self.active = None;
                self.check = None;
                self.chart = map::Map::default();
                self.analyze(ctx);
            }
            Ok(Outcome::Ready(a)) => {
                self.check = None;
                self.chart.invalidate();
                self.active = Some(a);
            }
            Ok(Outcome::Saved(path)) => self.saved = Some(path),
            Err(err) => self.error = Some(format!("{err:#}")),
        }
    }

    pub fn poll(&mut self, ctx: &egui::Context, visible: bool) {
        if visible && !self.started {
            self.load(ctx, None);
        }
        self.poll_worker(ctx);
        for dialog in self.dialogs.poll() {
            match dialog {
                DialogResult::Selected {
                    key: Picker::Csv,
                    path,
                } => self.load(ctx, Some(path)),
                DialogResult::Selected {
                    key: Picker::Folder,
                    path,
                } => self.save(ctx, path),
                DialogResult::Cancelled(_) => {}
            }
        }
        if visible && !self.busy() {
            let files = ctx.input(|i| i.raw.dropped_files.clone());
            match files.as_slice() {
                [] => {}
                [f] if f
                    .path()
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("csv")) =>
                {
                    self.load(ctx, Some(f.path().to_owned()))
                }
                _ => self.error = Some("Expected one paired .csv".into()),
            }
        }
    }
    fn open(&mut self, ctx: &egui::Context, key: Picker) {
        let spec = match key {
            Picker::Csv => FileDialogSpec::pick_file().with_filter("CSV", &["csv"]),
            Picker::Folder => FileDialogSpec::pick_folder(),
        };
        if !self.dialogs.open(key, spec, ctx) {
            self.error = Some("File dialog unavailable".into());
        }
    }

    fn results(&mut self, ui: &mut Ui, l: UiLang) {
        let (Some(active), Some(draft)) = (&self.active, &mut self.draft) else {
            return;
        };
        let study = &active.study;
        let same_axes = study.settings.x == draft.x && study.settings.y == draft.y;
        let ready = self.jobs.is_none() && !self.dialogs.has_active();
        if ui.available_width() >= 755. {
            ui.horizontal_top(|ui| {
                let map_width = (ui.available_width() - 282.).min(785.);
                ui.allocate_ui_with_layout(
                    egui::vec2(map_width, 1.),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(map_width);
                        self.chart.draw(ui, l, study, draft, same_axes && ready);
                    },
                );
                ui.add_space(5.);
                ui.vertical(|ui| {
                    ui.set_width(ui.available_width());
                    summary::show(ui, l, study, self.check.as_deref());
                });
            });
        } else {
            self.chart.draw(ui, l, study, draft, same_axes && ready);
            ui.add_space(7.);
            summary::show(ui, l, study, self.check.as_deref());
        }
    }

    pub fn show(&mut self, ui: &mut Ui, l: UiLang) -> Option<Action> {
        if let Some(worker) = &self.jobs {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(tr(
                    l,
                    "Processing data…",
                    "正在处理数据…",
                    "Traitement…",
                    "Berechnung…",
                    "Обробка даних…",
                ));
                if worker.cancellable && ui.button(l.tr(Msg::LabStop)).clicked() {
                    worker.cancel.store(true, Ordering::Relaxed);
                }
            });
        }
        if let Some(e) = &self.error {
            ui.colored_label(theme::rose(), e);
        }
        if self
            .active
            .as_ref()
            .is_some_and(|a| Some(a.study.settings) != self.draft)
        {
            ui.colored_label(
                theme::amber(),
                tr(
                    l,
                    "Showing the last result. Run analysis to apply the selection.",
                    "图中显示上次计算结果。点击“开始分析”应用新选区和参数。",
                    "Dernier résultat affiché. Relancer pour appliquer les modifications.",
                    "Letztes Ergebnis. Änderungen mit neuer Analyse übernehmen.",
                    "Показано попередній результат. Запустіть аналіз для оновлення.",
                ),
            );
        }
        let height = ui.available_height();
        if ui.available_width() >= 860. {
            ui.horizontal_top(|ui| {
                let w = (ui.available_width() * 0.235).clamp(278., 330.);
                ui.allocate_ui_with_layout(
                    egui::vec2(w, height),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(w);
                        egui::ScrollArea::vertical()
                            .id_salt("surface-settings")
                            .auto_shrink([false, false])
                            .show(ui, |ui| self.controls(ui, l));
                    },
                );
                ui.add_space(8.);
                ui.allocate_ui_with_layout(
                    ui.available_size(),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(ui.available_width());
                        egui::ScrollArea::vertical()
                            .id_salt("surface-view")
                            .auto_shrink([false, false])
                            .show(ui, |ui| self.results(ui, l));
                    },
                );
            });
        } else {
            egui::ScrollArea::vertical()
                .id_salt("surface-narrow")
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    self.controls(ui, l);
                    self.results(ui, l);
                });
        }
        self.next.take()
    }
}
