//! Separate Studio workspace. No network traffic until a generation/encoding
//! request, and no replacement of a simulation when returning to Studio.
mod cards;
mod scene;
mod scene_hud;
#[cfg(test)]
mod test_support;

use super::{client::Workbench, Query, Study};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    glass,
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme::*,
    themes::{color32, pal},
    workspace_header::{show_workspace_header_with_focus, WorkspaceHeaderConfig},
};
use anyhow::Result;
use cards::ShelfEntry;
use egui::{Align, Button, Key, Layout, RichText, Ui};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const WORKBENCH_APP: &str = "/Applications/ZAO Workbench.app";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ZaoDialog {
    ExportBundle,
    OpenBundle,
    OpenFile,
}

pub(super) enum Output {
    Geometry(Study),
    Vector { study_id: u64, values: Vec<f32> },
    Exported(PathBuf),
    Launched,
}

pub(crate) struct Panel {
    pub(super) input: Query,
    pub(super) studies: Vec<ShelfEntry>,
    pub(super) active_study: usize,
    pub(super) compare_study_id: Option<u64>,
    next_id: u64,
    pub(super) active: usize,
    pub(super) scene: scene::Scene,
    pub(super) workbench_installed: bool,
    pub(super) job: Option<Receiver<Result<Output>>>,
    pub(super) dialogs: AsyncDialogRunner<ZaoDialog>,
    pub(super) error: Option<String>,
    pub(super) message: String,
    was_text_edit_focused: bool,
}

impl Panel {
    pub fn new(smiles: Option<&str>, port: Option<u16>) -> Self {
        Self::with_bundle(smiles, port, None)
    }

    pub fn from_gui_args(args: &crate::cli::GuiArgs) -> Option<Self> {
        (args.zao || args.zao_bundle.is_some()).then(|| {
            Self::with_bundle(
                args.zao_smiles.as_deref(),
                args.zao_port,
                args.zao_bundle.as_deref(),
            )
        })
    }

    pub fn with_bundle(smiles: Option<&str>, port: Option<u16>, bundle: Option<&Path>) -> Self {
        let mut input = Query {
            smiles: "CC(=O)Oc1ccccc1C(=O)O".into(),
            count: 6,
            port: port.unwrap_or(8765),
            encode: false,
        };
        // Generated with ZAO Workbench v0.9.0 /api/studio/conformers.
        // This offline example includes only RDKit coordinates and energies.
        let ensemble =
            serde_json::from_str(include_str!("aspirin.json")).expect("bundled conformers");
        let demo = Study::new(input.clone(), ensemble).expect("valid bundled geometry");
        if let Some(s) = smiles {
            input.smiles = s.to_owned();
        }
        let workbench_installed =
            cfg!(target_os = "macos") && std::path::Path::new(WORKBENCH_APP).is_dir();
        let mut panel = Self {
            input,
            studies: vec![ShelfEntry::new(1, demo, true)],
            active_study: 0,
            compare_study_id: None,
            next_id: 2,
            active: 0,
            scene: scene::Scene::default(),
            workbench_installed,
            job: None,
            dialogs: AsyncDialogRunner::new(),
            error: None,
            message: String::new(),
            was_text_edit_focused: false,
        };
        if let Some(path) = bundle {
            match Study::load_path(path) {
                Ok(study) => panel.push_study(study),
                Err(e) => panel.error = Some(format!("{e:#}")),
            }
        } else if smiles.is_some() {
            panel.start(false, None);
        }
        panel
    }

    pub(super) fn active_entry(&self) -> &ShelfEntry {
        &self.studies[self.active_study]
    }

    pub(super) fn push_study(&mut self, study: Study) {
        let id = self.next_id;
        self.next_id += 1;
        self.input = study.query.clone();
        self.studies.push(ShelfEntry::new(id, study, false));
        self.active_study = self.studies.len() - 1;
        self.active = 0;
        self.scene.reset();
        self.scene.clear_selection();
    }

    pub(super) fn select_study(&mut self, index: usize) {
        if index < self.studies.len() && index != self.active_study {
            self.active_study = index;
            self.active = 0;
            self.input = self.studies[index].study.query.clone();
            self.scene.clear_selection();
        }
    }

    pub(super) fn remove_study(&mut self, index: usize) {
        if self.studies.len() <= 1 || index >= self.studies.len() {
            return;
        }
        let removed_id = self.studies[index].id;
        self.studies.remove(index);
        if self.compare_study_id == Some(removed_id) {
            self.compare_study_id = None;
        }
        if self.active_study >= self.studies.len() {
            self.active_study = self.studies.len() - 1;
            self.active = 0;
            self.scene.clear_selection();
        } else if index < self.active_study {
            self.active_study -= 1;
        } else if index == self.active_study {
            self.active = 0;
            self.scene.clear_selection();
        }
        self.input = self.studies[self.active_study].study.query.clone();
    }

    pub fn busy(&self) -> bool {
        self.job.is_some() || self.dialogs.has_active()
    }

    fn spawn_job(
        &mut self,
        thread_name: &'static str,
        ctx: Option<egui::Context>,
        work: impl FnOnce() -> Result<Output> + Send + 'static,
    ) {
        if self.busy() {
            return;
        }
        self.error = None;
        self.message.clear();
        let (tx, rx) = mpsc::channel();
        match std::thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                let _ = tx.send(work());
                if let Some(wake) = ctx {
                    wake.request_repaint();
                }
            }) {
            Ok(_) => self.job = Some(rx),
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn start(&mut self, encode: bool, ctx: Option<egui::Context>) {
        let study_id = self.active_entry().id;
        let q = if encode {
            self.active_entry().study.query.clone()
        } else {
            self.input.clone()
        };
        self.spawn_job("zao-local", ctx, move || {
            if encode {
                Workbench::connect(q.port)
                    .and_then(|api| api.encode(&q))
                    .map(|values| Output::Vector { study_id, values })
            } else {
                q.run().map(Output::Geometry)
            }
        });
    }

    fn start_export(&mut self, out: PathBuf, ctx: &egui::Context) {
        let study = Arc::clone(&self.active_entry().study);
        self.spawn_job("zao-export", Some(ctx.clone()), move || {
            study.export(&out)?;
            Ok(Output::Exported(out))
        });
    }

    fn start_load(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.spawn_job("zao-load", Some(ctx.clone()), move || {
            Study::load_path(&path).map(Output::Geometry)
        });
    }

    pub(super) fn run_launcher(program: &str, args: &[&str]) -> Result<Output> {
        let status = std::process::Command::new(program).args(args).status()?;
        if status.success() {
            Ok(Output::Launched)
        } else {
            anyhow::bail!("ZAO Workbench · {status}")
        }
    }

    pub(super) fn start_launch(&mut self, ctx: &egui::Context) {
        self.spawn_job("zao-launch", Some(ctx.clone()), || {
            Self::run_launcher("/usr/bin/open", &[WORKBENCH_APP])
        });
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context, lang: UiLang) {
        for result in self.dialogs.poll() {
            if let DialogResult::Selected { key, path } = result {
                match key {
                    ZaoDialog::ExportBundle => {
                        let now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis();
                        let out = path.join(format!("Particle-Dance-ZAO-{now}"));
                        self.start_export(out, ctx);
                    }
                    ZaoDialog::OpenBundle | ZaoDialog::OpenFile => {
                        self.start_load(path, ctx);
                    }
                }
            }
        }

        let Some(job) = &self.job else {
            return;
        };
        match job.try_recv() {
            Err(TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));
                return;
            }
            Err(TryRecvError::Disconnected) => self.error = Some("ZAO worker stopped".into()),
            Ok(Err(e)) => self.error = Some(format!("{e:#}")),
            Ok(Ok(Output::Geometry(study))) => {
                self.push_study(study);
            }
            Ok(Ok(Output::Vector { study_id, values })) => {
                if let Some(entry) = self.studies.iter_mut().find(|e| e.id == study_id) {
                    entry.set_embedding(values);
                }
            }
            Ok(Ok(Output::Exported(out))) => {
                self.error = None;
                self.message = format!("{} · {}", lang.tr(Msg::LabSaved), out.display());
            }
            Ok(Ok(Output::Launched)) => {
                self.error = None;
            }
        }
        self.job = None;
    }

    fn handle_conformer_keys(&mut self, ctx: &egui::Context) {
        if ctx.text_edit_focused() {
            return;
        }
        let len = self.active_entry().study.molecules.len();
        if len <= 1 {
            return;
        }
        let (up, down) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::NONE, Key::ArrowUp),
                i.consume_key(egui::Modifiers::NONE, Key::ArrowDown),
            )
        });
        if up && self.active > 0 {
            self.active -= 1;
        } else if down && self.active + 1 < len {
            self.active += 1;
        }
    }

    pub fn show_with_focus(
        &mut self,
        ui: &mut Ui,
        lang: &mut UiLang,
        focus: &mut ModalFocusState,
    ) -> bool {
        self.poll(ui.ctx(), *lang);
        let text_edit_active = self.was_text_edit_focused || ui.ctx().text_edit_focused();
        let focus_back = focus.take_pending();
        let mut back = false;
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(18),
            )
            .show(ui, |ui| {
                let current_lang = *lang;
                back = show_workspace_header_with_focus(
                    ui,
                    lang,
                    WorkspaceHeaderConfig {
                        title: current_lang.tr(Msg::ZaoOpen),
                        back_enabled: true,
                        right_note: None,
                    },
                    focus_back,
                    |_| {},
                );
                ui.add_space(8.);
                ui.separator();
                ui.add_space(8.);
                let height = ui.available_height();
                ui.horizontal_top(|ui| {
                    let w = (ui.available_width() * 0.305).clamp(324., 420.);
                    ui.allocate_ui_with_layout(
                        egui::vec2(w, height),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.set_width(w);
                            egui::ScrollArea::vertical()
                                .id_salt("zao-controls")
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    self.controls(ui, *lang);
                                });
                        },
                    );
                    ui.add_space(10.);
                    ui.allocate_ui_with_layout(
                        ui.available_size(),
                        Layout::top_down(Align::Min),
                        |ui| {
                            ui.set_width(ui.available_width());
                            self.viewer(ui, *lang);
                        },
                    );
                });
            });
        self.handle_conformer_keys(ui.ctx());
        if !back
            && !text_edit_active
            && !ui.ctx().text_edit_focused()
            && !egui::Popup::is_any_open(ui.ctx())
            && ui
                .ctx()
                .input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
        {
            back = true;
        }
        self.was_text_edit_focused = ui.ctx().text_edit_focused();
        if self.busy() {
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        back
    }

    fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        cards::show_shelf_card(self, ui, l);
        ui.add_space(10.);
        if cards::show_input_card(self, ui, l) {
            self.start(false, Some(ui.ctx().clone()));
        }
        ui.add_space(10.);
        cards::show_conformers_card(self, ui, l);
        ui.add_space(10.);
        if cards::show_embedding_card(self, ui, l) {
            self.start(true, Some(ui.ctx().clone()));
        }
    }

    fn viewer(&mut self, ui: &mut Ui, l: UiLang) {
        let entry = &self.studies[self.active_study];
        let study = Arc::clone(&entry.study);
        let is_example = entry.is_example;
        let mol = &study.molecules[self.active];
        let ref_mol = (self.active > 0).then(|| &study.molecules[0]);
        let e = &study.ensemble;
        ui.horizontal_wrapped(|ui| {
            if is_example {
                pill_badge(ui, l.tr(Msg::ZaoDemo), accent(), accent_dim());
            }
            crate::ui::glass::focusable_label_popover(
                ui,
                RichText::new(&e.canonical).monospace().size(16.).strong(),
                &e.canonical,
                &e.canonical,
            );
            ui.weak(format!(
                "{} {}   ·   #{:02} / {:02}",
                mol.elements.len(),
                l.tr(Msg::ZaoAtoms),
                self.active + 1,
                e.conformers.len()
            ));
        });
        ui.add_space(8.);
        self.scene.show(ui, mol, ref_mol, l);
        ui.add_space(7.);
        let can_dialog = !self.busy();
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::ZaoCopy)).clicked() {
                ui.ctx().copy_text(study.xyz(self.active));
                self.message = l.tr(Msg::ZaoCopied).to_string();
            }
            if ui
                .add_enabled(can_dialog, Button::new(l.tr(Msg::ZaoOpenBundle)))
                .clicked()
            {
                self.dialogs.open(
                    ZaoDialog::OpenBundle,
                    FileDialogSpec::pick_folder(),
                    ui.ctx(),
                );
            }
            if ui
                .add_enabled(can_dialog, Button::new(l.tr(Msg::ZaoOpenFile)))
                .clicked()
            {
                self.dialogs.open(
                    ZaoDialog::OpenFile,
                    FileDialogSpec::pick_file()
                        .with_filter("Molecular files", &["sdf", "mol", "xyz"]),
                    ui.ctx(),
                );
            }
            if ui
                .add_enabled(can_dialog, Button::new(l.tr(Msg::ZaoExport)))
                .clicked()
            {
                self.dialogs.open(
                    ZaoDialog::ExportBundle,
                    FileDialogSpec::pick_folder(),
                    ui.ctx(),
                );
            }
            ui.weak(if study.embedding.is_some() {
                "XYZ  /  SDF  /  CSV  /  JSON  /  ZAO 2048"
            } else {
                "XYZ  /  SDF  /  CSV  /  JSON"
            });
        });
        glass::a11y_live_status(
            ui,
            ui.make_persistent_id("zao-message-status"),
            &self.message,
        );
        if !self.message.is_empty() {
            ui.colored_label(emerald(), &self.message);
        }
    }
}

/// Mounts a persistent assertive AccessKit `Role::Alert` (`Live::Assertive`) node across frames
/// without moving focus or taking visual layout space.
pub(super) fn mount_live_alert(ui: &mut Ui, id_salt: &str, message: &str) {
    let rect = egui::Rect::from_min_size(ui.next_widget_position(), egui::Vec2::splat(1.0));
    let resp = ui.interact(rect, ui.make_persistent_id(id_salt), egui::Sense::empty());
    glass::a11y_live_region(&resp, true, message);
}
