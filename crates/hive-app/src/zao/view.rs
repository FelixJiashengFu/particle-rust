//! Separate Studio workspace. No network traffic until a generation/encoding
//! request, and no replacement of a simulation when returning to Studio.
mod scene;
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
use egui::{Align, Button, Layout, RichText, Ui};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const WORKBENCH_APP: &str = "/Applications/ZAO Workbench.app";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ZaoDialog {
    ExportBundle,
}

pub(super) enum Output {
    Geometry(Study),
    Vector(Vec<f32>),
    Exported(PathBuf),
    Launched,
}

pub(crate) struct Panel {
    pub(super) input: Query,
    pub(super) result: Arc<Study>,
    example: bool,
    active: usize,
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
        let result = Arc::new(Study::new(input.clone(), ensemble).expect("valid bundled geometry"));
        if let Some(s) = smiles {
            input.smiles = s.to_owned();
        }
        let workbench_installed =
            cfg!(target_os = "macos") && std::path::Path::new(WORKBENCH_APP).is_dir();
        let mut panel = Self {
            input,
            result,
            example: true,
            active: 0,
            scene: scene::Scene::default(),
            workbench_installed,
            job: None,
            dialogs: AsyncDialogRunner::new(),
            error: None,
            message: String::new(),
            was_text_edit_focused: false,
        };
        if smiles.is_some() {
            panel.start(false, None);
        }
        panel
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
        let q = if encode {
            self.result.query.clone()
        } else {
            self.input.clone()
        };
        self.spawn_job("zao-local", ctx, move || {
            if encode {
                Workbench::connect(q.port)
                    .and_then(|api| api.encode(&q))
                    .map(Output::Vector)
            } else {
                q.run().map(Output::Geometry)
            }
        });
    }

    fn start_export(&mut self, out: PathBuf, ctx: &egui::Context) {
        let study = Arc::clone(&self.result);
        self.spawn_job("zao-export", Some(ctx.clone()), move || {
            study.export(&out)?;
            Ok(Output::Exported(out))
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

    fn start_launch(&mut self, ctx: &egui::Context) {
        self.spawn_job("zao-launch", Some(ctx.clone()), || {
            Self::run_launcher("/usr/bin/open", &[WORKBENCH_APP])
        });
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context, lang: UiLang) {
        for result in self.dialogs.poll() {
            if let DialogResult::Selected {
                key: ZaoDialog::ExportBundle,
                path,
            } = result
            {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis();
                let out = path.join(format!("Particle-Dance-ZAO-{now}"));
                self.start_export(out, ctx);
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
                self.result = Arc::new(study);
                self.active = 0;
                self.example = false;
                self.scene.reset();
            }
            Ok(Ok(Output::Vector(values))) => {
                Arc::make_mut(&mut self.result).embedding = Some(values);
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
                    let w = (ui.available_width() * 0.305).clamp(314., 405.);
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
        if self.show_input_card(ui, l) {
            self.start(false, Some(ui.ctx().clone()));
        }
        ui.add_space(10.);
        self.show_conformers_card(ui, l);
        ui.add_space(10.);
        if self.show_embedding_card(ui, l) {
            self.start(true, Some(ui.ctx().clone()));
        }
    }

    fn show_input_card(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        let busy = self.busy();
        let mut generate = false;
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.heading(l.tr(Msg::ZaoInput));
            ui.weak(l.tr(Msg::ZaoLocal));
            if self.workbench_installed && !busy && ui.button(l.tr(Msg::ZaoLaunch)).clicked() {
                self.start_launch(ui.ctx());
            }
            ui.add_space(8.);
            ui.add_enabled_ui(!busy, |ui| {
                let smiles_label = ui.label("SMILES");
                let smiles_resp = ui
                    .add(
                        egui::TextEdit::singleline(&mut self.input.smiles)
                            .font(egui::TextStyle::Monospace)
                            .char_limit(2048)
                            .desired_width(f32::INFINITY),
                    )
                    .labelled_by(smiles_label.id);
                glass::a11y_name(&smiles_resp, "SMILES");
                ui.horizontal_wrapped(|ui| {
                    let count_text = l.tr(Msg::ZaoCount);
                    let count_label = ui.label(count_text);
                    let count_resp = ui
                        .add(egui::DragValue::new(&mut self.input.count).range(1..=8))
                        .labelled_by(count_label.id);
                    glass::a11y_name(&count_resp, count_text);
                    ui.add_space(12.);
                    let port_text = l.tr(Msg::ZaoPort);
                    let port_label = ui.label(port_text);
                    let port_resp = ui
                        .add(egui::DragValue::new(&mut self.input.port).range(1..=65535))
                        .labelled_by(port_label.id);
                    glass::a11y_name(&port_resp, port_text);
                });
                ui.add_space(5.);
                generate = ui
                    .add_sized(
                        [ui.available_width(), 32.],
                        Button::new(RichText::new(l.tr(Msg::ZaoGenerate)).strong())
                            .fill(accent_dim()),
                    )
                    .clicked();
            });
            let busy_msg = if busy { l.tr(Msg::ZaoWorking) } else { "" };
            glass::a11y_live_status(ui, ui.make_persistent_id("zao-busy-status"), busy_msg);
            if busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(busy_msg);
                });
            }
            let stale_msg = if self.input != self.result.query && !busy {
                l.tr(Msg::ZaoStale)
            } else {
                ""
            };
            glass::a11y_live_status(ui, ui.make_persistent_id("zao-stale-status"), stale_msg);
            if !stale_msg.is_empty() {
                ui.colored_label(amber(), stale_msg);
            }
            mount_live_alert(ui, "zao-error-alert", self.error.as_deref().unwrap_or(""));
            if let Some(e) = &self.error {
                ui.colored_label(rose(), e);
            }
        });
        generate
    }

    fn show_conformers_card(&mut self, ui: &mut Ui, l: UiLang) {
        let e = &self.result.ensemble;
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.heading(l.tr(Msg::ZaoModels));
                pill_badge(ui, &e.method, emerald(), emerald_dim());
            });
            ui.weak(l.tr(Msg::ZaoUnits));
            ui.add_space(6.);
            egui::Grid::new("zao-energies")
                .spacing([12., 6.])
                .show(ui, |ui| {
                    ui.weak("#");
                    ui.weak("E");
                    ui.weak("ΔE");
                    ui.end_row();
                    for (i, c) in e.conformers.iter().enumerate() {
                        ui.selectable_value(&mut self.active, i, format!("{:02}", i + 1));
                        ui.monospace(format!("{:.4}", c.energy));
                        ui.monospace(format!("{:.4}", c.relative_energy));
                        if !c.converged {
                            ui.colored_label(amber(), l.tr(Msg::ZaoNotConverged));
                        }
                        ui.end_row();
                    }
                });
            let stereo_msg = if e.unspecified_stereo > 0 {
                format!("{} · {}", l.tr(Msg::ZaoStereo), e.unspecified_stereo)
            } else {
                String::new()
            };
            mount_live_alert(ui, "zao-stereo-alert", &stereo_msg);
            if !stereo_msg.is_empty() {
                ui.colored_label(amber(), &stereo_msg);
            }
        });
    }

    fn show_embedding_card(&self, ui: &mut Ui, l: UiLang) -> bool {
        let mut encode = false;
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.heading(l.tr(Msg::ZaoEmbedding));
            if let Some(v) = &self.result.embedding {
                let norm = v
                    .iter()
                    .fold(0_f64, |a, b| a + f64::from(*b).powi(2))
                    .sqrt();
                ui.colored_label(
                    emerald(),
                    format!(
                        "{} {}   ·   L2 {norm:.4}",
                        v.len(),
                        l.tr(Msg::ZaoDimensions)
                    ),
                );
                ui.monospace(format!(
                    "{:.4}  {:.4}  {:.4}  {:.4} …",
                    v[0], v[1], v[2], v[3]
                ));
            } else {
                ui.weak(l.tr(Msg::ZaoNotice));
                ui.add_space(5.);
                encode = ui
                    .add_enabled(
                        !self.busy() && self.input == self.result.query,
                        Button::new(l.tr(Msg::ZaoEncode)),
                    )
                    .clicked();
            }
        });
        encode
    }

    fn viewer(&mut self, ui: &mut Ui, l: UiLang) {
        let mol = &self.result.molecules[self.active];
        let e = &self.result.ensemble;
        ui.horizontal_wrapped(|ui| {
            if self.example {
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
        self.scene.show(ui, mol, l);
        ui.add_space(7.);
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::ZaoCopy)).clicked() {
                ui.ctx().copy_text(self.result.xyz(self.active));
                self.message = l.tr(Msg::ZaoCopied).to_string();
            }
            if ui
                .add_enabled(!self.busy(), Button::new(l.tr(Msg::ZaoExport)))
                .clicked()
            {
                self.dialogs.open(
                    ZaoDialog::ExportBundle,
                    FileDialogSpec::pick_folder(),
                    ui.ctx(),
                );
            }
            ui.weak(if self.result.embedding.is_some() {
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
fn mount_live_alert(ui: &mut Ui, id_salt: &str, message: &str) {
    let rect = egui::Rect::from_min_size(ui.next_widget_position(), egui::Vec2::splat(1.0));
    let resp = ui.interact(rect, ui.make_persistent_id(id_salt), egui::Sense::empty());
    glass::a11y_live_region(&resp, true, message);
}
