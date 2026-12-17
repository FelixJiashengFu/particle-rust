//! Separate Studio workspace. No network traffic until a generation/encoding
//! request, and no replacement of a simulation when returning to Studio.
mod scene;

use super::{client::Workbench, Query, Study};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::{Msg, UiLang},
    theme::*,
    themes::{color32, pal},
    workspace_header::{show_workspace_header, WorkspaceHeaderConfig},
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
    input: Query,
    result: Arc<Study>,
    example: bool,
    active: usize,
    scene: scene::Scene,
    pub(super) workbench_installed: bool,
    pub(super) job: Option<Receiver<Result<Output>>>,
    pub(super) dialogs: AsyncDialogRunner<ZaoDialog>,
    pub(super) error: Option<String>,
    pub(super) message: String,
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

    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang) -> bool {
        self.poll(ui.ctx(), *lang);
        let mut back = false;
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(18),
            )
            .show(ui, |ui| {
                let current_lang = *lang;
                back = show_workspace_header(
                    ui,
                    lang,
                    WorkspaceHeaderConfig {
                        title: current_lang.tr(Msg::ZaoOpen),
                        back_enabled: true,
                        right_note: None,
                    },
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
                ui.label("SMILES");
                ui.add(
                    egui::TextEdit::singleline(&mut self.input.smiles)
                        .font(egui::TextStyle::Monospace)
                        .char_limit(2048)
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.label(l.tr(Msg::ZaoCount));
                    ui.add(egui::DragValue::new(&mut self.input.count).range(1..=8));
                    ui.add_space(12.);
                    ui.label(l.tr(Msg::ZaoPort));
                    ui.add(egui::DragValue::new(&mut self.input.port).range(1..=65535));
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
            if busy {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(l.tr(Msg::ZaoWorking));
                });
            }
            if self.input != self.result.query && !busy {
                ui.colored_label(amber(), l.tr(Msg::ZaoStale));
            }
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
            if e.unspecified_stereo > 0 {
                ui.colored_label(
                    amber(),
                    format!("{} · {}", l.tr(Msg::ZaoStereo), e.unspecified_stereo),
                );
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
        if !self.message.is_empty() {
            ui.colored_label(emerald(), &self.message);
        }
    }
}
