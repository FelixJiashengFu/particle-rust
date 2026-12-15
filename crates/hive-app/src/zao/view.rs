//! Separate Studio workspace. No network traffic until a generation/encoding
//! request, and no replacement of a simulation when returning to Studio.
mod scene;

use super::{client::Workbench, Query, Study};
use crate::ui::{
    i18n::{Msg, UiLang},
    theme::*,
    themes::{color32, pal},
};
use anyhow::Result;
use egui::{Align, Button, Layout, RichText, Ui};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub(super) enum Output {
    Geometry(Study),
    Vector(Vec<f32>),
    Exported(Option<PathBuf>),
}

pub(crate) struct Panel {
    input: Query,
    result: Study,
    example: bool,
    active: usize,
    scene: scene::Scene,
    pub(super) job: Option<Receiver<Result<Output>>>,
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
        let result = Study::new(input.clone(), ensemble).expect("valid bundled geometry");
        if let Some(s) = smiles {
            input.smiles = s.to_owned();
        }
        let mut panel = Self {
            input,
            result,
            example: true,
            active: 0,
            scene: scene::Scene::default(),
            job: None,
            error: None,
            message: String::new(),
        };
        if smiles.is_some() {
            panel.start(false);
        }
        panel
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    fn start(&mut self, encode: bool) {
        if self.busy() {
            return;
        }
        let q = if encode {
            self.result.query.clone()
        } else {
            self.input.clone()
        };
        self.error = None;
        self.message.clear();
        let (tx, rx) = mpsc::channel();
        match std::thread::Builder::new()
            .name("zao-local".into())
            .spawn(move || {
                let result = if encode {
                    Workbench::connect(q.port)
                        .and_then(|api| api.encode(&q))
                        .map(Output::Vector)
                } else {
                    q.run().map(Output::Geometry)
                };
                let _ = tx.send(result);
            }) {
            Ok(_) => self.job = Some(rx),
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    fn start_export(&mut self, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        self.error = None;
        self.message.clear();
        let study = self.result.clone();
        let ctx = ctx.clone();
        let (tx, rx) = mpsc::channel();
        match std::thread::Builder::new()
            .name("zao-export".into())
            .spawn(move || {
                let result = (|| {
                    let Some(dir) = pollster::block_on(rfd::AsyncFileDialog::new().pick_folder())
                    else {
                        return Ok(Output::Exported(None));
                    };
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis();
                    let out = dir.path().join(format!("Particle-Dance-ZAO-{now}"));
                    study.export(&out)?;
                    Ok(Output::Exported(Some(out)))
                })();
                let _ = tx.send(result);
                ctx.request_repaint();
            }) {
            Ok(_) => self.job = Some(rx),
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub(super) fn poll(&mut self, ctx: &egui::Context, lang: UiLang) {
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
                self.result = study;
                self.active = 0;
                self.example = false;
                self.scene.reset();
            }
            Ok(Ok(Output::Vector(values))) => self.result.embedding = Some(values),
            Ok(Ok(Output::Exported(Some(out)))) => {
                self.error = None;
                self.message = format!("{} · {}", lang.tr(Msg::LabSaved), out.display());
            }
            Ok(Ok(Output::Exported(None))) => {}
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
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Particle/Dance")
                            .size(21.)
                            .strong()
                            .color(accent()),
                    );
                    ui.add_space(12.);
                    ui.heading(lang.tr(Msg::ZaoOpen));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        back = ui.button(lang.tr(Msg::LabBack)).clicked();
                        if ui
                            .button(lang.toggle_label())
                            .on_hover_text(UiLang::SWITCH_HINT)
                            .clicked()
                        {
                            *lang = lang.toggle();
                        }
                    });
                });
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
        let busy = self.busy();
        let mut generate = false;
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.heading(l.tr(Msg::ZaoInput));
            ui.weak(l.tr(Msg::ZaoLocal));
            if cfg!(target_os = "macos") {
                let app = "/Applications/ZAO Workbench.app";
                if !busy
                    && std::path::Path::new(app).is_dir()
                    && ui.button(l.tr(Msg::ZaoLaunch)).clicked()
                {
                    match std::process::Command::new("/usr/bin/open")
                        .arg(app)
                        .status()
                    {
                        Ok(status) if status.success() => self.error = None,
                        Ok(status) => self.error = Some(format!("ZAO Workbench · {status}")),
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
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
        if generate {
            self.start(false);
        }
        ui.add_space(10.);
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
        ui.add_space(10.);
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
        if encode {
            self.start(true);
        }
    }

    fn viewer(&mut self, ui: &mut Ui, l: UiLang) {
        let mol = &self.result.molecules[self.active];
        let e = &self.result.ensemble;
        ui.horizontal_wrapped(|ui| {
            if self.example {
                pill_badge(ui, l.tr(Msg::ZaoDemo), accent(), accent_dim());
            }
            ui.label(RichText::new(&e.canonical).monospace().size(16.).strong())
                .on_hover_text(&e.canonical);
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
                self.start_export(ui.ctx());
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
