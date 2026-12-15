#![cfg_attr(not(test), warn(clippy::too_many_lines))]

use anyhow::{ensure, Context, Result};
use egui::{Color32, RichText, Ui};
use hive_core::{
    builtin_presets, crystal::CrystalEdit, parse_yaml_config, serialize_yaml_config, BoundaryMode,
    ParticleSnapshot, SimulationConfig,
};
use std::sync::Arc;

use super::{
    reading::Metric,
    study::{defaults, Observation, Plan, Study},
    worker::{self, Job, Output},
};
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::{preset_text, Msg, UiLang},
    theme::*,
    workspace_header::{show_workspace_header, WorkspaceHeaderConfig},
};
mod cache;
mod controls;
mod plots;
mod results;
mod ruler;

pub enum Action {
    Stay,
    Return,
    Load(String, u64),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Paint {
    Species,
    Coordination,
    Displacement,
    Nonaffinity,
}

#[derive(Clone, Copy, PartialEq)]
enum Work {
    Preview,
    Capture,
    Study,
    Save,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LabDialog {
    ExportStudy,
    SaveYaml,
}

pub struct Laboratory {
    cfg: SimulationConfig,
    id: Option<String>,
    live: Option<Arc<ParticleSnapshot>>,
    seed: u64,
    edit: CrystalEdit,
    plan: Plan,
    preview_steps: u32,
    mode: Paint,
    ruler: ruler::Ruler,
    scan: bool,
    variable: Option<usize>,
    range: [f32; 2],
    points: usize,
    seeds: String,
    metric: Metric,
    frame: Option<Box<Observation>>,
    pub last: Option<Arc<Study>>,
    case: usize,
    show_example: bool,
    job: Option<(Work, Job)>,
    dialogs: AsyncDialogRunner<LabDialog>,
    pending_study_export: Option<Arc<Study>>,
    pending_yaml_save: Option<String>,
    model_changed: bool,
    analysis_changed: bool,
    error: Option<String>,
    status: String,
    captured: bool,
    obs_version: u64,
    cache: cache::ViewCache,
}

impl Laboratory {
    pub fn new(
        cfg: SimulationConfig,
        id: Option<String>,
        live: Option<Arc<ParticleSnapshot>>,
        seed: u64,
    ) -> Self {
        let plan = Plan::new(&cfg);
        let metric = defaults(&cfg).1;
        let variable = (!cfg.live_params.is_empty()).then_some(0);
        let range = cfg.live_params.first().map_or([0., 1.], |p| [p.min, p.max]);
        Self {
            cfg,
            id,
            live,
            seed,
            plan,
            metric,
            range,
            variable,
            edit: CrystalEdit {
                seed,
                ..Default::default()
            },
            preview_steps: 0,
            mode: Paint::Species,
            ruler: ruler::Ruler::default(),
            scan: false,
            points: 3,
            seeds: "17,42,73".into(),
            frame: None,
            last: None,
            case: 0,
            show_example: false,
            job: None,
            dialogs: AsyncDialogRunner::new(),
            pending_study_export: None,
            pending_yaml_save: None,
            model_changed: false,
            analysis_changed: false,
            error: None,
            status: String::new(),
            captured: false,
            obs_version: 0,
            cache: cache::ViewCache::default(),
        }
    }

    fn title(&self, lang: UiLang) -> String {
        self.id
            .as_deref()
            .and_then(hive_core::find_preset)
            .map(|p| preset_text(lang, p.id, p.name, p.summary).0.to_owned())
            .unwrap_or_else(|| self.cfg.name.clone())
    }

    fn can_edit_crystal(&self) -> bool {
        self.cfg.simulation.initial_cell.is_some()
            && self.cfg.simulation.boundary == BoundaryMode::Periodic
    }

    fn prepared(&self) -> Result<SimulationConfig> {
        if !self.can_edit_crystal() {
            return Ok(self.cfg.clone());
        }
        let mut edit = self.edit.clone();
        if edit.edits == 0 {
            edit.from = None;
            edit.to = None;
        }
        edit.apply(&self.cfg)
    }

    fn scan_plan_localized(&self, lang: UiLang) -> Result<Plan> {
        let mut plan = self.plan.clone();
        plan.seeds = self
            .seeds
            .replace('，', ",")
            .split(',')
            .map(|s| s.trim().parse::<u64>())
            .collect::<Result<_, _>>()
            .map_err(|_| anyhow::anyhow!("{}", lang.tr(Msg::LabBadSeeds)))?;
        crate::config_io::validate_unique_seeds(&plan.seeds, 16, "seeds")
            .map_err(|e| anyhow::anyhow!("{} ({e})", lang.tr(Msg::LabBadSeeds)))?;
        if let Some(i) = self.variable {
            plan.parameter = Some(self.cfg.live_params[i].path.clone());
            let [a, b] = self.range;
            ensure!(
                a.is_finite() && b.is_finite() && (a - b).abs() > f32::EPSILON,
                "{}",
                lang.tr(Msg::LabScanRangeError)
            );
            plan.values = (0..self.points)
                .map(|j| {
                    if j + 1 == self.points {
                        b
                    } else {
                        a + (b - a) * (j as f32 / (self.points - 1) as f32)
                    }
                })
                .collect();
        }
        Ok(plan)
    }

    #[cfg(test)]
    fn scan_plan(&self) -> Result<Plan> {
        self.scan_plan_localized(UiLang::En)
    }

    fn start(&mut self, ctx: &egui::Context, what: Work, lang: UiLang) -> Result<()> {
        ensure!(self.job.is_none(), "A job is already active");
        let plan = self.plan.clone();
        let job = match what {
            Work::Capture => {
                let frame = self.live.clone().context("No studio frame")?;
                Job::spawn(ctx, move |_| worker::captured(&frame, &plan))?
            }
            Work::Preview => {
                let cfg = self.prepared()?;
                let (seed, steps) = (self.seed, self.preview_steps);
                Job::spawn(ctx, move |progress| {
                    worker::preview(&cfg, &plan, seed, steps, progress)
                })?
            }
            Work::Study => {
                let cfg = self.prepared()?;
                let plan = self.scan_plan_localized(lang)?;
                let provenance = super::provenance::ProvenanceInput {
                    origin: "studio".to_owned(),
                    cli_args: None,
                    source_preset: self.id.clone(),
                    source_config_path: None,
                    input_yaml: None,
                };
                Job::spawn(ctx, move |progress| {
                    worker::experiment(&cfg, plan, provenance, progress)
                })?
            }
            Work::Save => anyhow::bail!("Use the export dialog"),
        };
        self.job = Some((what, job));
        self.status.clear();
        self.error = None;
        Ok(())
    }

    pub fn preview(&mut self, ctx: &egui::Context, lang: UiLang) {
        if let Err(e) = self.start(ctx, Work::Preview, lang) {
            self.error = Some(e.to_string());
        }
    }

    fn poll(&mut self, lang: UiLang) {
        let Some((kind, job)) = &self.job else {
            return;
        };
        let Some(result) = job.poll() else {
            return;
        };
        match result {
            Ok(Output::Frame(observation)) => {
                self.frame = Some(observation);
                self.obs_version = self.obs_version.wrapping_add(1);
                self.captured = *kind == Work::Capture;
                self.ruler.0.clear();
                self.show_example = false;
                self.model_changed = false;
                self.analysis_changed = false;
            }
            Ok(Output::Run(result)) => {
                self.last = Some(result);
                self.obs_version = self.obs_version.wrapping_add(1);
                self.case = 0;
                self.show_example = true;
                self.ruler.0.clear();
                self.model_changed = false;
                self.analysis_changed = false;
            }
            Ok(Output::Saved(path)) => {
                self.status = path
                    .map(|p| format!("{} · {}", lang.tr(Msg::LabSaved), p.display()))
                    .unwrap_or_default()
            }
            Err(e) if e.to_string() == "Cancelled" => {
                self.status = lang.tr(Msg::LabJobCancelled).to_owned()
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
        self.job = None;
    }
}

fn num(v: Option<f64>) -> String {
    match v {
        Some(x) if !x.is_finite() => "—".to_owned(),
        Some(0.) => "0".to_owned(),
        Some(x) if x.abs() < 0.001 || x.abs() >= 1e5 => format!("{x:.3e}"),
        Some(x) => format!("{x:.5}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
        None => "—".to_owned(),
    }
}

pub(super) fn surface_fill(p: &crate::ui::themes::Palette) -> Color32 {
    crate::ui::themes::color32(p.panel_tint)
}

impl Laboratory {
    fn poll_dialogs(&mut self, ctx: &egui::Context) {
        for result in self.dialogs.poll() {
            match result {
                DialogResult::Cancelled(LabDialog::ExportStudy) => {
                    self.pending_study_export = None;
                }
                DialogResult::Cancelled(LabDialog::SaveYaml) => {
                    self.pending_yaml_save = None;
                }
                DialogResult::Selected {
                    key: LabDialog::ExportStudy,
                    path,
                } => {
                    let Some(study) = self.pending_study_export.take() else {
                        continue;
                    };
                    self.spawn_save_job(ctx, move |_| {
                        let now = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)?
                            .as_millis();
                        let dir = path.join(format!("Particle-Dance-lab-{now}"));
                        super::export::write_study(&study, &dir)?;
                        Ok(Output::Saved(Some(dir)))
                    });
                }
                DialogResult::Selected {
                    key: LabDialog::SaveYaml,
                    path,
                } => {
                    let Some(yaml) = self.pending_yaml_save.take() else {
                        continue;
                    };
                    self.spawn_save_job(ctx, move |_| {
                        std::fs::write(&path, yaml)?;
                        Ok(Output::Saved(Some(path)))
                    });
                }
            }
        }
    }

    fn spawn_save_job(
        &mut self,
        ctx: &egui::Context,
        work: impl FnOnce(&dyn Fn(u64, u64) -> bool) -> Result<Output> + Send + 'static,
    ) {
        if self.job.is_some() {
            self.error = Some("A job is already active".to_owned());
            return;
        }
        match Job::spawn(ctx, work) {
            Ok(job) => {
                self.error = None;
                self.status.clear();
                self.job = Some((Work::Save, job));
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub fn show(&mut self, ui: &mut Ui, l: &mut UiLang, dirty: bool) -> Action {
        self.poll_dialogs(ui.ctx());
        self.poll(*l);
        let busy = self.job.is_some();
        let mut action = Action::Stay;
        let fg = surface_fill(&crate::ui::themes::pal());
        egui::CentralPanel::no_frame()
            .frame(egui::Frame::new().fill(fg).inner_margin(18))
            .show(ui, |ui| {
                let header_action = self.show_header(ui, l, busy);
                if !matches!(header_action, Action::Stay) {
                    action = header_action;
                }
                ui.add_space(6.);
                ui.separator();
                self.show_banners(ui, *l);
                ui.add_space(6.);
                let pane_action = self.show_panes(ui, *l, dirty, busy);
                if !matches!(pane_action, Action::Stay) {
                    action = pane_action;
                }
            });
        if !busy
            && !ui.ctx().egui_wants_keyboard_input()
            && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))
        {
            action = Action::Return;
        }
        action
    }

    fn show_header(&mut self, ui: &mut Ui, l: &mut UiLang, busy: bool) -> Action {
        let lang = *l;
        let back = show_workspace_header(
            ui,
            l,
            WorkspaceHeaderConfig {
                title: lang.tr(Msg::LabName),
                back_enabled: !busy,
                right_note: Some(lang.tr(Msg::LabUnits)),
            },
            |ui| {
                ui.add_space(18.);
                ui.selectable_value(&mut self.scan, false, lang.tr(Msg::LabMap));
                ui.selectable_value(&mut self.scan, true, lang.tr(Msg::LabScan));
            },
        );
        if back {
            Action::Return
        } else {
            Action::Stay
        }
    }

    fn show_banners(&self, ui: &mut Ui, l: UiLang) {
        if let Some((kind, job)) = &self.job {
            ui.horizontal(|ui| {
                if *kind != Work::Save && ui.button(l.tr(Msg::LabStop)).clicked() {
                    job.cancel();
                }
                ui.add(
                    egui::ProgressBar::new(job.fraction())
                        .text(l.tr(if *kind == Work::Save {
                            Msg::LabArchive
                        } else {
                            Msg::LabBusy
                        }))
                        .animate(true),
                );
            });
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(35));
        }
        if let Some(e) = &self.error {
            ui.colored_label(rose(), e);
        }
        if !self.status.is_empty() {
            ui.colored_label(emerald(), &self.status);
        }
    }

    fn show_panes(&mut self, ui: &mut Ui, l: UiLang, dirty: bool, busy: bool) -> Action {
        let mut action = Action::Stay;
        let height = ui.available_height();
        ui.horizontal_top(|ui| {
            let w = (ui.available_width() * 0.235).clamp(264., 322.);
            ui.allocate_ui_with_layout(
                egui::vec2(w, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(w);
                    egui::ScrollArea::vertical()
                        .id_salt("lab-controls")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            card_frame(false).show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.add_enabled_ui(!busy, |ui| {
                                    let a = self.controls(ui, l, dirty);
                                    if !matches!(a, Action::Stay) {
                                        action = a;
                                    }
                                });
                            });
                        });
                },
            );
            ui.add_space(10.);
            ui.allocate_ui_with_layout(
                ui.available_size(),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .id_salt(("lab-results-pane", self.scan))
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if self.scan {
                                let a = self.results(ui, l, dirty);
                                if !matches!(a, Action::Stay) {
                                    action = a;
                                }
                            } else {
                                self.structure(ui, l);
                            }
                        });
                },
            );
        });
        action
    }
}

impl Laboratory {
    pub fn prepare(&mut self, ctx: &egui::Context, lang: UiLang, demo: bool) {
        self.scan = demo;
        if demo {
            self.plan.steps = 120;
            self.plan.discard = 48;
        }
        let work = if demo {
            Work::Study
        } else if self.live.as_ref().is_some_and(|s| s.step > 0) {
            Work::Capture
        } else {
            Work::Preview
        };
        if let Err(e) = self.start(ctx, work, lang) {
            self.error = Some(e.to_string());
        }
    }

    pub fn busy(&self) -> bool {
        self.job.is_some()
    }

    pub fn load_failed(&mut self, lang: UiLang) {
        self.error = Some(lang.tr(Msg::FailedToLoadYaml).to_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lab_is_usable_at_minimum_and_wide_sizes_in_all_locales() {
        for width in [960., 1480.] {
            for mut lang in UiLang::ALL {
                let ctx = egui::Context::default();
                let preset = hive_core::find_preset("21").unwrap();
                let mut lab = Laboratory::new(
                    parse_yaml_config(preset.yaml).unwrap(),
                    Some(preset.id.into()),
                    None,
                    42,
                );
                let Output::Frame(frame) =
                    worker::preview(&lab.cfg, &lab.plan, 42, 0, &|_, _| true).unwrap()
                else {
                    panic!()
                };
                lab.frame = Some(frame);
                lab.edit.edits = 1;
                lab.plan.steps = 4;
                lab.plan.discard = 2;
                lab.plan.samples = 2;
                lab.plan.seeds = vec![17, 42];
                lab.plan.order = 6;
                let p = lab.scan_plan().unwrap();
                let Output::Run(study) = worker::experiment(
                    &lab.cfg,
                    p,
                    super::super::provenance::ProvenanceInput::default(),
                    &|_, _| true,
                )
                .unwrap() else {
                    panic!()
                };
                lab.last = Some(study);
                for scan in [false, false, true, true] {
                    lab.scan = scan;
                    let input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, 720.),
                        )),
                        ..Default::default()
                    };
                    let mut out = ctx.run_ui(input, |ui| {
                        lab.show(ui, &mut lang, false);
                    });
                    out.textures_delta.clear();
                }
            }
        }
    }

    fn draw(
        ctx: &egui::Context,
        lab: &mut Laboratory,
        events: Vec<egui::Event>,
        dirty: bool,
    ) -> (Action, egui::FullOutput) {
        let mut lang = UiLang::Zh;
        let mut action = Action::Stay;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440., 1060.),
            )),
            events,
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| action = lab.show(ui, &mut lang, dirty));
        output.textures_delta.clear();
        (action, output)
    }
    fn click(ctx: &egui::Context, lab: &mut Laboratory, msg: Msg, dirty: bool) -> Action {
        let label = UiLang::Zh.tr(msg);
        draw(ctx, lab, vec![], dirty);
        let (_, out) = draw(ctx, lab, vec![], dirty);
        let tree = out.platform_output.accesskit_update.unwrap();
        let (_, node) = tree
            .nodes
            .iter()
            .find(|(_, node)| node.label() == Some(label))
            .unwrap_or_else(|| panic!("Missing {label}"));
        let b = node.bounds().unwrap();
        let pos =
            egui::pos2((b.x0 + b.x1) as f32, (b.y0 + b.y1) as f32) / (2. * out.pixels_per_point);
        let mut action = Action::Stay;
        for pressed in [true, false] {
            let events = vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ];
            action = draw(ctx, lab, events, dirty).0;
        }
        action
    }
    #[test]
    fn pointer_run_select_and_load_respects_unapplied_yaml() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
        lab.plan.steps = 4;
        lab.plan.discard = 2;
        lab.plan.samples = 2;
        lab.plan.order = 5;
        lab.points = 2;
        lab.seeds = "13,27".into();
        click(&ctx, &mut lab, Msg::LabScan, false);
        assert!(lab.scan);
        click(&ctx, &mut lab, Msg::LabRun, false);
        let start = std::time::Instant::now();
        while lab.busy() {
            lab.poll(UiLang::Zh);
            assert!(start.elapsed() < std::time::Duration::from_secs(30));
            std::thread::yield_now();
        }
        assert!(lab.error.is_none(), "{:?}", lab.error);
        assert_eq!(lab.last.as_ref().unwrap().conditions.len(), 2);
        lab.case = 1;
        click(&ctx, &mut lab, Msg::LabExample, false);
        assert!(lab.show_example && !lab.scan);
        assert!(matches!(
            click(&ctx, &mut lab, Msg::LabApply, true),
            Action::Stay
        ));
        let Action::Load(text, seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
            panic!("expected load")
        };
        assert_eq!(seed, 13);
        assert_eq!(text, lab.last.as_ref().unwrap().conditions[1].yaml);
    }

    fn wait_job(lab: &mut Laboratory) {
        let start = std::time::Instant::now();
        while lab.busy() {
            lab.poll(UiLang::Zh);
            assert!(start.elapsed() < std::time::Duration::from_secs(30));
            std::thread::yield_now();
        }
        assert!(lab.error.is_none(), "{:?}", lab.error);
    }

    fn has_label(out: &egui::FullOutput, msg: Msg) -> bool {
        let label = UiLang::Zh.tr(msg);
        out.platform_output
            .accesskit_update
            .as_ref()
            .expect("accesskit enabled")
            .nodes
            .iter()
            .any(|(_, node)| node.label() == Some(label) || node.value() == Some(label))
    }

    fn non_periodic_initial_cell_config(boundary: BoundaryMode) -> SimulationConfig {
        let mut cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        assert!(cfg.simulation.initial_cell.is_some());
        cfg.simulation.boundary = boundary;
        hive_core::ensure_valid_config(&cfg).unwrap();
        cfg
    }

    #[test]
    fn non_periodic_initial_cell_supports_full_lab_workflow_and_hides_crystal_controls() {
        for boundary in [BoundaryMode::Reflect, BoundaryMode::SoftWall] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let cfg = non_periodic_initial_cell_config(boundary);
            let mut lab = Laboratory::new(cfg.clone(), None, None, 42);
            assert!(!lab.can_edit_crystal());

            // Entry via Laboratory::prepare succeeds without CrystalEdit::apply error.
            lab.prepare(&ctx, UiLang::Zh, false);
            wait_job(&mut lab);
            assert!(lab.frame.is_some(), "{boundary:?}: missing initial preview");

            // Left sidebar hides Msg::LabEdit header and crystal edit inputs.
            draw(&ctx, &mut lab, vec![], false);
            let (_, out) = draw(&ctx, &mut lab, vec![], false);
            for hidden in [Msg::LabEdit, Msg::LabTiles, Msg::LabStrain, Msg::LabCount] {
                assert!(
                    !has_label(&out, hidden),
                    "{boundary:?}: expected {hidden:?} to be hidden"
                );
            }

            // Preview button succeeds and preserves configuration.
            click(&ctx, &mut lab, Msg::LabPreview, false);
            wait_job(&mut lab);
            assert!(lab.frame.is_some());

            // YAML export path (model_for_output) and Apply to Studio succeed and preserve config.
            let (exported_yaml, exported_seed) = lab.model_for_output().unwrap();
            assert_eq!(exported_seed, 42);
            assert_eq!(parse_yaml_config(&exported_yaml).unwrap(), cfg);

            let Action::Load(applied_yaml, applied_seed) =
                click(&ctx, &mut lab, Msg::LabApply, false)
            else {
                panic!("{boundary:?}: expected Action::Load from Apply to Studio");
            };
            assert_eq!(applied_seed, 42);
            assert_eq!(parse_yaml_config(&applied_yaml).unwrap(), cfg);

            // Reset succeeds without error.
            click(&ctx, &mut lab, Msg::LabReset, false);
            wait_job(&mut lab);
            assert!(lab.frame.is_some());

            // Run Scan succeeds without error.
            lab.plan.steps = 4;
            lab.plan.discard = 2;
            lab.plan.samples = 2;
            lab.points = 2;
            lab.seeds = "13,27".into();
            click(&ctx, &mut lab, Msg::LabScan, false);
            assert!(lab.scan);
            click(&ctx, &mut lab, Msg::LabRun, false);
            wait_job(&mut lab);
            assert_eq!(lab.last.as_ref().unwrap().conditions.len(), 2);
        }
    }

    #[test]
    fn periodic_initial_cell_keeps_crystal_controls_and_edits_and_switches_cleanly() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let periodic = parse_yaml_config(hive_core::find_preset("22").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(periodic.clone(), Some("22_mos2".into()), None, 42);
        assert!(lab.can_edit_crystal());

        // Periodic model displays crystal edit controls.
        draw(&ctx, &mut lab, vec![], false);
        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        for shown in [Msg::LabEdit, Msg::LabTiles, Msg::LabStrain, Msg::LabCount] {
            assert!(
                has_label(&out, shown),
                "expected {shown:?} to be visible for periodic initialCell"
            );
        }

        // Tiling, strain, vacancy, and substitution edits still apply via prepared().
        lab.edit = CrystalEdit {
            tiles: [2, 1, 1],
            strain_percent: [2., -1., 0.],
            edits: 5,
            from: Some("S".into()),
            to: None,
            seed: 42,
        };
        let edited_vacancy = lab.prepared().unwrap();
        assert_eq!(
            edited_vacancy.simulation.count,
            periodic.simulation.count * 2 - 5
        );

        lab.edit.to = Some("Mo".into());
        let edited_sub = lab.prepared().unwrap();
        assert_eq!(edited_sub.simulation.count, periodic.simulation.count * 2);

        // Switching to a non-periodic initialCell model hides crystal controls and avoids stale edit errors.
        let non_periodic = non_periodic_initial_cell_config(BoundaryMode::Reflect);
        lab.cfg = non_periodic.clone();
        assert!(!lab.can_edit_crystal());
        assert_eq!(lab.prepared().unwrap(), non_periodic);

        draw(&ctx, &mut lab, vec![], false);
        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        assert!(!has_label(&out, Msg::LabEdit));
    }

    fn drag_control(ctx: &egui::Context, lab: &mut Laboratory, msg: Msg, dx: f32) {
        let label = UiLang::Zh.tr(msg);
        draw(ctx, lab, vec![], false);
        let (_, out) = draw(ctx, lab, vec![], false);
        let tree = out.platform_output.accesskit_update.unwrap();
        let (label_id, label_node) = tree
            .nodes
            .iter()
            .find(|(_, node)| node.label() == Some(label) || node.value() == Some(label))
            .unwrap_or_else(|| panic!("Missing {label}"));
        let target = tree
            .nodes
            .iter()
            .find(|(_, node)| node.labelled_by().contains(label_id))
            .map(|(_, node)| node)
            .unwrap_or(label_node);
        let b = target.bounds().unwrap();
        let start =
            egui::pos2((b.x0 + b.x1) as f32, (b.y0 + b.y1) as f32) / (2. * out.pixels_per_point);
        let end = egui::pos2(start.x + dx, start.y);
        draw(
            ctx,
            lab,
            vec![
                egui::Event::PointerMoved(start),
                egui::Event::PointerButton {
                    pos: start,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            false,
        );
        draw(ctx, lab, vec![egui::Event::PointerMoved(end)], false);
        draw(
            ctx,
            lab,
            vec![
                egui::Event::PointerMoved(end),
                egui::Event::PointerButton {
                    pos: end,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            false,
        );
    }

    fn lab_with_scan_example(ctx: &egui::Context) -> Laboratory {
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
        lab.plan.steps = 4;
        lab.plan.discard = 2;
        lab.plan.samples = 2;
        lab.plan.order = 5;
        lab.points = 2;
        lab.seeds = "13,27".into();
        let p = lab.scan_plan().unwrap();
        let Output::Run(study) = worker::experiment(
            &lab.cfg,
            p,
            super::super::provenance::ProvenanceInput::default(),
            &|_, _| true,
        )
        .unwrap() else {
            panic!("expected study")
        };
        lab.last = Some(study);
        lab.case = 1;
        lab.scan = true;
        click(ctx, &mut lab, Msg::LabExample, false);
        assert!(lab.show_example && !lab.scan);
        assert!(!lab.model_changed && !lab.analysis_changed);
        lab
    }

    #[test]
    fn probe_and_preview_step_edits_preserve_scan_condition_output() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut lab = lab_with_scan_example(&ctx);
        let expected_yaml = lab.last.as_ref().unwrap().conditions[1].yaml.clone();
        let expected_seed = lab.last.as_ref().unwrap().conditions[1].trials[0].seed;

        // Open the Neighbor shell collapsing header if it was initialized while on the scan tab.
        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        if !has_label(&out, Msg::LabTarget) {
            click(&ctx, &mut lab, Msg::LabShell, false);
        }

        // Edit a probe control (target coordination) via the UI.
        drag_control(&ctx, &mut lab, Msg::LabTarget, 40.);
        assert!(lab.analysis_changed);
        assert!(!lab.model_changed);

        // Also edit preview_steps via the UI.
        drag_control(&ctx, &mut lab, Msg::LabSteps, 40.);
        assert!(lab.analysis_changed);
        assert!(!lab.model_changed);

        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        assert!(has_label(&out, Msg::LabChanged));
        assert!(!has_label(&out, Msg::LabModelOverride));

        // Save YAML path uses model_for_output().
        let (yaml, seed) = lab.model_for_output().unwrap();
        assert_eq!(yaml, expected_yaml);
        assert_eq!(seed, expected_seed);

        // Load into Studio emits the selected scan condition YAML and first trial seed.
        let Action::Load(load_yaml, load_seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
            panic!("expected Action::Load")
        };
        assert_eq!(load_yaml, expected_yaml);
        assert_eq!(load_seed, expected_seed);
    }

    #[test]
    fn model_and_seed_edits_override_scan_condition_and_show_notice() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        // Crystal edit path.
        let mut lab = lab_with_scan_example(&ctx);
        let scan_yaml = lab.last.as_ref().unwrap().conditions[1].yaml.clone();
        drag_control(&ctx, &mut lab, Msg::LabCount, 40.);
        assert!(lab.model_changed);
        assert!(!lab.analysis_changed);

        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        assert!(has_label(&out, Msg::LabChanged));
        assert!(has_label(&out, Msg::LabModelOverride));

        let expected_yaml = serialize_yaml_config(&lab.prepared().unwrap()).unwrap();
        assert_ne!(expected_yaml, scan_yaml);
        let (yaml, seed) = lab.model_for_output().unwrap();
        assert_eq!(yaml, expected_yaml);
        assert_eq!(seed, lab.seed);

        let Action::Load(load_yaml, load_seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
            panic!("expected Action::Load")
        };
        assert_eq!(load_yaml, expected_yaml);
        assert_eq!(load_seed, lab.seed);

        // Base seed edit path.
        let mut lab = lab_with_scan_example(&ctx);
        drag_control(&ctx, &mut lab, Msg::LabSeed, 40.);
        assert!(lab.model_changed);
        assert!(!lab.analysis_changed);

        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        assert!(has_label(&out, Msg::LabChanged));
        assert!(has_label(&out, Msg::LabModelOverride));

        let expected_yaml = serialize_yaml_config(&lab.prepared().unwrap()).unwrap();
        let Action::Load(load_yaml, load_seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
            panic!("expected Action::Load")
        };
        assert_eq!(load_yaml, expected_yaml);
        assert_eq!(load_seed, lab.seed);
    }

    #[test]
    fn jobs_and_example_button_clear_both_dirty_flags() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut lab = lab_with_scan_example(&ctx);
        let live = Arc::new(
            hive_core::CpuSimulation::try_new(&lab.cfg, 42)
                .unwrap()
                .snapshot(),
        );
        lab.live = Some(live);

        // Msg::LabExample resets both flags.
        lab.model_changed = true;
        lab.analysis_changed = true;
        lab.scan = true;
        click(&ctx, &mut lab, Msg::LabExample, false);
        assert!(!lab.model_changed && !lab.analysis_changed);

        // Work::Preview clears both flags.
        lab.model_changed = true;
        lab.analysis_changed = true;
        lab.start(&ctx, Work::Preview, UiLang::En).unwrap();
        wait_job(&mut lab);
        assert!(!lab.model_changed && !lab.analysis_changed);

        // Work::Capture clears both flags.
        lab.model_changed = true;
        lab.analysis_changed = true;
        lab.start(&ctx, Work::Capture, UiLang::En).unwrap();
        wait_job(&mut lab);
        assert!(!lab.model_changed && !lab.analysis_changed);

        // Work::Study clears both flags.
        lab.model_changed = true;
        lab.analysis_changed = true;
        lab.start(&ctx, Work::Study, UiLang::En).unwrap();
        wait_job(&mut lab);
        assert!(!lab.model_changed && !lab.analysis_changed);
    }

    #[test]
    fn model_override_notice_renders_at_minimum_and_wide_sizes_in_all_locales() {
        for width in [960., 1480.] {
            for mut lang in UiLang::ALL {
                let ctx = egui::Context::default();
                let preset = hive_core::find_preset("21").unwrap();
                let mut lab = Laboratory::new(
                    parse_yaml_config(preset.yaml).unwrap(),
                    Some(preset.id.into()),
                    None,
                    42,
                );
                lab.plan.steps = 4;
                lab.plan.discard = 2;
                lab.plan.samples = 2;
                lab.plan.seeds = vec![17, 42];
                lab.plan.order = 6;
                let p = lab.scan_plan().unwrap();
                let Output::Run(study) = worker::experiment(
                    &lab.cfg,
                    p,
                    super::super::provenance::ProvenanceInput::default(),
                    &|_, _| true,
                )
                .unwrap() else {
                    panic!()
                };
                lab.last = Some(study);
                lab.show_example = true;
                lab.model_changed = true;
                lab.analysis_changed = true;
                lab.scan = false;
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 720.),
                    )),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    lab.show(ui, &mut lang, false);
                });
                out.textures_delta.clear();
            }
        }
    }

    fn synthetic_observation(n: usize, z: usize, order: i32) -> Box<Observation> {
        use hive_analytics::{
            local::{LocalMap, Probe, ShellStats, Site},
            scattering::{ReciprocalPlane, ReciprocalPoint},
        };
        let side = (n as f32).cbrt().ceil() as usize;
        let len = side as f32 * 2.0;
        let mut sites = Vec::with_capacity(n);
        for i in 0..n {
            let ix = i % side;
            let iy = (i / side) % side;
            let iz = i / (side * side);
            let mut neighbors = Vec::with_capacity(z);
            for k in 1..=z {
                let j = (i + k) % n;
                if j != i {
                    neighbors.push(j);
                }
            }
            sites.push(Site {
                id: i as u32,
                kind: (i % 2) as u32,
                position: [
                    (ix as f32 + 0.25) * 2.0,
                    (iy as f32 + 0.25) * 2.0,
                    (iz as f32 + 0.25) * 2.0,
                ],
                neighbors: Some(neighbors),
                mean_distance: Some(2.0),
                shift: Some((i % 17) as f64 * 0.05),
                d2_min: Some((i % 13) as f64 * 0.02),
                dilation: Some(0.01),
                lost: Some(0),
            });
        }
        let mut points = Vec::with_capacity(2 * order as usize * (order as usize + 1));
        for h in 0..=order {
            for k in -order..=order {
                if h == 0 && k <= 0 {
                    continue;
                }
                let r2 = (h * h + k * k) as f64;
                let intensity = if (h % 6 == 0) && (k % 6 == 0) {
                    100.0 / (1.0 + r2 * 0.01)
                } else {
                    1.0 / (1.0 + r2 * 0.05)
                };
                points.push(ReciprocalPoint {
                    index: [h, k],
                    intensity,
                });
            }
        }
        let map = LocalMap {
            step: 100,
            reference_step: Some(0),
            lengths: [len, len, len],
            is_3d: true,
            periodic: true,
            species: vec!["A".into(), "B".into()],
            probe: Probe {
                center: None,
                neighbor: None,
                cutoff: 2.5,
                target: Some(z as u32),
                angle_deg: Some(109.5),
            },
            sites,
            stats: ShellStats {
                centers: n,
                mean_coordination: z as f64,
                mismatches: Some(0),
                mean_distance: Some(2.0),
                distance_sd: Some(0.05),
                angle_rms_deg: Some(1.2),
                rms_shift: Some(0.1),
                fitted: n,
                mean_d2_min: Some(0.02),
                histogram: vec![0; z + 1],
            },
        };
        let plane = ReciprocalPlane {
            axes: [0, 1],
            spacing: [0.2, 0.2],
            particles: n,
            order,
            points,
        };
        Box::new(Observation {
            map,
            plane: Some(plane),
        })
    }

    fn count_shapes(shapes: &[egui::epaint::ClippedShape]) -> usize {
        fn count_shape(s: &egui::epaint::Shape) -> usize {
            match s {
                egui::epaint::Shape::Vec(v) => v.iter().map(count_shape).sum(),
                egui::epaint::Shape::Noop => 0,
                _ => 1,
            }
        }
        shapes.iter().map(|cs| count_shape(&cs.shape)).sum()
    }

    #[test]
    fn benchmark_structure_view_100_frames() {
        let cfg = parse_yaml_config(hive_core::find_preset("28").unwrap().yaml).unwrap();
        for n in [2048usize, 8192usize] {
            let ctx = egui::Context::default();
            let mut lab = Laboratory::new(cfg.clone(), Some("28_diamond".into()), None, 42);
            lab.frame = Some(synthetic_observation(n, 12, 48));
            let mut lang = UiLang::En;
            // Warmup frame
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1440., 900.),
                )),
                ..Default::default()
            };
            let mut warm = ctx.run_ui(input, |ui| {
                lab.show(ui, &mut lang, false);
            });
            warm.textures_delta.clear();

            let start = std::time::Instant::now();
            let mut last_shapes = 0usize;
            for f in 0..100 {
                let hover = egui::pos2(600. + (f % 20) as f32 * 4., 320. + (f / 20) as f32 * 4.);
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1440., 900.),
                    )),
                    events: vec![egui::Event::PointerMoved(hover)],
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    lab.show(ui, &mut lang, false);
                });
                last_shapes = count_shapes(&out.shapes);
                out.textures_delta.clear();
            }
            let elapsed = start.elapsed();
            assert_eq!(
                lab.cache.stats,
                cache::CacheStats {
                    map_geometry_rebuilds: 1,
                    map_paint_rebuilds: 1,
                    map_texture_rebuilds: 1,
                    diffraction_data_rebuilds: 1,
                    diffraction_texture_rebuilds: 1,
                },
                "steady-state frames must not rebuild caches"
            );
            assert!(
                last_shapes < 500,
                "expected static plot geometry to collapse to 2 textured quads, got {last_shapes} shapes"
            );
            eprintln!(
                "[BENCH] N={n} z=12 order=48: 100 frames in {:.2} ms ({:.3} ms/frame), shapes={last_shapes}",
                elapsed.as_secs_f64() * 1000.0,
                elapsed.as_secs_f64() * 10.0,
            );
        }
    }

    #[test]
    fn cache_stays_warm_across_hover_clicks_and_repaints() {
        let ctx = egui::Context::default();
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
        lab.edit.edits = 2;
        lab.edit.from = Some(lab.cfg.species_names()[0].clone());
        let prepared = lab.prepared().unwrap();
        let Output::Frame(frame) =
            worker::preview(&prepared, &lab.plan, 42, 0, &|_, _| true).unwrap()
        else {
            panic!("expected preview frame");
        };
        lab.frame = Some(frame);

        let mut lang = UiLang::En;
        let mut run_frame = |lab: &mut Laboratory, events: Vec<egui::Event>| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1440., 900.),
                )),
                events,
                ..Default::default()
            };
            ctx.run_ui(input, |ui| {
                lab.show(ui, &mut lang, false);
            })
        };

        // Frame 1 populates all caches and uploads both plot textures.
        let mut first = run_frame(&mut lab, vec![]);
        let initial_user_uploads = first
            .textures_delta
            .set
            .iter()
            .filter(|(id, _)| matches!(id, egui::TextureId::Managed(n) if *n > 0))
            .count();
        assert!(
            initial_user_uploads >= 2,
            "expected map and diffraction textures to upload on first frame"
        );
        first.textures_delta.clear();
        assert_eq!(
            lab.cache.stats,
            cache::CacheStats {
                map_geometry_rebuilds: 1,
                map_paint_rebuilds: 1,
                map_texture_rebuilds: 1,
                diffraction_data_rebuilds: 1,
                diffraction_texture_rebuilds: 1,
            }
        );

        // Repeated hover, click, and steady-state repaints must perform zero rebuilds or texture uploads.
        for step in 0..5 {
            let pos = egui::pos2(540. + step as f32 * 25., 320. + step as f32 * 10.);
            let mut events = vec![egui::Event::PointerMoved(pos)];
            if step == 2 {
                events.push(egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                });
            } else if step == 3 {
                events.push(egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                });
            }
            let mut out = run_frame(&mut lab, events);
            let steady_user_uploads = out
                .textures_delta
                .set
                .iter()
                .filter(|(id, _)| matches!(id, egui::TextureId::Managed(n) if *n > 0))
                .count();
            assert_eq!(
                steady_user_uploads, 0,
                "steady-state frame {step} should not re-upload plot textures"
            );
            out.textures_delta.clear();
        }

        assert_eq!(
            lab.cache.stats,
            cache::CacheStats {
                map_geometry_rebuilds: 1,
                map_paint_rebuilds: 1,
                map_texture_rebuilds: 1,
                diffraction_data_rebuilds: 1,
                diffraction_texture_rebuilds: 1,
            }
        );
    }

    #[test]
    fn cache_invalidates_on_mode_axes_viewport_dpi_and_observation_changes() {
        let ctx = egui::Context::default();
        let cfg = parse_yaml_config(hive_core::find_preset("28").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("28_diamond".into()), None, 42);
        let mut obs = synthetic_observation(64, 4, 8);
        obs.plane = None; // Without plane, axes follows self.plan.axes in 3D.
        lab.frame = Some(obs);

        let mut lang = UiLang::En;
        let mut run_sized = |lab: &mut Laboratory, width: f32, ppp: f32| {
            let mut input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 900.),
                )),
                ..Default::default()
            };
            input
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .native_pixels_per_point = Some(ppp);
            let mut out = ctx.run_ui(input, |ui| {
                lab.show(ui, &mut lang, false);
            });
            out.textures_delta.clear();
        };

        // Initial frame
        run_sized(&mut lab, 1440., 1.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 1);
        assert_eq!(lab.cache.stats.map_paint_rebuilds, 1);
        assert_eq!(lab.cache.stats.map_texture_rebuilds, 1);

        // Changing paint mode rebuilds paint + texture only (geometry untouched).
        lab.mode = Paint::Coordination;
        run_sized(&mut lab, 1440., 1.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 1);
        assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_texture_rebuilds, 2);

        // Changing projection axes rebuilds geometry + texture only (paint untouched).
        lab.plan.axes = [0, 2];
        run_sized(&mut lab, 1440., 1.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_texture_rebuilds, 3);

        // Resizing window width rebuilds texture only.
        run_sized(&mut lab, 1100., 1.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_texture_rebuilds, 4);

        // Changing pixels_per_point rebuilds texture only.
        run_sized(&mut lab, 1100., 2.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
        assert_eq!(lab.cache.stats.map_texture_rebuilds, 5);

        // Replacing frame observation with a plane invalidates everything and builds diffraction.
        lab.frame = Some(synthetic_observation(64, 4, 8));
        lab.obs_version = lab.obs_version.wrapping_add(1);
        run_sized(&mut lab, 1100., 2.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 3);
        assert_eq!(lab.cache.stats.map_paint_rebuilds, 3);
        assert_eq!(lab.cache.stats.map_texture_rebuilds, 6);
        assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 1);
        assert_eq!(lab.cache.stats.diffraction_texture_rebuilds, 1);

        // Switching to a scan study example and changing case invalidates caches.
        let cfg2 = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut study_lab = Laboratory::new(cfg2, Some("21_graphene".into()), None, 42);
        study_lab.plan.steps = 4;
        study_lab.plan.discard = 2;
        study_lab.plan.samples = 2;
        study_lab.plan.order = 5;
        study_lab.points = 2;
        study_lab.seeds = "13,27".into();
        let p = study_lab.scan_plan().unwrap();
        let Output::Run(study) =
            worker::experiment(&study_lab.cfg, p, Default::default(), &|_, _| true).unwrap()
        else {
            panic!("expected study");
        };
        lab.last = Some(study);
        lab.show_example = true;
        lab.case = 0;
        run_sized(&mut lab, 1100., 2.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 4);
        assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 2);

        lab.case = 1;
        run_sized(&mut lab, 1100., 2.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 5);
        assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 3);

        lab.show_example = false;
        run_sized(&mut lab, 1100., 2.0);
        assert_eq!(lab.cache.stats.map_geometry_rebuilds, 6);
        assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 4);

        // A theme change refreshes colors and textures without reprojecting the particles.
        let old = crate::ui::themes::pal();
        let mut other = old;
        other.accent = Color32::from_rgb(210, 14, 22);
        let before = lab.cache.stats;
        crate::ui::themes::set_pal(other);
        run_sized(&mut lab, 1100., 2.0);
        crate::ui::themes::set_pal(old);
        assert_eq!(
            lab.cache.stats.map_geometry_rebuilds,
            before.map_geometry_rebuilds
        );
        assert_eq!(
            lab.cache.stats.map_texture_rebuilds,
            before.map_texture_rebuilds + 1
        );
        assert_eq!(
            lab.cache.stats.diffraction_texture_rebuilds,
            before.diffraction_texture_rebuilds + 1
        );
    }

    #[test]
    fn top_three_peaks_matches_full_sort() {
        use hive_analytics::scattering::ReciprocalPoint;

        // Edge cases: empty, 1, 2, 3, and larger planes.
        let empty: Vec<ReciprocalPoint> = vec![];
        assert_eq!(cache::top_three_peaks(&empty).1, 0);

        let one = vec![ReciprocalPoint {
            index: [1, 0],
            intensity: 4.5,
        }];
        let (top1, len1) = cache::top_three_peaks(&one);
        assert_eq!(len1, 1);
        assert_eq!(top1[0].index, [1, 0]);

        let two = vec![
            ReciprocalPoint {
                index: [1, 0],
                intensity: 2.0,
            },
            ReciprocalPoint {
                index: [0, 1],
                intensity: 9.0,
            },
        ];
        let (top2, len2) = cache::top_three_peaks(&two);
        assert_eq!(len2, 2);
        assert_eq!(top2[0].index, [0, 1]);
        assert_eq!(top2[1].index, [1, 0]);

        // Realistic graphene diffraction plane.
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let plan = Plan::new(&cfg);
        let Output::Frame(obs) = worker::preview(&cfg, &plan, 42, 0, &|_, _| true).unwrap() else {
            panic!("expected frame");
        };
        let plane = obs.plane.as_ref().unwrap();
        let (linear_top, linear_len) = cache::top_three_peaks(&plane.points);
        let mut sorted = plane.points.to_vec();
        sorted.sort_unstable_by(|a, b| b.intensity.total_cmp(&a.intensity));
        assert_eq!(linear_len, 3);
        for i in 0..3 {
            assert_eq!(linear_top[i].intensity, sorted[i].intensity);
            assert!(plane
                .points
                .iter()
                .any(|p| p.index == linear_top[i].index && p.intensity == linear_top[i].intensity));
        }
    }

    #[test]
    fn diffraction_inverse_grid_hit_test_matches_bruteforce() {
        let obs = synthetic_observation(128, 4, 16);
        let plane = obs.plane.as_ref().unwrap();
        let mut view_cache = cache::ViewCache::default();
        let key = cache::ObsKey::new(0, &obs, false, 0);
        let data = view_cache.ensure_diffraction_data(key, plane);

        let rect = egui::Rect::from_min_size(egui::pos2(100., 100.), egui::vec2(320., 320.));
        let mid = rect.center();
        let scale = rect.size() / (2.0 * plane.order as f32);

        let brute = |mouse: egui::Pos2| {
            let mut nearest = 10.0_f32;
            let mut info = None;
            for pt in &plane.points {
                let [h, k] = pt.index;
                for sign in [-1, 1] {
                    let xy = mid + egui::vec2((h * sign) as f32, -(k * sign) as f32) * scale;
                    let dist = xy.distance(mouse);
                    if dist < nearest {
                        nearest = dist;
                        info = Some((xy, sign * h, sign * k, pt.intensity));
                    }
                }
            }
            info
        };

        // Probe exact spots (both +k and -k), near-origin, offsets, and outside points.
        let samples = [
            mid,
            mid + egui::vec2(3.0, -4.0) * scale + egui::vec2(1.2, -0.8),
            mid + egui::vec2(-6.0, 6.0) * scale + egui::vec2(-0.5, 0.7),
            mid + egui::vec2(0.0, -5.0) * scale,
            mid + egui::vec2(0.0, 5.0) * scale,
            egui::pos2(10.0, 10.0),
        ];
        for mouse in samples {
            let expected = brute(mouse);
            let actual = data.hit_test(plane, rect, mouse);
            match (expected, actual) {
                (None, None) => {}
                (Some((ep, eh, ek, ev)), Some((ap, ah, ak, av))) => {
                    assert_eq!((ah, ak), (eh, ek), "mismatch at {mouse:?}");
                    assert_eq!(av, ev);
                    assert!(ap.distance(ep) < 1e-4);
                }
                _ => {
                    panic!("hit-test mismatch at {mouse:?}: expected {expected:?}, got {actual:?}")
                }
            }
        }
    }

    #[test]
    fn rasterization_matches_palette_at_1x_and_2x_dpi() {
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
        lab.edit.edits = 3;
        lab.edit.from = Some(lab.cfg.species_names()[0].clone());
        let prepared = lab.prepared().unwrap();
        let Output::Frame(obs) =
            worker::preview(&prepared, &lab.plan, 42, 0, &|_, _| true).unwrap()
        else {
            panic!("expected preview frame");
        };
        let colors: Vec<_> = lab
            .cfg
            .particles
            .iter()
            .map(|sp| {
                let [r, g, b, _] = sp.def.color_rgba();
                Color32::from_rgb((255. * r) as u8, (255. * g) as u8, (255. * b) as u8)
            })
            .collect();
        let plane = obs.plane.as_ref().unwrap();
        let key = cache::ObsKey::new(0, &obs, false, 0);
        let outer = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(480.0, 360.0));

        for ppp in [1.0_f32, 2.0_f32] {
            let ctx = egui::Context::default();
            let mut input = egui::RawInput::default();
            input
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .native_pixels_per_point = Some(ppp);
            let mut view_cache = cache::ViewCache::default();
            let mut out = ctx.run_ui(input, |ui| {
                let _ = view_cache.ensure_map(
                    ui.ctx(),
                    key,
                    &obs.map,
                    [0, 1],
                    &colors,
                    Paint::Species,
                    outer,
                );
                let _ = view_cache.ensure_diffraction(ui.ctx(), key, plane, outer);
            });
            out.textures_delta.clear();
            let px = [
                (outer.width() * ppp).round() as usize,
                (outer.height() * ppp).round() as usize,
            ];
            let (geom, paint, _) =
                view_cache.ensure_map(&ctx, key, &obs.map, [0, 1], &colors, Paint::Species, outer);
            let map_img = cache::rasterize_map(geom, paint, outer, px, ppp);
            assert_eq!(map_img.resolution(), px);
            // Corner pixel is masked transparent by rounded corners.
            assert_eq!(map_img.pixels()[0], Color32::TRANSPARENT);
            let theme = plots::PlotTheme::from_palette(&crate::ui::themes::pal());
            assert!(map_img.pixels().contains(&theme.canvas));
            assert!(map_img.pixels().contains(&colors[0]));
            assert!(map_img.pixels().contains(&theme.alert));

            let diff_data = view_cache.ensure_diffraction_data(key, plane);
            let diff_img = cache::rasterize_diffraction(diff_data, plane, outer, px, ppp);
            assert_eq!(diff_img.resolution(), px);
            assert_eq!(diff_img.pixels()[0], Color32::TRANSPARENT);
            assert!(diff_img.pixels().contains(&theme.canvas));
            // Grid strokes are translucent. Match their composite over the current canvas.
            let grid = theme.grid;
            let expected = |coverage: f32| {
                let blend = |fg: u8, bg: u8| {
                    (fg as f32 * coverage + bg as f32 * (1.0 - grid.a() as f32 / 255.0 * coverage))
                        .round() as u8
                };
                Color32::from_rgb(
                    blend(grid.r(), theme.canvas.r()),
                    blend(grid.g(), theme.canvas.g()),
                    blend(grid.b(), theme.canvas.b()),
                )
            };
            assert!(diff_img
                .pixels()
                .iter()
                .any(|c| *c == expected(1.0) || *c == expected(0.5)));

            if std::env::var_os("HIVE_DUMP_LAB_PLOTS").is_some() {
                let tag = if ppp > 1.5 { "2x" } else { "1x" };
                crate::studio::io_worker::save_color_image_png(
                    std::path::Path::new(&format!("/tmp/lab_map_{tag}.png")),
                    &map_img,
                )
                .unwrap();
                crate::studio::io_worker::save_color_image_png(
                    std::path::Path::new(&format!("/tmp/lab_diff_{tag}.png")),
                    &diff_img,
                )
                .unwrap();
            }
        }
    }
}
