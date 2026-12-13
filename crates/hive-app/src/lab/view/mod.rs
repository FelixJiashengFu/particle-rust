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
    i18n::{preset_text, Msg, UiLang},
    theme::*,
};
mod controls;
mod plots;
mod results;
mod ruler;

pub enum Action {
    Stay,
    Return,
    Load(String, u64),
}

#[derive(Clone, Copy, PartialEq)]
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
    model_changed: bool,
    analysis_changed: bool,
    error: Option<String>,
    status: String,
    captured: bool,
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
            model_changed: false,
            analysis_changed: false,
            error: None,
            status: String::new(),
            captured: false,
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

    fn scan_plan(&self) -> Result<Plan> {
        let mut plan = self.plan.clone();
        plan.seeds = self
            .seeds
            .replace('，', ",")
            .split(',')
            .map(|s| s.trim().parse::<u64>())
            .collect::<Result<_, _>>()?;
        ensure!(
            !plan.seeds.is_empty()
                && plan
                    .seeds
                    .iter()
                    .enumerate()
                    .all(|(i, s)| !plan.seeds[..i].contains(s)),
            "Duplicate seeds"
        );
        if let Some(i) = self.variable {
            plan.parameter = Some(self.cfg.live_params[i].path.clone());
            let [a, b] = self.range;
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
                let plan = self
                    .scan_plan()
                    .map_err(|_| anyhow::anyhow!("{}", lang.tr(Msg::LabBadSeeds)))?;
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
                self.captured = *kind == Work::Capture;
                self.ruler.0.clear();
                self.show_example = false;
                self.model_changed = false;
                self.analysis_changed = false;
            }
            Ok(Output::Run(result)) => {
                self.last = Some(result);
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
    pub fn show(&mut self, ui: &mut Ui, l: &mut UiLang, dirty: bool) -> Action {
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
        let mut action = Action::Stay;
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("HIVE")
                    .size(20.)
                    .strong()
                    .color(accent())
                    .extra_letter_spacing(2.0),
            );
            ui.heading(l.tr(Msg::LabName));
            ui.add_space(18.);
            ui.selectable_value(&mut self.scan, false, l.tr(Msg::LabMap));
            ui.selectable_value(&mut self.scan, true, l.tr(Msg::LabScan));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(!busy, egui::Button::new(l.tr(Msg::LabBack)))
                    .clicked()
                {
                    action = Action::Return;
                }
                if ui.button(l.toggle_label()).clicked() {
                    *l = l.toggle();
                }
                ui.weak(l.tr(Msg::LabUnits));
            });
        });
        action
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
            for mut lang in [UiLang::Zh, UiLang::En, UiLang::Uk] {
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
            for mut lang in [UiLang::Zh, UiLang::En, UiLang::Uk] {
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
}
