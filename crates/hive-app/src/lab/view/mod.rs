use anyhow::{ensure, Context, Result};
use egui::{Color32, RichText, Ui};
use hive_core::{
    builtin_presets, crystal::CrystalEdit, parse_yaml_config, serialize_yaml_config, BoundaryMode,
    ParticleSnapshot, SimulationConfig,
};
use std::sync::Arc;

use super::{
    reading::Metric,
    study::{defaults, Observation, Plan, Study, SweepAxis},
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
mod replay_cache;
mod results;
mod ruler;
use plots::num;
mod session;
pub(crate) use session::open_or_sync_from_studio;
mod trajectory;
mod viewport;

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
    Replay(replay_cache::ReplayKey),
    Trajectory(trajectory::TrajectoryKey),
    Save,
    Load,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum LabDialog {
    ExportStudy,
    ExportObservables,
    SaveYaml,
    OpenYaml,
    OpenTrajectory,
    OpenStudy,
}

pub struct Laboratory {
    cfg: SimulationConfig,
    id: Option<String>,
    live: Option<Arc<ParticleSnapshot>>,
    reference: Option<Arc<ParticleSnapshot>>,
    studio_fingerprint: String,
    pending_studio_sync: Option<session::PendingStudioSync>,
    seed: u64,
    edit: CrystalEdit,
    plan: Plan,
    preview_steps: u32,
    mode: Paint,
    ruler: ruler::Ruler,
    map_cursor: Option<usize>,
    peak_cursor: Option<usize>,
    cursor_obs_version: u64,
    scan: bool,
    sweep_axis: Option<SweepAxis>,
    range: [f32; 2],
    points: usize,
    seeds: String,
    metric: Metric,
    frame: Option<Box<Observation>>,
    pub last: Option<Arc<Study>>,
    case: usize,
    selected_seed: Option<u64>,
    selected_sample: Option<usize>,
    study_gen: u64,
    replay_cache: replay_cache::ObservationCache,
    trajectory: trajectory::TrajectoryState,
    map_viewport: viewport::Viewport2D,
    diff_viewport: viewport::Viewport2D,
    show_example: bool,
    job: Option<(Work, Job)>,
    dialogs: AsyncDialogRunner<LabDialog>,
    pending_study_export: Option<(Arc<Study>, super::export::ExportTarget)>,
    pending_observable_export: Option<Box<super::export::TrajectoryExportInput>>,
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
        reference: Option<Arc<ParticleSnapshot>>,
        seed: u64,
    ) -> Self {
        let studio_fingerprint = session::studio_fingerprint(&cfg, id.as_deref());
        let plan = Plan::new(&cfg);
        let metric = defaults(&cfg).1;
        let sweep_axis = cfg
            .live_params
            .first()
            .map(|p| SweepAxis::LiveParam(p.path.clone()));
        let range = cfg.live_params.first().map_or([0., 1.], |p| [p.min, p.max]);
        Self {
            cfg,
            id,
            live,
            reference,
            studio_fingerprint,
            pending_studio_sync: None,
            seed,
            plan,
            metric,
            range,
            sweep_axis,
            edit: CrystalEdit {
                seed,
                ..Default::default()
            },
            preview_steps: 0,
            mode: Paint::Species,
            ruler: ruler::Ruler::default(),
            map_cursor: None,
            peak_cursor: None,
            cursor_obs_version: 0,
            scan: false,
            points: 3,
            seeds: "17,42,73".into(),
            frame: None,
            last: None,
            case: 0,
            selected_seed: None,
            selected_sample: None,
            study_gen: 0,
            replay_cache: replay_cache::ObservationCache::default(),
            trajectory: trajectory::TrajectoryState::default(),
            map_viewport: viewport::Viewport2D::default(),
            diff_viewport: viewport::Viewport2D::default(),
            show_example: false,
            job: None,
            dialogs: AsyncDialogRunner::new(),
            pending_study_export: None,
            pending_observable_export: None,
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

    #[cfg(test)]
    fn scan_plan(&self) -> Result<Plan> {
        self.scan_plan_localized(UiLang::En)
    }

    fn start(&mut self, ctx: &egui::Context, what: Work, lang: UiLang) -> Result<()> {
        ensure!(
            !self.dialogs.has_active(),
            "A job or file dialog is already active"
        );
        self.cancel_trajectory_job();
        ensure!(!self.busy(), "A job or file dialog is already active");
        let plan = self.plan.clone();
        let job = match what {
            Work::Capture => {
                let frame = self.live.clone().context("No studio frame")?;
                let reference = self.reference.clone();
                Job::spawn(ctx, move |_| {
                    worker::captured(&frame, reference.as_deref(), &plan)
                })?
            }
            Work::Preview => {
                let cfg = self.prepared()?;
                let (seed, steps) = (self.seed, self.preview_steps);
                Job::spawn(ctx, move |progress| {
                    worker::preview(&cfg, &plan, seed, steps, progress)
                })?
            }
            Work::Study => {
                let plan = self.scan_plan_localized(lang)?;
                let cfg = if plan.effective_axis().is_some_and(|a| a.is_crystal()) {
                    self.cfg.clone()
                } else {
                    self.prepared()?
                };
                plan.validate(&cfg)?;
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
            Work::Save | Work::Load | Work::Replay(_) | Work::Trajectory(_) => {
                anyhow::bail!("Use the dedicated job launcher")
            }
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

    pub(super) fn clear_selection(&mut self) {
        self.ruler.clear();
        self.map_cursor = None;
        self.peak_cursor = None;
    }

    pub(super) fn sync_cursors(&mut self) {
        if self.cursor_obs_version != self.obs_version {
            self.map_cursor = None;
            self.peak_cursor = None;
            self.cursor_obs_version = self.obs_version;
        }
    }

    fn reset_obs_view(&mut self) {
        self.obs_version = self.obs_version.wrapping_add(1);
        self.clear_selection();
        self.cursor_obs_version = self.obs_version;
        self.model_changed = false;
        self.analysis_changed = false;
    }

    fn poll(&mut self, lang: UiLang) {
        let Some((kind, job)) = &self.job else {
            return;
        };
        let Some(result) = job.poll() else {
            return;
        };
        match result {
            Ok(Output::Frame(observation)) => match *kind {
                Work::Replay(key) => {
                    self.replay_cache.insert(key, Arc::from(*observation));
                    self.obs_version = self.obs_version.wrapping_add(1);
                }
                Work::Trajectory(key) => self.finish_trajectory_frame(key, observation),
                _ => {
                    self.trajectory.clear();
                    self.frame = Some(observation);
                    self.captured = *kind == Work::Capture;
                    self.show_example = false;
                    self.reset_obs_view();
                }
            },
            Ok(Output::Run(result)) => {
                self.trajectory.clear();
                self.last = Some(result);
                self.study_gen = self.study_gen.wrapping_add(1);
                self.replay_cache.clear();
                self.case = 0;
                self.selected_seed = None;
                self.selected_sample = None;
                self.show_example = true;
                self.reset_obs_view();
            }
            Ok(Output::Saved(path)) => {
                self.status = path
                    .map(|p| format!("{} · {}", lang.tr(Msg::LabSaved), p.display()))
                    .unwrap_or_default()
            }
            Ok(Output::LoadedYaml(loaded)) => {
                self.job = None;
                self.apply_loaded_yaml(loaded);
                return;
            }
            Ok(Output::LoadedTrajectory(loaded)) => {
                self.job = None;
                self.apply_loaded_trajectory(loaded);
                return;
            }
            Ok(Output::LoadedStudy(loaded)) => {
                self.job = None;
                self.apply_loaded_study(loaded);
                return;
            }
            Err(e) if e.to_string() == "Cancelled" => {
                self.status = lang.tr(Msg::LabJobCancelled).to_owned()
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
        self.job = None;
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        l: &mut UiLang,
        dirty: bool,
        focus_initial: bool,
    ) -> Action {
        self.poll(*l);
        self.poll_trajectory_summary(ui.ctx());
        self.poll_dialogs(ui.ctx());
        let busy = self.dialogs.has_active()
            || self
                .job
                .as_ref()
                .is_some_and(|(k, _)| !matches!(k, Work::Trajectory(_)));
        let mut action = Action::Stay;
        let fg = surface_fill(&crate::ui::themes::pal());
        egui::CentralPanel::no_frame()
            .frame(egui::Frame::new().fill(fg).inner_margin(18))
            .show(ui, |ui| {
                let header_action = self.show_header(ui, l, busy, focus_initial);
                if !matches!(header_action, Action::Stay) {
                    action = header_action;
                }
                ui.add_space(6.);
                ui.separator();
                self.show_sync_banner(ui, *l, busy);
                self.show_banners(ui, *l);
                ui.add_space(6.);
                let pane_action = self.show_panes(ui, *l, dirty, busy);
                if !matches!(pane_action, Action::Stay) {
                    action = pane_action;
                }
            });
        self.handle_trajectory_keys(ui.ctx());
        if !busy
            && !ui.ctx().text_edit_focused()
            && !egui::Popup::is_any_open(ui.ctx())
            && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))
        {
            action = Action::Return;
        }
        action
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
        self.job.is_some() || self.dialogs.has_active()
    }
    /// Drops the active job, which signals its worker to stop.
    pub fn cancel_job(&mut self) {
        self.job = None;
    }
    pub fn load_failed(&mut self, lang: UiLang) {
        self.error = Some(lang.tr(Msg::FailedToLoadYaml).to_owned());
    }
}

pub(super) fn surface_fill(p: &crate::ui::themes::Palette) -> Color32 {
    crate::ui::themes::color32(p.panel_tint)
}

#[cfg(test)]
mod tests;
