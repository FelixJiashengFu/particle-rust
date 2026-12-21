//! Studio <-> Lab session synchronization, model-change banner, and non-blocking file loaders.
use super::*;
use crate::lab::load::{self, LoadedStudy, LoadedTrajectory, LoadedYaml};
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::study_bundle::sha256_hex;

pub(crate) fn open_or_sync_from_studio<S: SimulationBackend>(
    laboratory: &mut Option<Laboratory>,
    session: &mut StudioSession<S>,
    ctx: &egui::Context,
    demo: bool,
) {
    if session.state.runtime.is_recording() {
        session.io.stop_recording(&mut session.state);
    }
    let live = if session.state.sim.is_replaying() {
        session.analytics.history.current()
    } else if session.state.sim.effective_config().simulation.count as usize
        <= hive_analytics::local::MAX_LAB_PARTICLES
    {
        readback_or_report(
            &mut session.state,
            &session.sim,
            session.sim.readback_snapshot(),
        )
        .map(Arc::new)
    } else {
        None
    };
    let reference = session.analytics.history.initial_frame();
    let cfg = session.state.sim.effective_config().clone();
    let preset_id = session.state.sim.active_preset_id.clone();
    let seed = session.state.sim.seed;
    if let Some(lab) = laboratory.as_mut() {
        lab.sync_from_studio(cfg, preset_id, live, reference, seed);
    } else {
        let mut lab = Laboratory::new(cfg, preset_id, live, reference, seed);
        lab.prepare(ctx, session.state.chrome.lang, demo);
        *laboratory = Some(lab);
    }
}

pub(super) struct PendingStudioSync {
    pub cfg: SimulationConfig,
    pub id: Option<String>,
    pub seed: u64,
    pub fingerprint: String,
}

pub(super) fn studio_fingerprint(cfg: &SimulationConfig, id: Option<&str>) -> String {
    let body = serialize_yaml_config(cfg).unwrap_or_else(|_| cfg.name.clone());
    let hash = sha256_hex(body.as_bytes());
    format!("{}|{hash}", id.unwrap_or(""))
}

impl Laboratory {
    /// Refreshes Studio's live and pinned reference snapshots when reopening an existing Lab.
    /// If Studio switched to a different preset or YAML config while Lab was closed, queues
    /// a non-destructive banner so the user can keep the current Lab session or sync to Studio.
    pub fn sync_from_studio(
        &mut self,
        cfg: SimulationConfig,
        id: Option<String>,
        live: Option<Arc<ParticleSnapshot>>,
        reference: Option<Arc<ParticleSnapshot>>,
        seed: u64,
    ) {
        self.live = live;
        self.reference = reference;
        let fp = studio_fingerprint(&cfg, id.as_deref());
        if fp != self.studio_fingerprint {
            self.pending_studio_sync = Some(PendingStudioSync {
                cfg,
                id,
                seed,
                fingerprint: fp,
            });
        } else {
            self.pending_studio_sync = None;
        }
    }

    /// Records the current Studio model fingerprint after Lab explicitly loads a model into Studio.
    pub fn mark_studio_synced(&mut self, cfg: &SimulationConfig, id: Option<&str>) {
        self.studio_fingerprint = studio_fingerprint(cfg, id);
        self.pending_studio_sync = None;
    }

    pub(super) fn show_sync_banner(&mut self, ui: &mut Ui, l: UiLang, busy: bool) {
        if self.pending_studio_sync.is_none() {
            return;
        }
        let mut keep = false;
        let mut sync = false;
        egui::Frame::new()
            .fill(wash(16))
            .stroke(egui::Stroke::new(1.0, amber()))
            .corner_radius(8)
            .inner_margin(egui::Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(amber(), l.tr(Msg::LabStudioChanged));
                    ui.add_enabled_ui(!busy, |ui| {
                        if ui.button(l.tr(Msg::LabKeepSession)).clicked() {
                            keep = true;
                        }
                        if ui.button(l.tr(Msg::LabSyncStudio)).clicked() {
                            sync = true;
                        }
                    });
                });
            });
        if keep {
            if let Some(pending) = self.pending_studio_sync.take() {
                self.studio_fingerprint = pending.fingerprint;
            }
        } else if sync {
            if let Some(pending) = self.pending_studio_sync.take() {
                let live = self.live.clone();
                let reference = self.reference.clone();
                *self = Self::new(pending.cfg, pending.id, live, reference, pending.seed);
                self.prepare(ui.ctx(), l, false);
            }
        }
    }

    pub(super) fn open_yaml_dialog(&mut self, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        let spec = FileDialogSpec::pick_file().with_filter("YAML", &["yml", "yaml"]);
        if self.dialogs.open(LabDialog::OpenYaml, spec, ctx) {
            self.error = None;
            self.status.clear();
        }
    }

    pub(super) fn open_trajectory_dialog(&mut self, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        let spec =
            FileDialogSpec::pick_file().with_filter("Extended XYZ", &["xyz", "extxyz", "gz"]);
        if self.dialogs.open(LabDialog::OpenTrajectory, spec, ctx) {
            self.error = None;
            self.status.clear();
        }
    }

    pub(super) fn open_study_dialog(&mut self, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        if self
            .dialogs
            .open(LabDialog::OpenStudy, FileDialogSpec::pick_folder(), ctx)
        {
            self.error = None;
            self.status.clear();
        }
    }

    /// Loads an offline Materials Lab study bundle directory on the Lab worker thread.
    pub(crate) fn start_load_study_path(&mut self, path: std::path::PathBuf, ctx: &egui::Context) {
        self.spawn_worker_job(ctx, Work::Load, move |_| {
            Ok(Output::LoadedStudy(load::load_study_path(&path)?))
        });
    }

    pub(super) fn poll_dialogs(&mut self, ctx: &egui::Context) {
        for result in self.dialogs.poll() {
            match result {
                DialogResult::Cancelled(LabDialog::ExportStudy) => {
                    self.pending_study_export = None;
                }
                DialogResult::Cancelled(LabDialog::ExportObservables) => {
                    self.pending_observable_export = None;
                }
                DialogResult::Cancelled(LabDialog::SaveYaml) => {
                    self.pending_yaml_save = None;
                }
                DialogResult::Cancelled(
                    LabDialog::OpenYaml | LabDialog::OpenTrajectory | LabDialog::OpenStudy,
                ) => {}
                DialogResult::Selected { key, path } => {
                    self.handle_selected_dialog(ctx, key, path);
                }
            }
        }
    }

    fn handle_selected_dialog(
        &mut self,
        ctx: &egui::Context,
        key: LabDialog,
        path: std::path::PathBuf,
    ) {
        match key {
            LabDialog::ExportStudy => {
                if self.job.is_some() {
                    self.error = Some("A job is already active".to_owned());
                    return;
                }
                let Some((study, target)) = self.pending_study_export.as_ref() else {
                    return;
                };
                let study = Arc::clone(study);
                let target = *target;
                if self.spawn_worker_job(ctx, Work::Save, move |_| {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)?
                        .as_millis();
                    let dir = path.join(format!("Particle-Dance-lab-{now}"));
                    super::super::export::write_study_with_target(&study, &dir, target)?;
                    Ok(Output::Saved(Some(dir)))
                }) {
                    self.pending_study_export = None;
                }
            }
            LabDialog::ExportObservables => {
                if self.job.is_some() {
                    self.error = Some("A job is already active".to_owned());
                    return;
                }
                let Some(input) = self.pending_observable_export.take() else {
                    return;
                };
                let spawned = self.spawn_worker_job(ctx, Work::Save, move |progress| {
                    let now = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)?
                        .as_millis();
                    let dir = path.join(format!("Particle-Dance-observables-{now}"));
                    super::super::export::write_trajectory_bundle(&input, &dir, progress)?;
                    Ok(Output::Saved(Some(dir)))
                });
                if !spawned {
                    self.error = Some("Failed to start observable export".to_owned());
                }
            }
            LabDialog::SaveYaml => {
                if self.job.is_some() {
                    self.error = Some("A job is already active".to_owned());
                    return;
                }
                let Some(yaml) = self.pending_yaml_save.clone() else {
                    return;
                };
                if self.spawn_worker_job(ctx, Work::Save, move |_| {
                    std::fs::write(&path, yaml)?;
                    Ok(Output::Saved(Some(path)))
                }) {
                    self.pending_yaml_save = None;
                }
            }
            LabDialog::OpenYaml => {
                let seed = self.seed;
                let _ = self.spawn_worker_job(ctx, Work::Load, move |progress| {
                    Ok(Output::LoadedYaml(load::load_yaml_file(
                        &path, seed, progress,
                    )?))
                });
            }
            LabDialog::OpenTrajectory => {
                let _ = self.spawn_worker_job(ctx, Work::Load, move |_| {
                    Ok(Output::LoadedTrajectory(load::load_trajectory_file(&path)?))
                });
            }
            LabDialog::OpenStudy => {
                let _ = self.spawn_worker_job(ctx, Work::Load, move |_| {
                    Ok(Output::LoadedStudy(load::load_study_path(&path)?))
                });
            }
        }
    }

    pub(super) fn spawn_worker_job(
        &mut self,
        ctx: &egui::Context,
        kind: Work,
        work: impl FnOnce(&dyn Fn(u64, u64) -> bool) -> Result<Output> + Send + 'static,
    ) -> bool {
        self.cancel_trajectory_job();
        if self.job.is_some() {
            self.error = Some("A job is already active".to_owned());
            return false;
        }
        match Job::spawn(ctx, work) {
            Ok(job) => {
                self.error = None;
                self.status.clear();
                self.job = Some((kind, job));
                true
            }
            Err(e) => {
                self.error = Some(e.to_string());
                false
            }
        }
    }

    pub(super) fn apply_loaded_yaml(&mut self, loaded: LoadedYaml) {
        let studio_fp = self.studio_fingerprint.clone();
        let pending = self.pending_studio_sync.take();
        *self = Self::new(*loaded.cfg, None, None, None, self.seed);
        self.studio_fingerprint = studio_fp;
        self.pending_studio_sync = pending;
        self.plan = loaded.plan;
        self.frame = Some(loaded.obs);
        self.obs_version = self.obs_version.wrapping_add(1);
    }

    pub(super) fn build_observable_export_input(
        &mut self,
    ) -> Result<super::super::export::TrajectoryExportInput> {
        let yaml = self.model_for_output()?.0;
        let cfg = self.prepared()?;
        if self.trajectory.is_active() {
            let active_obs = self
                .trajectory
                .active_or_last_obs()
                .context("No active trajectory observation")?;
            return Ok(super::super::export::TrajectoryExportInput {
                name: self.cfg.name.clone(),
                yaml,
                cfg,
                plan: self.plan.clone(),
                frames: self.trajectory.frames.clone(),
                thermo_history: self.trajectory.thermo_history.clone(),
                cached_readings: self.trajectory.summaries.clone(),
                active_idx: self.trajectory.active_idx,
                reference_idx: self.trajectory.reference_idx,
                active_obs,
                source_preset: self.id.clone(),
                source_path: self.trajectory.source_path.clone(),
            });
        }
        let obs = self.frame.as_ref().context("No active observation")?;
        let active_obs = Arc::new(Observation {
            map: obs.map.clone(),
            plane: obs.plane.clone(),
        });
        let mut thermo_history = hive_analytics::ThermoHistory::new(1);
        if let Some(snap) = self.live.as_deref() {
            if snap.step == obs.map.step {
                thermo_history.push(hive_analytics::compute_thermo(snap, &cfg, 0.0));
            }
        }
        Ok(super::super::export::TrajectoryExportInput {
            name: self.cfg.name.clone(),
            yaml,
            cfg,
            plan: self.plan.clone(),
            frames: Vec::new(),
            thermo_history,
            cached_readings: Vec::new(),
            active_idx: 0,
            reference_idx: None,
            active_obs,
            source_preset: self.id.clone(),
            source_path: None,
        })
    }

    pub(super) fn apply_loaded_trajectory(&mut self, loaded: LoadedTrajectory) {
        let studio_fp = self.studio_fingerprint.clone();
        let pending = self.pending_studio_sync.take();
        *self = Self::new(*loaded.cfg, None, None, None, self.seed);
        self.studio_fingerprint = studio_fp;
        self.pending_studio_sync = pending;
        self.plan = loaded.plan;
        self.trajectory.load(
            loaded.frames,
            loaded.thermo_history,
            loaded.source_path,
            Arc::from(*loaded.obs),
            &self.cfg,
        );
        self.captured = true;
        self.obs_version = self.obs_version.wrapping_add(1);
    }

    pub(super) fn apply_loaded_study(&mut self, loaded: LoadedStudy) {
        let studio_fp = self.studio_fingerprint.clone();
        let pending = self.pending_studio_sync.take();
        let preset_id = loaded.study.provenance.source_preset.clone();
        let seed = loaded
            .study
            .conditions
            .first()
            .and_then(|c| c.trials.first())
            .map_or(self.seed, |t| t.seed);
        *self = Self::new(*loaded.cfg, preset_id, None, None, seed);
        self.studio_fingerprint = studio_fp;
        self.pending_studio_sync = pending;
        self.plan = loaded.study.plan.clone();
        self.seeds = loaded
            .study
            .plan
            .seeds
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        self.last = Some(loaded.study);
        self.case = 0;
        self.show_example = true;
        self.scan = true;
        self.obs_version = self.obs_version.wrapping_add(1);
    }
}
