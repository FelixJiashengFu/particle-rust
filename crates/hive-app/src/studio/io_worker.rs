use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use anyhow::{Context, Result};
use hive_core::serialize_yaml_config;

use crate::app_state::{RecordingState, StudioState};
use crate::config_io::read_yaml_file_bounded;
use crate::export_helpers::{
    build_studio_export_bundle, save_clusters_csv, save_density_profile_csv, save_msd_csv,
    save_order_history_csv, save_rdf_csv, save_structure_factor_csv, save_thermo_csv,
    save_trajectory_xyz, save_velocity_csv, save_xyz,
};
use crate::png_worker::{EnqueueOutcome, PngEncodeJob, PngEncodeWorker, PNG_WORKER_QUEUE_BOUND};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::input::reload_simulation_from_yaml;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::BG_OBSIDIAN;
use crate::ui::toasts::ToastKind;

/// Default frame limit for interactive Studio PNG sequence recordings.
const DEFAULT_MAX_RECORDING_FRAMES: u32 = 600;

type PendingShot = Arc<Mutex<Option<std::result::Result<PathBuf, String>>>>;

/// Native file/folder dialog kinds dispatched on background threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DialogKind {
    OpenYaml,
    OpenTrajectory,
    SaveYaml,
    SavePng,
    SaveStudioScreenshot,
    ExportXyz,
    ExportTrajectoryXyz,
    ExportCsv,
    ExportJson,
    ExportBundle,
    ExportClustersCsv,
    ExportSpeedsCsv,
    ExportRdfCsv,
    ExportMsdCsv,
    ExportOrderHistoryCsv,
    ExportStructureFactorCsv,
    ExportDensityProfileCsv,
    ExportMaterialsCsv,
    PickRecordingDir,
}

/// Completed result from a background `rfd::AsyncFileDialog` task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DialogOutcome {
    Selected { kind: DialogKind, path: PathBuf },
    Cancelled(DialogKind),
}

impl DialogOutcome {
    pub fn kind(&self) -> DialogKind {
        match self {
            Self::Selected { kind, .. } => *kind,
            Self::Cancelled(kind) => *kind,
        }
    }
}

/// Completed background trajectory load tagged with the generation it was requested at.
pub struct TrajectoryLoadOutcome {
    pub generation: u64,
    pub result: std::result::Result<replay::PreparedTrajectory, String>,
}

struct TrajectoryLoadRequest {
    max_bytes: usize,
    thermo_capacity: usize,
    generation: u64,
    path: PathBuf,
    ctx: egui::Context,
}

/// Owns non-blocking file dialog dispatch, background trajectory loading, pending screenshot
/// capture, file exports, and recording.
pub struct IoWorker {
    tx: mpsc::Sender<DialogOutcome>,
    rx: mpsc::Receiver<DialogOutcome>,
    active_dialogs: HashSet<DialogKind>,
    trajectory_req_tx: Option<mpsc::Sender<TrajectoryLoadRequest>>,
    pub(crate) trajectory_tx: mpsc::Sender<TrajectoryLoadOutcome>,
    trajectory_rx: mpsc::Receiver<TrajectoryLoadOutcome>,
    load_generation: u64,
    latest_load_generation: Arc<AtomicU64>,
    studio_shot: PendingShot,
    recording_worker: Option<PngEncodeWorker>,
    recording_dir: Option<PathBuf>,
    /// Freeze the displayed measurement while its native save dialog is open.
    pub(super) materials_to_export: Option<hive_analytics::MaterialMorphology>,
}

impl Default for IoWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl IoWorker {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let (trajectory_tx, trajectory_rx) = mpsc::channel();
        Self {
            tx,
            rx,
            active_dialogs: HashSet::new(),
            trajectory_req_tx: None,
            trajectory_tx,
            trajectory_rx,
            load_generation: 0,
            latest_load_generation: Arc::new(AtomicU64::new(0)),
            studio_shot: Arc::new(Mutex::new(None)),
            recording_worker: None,
            recording_dir: None,
            materials_to_export: None,
        }
    }

    /// Current monotonic trajectory/simulation load generation.
    #[cfg(test)]
    pub fn load_generation(&self) -> u64 {
        self.load_generation
    }

    /// Bumps the load generation so any in-flight or completed background trajectory load from
    /// an earlier generation is skipped by the worker and discarded on poll.
    pub fn invalidate_trajectory_loads(&mut self) -> u64 {
        self.load_generation = self.load_generation.wrapping_add(1);
        self.latest_load_generation
            .store(self.load_generation, Ordering::Release);
        self.load_generation
    }

    /// Enqueues a background trajectory load and returns immediately without blocking the UI.
    /// Increments `load_generation` so any earlier in-flight load is superseded.
    pub fn enqueue_trajectory_load(
        &mut self,
        path: PathBuf,
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &AnalyticsController,
    ) -> u64 {
        let generation = self.invalidate_trajectory_loads();
        let lang = state.chrome.lang;
        state.notify(
            format!("{}: {}", lang.tr(Msg::LoadingTrajectory), path.display()),
            ToastKind::Info,
        );
        let request = TrajectoryLoadRequest {
            generation,
            path,
            max_bytes: analytics.history.max_bytes(),
            thermo_capacity: analytics.cache.thermo_history.capacity(),
            ctx: ctx.clone(),
        };
        if let Err(err) = self
            .ensure_trajectory_worker()
            .and_then(|tx| tx.send(request).map_err(anyhow::Error::from))
        {
            self.trajectory_req_tx = None;
            replay::report_trajectory_load_failed(state, &err.to_string());
        }
        generation
    }

    fn ensure_trajectory_worker(&mut self) -> Result<&mpsc::Sender<TrajectoryLoadRequest>> {
        if self.trajectory_req_tx.is_none() {
            let (req_tx, req_rx) = mpsc::channel::<TrajectoryLoadRequest>();
            let out_tx = self.trajectory_tx.clone();
            let latest_gen = Arc::clone(&self.latest_load_generation);
            std::thread::Builder::new()
                .name("hive-trajectory-loader".to_string())
                .spawn(move || {
                    while let Ok(req) = req_rx.recv() {
                        if req.generation != latest_gen.load(Ordering::Acquire) {
                            continue;
                        }
                        let result = replay::prepare_trajectory_from_path(
                            &req.path,
                            req.max_bytes,
                            req.thermo_capacity,
                        );
                        if req.generation != latest_gen.load(Ordering::Acquire) {
                            continue;
                        }
                        let _ = out_tx.send(TrajectoryLoadOutcome {
                            generation: req.generation,
                            result,
                        });
                        req.ctx.request_repaint();
                    }
                })?;
            self.trajectory_req_tx = Some(req_tx);
        }
        Ok(self
            .trajectory_req_tx
            .as_ref()
            .expect("trajectory worker channel initialized"))
    }

    /// Drains completed trajectory loads from the background worker channel, discarding any
    /// stale outcomes whose generation does not match the current `load_generation`.
    pub fn poll_trajectory_loads(&mut self) -> Vec<TrajectoryLoadOutcome> {
        let mut ready = Vec::new();
        while let Ok(outcome) = self.trajectory_rx.try_recv() {
            if outcome.generation == self.load_generation {
                ready.push(outcome);
            }
        }
        ready
    }

    #[cfg(test)]
    pub fn is_dialog_active(&self, kind: DialogKind) -> bool {
        self.active_dialogs.contains(&kind)
    }

    /// Opens a non-blocking native dialog on a background thread using `rfd::AsyncFileDialog`
    /// and `pollster::block_on`. Prevents duplicate concurrent dialogs of the same kind.
    pub fn open_dialog(&mut self, kind: DialogKind, ctx: &egui::Context, lang: UiLang) -> bool {
        if !self.active_dialogs.insert(kind) {
            return false;
        }
        let tx = self.tx.clone();
        let ctx_c = ctx.clone();
        std::thread::spawn(move || {
            let outcome = pollster::block_on(run_async_dialog(kind, lang));
            let _ = tx.send(outcome);
            ctx_c.request_repaint();
        });
        true
    }

    /// Drains completed dialog outcomes from the background worker channel.
    pub fn poll_dialog_outcomes(&mut self) -> Vec<DialogOutcome> {
        let mut outcomes = Vec::new();
        while let Ok(outcome) = self.rx.try_recv() {
            self.active_dialogs.remove(&outcome.kind());
            outcomes.push(outcome);
        }
        outcomes
    }

    /// Stops an active recording immediately, or opens the folder picker asynchronously.
    pub fn toggle_recording(&mut self, state: &mut StudioState, ctx: &egui::Context) {
        if !self.stop_recording(state) {
            self.open_dialog(DialogKind::PickRecordingDir, ctx, state.chrome.lang);
        }
    }

    /// Stops an active recording, drains pending background PNG writes and emits a summary
    /// toast; returns `true` if a recording was active.
    pub fn stop_recording(&mut self, state: &mut StudioState) -> bool {
        let was_active =
            state.runtime.recording.take().is_some() || self.recording_worker.is_some();
        self.finalize_recording(state);
        was_active
    }

    /// Drains the PNG worker once the recording state is gone (stopped, reloaded or reset)
    /// and reports the outcome. A no-op while a recording is active or no worker exists.
    pub fn finalize_recording(&mut self, state: &mut StudioState) {
        if state.runtime.recording.is_some() {
            return;
        }
        let Some(worker) = self.recording_worker.take() else {
            return;
        };
        let dir = self.recording_dir.take();
        let lang = state.chrome.lang;
        let summary = worker.finish();
        if let Some(err) = summary.error.as_deref() {
            state.set_status(format!("{}: {err}", lang.tr(Msg::RecordingFailed)), true);
            return;
        }
        state.notify(
            format!(
                "{} {} {} → {}",
                lang.tr(Msg::Recorded),
                summary.frames_written,
                lang.tr(Msg::Frames),
                dir.map(|d| d.display().to_string()).unwrap_or_default()
            ),
            ToastKind::Success,
        );
    }

    /// Aborts the recording after a failure: drops state and drains the worker, keeping the error.
    fn abort_recording(&mut self, state: &mut StudioState, err: String) {
        state.runtime.recording = None;
        self.recording_dir = None;
        if let Some(worker) = self.recording_worker.take() {
            let _ = worker.finish();
        }
        let lang = state.chrome.lang;
        state.set_status(format!("{}: {err}", lang.tr(Msg::RecordingFailed)), true);
    }

    /// Schedules an egui window screenshot capture to `path`.
    pub fn request_studio_screenshot(&self, ctx: &egui::Context, path: PathBuf) {
        let slot = Arc::clone(&self.studio_shot);
        let ctx_c = ctx.clone();
        ctx.request_screenshot(move |img: Arc<egui::ColorImage>| {
            let res = save_color_image_png(&path, &img)
                .map(|()| path.clone())
                .map_err(|e| format!("{e:#}"));
            if let Ok(mut s) = slot.lock() {
                *s = Some(res);
            }
            ctx_c.request_repaint();
        });
    }

    /// Polls a completed studio screenshot save and shows its status toast.
    pub fn poll_studio_shot(&mut self, state: &mut StudioState) {
        if let Some(res) = self.studio_shot.lock().ok().and_then(|mut s| s.take()) {
            let lang = state.chrome.lang;
            match res {
                Ok(path) => state.notify(
                    format!(
                        "{}: {}",
                        lang.tr(Msg::SavedStudioScreenshot),
                        path.display()
                    ),
                    ToastKind::Success,
                ),
                Err(e) => {
                    state.set_status(format!("{}: {e}", lang.tr(Msg::ScreenshotFailed)), true)
                }
            }
        }
    }

    /// Applies a single completed dialog outcome on the UI thread.
    pub fn apply_dialog_outcome<B: SimulationBackend>(
        outcome: DialogOutcome,
        ctx: &egui::Context,
        session: &mut StudioSession<B>,
        render_png: impl FnOnce(
            &StudioState,
            &B,
            Option<&hive_analytics::ClusterResult>,
            &Path,
            [u32; 2],
        ) -> Result<()>,
    ) {
        let DialogOutcome::Selected { kind, path } = outcome else {
            if outcome.kind() == DialogKind::ExportMaterialsCsv {
                session.io.materials_to_export = None;
            }
            return;
        };
        let lang = session.state.chrome.lang;
        match kind {
            DialogKind::OpenTrajectory => {
                session.io.enqueue_trajectory_load(
                    path,
                    ctx,
                    &mut session.state,
                    &session.analytics,
                );
            }
            DialogKind::OpenYaml if replay::is_trajectory_path(&path) => {
                session.io.enqueue_trajectory_load(
                    path,
                    ctx,
                    &mut session.state,
                    &session.analytics,
                );
            }
            DialogKind::OpenYaml => match read_yaml_file_bounded(&path) {
                Ok(text) => {
                    if reload_simulation_from_yaml(session, &text, None, Some(path.clone()), true) {
                        session.io.invalidate_trajectory_loads();
                        session.state.notify(
                            format!("{}: {}", lang.tr(Msg::Opened), path.display()),
                            ToastKind::Success,
                        );
                    }
                }
                Err(e) => session
                    .state
                    .set_status(format!("{}: {e}", lang.tr(Msg::OpenFailed)), true),
            },
            DialogKind::SaveYaml => {
                let text = if session.state.yaml.dirty {
                    session.state.yaml.text.clone()
                } else {
                    serialize_yaml_config(&session.state.sim.effective_config)
                        .unwrap_or_else(|_| session.state.yaml.text.clone())
                };
                match std::fs::write(&path, text) {
                    Ok(()) => {
                        session.state.sim.active_file_path = Some(path.clone());
                        session.state.notify(
                            format!("{}: {}", lang.tr(Msg::Saved), path.display()),
                            ToastKind::Success,
                        );
                    }
                    Err(e) => session
                        .state
                        .set_status(format!("{}: {e}", lang.tr(Msg::SaveFailed)), true),
                }
            }
            DialogKind::SavePng => {
                match render_png(
                    &session.state,
                    &session.sim,
                    session.analytics.cache.clusters.as_ref(),
                    &path,
                    [1920, 1080],
                ) {
                    Ok(()) => session.state.notify(
                        format!("{}: {}", lang.tr(Msg::SavedPng), path.display()),
                        ToastKind::Success,
                    ),
                    Err(e) => session
                        .state
                        .set_status(format!("{}: {e}", lang.tr(Msg::PngSaveFailed)), true),
                }
            }
            DialogKind::SaveStudioScreenshot => {
                session.io.request_studio_screenshot(ctx, path);
            }
            DialogKind::ExportXyz => {
                let state = &mut session.state;
                let sim = &session.sim;
                let analytics = &session.analytics;
                if let Some(snap) = readback_or_report(state, sim, sim.readback_snapshot()) {
                    // A native dialog may stay open while the simulation advances. Compute
                    // optional per-particle annotations on the exact snapshot being written.
                    let within_guard = snap.len() <= hive_analytics::DEFAULT_MAX_HEAVY_PARTICLES;
                    let use_selection = state.export_uses_active_selection();
                    let need_order_for_filter = use_selection
                        && state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
                        && state.filters.scalar_filter_metric
                            == crate::choices::ColorModeChoice::Order;
                    let need_clusters_for_filter = use_selection
                        && (state.filters.hide_cluster_noise
                            || state.filters.isolate_cluster_id.is_some()
                            || matches!(
                                state.analytics_sim.active_brush,
                                Some(crate::app_state::ActivePlotBrush::ClusterSize { .. })
                            ));
                    let order = (within_guard
                        && (analytics.cache.order.is_some() || need_order_for_filter))
                        .then(|| hive_analytics::compute_order_metrics(&snap, None));
                    let clusters = (within_guard
                        && (analytics.cache.clusters.is_some() || need_clusters_for_filter))
                        .then(|| {
                            hive_analytics::dbscan_clusters(
                                &snap,
                                &hive_analytics::ClusterOptions {
                                    species_filter: state
                                        .analytics_sim
                                        .dbscan_species
                                        .map(|s| vec![s as u32]),
                                    radius: state.analytics_sim.dbscan_radius,
                                    min_points: state.analytics_sim.dbscan_min_points,
                                },
                            )
                        });
                    let (export_snap, export_order) = if use_selection {
                        let indices = crate::export_helpers::selection_indices_for_snapshot(
                            state,
                            &snap,
                            order.as_ref(),
                            clusters.as_ref(),
                        );
                        if indices.is_empty() {
                            state.notify(
                                lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
                                ToastKind::Info,
                            );
                        }
                        let filtered_order = order.as_ref().map(|o| {
                            crate::export_helpers::filter_order_metrics_by_indices(o, &indices)
                        });
                        (snap.filter_by_indices(&indices), filtered_order)
                    } else {
                        (snap, order)
                    };
                    match save_xyz(
                        &path,
                        &export_snap,
                        &state.sim.effective_config,
                        export_order.as_ref(),
                        clusters.as_ref(),
                        false,
                    ) {
                        Ok(()) => state.notify(
                            format!("{}: {}", lang.tr(Msg::Exported), path.display()),
                            ToastKind::Success,
                        ),
                        Err(e) => state
                            .set_status(format!("{}: {e}", lang.tr(Msg::XyzExportFailed)), true),
                    }
                }
            }
            DialogKind::ExportTrajectoryXyz => {
                let state = &mut session.state;
                let sim = &session.sim;
                let analytics = &session.analytics;
                let Some(frames) = replay::trajectory_frames_for_export(state, sim, analytics)
                else {
                    return;
                };
                if state.export_uses_active_selection() && frames.iter().all(|f| f.is_empty()) {
                    state.notify(
                        lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
                        ToastKind::Info,
                    );
                }
                match save_trajectory_xyz(&path, &frames, &state.sim.effective_config) {
                    Ok(()) => state.notify(
                        format!(
                            "{}: {} ({} {})",
                            lang.tr(Msg::ExportedTrajectory),
                            path.display(),
                            frames.len(),
                            lang.tr(Msg::Frames)
                        ),
                        ToastKind::Success,
                    ),
                    Err(e) => state.set_status(
                        format!("{}: {e}", lang.tr(Msg::TrajectoryExportFailed)),
                        true,
                    ),
                }
            }
            DialogKind::ExportCsv => {
                let species_names = session.state.sim.effective_config.species_names();
                match save_thermo_csv(
                    &path,
                    &session.analytics.cache.thermo_history,
                    &species_names,
                ) {
                    Ok(()) => session.state.notify(
                        format!("{}: {}", lang.tr(Msg::Exported), path.display()),
                        ToastKind::Success,
                    ),
                    Err(e) => session
                        .state
                        .set_status(format!("{}: {e}", lang.tr(Msg::CsvExportFailed)), true),
                }
            }
            DialogKind::ExportJson => {
                let state = &mut session.state;
                let sim = &session.sim;
                let analytics = &mut session.analytics;
                if let Some((snap, stats)) =
                    readback_or_report(state, sim, sim.readback_snapshot_with_stats(true))
                {
                    if let Some(stats) = stats {
                        analytics.last_stats = stats;
                    }
                    let bundle = build_and_sync_export_bundle(state, analytics, &snap, false);
                    if bundle
                        .provenance
                        .selection
                        .as_ref()
                        .is_some_and(|s| s.matched_particles == 0)
                    {
                        state.notify(
                            lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
                            ToastKind::Info,
                        );
                    }
                    match bundle.write_summary_json(&path) {
                        Ok(()) => state.notify(
                            format!("{}: {}", lang.tr(Msg::Exported), path.display()),
                            ToastKind::Success,
                        ),
                        Err(e) => state
                            .set_status(format!("{}: {e}", lang.tr(Msg::JsonExportFailed)), true),
                    }
                }
            }
            DialogKind::ExportBundle => {
                let state = &mut session.state;
                let sim = &session.sim;
                let analytics = &mut session.analytics;
                if let Some((snap, stats)) =
                    readback_or_report(state, sim, sim.readback_snapshot_with_stats(true))
                {
                    if let Some(stats) = stats {
                        analytics.last_stats = stats;
                    }
                    let bundle = build_and_sync_export_bundle(state, analytics, &snap, false);
                    if bundle
                        .provenance
                        .selection
                        .as_ref()
                        .is_some_and(|s| s.matched_particles == 0)
                    {
                        state.notify(
                            lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
                            ToastKind::Info,
                        );
                    }
                    match bundle.write_bundle_dir(&path) {
                        Ok(manifest) => state.notify(
                            format!(
                                "{} ({} {}): {}",
                                lang.tr(Msg::ExportedAnalyticsBundle),
                                manifest.files.len(),
                                lang.tr(Msg::Files),
                                path.display()
                            ),
                            ToastKind::Success,
                        ),
                        Err(e) => state
                            .set_status(format!("{}: {e}", lang.tr(Msg::BundleExportFailed)), true),
                    }
                }
            }
            DialogKind::ExportClustersCsv => {
                let Some(cl) = &session.analytics.cache.clusters else {
                    session.state.notify(
                        format!(
                            "{}: {}",
                            lang.tr(Msg::ClustersCsvFailed),
                            lang.tr(Msg::NoData)
                        ),
                        ToastKind::Info,
                    );
                    return;
                };
                match save_clusters_csv(&path, cl) {
                    Ok(()) => session.state.notify(
                        format!("{}: {}", lang.tr(Msg::Exported), path.display()),
                        ToastKind::Success,
                    ),
                    Err(e) => session
                        .state
                        .set_status(format!("{}: {e}", lang.tr(Msg::ClustersCsvFailed)), true),
                }
            }
            DialogKind::ExportSpeedsCsv
            | DialogKind::ExportRdfCsv
            | DialogKind::ExportMsdCsv
            | DialogKind::ExportOrderHistoryCsv
            | DialogKind::ExportStructureFactorCsv
            | DialogKind::ExportDensityProfileCsv
            | DialogKind::ExportMaterialsCsv => {
                let is_3d = session
                    .state
                    .sim
                    .effective_config
                    .simulation
                    .three_dimensions;
                let cache = &session.analytics.cache;
                let (result, failed) = match kind {
                    DialogKind::ExportSpeedsCsv => (
                        cache
                            .velocity_hist
                            .as_ref()
                            .map(|vh| save_velocity_csv(&path, vh)),
                        lang.tr(Msg::SpeedsCsvFailed),
                    ),
                    DialogKind::ExportRdfCsv => (
                        cache.rdf.as_ref().map(|rdf| save_rdf_csv(&path, rdf)),
                        lang.tr(Msg::RdfCsvFailed),
                    ),
                    DialogKind::ExportMsdCsv => (
                        Some(save_msd_csv(
                            &path,
                            cache.msd_tracker.history(),
                            &session.state.sim.effective_config.species_names(),
                        )),
                        lang.tr(Msg::MsdCsvFailed),
                    ),
                    DialogKind::ExportOrderHistoryCsv => (
                        Some(save_order_history_csv(&path, &cache.order_history, is_3d)),
                        lang.tr(Msg::OrderHistoryCsvFailed),
                    ),
                    DialogKind::ExportStructureFactorCsv => (
                        cache
                            .structure
                            .as_ref()
                            .map(|sq| save_structure_factor_csv(&path, sq)),
                        lang.tr(Msg::SQCsvFailed),
                    ),
                    DialogKind::ExportMaterialsCsv => (
                        session
                            .io
                            .materials_to_export
                            .take()
                            .map(|m| hive_analytics::export::write_materials_csv(&path, &m)),
                        lang.tr(Msg::MaterialsCsvFailed),
                    ),
                    _ => (
                        cache
                            .density
                            .as_ref()
                            .map(|profile| save_density_profile_csv(&path, profile)),
                        lang.tr(Msg::DensityCsvFailed),
                    ),
                };
                match result {
                    Some(Ok(())) => session.state.notify(
                        format!("{}: {}", lang.tr(Msg::Exported), path.display()),
                        ToastKind::Success,
                    ),
                    Some(Err(e)) => session.state.set_status(format!("{failed}: {e}"), true),
                    None => session.state.notify(
                        format!("{failed}: {}", lang.tr(Msg::NoData)),
                        ToastKind::Info,
                    ),
                }
            }
            DialogKind::PickRecordingDir => match PngEncodeWorker::spawn(PNG_WORKER_QUEUE_BOUND) {
                Ok(worker) => {
                    session.io.recording_worker = Some(worker);
                    session.io.recording_dir = Some(path.clone());
                    session.state.runtime.recording = Some(RecordingState {
                        dir: path.clone(),
                        every: 2,
                        frames_written: 0,
                        frame_counter: 0,
                        max_frames: DEFAULT_MAX_RECORDING_FRAMES,
                    });
                    session.state.sim.paused = false;
                    session.state.notify(
                        format!("{}: {}", lang.tr(Msg::RecordingTo), path.display()),
                        ToastKind::Info,
                    );
                }
                Err(e) => session.state.set_status(
                    format!("{}: {e}", lang.tr(Msg::FailedToStartRecording)),
                    true,
                ),
            },
        }
    }

    /// Captures and enqueues the next frame of a recording, if one is due. Encoding and disk
    /// writes happen on the PNG worker thread; frames are skipped while its queue is full.
    pub fn record_frame(
        &mut self,
        state: &mut StudioState,
        size: [u32; 2],
        render_rgba: impl FnOnce(&StudioState, [u32; 2]) -> Result<Vec<u8>>,
    ) {
        if state.runtime.recording.is_none() {
            return;
        }
        if let Some(err) = self
            .recording_worker
            .as_ref()
            .and_then(PngEncodeWorker::take_error)
        {
            self.abort_recording(state, err);
            return;
        }
        if size[0] == 0 || size[1] == 0 || state.sim.paused {
            return;
        }
        if self
            .recording_worker
            .as_ref()
            .is_some_and(PngEncodeWorker::is_full)
        {
            return;
        }
        let path = {
            let Some(rec) = state.runtime.recording.as_mut() else {
                return;
            };
            rec.frame_counter += 1;
            if rec.frame_counter % rec.every.max(1) != 0 {
                return;
            }
            rec.dir.join(format!("frame_{:05}.png", rec.frames_written))
        };
        // The window's own size: the scene and glass textures are not reallocated per frame.
        let pixels = match render_rgba(state, size) {
            Ok(pixels) => pixels,
            Err(e) => {
                self.abort_recording(state, e.to_string());
                return;
            }
        };
        let enqueued = match self.recording_worker.as_ref() {
            Some(worker) => worker.try_enqueue(PngEncodeJob {
                path,
                width: size[0],
                height: size[1],
                pixels,
            }),
            None => Err(anyhow::anyhow!("PNG encoder worker not initialized")),
        };
        match enqueued {
            Ok(EnqueueOutcome::Enqueued) => {
                let reached_cap = state.runtime.recording.as_mut().is_some_and(|rec| {
                    rec.frames_written += 1;
                    rec.max_frames > 0 && rec.frames_written >= rec.max_frames
                });
                if reached_cap {
                    self.stop_recording(state);
                }
            }
            // Bounded queue saturated: skip this frame to keep the UI responsive.
            Ok(EnqueueOutcome::QueueFull) => {}
            Err(e) => self.abort_recording(state, format!("{e:#}")),
        }
    }
}

async fn run_async_dialog(kind: DialogKind, lang: UiLang) -> DialogOutcome {
    let picked = match kind {
        DialogKind::OpenYaml => rfd::AsyncFileDialog::new()
            .add_filter(
                lang.tr(Msg::YamlConfigExtendedXyz),
                &["yml", "yaml", "xyz", "extxyz", "gz"],
            )
            .add_filter(lang.tr(Msg::YamlConfig), &["yml", "yaml"])
            .add_filter(
                lang.tr(Msg::ExtendedXyzTrajectory),
                &["xyz", "extxyz", "gz"],
            )
            .pick_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::OpenTrajectory => rfd::AsyncFileDialog::new()
            .add_filter(
                lang.tr(Msg::ExtendedXyzTrajectory),
                &["xyz", "extxyz", "gz"],
            )
            .pick_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::SaveYaml => rfd::AsyncFileDialog::new()
            .add_filter(lang.tr(Msg::YamlConfig), &["yml", "yaml"])
            .set_file_name("simulation.yml")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::SavePng => rfd::AsyncFileDialog::new()
            .add_filter(lang.tr(Msg::PngImage), &["png"])
            .set_file_name("render.png")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::SaveStudioScreenshot => rfd::AsyncFileDialog::new()
            .add_filter(lang.tr(Msg::PngImage), &["png"])
            .set_file_name("studio.png")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::ExportXyz => rfd::AsyncFileDialog::new()
            .add_filter(lang.tr(Msg::ExtendedXyz), &["xyz"])
            .set_file_name("particles.xyz")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::ExportTrajectoryXyz => rfd::AsyncFileDialog::new()
            .add_filter(lang.tr(Msg::ExtendedXyzTrajectory), &["xyz", "extxyz"])
            .set_file_name("trajectory.xyz")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::ExportCsv => rfd::AsyncFileDialog::new()
            .add_filter("CSV", &["csv"])
            .set_file_name("thermodynamics.csv")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::ExportJson => rfd::AsyncFileDialog::new()
            .add_filter("JSON", &["json"])
            .set_file_name("summary.json")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::ExportClustersCsv => rfd::AsyncFileDialog::new()
            .add_filter("CSV", &["csv"])
            .set_file_name("clusters.csv")
            .save_file()
            .await
            .map(|h| h.path().to_path_buf()),
        DialogKind::ExportSpeedsCsv
        | DialogKind::ExportRdfCsv
        | DialogKind::ExportMsdCsv
        | DialogKind::ExportOrderHistoryCsv
        | DialogKind::ExportStructureFactorCsv
        | DialogKind::ExportDensityProfileCsv
        | DialogKind::ExportMaterialsCsv => {
            let file_name = match kind {
                DialogKind::ExportSpeedsCsv => "speeds.csv",
                DialogKind::ExportRdfCsv => "rdf.csv",
                DialogKind::ExportMsdCsv => "msd.csv",
                DialogKind::ExportOrderHistoryCsv => "order_history.csv",
                DialogKind::ExportStructureFactorCsv => "structure_factor.csv",
                DialogKind::ExportMaterialsCsv => "material_morphology.csv",
                _ => "density_profile.csv",
            };
            rfd::AsyncFileDialog::new()
                .add_filter("CSV", &["csv"])
                .set_file_name(file_name)
                .save_file()
                .await
                .map(|h| h.path().to_path_buf())
        }
        DialogKind::ExportBundle | DialogKind::PickRecordingDir => rfd::AsyncFileDialog::new()
            .pick_folder()
            .await
            .map(|h| h.path().to_path_buf()),
    };
    match picked {
        Some(path) => DialogOutcome::Selected { kind, path },
        None => DialogOutcome::Cancelled(kind),
    }
}

pub fn save_color_image_png(path: &Path, img: &egui::ColorImage) -> Result<()> {
    let w = img.width() as u32;
    let h = img.height() as u32;
    if w == 0 || h == 0 {
        anyhow::bail!("Screenshot image has zero dimensions ({w}x{h})");
    }
    let bg = [
        BG_OBSIDIAN.r() as u16,
        BG_OBSIDIAN.g() as u16,
        BG_OBSIDIAN.b() as u16,
    ];
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for px in img.pixels() {
        let a = px.a() as u16;
        let inv_a = 255u16.saturating_sub(a);
        let r = (px.r() as u16 + (bg[0] * inv_a + 127) / 255).min(255) as u8;
        let g = (px.g() as u16 + (bg[1] * inv_a + 127) / 255).min(255) as u8;
        let b = (px.b() as u16 + (bg[2] * inv_a + 127) / 255).min(255) as u8;
        rgba.extend_from_slice(&[r, g, b, 255]);
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let out = image::RgbaImage::from_raw(w, h, rgba)
        .context("Failed to create RgbaImage from egui screenshot")?;
    out.save(path)
        .with_context(|| format!("Failed to save screenshot PNG `{}`", path.display()))?;
    Ok(())
}

/// Builds the export bundle from the interactive state and syncs refreshed observables
/// back into the cache so the UI matches what was exported.
fn build_and_sync_export_bundle(
    state: &StudioState,
    analytics: &mut AnalyticsController,
    snap: &hive_core::ParticleSnapshot,
    include_curves: bool,
) -> hive_analytics::AnalyticsExportBundle {
    let bundle = build_studio_export_bundle(
        state,
        &analytics.cache,
        snap,
        analytics.last_stats.sum_virial,
        "gpu",
        include_curves,
    );
    // Do not overwrite live full-system Analytics tab caches with subset-filtered observables.
    if state.export_uses_active_selection() {
        return bundle;
    }
    let cache = &mut analytics.cache;
    cache.set_velocity_hist(Some(bundle.velocity_hist.clone()));
    if let Some(rdf) = &bundle.rdf {
        cache.set_rdf(rdf.clone(), snap);
    }
    if let Some(density) = &bundle.density_profile {
        cache.set_density_profile(Some(density.clone()));
    }
    if let Some(ord) = &bundle.order {
        cache.set_order(ord.clone(), snap);
    }
    if let Some(cl) = &bundle.clusters {
        cache.set_clusters(Some(cl.clone()));
    }
    if let Some(mat) = &bundle.materials {
        cache.materials = Some(mat.clone());
        cache.materials_error = None;
    }
    cache.last_heavy_step = Some(snap.step);
    bundle
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::camera_controller::CameraController;
    use crate::studio::panel_controller::PanelController;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::palette::{ModalFocusState, PaletteState};
    use hive_core::builtin_presets;
    use hive_gpu::GpuStatsOut;

    fn make_session(
        state: StudioState,
        sim: MockSimBackend,
        analytics: AnalyticsController,
    ) -> StudioSession<MockSimBackend> {
        let is_3d = state.sim.effective_config.simulation.three_dimensions;
        let box_arr = state.sim.effective_config.simulation.size.as_array(is_3d);
        StudioSession {
            sim,
            state,
            camera: CameraController::new(box_arr, is_3d),
            panels: PanelController::default(),
            analytics,
            io: IoWorker::new(),
            palette: PaletteState::default(),
            help_focus: ModalFocusState::default(),
        }
    }

    #[test]
    fn dialog_deduplication_and_outcome_handling() {
        let preset = &builtin_presets()[0];
        let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 8, 0);
        let sim = MockSimBackend::new(snap.clone());
        let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let mut session = make_session(state, sim, analytics);
        let ctx = egui::Context::default();

        // Duplicate dialog kind is rejected while active.
        session.io.active_dialogs.insert(DialogKind::SaveYaml);
        assert!(session.io.is_dialog_active(DialogKind::SaveYaml));
        assert!(!session
            .io
            .open_dialog(DialogKind::SaveYaml, &ctx, UiLang::En));

        // Sending an outcome clears the active flag and executes the save.
        let tmp = std::env::temp_dir().join("hive_io_worker_save_test.yml");
        session
            .io
            .tx
            .send(DialogOutcome::Selected {
                kind: DialogKind::SaveYaml,
                path: tmp.clone(),
            })
            .unwrap();
        let outcomes = session.io.poll_dialog_outcomes();
        assert_eq!(outcomes.len(), 1);
        assert!(!session.io.is_dialog_active(DialogKind::SaveYaml));

        IoWorker::apply_dialog_outcome(
            outcomes.into_iter().next().unwrap(),
            &ctx,
            &mut session,
            |_, _, _, _, _| Ok(()),
        );
        assert!(tmp.exists());
        assert_eq!(session.state.sim.active_file_path.as_ref(), Some(&tmp));
        let _ = std::fs::remove_file(&tmp);

        // Recording dir outcome starts recording and unpauses simulation.
        session.state.sim.paused = true;
        let rec_dir = std::env::temp_dir().join("hive_io_worker_rec_dir");
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::PickRecordingDir,
                path: rec_dir.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _, _| Ok(()),
        );
        assert!(!session.state.sim.paused);
        assert_eq!(
            session.state.runtime.recording.as_ref().map(|r| &r.dir),
            Some(&rec_dir)
        );
        assert!(session.io.stop_recording(&mut session.state));
        assert!(session.state.runtime.recording.is_none());
    }

    #[test]
    fn xyz_export_recomputes_annotations_after_dialog_simulation_advances() {
        let preset = &builtin_presets()[0];
        let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
        let initial = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 8, 0);
        let current = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 8, 10);
        let sim = MockSimBackend::new(current);
        let mut analytics =
            AnalyticsController::new(&state, initial.clone(), GpuStatsOut::default());
        let mut stale_order = hive_analytics::compute_order_metrics(&initial, None);
        stale_order.per_particle_psi6.fill(12345.0);
        analytics.cache.set_order(stale_order, &initial);
        let mut stale_clusters = hive_analytics::dbscan_clusters(&initial, &Default::default());
        stale_clusters.assignments_by_orig_id.fill(12345);
        analytics.cache.set_clusters(Some(stale_clusters));
        let mut session = make_session(state, sim, analytics);
        let path = std::env::temp_dir().join(format!(
            "hive_xyz_annotation_test_{}.xyz",
            std::process::id()
        ));
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::ExportXyz,
                path: path.clone(),
            },
            &egui::Context::default(),
            &mut session,
            |_, _, _, _, _| Ok(()),
        );
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("Step=10"));
        assert!(text.contains("psi6:R:1"));
        assert!(
            !text.contains("12345"),
            "stale annotations must not accompany current coordinates"
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn save_color_image_png_writes_valid_opaque_png() {
        let pixels = vec![
            egui::Color32::from_rgba_unmultiplied(200, 100, 50, 255),
            egui::Color32::from_rgba_unmultiplied(10, 20, 30, 128),
            egui::Color32::from_rgba_unmultiplied(0, 255, 255, 255),
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 0),
        ];
        let img = egui::ColorImage::new([2, 2], pixels);
        let tmp = std::env::temp_dir().join("hive_app_screenshot_unit_test.png");
        save_color_image_png(&tmp, &img).expect("save png");

        let decoded = image::open(&tmp).expect("read png").to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));
        for p in decoded.pixels() {
            assert_eq!(p[3], 255);
        }
        let _ = std::fs::remove_file(&tmp);
    }
}
