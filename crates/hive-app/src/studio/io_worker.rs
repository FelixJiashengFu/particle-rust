use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

use anyhow::{Context, Result};

use crate::app_state::{RecordingState, RuntimeStatusState, StudioState, UiChromeState};
use crate::config_io::read_yaml_file_bounded;
use crate::png_worker::{EnqueueOutcome, PngEncodeJob, PngEncodeWorker, PNG_WORKER_QUEUE_BOUND};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::export_worker::ExportWorker;
use crate::studio::input::reload_simulation_from_yaml;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec};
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
/// capture, background file exports, and recording.
pub struct IoWorker {
    dialogs: AsyncDialogRunner<DialogKind>,
    trajectory_req_tx: Option<mpsc::Sender<TrajectoryLoadRequest>>,
    pub(crate) trajectory_tx: mpsc::Sender<TrajectoryLoadOutcome>,
    trajectory_rx: mpsc::Receiver<TrajectoryLoadOutcome>,
    load_generation: u64,
    latest_load_generation: Arc<AtomicU64>,
    studio_shot: PendingShot,
    recording_worker: Option<PngEncodeWorker>,
    recording_dir: Option<PathBuf>,
    pub(crate) exports: ExportWorker,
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
        let (trajectory_tx, trajectory_rx) = mpsc::channel();
        Self {
            dialogs: AsyncDialogRunner::new(),
            trajectory_req_tx: None,
            trajectory_tx,
            trajectory_rx,
            load_generation: 0,
            latest_load_generation: Arc::new(AtomicU64::new(0)),
            studio_shot: Arc::new(Mutex::new(None)),
            recording_worker: None,
            recording_dir: None,
            exports: ExportWorker::new(),
            materials_to_export: None,
        }
    }

    /// Current monotonic trajectory/simulation load generation.
    #[cfg(test)]
    pub fn load_generation(&self) -> u64 {
        self.load_generation
    }

    #[cfg(test)]
    pub fn has_staged_snapshot_exports(&self) -> bool {
        self.exports.has_staged_snapshot_exports()
    }

    /// Drains any pending background export jobs cleanly before application shutdown.
    pub fn shutdown(&mut self) {
        self.exports.shutdown();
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
        self.dialogs.is_active(kind)
    }

    /// Opens a non-blocking native dialog on a background thread via the shared dialog runner.
    /// Prevents duplicate concurrent dialogs of the same kind.
    pub fn open_dialog(&mut self, kind: DialogKind, ctx: &egui::Context, lang: UiLang) -> bool {
        self.dialogs.open(kind, dialog_spec(kind, lang), ctx)
    }

    /// Drains completed dialog outcomes from the background worker channel.
    pub fn poll_dialog_outcomes(&mut self) -> Vec<DialogOutcome> {
        self.dialogs
            .poll()
            .into_iter()
            .map(|res| match res {
                DialogResult::Selected { key, path } => DialogOutcome::Selected { kind: key, path },
                DialogResult::Cancelled(key) => DialogOutcome::Cancelled(key),
            })
            .collect()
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
            state.runtime.stop_recording().is_some() || self.recording_worker.is_some();
        self.finalize_recording(&state.runtime, &mut state.chrome);
        was_active
    }

    /// Drains the PNG worker once the recording state is gone (stopped, reloaded or reset)
    /// and reports the outcome. A no-op while a recording is active or no worker exists.
    pub fn finalize_recording(&mut self, runtime: &RuntimeStatusState, chrome: &mut UiChromeState) {
        if runtime.is_recording() {
            return;
        }
        let Some(worker) = self.recording_worker.take() else {
            return;
        };
        let dir = self.recording_dir.take();
        let lang = chrome.lang;
        let summary = worker.finish();
        if let Some(err) = summary.error.as_deref() {
            chrome.set_status(format!("{}: {err}", lang.tr(Msg::RecordingFailed)), true);
            return;
        }
        chrome.notify(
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
    fn abort_recording(
        &mut self,
        runtime: &mut RuntimeStatusState,
        chrome: &mut UiChromeState,
        err: String,
    ) {
        runtime.stop_recording();
        self.recording_dir = None;
        if let Some(worker) = self.recording_worker.take() {
            let _ = worker.finish();
        }
        let lang = chrome.lang;
        chrome.set_status(format!("{}: {err}", lang.tr(Msg::RecordingFailed)), true);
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
    pub fn poll_studio_shot(&mut self, chrome: &mut UiChromeState) {
        if let Some(res) = self.studio_shot.lock().ok().and_then(|mut s| s.take()) {
            let lang = chrome.lang;
            match res {
                Ok(path) => chrome.notify(
                    format!(
                        "{}: {}",
                        lang.tr(Msg::SavedStudioScreenshot),
                        path.display()
                    ),
                    ToastKind::Success,
                ),
                Err(e) => {
                    chrome.set_status(format!("{}: {e}", lang.tr(Msg::ScreenshotFailed)), true)
                }
            }
        }
    }

    /// Applies a single completed dialog outcome on the UI thread, delegating all save and
    /// export operations to the background [`ExportWorker`].
    pub fn apply_dialog_outcome<B: SimulationBackend>(
        outcome: DialogOutcome,
        ctx: &egui::Context,
        session: &mut StudioSession<B>,
        render_rgba: impl FnOnce(
            &StudioState,
            &B,
            Option<&hive_analytics::ClusterResult>,
            [u32; 2],
        ) -> Result<Vec<u8>>,
    ) {
        let DialogOutcome::Selected { kind, path } = outcome else {
            if outcome.kind() == DialogKind::ExportMaterialsCsv {
                session.io.materials_to_export = None;
            }
            return;
        };
        let lang = session.state.chrome.lang;
        match kind {
            DialogKind::OpenTrajectory | DialogKind::OpenYaml => {
                apply_open_dialog(kind, path, ctx, session, lang);
            }
            DialogKind::SaveStudioScreenshot => {
                session.io.request_studio_screenshot(ctx, path);
            }
            DialogKind::PickRecordingDir => apply_recording_dir(path, session, lang),
            DialogKind::SaveYaml
            | DialogKind::SavePng
            | DialogKind::ExportXyz
            | DialogKind::ExportTrajectoryXyz
            | DialogKind::ExportCsv
            | DialogKind::ExportJson
            | DialogKind::ExportBundle
            | DialogKind::ExportClustersCsv
            | DialogKind::ExportSpeedsCsv
            | DialogKind::ExportRdfCsv
            | DialogKind::ExportMsdCsv
            | DialogKind::ExportOrderHistoryCsv
            | DialogKind::ExportStructureFactorCsv
            | DialogKind::ExportDensityProfileCsv
            | DialogKind::ExportMaterialsCsv => {
                ExportWorker::dispatch_dialog_export(kind, path, ctx, session, render_rgba);
            }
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
        if !state.runtime.is_recording() {
            return;
        }
        if let Some(err) = self
            .recording_worker
            .as_ref()
            .and_then(PngEncodeWorker::take_error)
        {
            self.abort_recording(&mut state.runtime, &mut state.chrome, err);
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
            let Some(rec) = state.runtime.recording_mut() else {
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
                self.abort_recording(&mut state.runtime, &mut state.chrome, e.to_string());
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
                let reached_cap = state.runtime.recording_mut().is_some_and(|rec| {
                    rec.frames_written += 1;
                    rec.max_frames > 0 && rec.frames_written >= rec.max_frames
                });
                if reached_cap {
                    self.stop_recording(state);
                }
            }
            // Bounded queue saturated: skip this frame to keep the UI responsive.
            Ok(EnqueueOutcome::QueueFull) => {}
            Err(e) => self.abort_recording(&mut state.runtime, &mut state.chrome, format!("{e:#}")),
        }
    }
}

fn apply_open_dialog<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
    lang: UiLang,
) {
    if kind == DialogKind::OpenTrajectory || replay::is_trajectory_path(&path) {
        session
            .io
            .enqueue_trajectory_load(path, ctx, &mut session.state, &session.analytics);
        return;
    }
    match read_yaml_file_bounded(&path) {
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
    }
}

fn apply_recording_dir<B: SimulationBackend>(
    path: PathBuf,
    session: &mut StudioSession<B>,
    lang: UiLang,
) {
    match PngEncodeWorker::spawn(PNG_WORKER_QUEUE_BOUND) {
        Ok(worker) => {
            session.io.recording_worker = Some(worker);
            session.io.recording_dir = Some(path.clone());
            session.state.runtime.start_recording(RecordingState {
                dir: path.clone(),
                every: 2,
                frames_written: 0,
                frame_counter: 0,
                max_frames: DEFAULT_MAX_RECORDING_FRAMES,
            });
            session.state.sim.resume();
            session.state.notify(
                format!("{}: {}", lang.tr(Msg::RecordingTo), path.display()),
                ToastKind::Info,
            );
        }
        Err(e) => session.state.set_status(
            format!("{}: {e}", lang.tr(Msg::FailedToStartRecording)),
            true,
        ),
    }
}

fn dialog_spec(kind: DialogKind, lang: UiLang) -> FileDialogSpec {
    match kind {
        DialogKind::OpenYaml => FileDialogSpec::pick_file()
            .with_filter(
                lang.tr(Msg::YamlConfigExtendedXyz),
                &["yml", "yaml", "xyz", "extxyz", "gz"],
            )
            .with_filter(lang.tr(Msg::YamlConfig), &["yml", "yaml"])
            .with_filter(
                lang.tr(Msg::ExtendedXyzTrajectory),
                &["xyz", "extxyz", "gz"],
            ),
        DialogKind::OpenTrajectory => FileDialogSpec::pick_file().with_filter(
            lang.tr(Msg::ExtendedXyzTrajectory),
            &["xyz", "extxyz", "gz"],
        ),
        DialogKind::SaveYaml => FileDialogSpec::save_file("simulation.yml")
            .with_filter(lang.tr(Msg::YamlConfig), &["yml", "yaml"]),
        DialogKind::SavePng => {
            FileDialogSpec::save_file("render.png").with_filter(lang.tr(Msg::PngImage), &["png"])
        }
        DialogKind::SaveStudioScreenshot => {
            FileDialogSpec::save_file("studio.png").with_filter(lang.tr(Msg::PngImage), &["png"])
        }
        DialogKind::ExportXyz => FileDialogSpec::save_file("particles.xyz")
            .with_filter(lang.tr(Msg::ExtendedXyz), &["xyz"]),
        DialogKind::ExportTrajectoryXyz => FileDialogSpec::save_file("trajectory.xyz")
            .with_filter(lang.tr(Msg::ExtendedXyzTrajectory), &["xyz", "extxyz"]),
        DialogKind::ExportCsv => {
            FileDialogSpec::save_file("thermodynamics.csv").with_filter("CSV", &["csv"])
        }
        DialogKind::ExportJson => {
            FileDialogSpec::save_file("summary.json").with_filter("JSON", &["json"])
        }
        DialogKind::ExportClustersCsv => {
            FileDialogSpec::save_file("clusters.csv").with_filter("CSV", &["csv"])
        }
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
            FileDialogSpec::save_file(file_name).with_filter("CSV", &["csv"])
        }
        DialogKind::ExportBundle | DialogKind::PickRecordingDir => FileDialogSpec::pick_folder(),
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

#[cfg(test)]
mod tests {
    mod selection;
    use super::*;
    use crate::studio::camera_controller::CameraController;
    use crate::studio::panel_controller::PanelController;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::palette::{ModalFocusState, PaletteState};
    use hive_core::builtin_presets;
    use hive_gpu::GpuStatsOut;
    use std::time::{Duration, Instant};

    fn make_session(
        state: StudioState,
        sim: MockSimBackend,
        analytics: AnalyticsController,
    ) -> StudioSession<MockSimBackend> {
        let is_3d = state.sim.effective_config().simulation.three_dimensions;
        let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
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

    pub(super) fn wait_for_exports(
        session: &mut StudioSession<MockSimBackend>,
        ctx: &egui::Context,
    ) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && session.io.exports.has_pending_exports() {
            ExportWorker::poll_background_exports(session, ctx);
            if session.io.exports.has_pending_exports() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(
            !session.io.exports.has_pending_exports(),
            "background export timed out"
        );
    }

    #[test]
    fn dialog_deduplication_and_outcome_handling() {
        let preset = &builtin_presets()[0];
        let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
        let sim = MockSimBackend::new(snap.clone());
        let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let mut session = make_session(state, sim, analytics);
        let ctx = egui::Context::default();

        // Duplicate dialog kind is rejected while active.
        session.io.dialogs.mark_active(DialogKind::SaveYaml);
        assert!(session.io.is_dialog_active(DialogKind::SaveYaml));
        assert!(!session
            .io
            .open_dialog(DialogKind::SaveYaml, &ctx, UiLang::En));

        // Sending an outcome clears the active flag and enqueues the save asynchronously.
        let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
        let tmp = _tmp_dir_1.path().join("hive_io_worker_save_test.yml");
        session.io.dialogs.inject_result(DialogResult::Selected {
            key: DialogKind::SaveYaml,
            path: tmp.clone(),
        });
        let outcomes = session.io.poll_dialog_outcomes();
        assert_eq!(outcomes.len(), 1);
        assert!(!session.io.is_dialog_active(DialogKind::SaveYaml));

        IoWorker::apply_dialog_outcome(
            outcomes.into_iter().next().unwrap(),
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        wait_for_exports(&mut session, &ctx);
        assert!(tmp.exists());
        assert_eq!(session.state.sim.active_file_path.as_ref(), Some(&tmp));

        // Recording dir outcome starts recording and unpauses simulation.
        session.state.sim.paused = true;
        let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
        let rec_dir = _tmp_dir_2.path().to_path_buf();
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::PickRecordingDir,
                path: rec_dir.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert!(!session.state.sim.paused);
        assert_eq!(
            session.state.runtime.recording().map(|r| &r.dir),
            Some(&rec_dir)
        );
        assert!(session.io.stop_recording(&mut session.state));
        assert!(!session.state.runtime.is_recording());
    }

    #[test]
    fn xyz_export_recomputes_annotations_after_dialog_simulation_advances() {
        let preset = &builtin_presets()[0];
        let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
        let initial = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
        let current = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 10);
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
        let ctx = egui::Context::default();
        let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
        let path = _tmp_dir_3.path().join(format!(
            "hive_xyz_annotation_test_{}.xyz",
            std::process::id()
        ));
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::ExportXyz,
                path: path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert_eq!(session.sim.sync_snapshot_readbacks(), 0);
        crate::studio::export_worker::tests::complete_async_snapshot_readback(&session.sim);
        wait_for_exports(&mut session, &ctx);
        assert_eq!(session.sim.sync_snapshot_readbacks(), 0);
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
        let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
        let tmp = _tmp_dir_4.path().join("hive_app_screenshot_unit_test.png");
        save_color_image_png(&tmp, &img).expect("save png");

        let decoded = image::open(&tmp).expect("read png").to_rgba8();
        assert_eq!(decoded.dimensions(), (2, 2));
        for p in decoded.pixels() {
            assert_eq!(p[3], 255);
        }
    }
}
