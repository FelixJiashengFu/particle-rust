//! Background export coordinator: stages async GPU snapshot readbacks, deduplicates active
//! paths, bounds queued export memory, runs heavy analytics/disk writes on a worker thread,
//! and applies completion outcomes with epoch/step-guarded cache synchronization.
mod dispatch;
mod jobs;
mod outcomes;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::JoinHandle;

use anyhow::{Context, Result};
use hive_gpu::RawSnapshotReadback;

use self::dispatch::StagedSnapshotExport;
use self::jobs::{execute_export_job, ExportJob, ExportJobEnvelope, ExportOutcome};
use self::outcomes::apply_export_outcome;
use crate::app_state::StudioState;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::i18n::Msg;
use crate::ui::toasts::ToastKind;

/// Bounded number of staged + in-flight background export jobs.
pub const EXPORT_WORKER_QUEUE_BOUND: usize = 8;

/// Manages async snapshot staging and background export execution off the UI thread.
pub struct ExportWorker {
    job_tx: Option<SyncSender<ExportJobEnvelope>>,
    out_tx: mpsc::Sender<ExportOutcome>,
    out_rx: mpsc::Receiver<ExportOutcome>,
    handle: Option<JoinHandle<()>>,
    capacity: usize,
    in_flight: usize,
    staged: Vec<StagedSnapshotExport>,
    active_paths: HashSet<PathBuf>,
}

impl Default for ExportWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl ExportWorker {
    pub fn new() -> Self {
        Self::with_capacity(EXPORT_WORKER_QUEUE_BOUND)
    }

    pub fn with_capacity(capacity: usize) -> Self {
        let (out_tx, out_rx) = mpsc::channel();
        Self {
            job_tx: None,
            out_tx,
            out_rx,
            handle: None,
            capacity: capacity.max(1),
            in_flight: 0,
            staged: Vec::new(),
            active_paths: HashSet::new(),
        }
    }

    pub fn has_staged_snapshot_exports(&self) -> bool {
        !self.staged.is_empty()
    }

    pub fn has_pending_exports(&self) -> bool {
        !self.staged.is_empty() || self.in_flight > 0
    }

    fn push_staged(&mut self, item: StagedSnapshotExport) {
        self.staged.push(item);
    }

    fn release_path(&mut self, path: &Path) {
        self.active_paths.remove(path);
    }

    fn ensure_worker(&mut self) -> Result<&SyncSender<ExportJobEnvelope>> {
        if self.job_tx.is_none() {
            let (tx, rx) = mpsc::sync_channel::<ExportJobEnvelope>(self.capacity);
            let out_tx = self.out_tx.clone();
            let handle = std::thread::Builder::new()
                .name("hive-export-worker".to_string())
                .spawn(move || {
                    while let Ok(envelope) = rx.recv() {
                        let outcome = execute_export_job(envelope.job);
                        let _ = out_tx.send(outcome);
                        envelope.ctx.request_repaint();
                    }
                })
                .context("Failed to spawn background export worker thread")?;
            self.job_tx = Some(tx);
            self.handle = Some(handle);
        }
        Ok(self
            .job_tx
            .as_ref()
            .expect("export worker channel initialized"))
    }

    fn reserve_slot(&mut self, path: &PathBuf, state: &mut StudioState) -> bool {
        let lang = state.chrome.lang;
        if self.active_paths.contains(path) {
            state.notify(
                format!(
                    "{}: {}",
                    lang.tr(Msg::ExportAlreadyInProgress),
                    path.display()
                ),
                ToastKind::Info,
            );
            return false;
        }
        if self.staged.len() + self.in_flight >= self.capacity {
            state.set_status(lang.tr(Msg::ExportQueueFull).to_string(), true);
            return false;
        }
        self.active_paths.insert(path.clone());
        true
    }

    fn enqueue_job(
        &mut self,
        path: PathBuf,
        job: ExportJob,
        ctx: &egui::Context,
        state: &mut StudioState,
        start_msg: Msg,
        fail_msg: Msg,
    ) {
        let lang = state.chrome.lang;
        let tx = match self.ensure_worker() {
            Ok(tx) => tx.clone(),
            Err(err) => {
                self.active_paths.remove(&path);
                state.set_status(format!("{}: {err:#}", lang.tr(fail_msg)), true);
                return;
            }
        };
        let envelope = ExportJobEnvelope {
            job,
            ctx: ctx.clone(),
        };
        match tx.try_send(envelope) {
            Ok(()) => {
                self.in_flight += 1;
                state.notify(
                    format!("{}: {}", lang.tr(start_msg), path.display()),
                    ToastKind::Info,
                );
                ctx.request_repaint();
            }
            Err(TrySendError::Full(_)) => {
                self.active_paths.remove(&path);
                state.set_status(lang.tr(Msg::ExportQueueFull).to_string(), true);
            }
            Err(TrySendError::Disconnected(_)) => {
                self.job_tx = None;
                self.active_paths.remove(&path);
                state.set_status(
                    format!("{}: export worker thread stopped", lang.tr(fail_msg)),
                    true,
                );
            }
        }
    }

    /// Hands a completed non-blocking GPU snapshot readback to any staged snapshot exports
    /// and dispatches them to the background export worker thread.
    pub fn deliver_async_snapshot(&mut self, raw: RawSnapshotReadback, sim_epoch: u64) {
        if self.staged.is_empty() {
            return;
        }
        let staged = std::mem::take(&mut self.staged);
        let mut raw_opt = Some(raw);
        let mut iter = staged.into_iter().peekable();
        while let Some(item) = iter.next() {
            let path = item.path().clone();
            let fail_msg = item.fail_msg();
            if item.sim_epoch() != sim_epoch {
                let _ = self.out_tx.send(ExportOutcome::io_err(
                    path,
                    fail_msg,
                    "Simulation reset before snapshot readback completed",
                ));
                self.in_flight += 1;
                continue;
            }
            let tx = match self.ensure_worker() {
                Ok(tx) => tx.clone(),
                Err(err) => {
                    let _ =
                        self.out_tx
                            .send(ExportOutcome::io_err(path, fail_msg, format!("{err:#}")));
                    self.in_flight += 1;
                    continue;
                }
            };
            let payload = if iter.peek().is_some() {
                raw_opt.as_ref().expect("raw snapshot present").clone()
            } else {
                raw_opt.take().expect("raw snapshot present")
            };
            let envelope = item.into_envelope(payload);
            let ctx = envelope.ctx.clone();
            match tx.try_send(envelope) {
                Ok(()) => {
                    self.in_flight += 1;
                    ctx.request_repaint();
                }
                Err(err) => {
                    let _ =
                        self.out_tx
                            .send(ExportOutcome::io_err(path, fail_msg, err.to_string()));
                    self.in_flight += 1;
                    ctx.request_repaint();
                }
            }
        }
    }

    /// Polls non-blocking GPU readbacks when snapshot exports are staged, forwarding the
    /// polled payload to both the export worker and `AnalyticsController`.
    pub fn poll_staged_readbacks<B: SimulationBackend>(session: &mut StudioSession<B>) {
        if !session.io.exports.has_staged_snapshot_exports() {
            return;
        }
        match session.sim.poll_async_readbacks() {
            Ok(polled) => {
                if let Some(raw) = polled
                    .snapshot
                    .as_ref()
                    .filter(|r| r.buffer_generation == polled.buffer_generation)
                {
                    session
                        .io
                        .exports
                        .deliver_async_snapshot(raw.clone(), polled.sim_epoch);
                }
                session
                    .analytics
                    .ingest_async_readbacks(&session.state, polled);
            }
            Err(err) => {
                session.sim.report_lock_error(&mut session.state, &err);
                return;
            }
        }
        if session.io.exports.has_staged_snapshot_exports()
            && !session.sim.has_inflight_readbacks().unwrap_or(false)
        {
            if let Err(err) = session.sim.request_snapshot_readback() {
                session.sim.report_lock_error(&mut session.state, &err);
            }
        }
    }

    /// Advances staged async readbacks, drains completed export outcomes, and requests
    /// another repaint while exports are still in flight.
    pub fn poll_background_exports<B: SimulationBackend>(
        session: &mut StudioSession<B>,
        ctx: &egui::Context,
    ) {
        Self::poll_staged_readbacks(session);
        Self::poll_and_apply_outcomes(session);
        if session.io.exports.has_pending_exports() {
            ctx.request_repaint();
        }
    }

    /// Drains completed export outcomes, updates UI status/toasts, and performs epoch/step-guarded
    /// cache synchronization for full-system JSON/bundle exports.
    pub fn poll_and_apply_outcomes<B: SimulationBackend>(session: &mut StudioSession<B>) {
        let mut outcomes = Vec::new();
        while let Ok(outcome) = session.io.exports.out_rx.try_recv() {
            session.io.exports.active_paths.remove(&outcome.path);
            session.io.exports.in_flight = session.io.exports.in_flight.saturating_sub(1);
            outcomes.push(outcome);
        }
        for outcome in outcomes {
            apply_export_outcome(session, outcome);
        }
    }

    /// Closes the job channel and waits for all queued background exports to finish cleanly.
    pub fn shutdown(&mut self) {
        for item in self.staged.drain(..) {
            self.active_paths.remove(item.path());
        }
        self.job_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.in_flight = 0;
        self.active_paths.clear();
    }
}

impl Drop for ExportWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
pub(crate) mod tests;
