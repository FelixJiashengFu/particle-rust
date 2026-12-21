use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use anyhow::{Context, Result};

/// Bounded number of decoded RGBA frames that can wait for PNG encoding/disk write.
pub const PNG_WORKER_QUEUE_BOUND: usize = 6;

/// A single RGBA8 frame to encode as PNG and write to disk on the worker thread.
pub struct PngEncodeJob {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Outcome of a non-blocking frame submission to [`PngEncodeWorker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueOutcome {
    Enqueued,
    QueueFull,
}

/// Final summary returned after draining all pending background PNG writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PngWorkerSummary {
    pub frames_written: u32,
    pub error: Option<String>,
}

type WakeCallback = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;

/// Handle for a [`PngEncodeWorker`] whose job channel has been closed and is draining
/// remaining frames in the background without blocking the UI thread.
pub struct DrainingPngWorker {
    handle: Option<JoinHandle<()>>,
    done_rx: Receiver<PngWorkerSummary>,
    frames_written: Arc<AtomicU32>,
    error: Arc<Mutex<Option<String>>>,
}

impl DrainingPngWorker {
    /// Non-blocking poll for drain completion. Returns `Some(summary)` once the encoder
    /// thread has finished all queued frames.
    pub fn try_poll(&mut self) -> Option<PngWorkerSummary> {
        match self.done_rx.try_recv() {
            Ok(summary) => {
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
                Some(summary)
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
                let err = self
                    .error
                    .lock()
                    .ok()
                    .and_then(|mut slot| slot.take())
                    .or_else(|| Some("PNG encoder worker thread exited unexpectedly".to_string()));
                Some(PngWorkerSummary {
                    frames_written: self.frames_written.load(Ordering::Acquire),
                    error: err,
                })
            }
        }
    }

    /// Blocks until the draining encoder thread exits and returns its final summary.
    pub fn wait(mut self) -> PngWorkerSummary {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        match self.done_rx.try_recv() {
            Ok(summary) => summary,
            Err(_) => PngWorkerSummary {
                frames_written: self.frames_written.load(Ordering::Acquire),
                error: self.error.lock().ok().and_then(|mut slot| slot.take()),
            },
        }
    }
}

impl Drop for DrainingPngWorker {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Bounded background worker that encodes RGBA8 buffers to PNG and writes them to disk
/// off the Studio UI thread.
pub struct PngEncodeWorker {
    tx: Option<SyncSender<PngEncodeJob>>,
    handle: Option<JoinHandle<()>>,
    done_rx: Option<Receiver<PngWorkerSummary>>,
    tail_jobs: Arc<Mutex<Vec<PngEncodeJob>>>,
    wake: WakeCallback,
    capacity: usize,
    in_flight: Arc<AtomicUsize>,
    frames_written: Arc<AtomicU32>,
    error: Arc<Mutex<Option<String>>>,
}

impl PngEncodeWorker {
    /// Spawns a background PNG encoder thread with a bounded channel of `capacity` frames.
    pub fn spawn(capacity: usize) -> Result<Self> {
        Self::spawn_inner(capacity, None)
    }

    #[cfg(test)]
    pub(crate) fn spawn_paused(capacity: usize) -> Result<(Self, SyncSender<()>)> {
        let (gate_tx, gate_rx) = mpsc::sync_channel::<()>(1);
        let worker = Self::spawn_inner(capacity, Some(gate_rx))?;
        Ok((worker, gate_tx))
    }

    fn spawn_inner(capacity: usize, start_gate: Option<Receiver<()>>) -> Result<Self> {
        let cap = capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<PngEncodeJob>(cap);
        let (done_tx, done_rx) = mpsc::channel::<PngWorkerSummary>();
        let tail_jobs: Arc<Mutex<Vec<PngEncodeJob>>> = Arc::new(Mutex::new(Vec::new()));
        let wake: WakeCallback = Arc::new(Mutex::new(None));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let frames_written = Arc::new(AtomicU32::new(0));
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let in_flight_w = Arc::clone(&in_flight);
        let written_w = Arc::clone(&frames_written);
        let error_w = Arc::clone(&error);
        let tail_w = Arc::clone(&tail_jobs);
        let wake_w = Arc::clone(&wake);

        let handle = std::thread::Builder::new()
            .name("hive-png-encoder".to_string())
            .spawn(move || {
                if let Some(gate) = start_gate {
                    let _ = gate.recv();
                }
                let process_job = |job: PngEncodeJob| match encode_and_write_png(job) {
                    Ok(()) => {
                        written_w.fetch_add(1, Ordering::AcqRel);
                    }
                    Err(err) => {
                        if let Ok(mut slot) = error_w.lock() {
                            if slot.is_none() {
                                *slot = Some(format!("{err:#}"));
                            }
                        }
                    }
                };
                while let Ok(job) = rx.recv() {
                    process_job(job);
                    in_flight_w.fetch_sub(1, Ordering::AcqRel);
                }
                let tail = tail_w
                    .lock()
                    .map(|mut slot| std::mem::take(&mut *slot))
                    .unwrap_or_default();
                for job in tail {
                    process_job(job);
                }
                let summary = PngWorkerSummary {
                    frames_written: written_w.load(Ordering::Acquire),
                    error: error_w.lock().ok().and_then(|mut slot| slot.take()),
                };
                let _ = done_tx.send(summary);
                if let Some(cb) = wake_w.lock().ok().and_then(|mut slot| slot.take()) {
                    cb();
                }
            })
            .context("Failed to spawn background PNG encoder thread")?;

        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            done_rx: Some(done_rx),
            tail_jobs,
            wake,
            capacity: cap,
            in_flight,
            frames_written,
            error,
        })
    }

    /// Returns the number of frames currently queued or being encoded by the worker.
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    /// Returns `true` when the bounded queue has room for `extra` additional frames.
    pub fn has_capacity_for(&self, extra: usize) -> bool {
        self.in_flight_count().saturating_add(extra) <= self.capacity
    }

    /// Returns true when the bounded queue is currently at capacity so callers can skip
    /// GPU readback instead of stalling the UI thread.
    #[cfg(test)]
    pub fn is_full(&self) -> bool {
        !self.has_capacity_for(1)
    }

    /// Returns and clears the first background write error, if any occurred.
    pub fn take_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|mut slot| slot.take())
    }

    /// Attempts to enqueue a frame without blocking the caller.
    pub fn try_enqueue(&self, job: PngEncodeJob) -> Result<EnqueueOutcome> {
        if let Some(err) = self.take_error() {
            anyhow::bail!("{err}");
        }
        let Some(tx) = &self.tx else {
            anyhow::bail!("PNG encoder worker has already stopped");
        };
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        match tx.try_send(job) {
            Ok(()) => Ok(EnqueueOutcome::Enqueued),
            Err(TrySendError::Full(_)) => {
                self.in_flight.fetch_sub(1, Ordering::AcqRel);
                Ok(EnqueueOutcome::QueueFull)
            }
            Err(TrySendError::Disconnected(_)) => {
                self.in_flight.fetch_sub(1, Ordering::AcqRel);
                anyhow::bail!("PNG encoder worker thread exited unexpectedly");
            }
        }
    }

    /// Closes the job channel without blocking and returns a [`DrainingPngWorker`] whose
    /// completion can be polled each frame. `on_complete`, if provided, is called from the
    /// worker thread right after sending the summary (e.g. to trigger `ctx.request_repaint()`).
    pub fn begin_finish(self, on_complete: Option<Box<dyn FnOnce() + Send>>) -> DrainingPngWorker {
        self.begin_finish_with_tail(Vec::new(), on_complete)
    }

    /// Closes the job channel without blocking and hands `tail_jobs` to the worker thread to
    /// encode in FIFO order after all previously queued channel jobs finish.
    pub fn begin_finish_with_tail(
        mut self,
        tail_jobs: Vec<PngEncodeJob>,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> DrainingPngWorker {
        if !tail_jobs.is_empty() {
            if let Ok(mut slot) = self.tail_jobs.lock() {
                *slot = tail_jobs;
            }
        }
        if let Some(cb) = on_complete {
            if let Ok(mut slot) = self.wake.lock() {
                *slot = Some(cb);
            }
        }
        // Dropping the sender signals the worker loop to exit once queued and tail jobs finish.
        self.tx.take();
        let handle = self.handle.take();
        let done_rx = self
            .done_rx
            .take()
            .expect("done_rx present until begin_finish");
        DrainingPngWorker {
            handle,
            done_rx,
            frames_written: Arc::clone(&self.frames_written),
            error: Arc::clone(&self.error),
        }
    }

    /// Closes the queue and waits for all pending PNG writes to complete cleanly.
    #[cfg(test)]
    pub fn finish(self) -> PngWorkerSummary {
        self.finish_with_tail(Vec::new())
    }

    /// Closes the queue, encodes `tail_jobs` in FIFO order after queued jobs, and waits for
    /// all PNG writes to complete cleanly.
    pub fn finish_with_tail(self, tail_jobs: Vec<PngEncodeJob>) -> PngWorkerSummary {
        self.begin_finish_with_tail(tail_jobs, None).wait()
    }

    fn drain_inner(&mut self) {
        // Dropping the sender signals the worker loop to exit once queued jobs finish.
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PngEncodeWorker {
    fn drop(&mut self) {
        self.drain_inner();
    }
}

pub(crate) fn encode_and_write_png(job: PngEncodeJob) -> Result<()> {
    if job.width == 0 || job.height == 0 {
        anyhow::bail!(
            "Cannot encode PNG with zero dimensions ({}x{})",
            job.width,
            job.height
        );
    }
    if let Some(parent) = job.path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let img = image::RgbaImage::from_raw(job.width, job.height, job.pixels)
        .context("Failed to construct RgbaImage from frame pixels")?;
    img.save(&job.path)
        .with_context(|| format!("Failed to save PNG to {}", job.path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn worker_encodes_multiple_pngs_and_drains_cleanly() {
        let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
        let dir = _tmp_dir_1.path().to_path_buf();
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let worker = PngEncodeWorker::spawn(PNG_WORKER_QUEUE_BOUND).expect("spawn worker");
        for i in 0..4u32 {
            let path = dir.join(format!("frame_{i:05}.png"));
            let pixels = [(i * 40) as u8, 120, 200, 255].repeat(4);
            let outcome = worker
                .try_enqueue(PngEncodeJob {
                    path,
                    width: 2,
                    height: 2,
                    pixels,
                })
                .expect("enqueue frame");
            assert_eq!(outcome, EnqueueOutcome::Enqueued);
        }

        let summary = worker.finish();
        assert_eq!(summary.error, None);
        assert_eq!(summary.frames_written, 4);

        for i in 0..4u32 {
            let path = dir.join(format!("frame_{i:05}.png"));
            let img = image::open(&path).expect("open written png").to_rgba8();
            assert_eq!(img.dimensions(), (2, 2));
        }
    }

    #[test]
    fn worker_reports_error_for_zero_dimensions() {
        let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
        let dir = _tmp_dir_2.path().to_path_buf();

        let worker = PngEncodeWorker::spawn(2).expect("spawn worker");
        let outcome = worker
            .try_enqueue(PngEncodeJob {
                path: dir.join("bad.png"),
                width: 0,
                height: 0,
                pixels: Vec::new(),
            })
            .expect("enqueue");
        assert_eq!(outcome, EnqueueOutcome::Enqueued);

        let summary = worker.finish();
        assert_eq!(summary.frames_written, 0);
        assert!(summary.error.is_some());
    }

    fn solid_job(path: PathBuf, r: u8) -> PngEncodeJob {
        PngEncodeJob {
            path,
            width: 2,
            height: 2,
            pixels: [r, 10, 20, 255].repeat(4),
        }
    }

    fn poll_until_done(draining: &mut DrainingPngWorker) -> PngWorkerSummary {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(s) = draining.try_poll() {
                return s;
            }
            assert!(Instant::now() < deadline, "draining worker timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn begin_finish_drains_asynchronously_and_signals_wakeup() {
        let tmp = tempfile::tempdir().expect("create temp dir");
        let dir = tmp.path();
        let worker = PngEncodeWorker::spawn(PNG_WORKER_QUEUE_BOUND).expect("spawn worker");
        for i in 0..3u32 {
            let job = solid_job(dir.join(format!("async_{i:05}.png")), 80);
            assert_eq!(worker.try_enqueue(job).unwrap(), EnqueueOutcome::Enqueued);
        }

        let woke = Arc::new(AtomicBool::new(false));
        let woke_c = Arc::clone(&woke);
        let t0 = Instant::now();
        let mut draining = worker.begin_finish(Some(Box::new(move || {
            woke_c.store(true, Ordering::Release);
        })));
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "begin_finish must return immediately without joining"
        );

        let summary = poll_until_done(&mut draining);
        assert_eq!(summary.error, None);
        assert_eq!(summary.frames_written, 3);
        assert!(woke.load(Ordering::Acquire));
        for i in 0..3u32 {
            assert!(dir.join(format!("async_{i:05}.png")).exists());
        }
    }

    #[test]
    fn begin_finish_with_tail_drains_fifo_when_channel_is_full() {
        let tmp = tempfile::tempdir().expect("create temp dir");
        let dir = tmp.path();
        let (worker, gate) = PngEncodeWorker::spawn_paused(2).expect("spawn paused worker");

        assert!(worker.has_capacity_for(2));
        assert!(!worker.has_capacity_for(3));
        for i in 0..2u32 {
            let job = solid_job(dir.join(format!("frame_{i:05}.png")), (i * 50) as u8);
            assert_eq!(worker.try_enqueue(job).unwrap(), EnqueueOutcome::Enqueued);
        }
        assert_eq!(worker.in_flight_count(), 2);
        assert!(worker.is_full());
        assert!(!worker.has_capacity_for(1));

        let tail_jobs = (2..4u32)
            .map(|i| solid_job(dir.join(format!("frame_{i:05}.png")), (i * 50) as u8))
            .collect();
        let woke = Arc::new(AtomicBool::new(false));
        let woke_c = Arc::clone(&woke);
        let t0 = Instant::now();
        let mut draining = worker.begin_finish_with_tail(
            tail_jobs,
            Some(Box::new(move || woke_c.store(true, Ordering::Release))),
        );
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "begin_finish_with_tail must not block even when channel is full"
        );
        drop(gate);

        let summary = poll_until_done(&mut draining);
        assert_eq!(summary.error, None);
        assert_eq!(summary.frames_written, 4);
        assert!(woke.load(Ordering::Acquire));
        for i in 0..4u32 {
            let img = image::open(dir.join(format!("frame_{i:05}.png")))
                .expect("open frame")
                .to_rgba8();
            assert_eq!(img.get_pixel(0, 0).0[0], (i * 50) as u8);
        }
    }

    #[test]
    fn finish_with_tail_preserves_prior_worker_error() {
        let tmp = tempfile::tempdir().expect("create temp dir");
        let dir = tmp.path();
        let (worker, gate) = PngEncodeWorker::spawn_paused(2).expect("spawn paused worker");
        let bad = PngEncodeJob {
            path: dir.join("frame_00000.png"),
            width: 0,
            height: 0,
            pixels: Vec::new(),
        };
        assert_eq!(worker.try_enqueue(bad).unwrap(), EnqueueOutcome::Enqueued);
        drop(gate);
        let summary = worker.finish_with_tail(vec![solid_job(dir.join("frame_00001.png"), 10)]);
        assert_eq!(summary.frames_written, 1);
        assert!(summary
            .error
            .as_deref()
            .is_some_and(|e| e.contains("zero dimensions")));
        assert!(dir.join("frame_00001.png").exists());
    }
}
