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
    wake: WakeCallback,
    capacity: usize,
    in_flight: Arc<AtomicUsize>,
    frames_written: Arc<AtomicU32>,
    error: Arc<Mutex<Option<String>>>,
}

impl PngEncodeWorker {
    /// Spawns a background PNG encoder thread with a bounded channel of `capacity` frames.
    pub fn spawn(capacity: usize) -> Result<Self> {
        let cap = capacity.max(1);
        let (tx, rx) = mpsc::sync_channel::<PngEncodeJob>(cap);
        let (done_tx, done_rx) = mpsc::channel::<PngWorkerSummary>();
        let wake: WakeCallback = Arc::new(Mutex::new(None));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let frames_written = Arc::new(AtomicU32::new(0));
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let in_flight_w = Arc::clone(&in_flight);
        let written_w = Arc::clone(&frames_written);
        let error_w = Arc::clone(&error);
        let wake_w = Arc::clone(&wake);

        let handle = std::thread::Builder::new()
            .name("hive-png-encoder".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let res = encode_and_write_png(job);
                    in_flight_w.fetch_sub(1, Ordering::AcqRel);
                    match res {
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
                    }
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
            wake,
            capacity: cap,
            in_flight,
            frames_written,
            error,
        })
    }

    /// Returns true when the bounded queue is currently at capacity so callers can skip
    /// GPU readback instead of stalling the UI thread.
    pub fn is_full(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) >= self.capacity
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
    pub fn begin_finish(
        mut self,
        on_complete: Option<Box<dyn FnOnce() + Send>>,
    ) -> DrainingPngWorker {
        if let Some(cb) = on_complete {
            if let Ok(mut slot) = self.wake.lock() {
                *slot = Some(cb);
            }
        }
        // Dropping the sender signals the worker loop to exit once queued jobs finish.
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
    pub fn finish(self) -> PngWorkerSummary {
        self.begin_finish(None).wait()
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

    #[test]
    fn begin_finish_drains_asynchronously_and_signals_wakeup() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let tmp = tempfile::tempdir().expect("create temp dir");
        let dir = tmp.path().to_path_buf();
        let worker = PngEncodeWorker::spawn(PNG_WORKER_QUEUE_BOUND).expect("spawn worker");
        for i in 0..3u32 {
            let outcome = worker
                .try_enqueue(PngEncodeJob {
                    path: dir.join(format!("async_{i:05}.png")),
                    width: 4,
                    height: 4,
                    pixels: [80u8, 160, 240, 255].repeat(16),
                })
                .expect("enqueue");
            assert_eq!(outcome, EnqueueOutcome::Enqueued);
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

        let deadline = Instant::now() + Duration::from_secs(5);
        let summary = loop {
            if let Some(s) = draining.try_poll() {
                break s;
            }
            assert!(Instant::now() < deadline, "draining worker timed out");
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_eq!(summary.error, None);
        assert_eq!(summary.frames_written, 3);
        assert!(woke.load(Ordering::Acquire));
        for i in 0..3u32 {
            assert!(dir.join(format!("async_{i:05}.png")).exists());
        }
    }
}
