use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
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

/// Bounded background worker that encodes RGBA8 buffers to PNG and writes them to disk
/// off the Studio UI thread.
pub struct PngEncodeWorker {
    tx: Option<SyncSender<PngEncodeJob>>,
    handle: Option<JoinHandle<()>>,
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
        let in_flight = Arc::new(AtomicUsize::new(0));
        let frames_written = Arc::new(AtomicU32::new(0));
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let in_flight_w = Arc::clone(&in_flight);
        let written_w = Arc::clone(&frames_written);
        let error_w = Arc::clone(&error);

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
            })
            .context("Failed to spawn background PNG encoder thread")?;

        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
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

    /// Closes the queue and waits for all pending PNG writes to complete cleanly.
    pub fn finish(mut self) -> PngWorkerSummary {
        self.drain_inner();
        PngWorkerSummary {
            frames_written: self.frames_written.load(Ordering::Acquire),
            error: self.take_error(),
        }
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

fn encode_and_write_png(job: PngEncodeJob) -> Result<()> {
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
}
