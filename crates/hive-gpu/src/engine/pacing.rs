//! Limits how much work waits on the GPU and how long one command buffer runs.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::compute::BATCH_UNIFORM_SLOTS;
use crate::readback::poll_device;

/// One batch runs while the next one waits, so the GPU does not idle between them.
const MAX_QUEUED: usize = 2;
/// Displays share the GPU, and Windows resets it when a command buffer runs for two seconds.
const TARGET: Duration = Duration::from_millis(100);
const MAX_STEPS: u32 = BATCH_UNIFORM_SLOTS as u32;
/// A short batch says little about a long one, so the length grows gradually.
const MAX_GROWTH: u32 = 4;

struct QueuedBatch {
    steps: u32,
    submission: wgpu::SubmissionIndex,
    submitted: Instant,
    /// Set by whichever wait first sees the batch finished.
    finished: Arc<OnceLock<Instant>>,
}

/// Chooses the length of step batches from the time that the GPU took for earlier ones.
/// The trajectory does not depend on it.
pub(super) struct BatchPacer {
    steps: u32,
    queued: VecDeque<QueuedBatch>,
    last_finished: Option<Instant>,
}

impl BatchPacer {
    pub(super) fn new() -> Self {
        Self {
            steps: 1,
            queued: VecDeque::with_capacity(MAX_QUEUED),
            last_finished: None,
        }
    }

    /// Starts again from one step, for a system whose cost per step is not known yet. Batches of
    /// the old system may still wait in the queue; without steps they keep the length at one.
    pub(super) fn restart(&mut self) {
        self.steps = 1;
        for batch in &mut self.queued {
            batch.steps = 0;
        }
    }

    /// Longest batch to submit next.
    pub(super) fn steps(&self) -> u32 {
        self.steps
    }

    /// Waits until another batch may be queued.
    pub(super) fn make_room(&mut self, device: &wgpu::Device) -> anyhow::Result<()> {
        while self.queued.len() >= MAX_QUEUED {
            let Some(batch) = self.queued.pop_front() else {
                break;
            };
            poll_device(
                device,
                wgpu::PollType::Wait {
                    submission_index: Some(batch.submission),
                    timeout: None,
                },
            )?;
            let finished = batch.finished.get().copied().unwrap_or_else(Instant::now);
            // One wait can see both batches end, and does not tell when the first one did. The
            // GPU ran them without a pause, so they count as one.
            if let Some(next) = self.queued.front_mut() {
                if next.finished.get().is_some() && next.submitted < finished {
                    next.steps += batch.steps;
                    next.submitted = batch.submitted;
                    continue;
                }
            }
            // The batch started when it was submitted or when the one before it was done.
            let started = self
                .last_finished
                .map_or(batch.submitted, |previous| previous.max(batch.submitted));
            self.last_finished = Some(finished);
            self.steps = next_steps(
                self.steps,
                batch.steps,
                finished.saturating_duration_since(started),
            );
        }
        Ok(())
    }

    pub(super) fn submitted(
        &mut self,
        queue: &wgpu::Queue,
        submission: wgpu::SubmissionIndex,
        steps: u32,
    ) {
        let finished = Arc::new(OnceLock::new());
        let seen = Arc::clone(&finished);
        queue.on_submitted_work_done(move || {
            let _ = seen.set(Instant::now());
        });
        self.queued.push_back(QueuedBatch {
            steps,
            submission,
            submitted: Instant::now(),
            finished,
        });
    }
}

/// Length of the next batch, given that `measured` steps took `took` and the limit was `current`.
fn next_steps(current: u32, measured: u32, took: Duration) -> u32 {
    let fitting = f64::from(measured) * TARGET.as_secs_f64() / took.as_secs_f64().max(1e-9);
    let longest = current.max(measured.saturating_mul(MAX_GROWTH));
    (fitting as u32).clamp(1, longest.min(MAX_STEPS))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Batch lengths of a system that needs `step` for each step.
    fn lengths(step: Duration, batches: usize) -> Vec<u32> {
        let mut current = 1;
        (0..batches)
            .map(|_| {
                current = next_steps(current, current, step * current);
                current
            })
            .collect()
    }

    #[test]
    fn batches_grow_to_the_slot_count_for_a_small_system() {
        assert_eq!(lengths(Duration::from_micros(300), 4), [4, 16, 64, 64]);
    }

    #[test]
    fn batches_of_a_large_system_stay_near_the_target_time() {
        // A million particles on an M2 need about 95 ms per step.
        assert_eq!(lengths(Duration::from_millis(95), 3), [1, 1, 1]);
        assert_eq!(lengths(Duration::from_millis(8), 4), [4, 12, 12, 12]);
        // Slower than the target: still one step at a time.
        assert_eq!(lengths(Duration::from_secs(3), 2), [1, 1]);
    }

    #[test]
    fn a_sudden_slowdown_shortens_the_next_batch_at_once() {
        assert_eq!(next_steps(64, 64, Duration::from_secs(4)), 1);
        assert_eq!(next_steps(64, 64, Duration::from_millis(400)), 16);
    }

    #[test]
    fn short_batches_between_samples_do_not_reduce_an_established_length() {
        assert_eq!(next_steps(64, 5, Duration::from_millis(2)), 64);
        assert_eq!(next_steps(1, 5, Duration::from_millis(2)), 20);
    }

    #[test]
    fn batches_of_the_previous_system_say_nothing_about_a_new_one() {
        let cfg = hive_core::parse_yaml_config(
            "simulation: { count: 64, size: { width: 20, height: 20 } }
particles: { A: { mass: 1.0, distribution: 1.0 } }",
        )
        .expect("yaml");
        let Ok(mut sim) = crate::GpuSimulation::new_headless(&cfg, 1) else {
            eprintln!("Skipping batch length GPU test: no wgpu adapter available");
            return;
        };
        sim.step(300);
        sim.reload_config(&cfg, 2).expect("reload");
        sim.step(2);
        let newest = sim.pacer.queued.back().expect("a batch");
        assert_eq!(newest.steps, 1);
    }

    /// After a readback both queued batches turn out to be done at the same moment.
    #[test]
    fn batches_seen_to_end_together_are_measured_together() {
        let Ok(sim) = crate::GpuSimulation::new_headless(&Default::default(), 1) else {
            eprintln!("Skipping batch length GPU test: no wgpu adapter available");
            return;
        };
        let start = Instant::now();
        let after = |ms| start + Duration::from_millis(ms);
        // Two steps of 90 ms each, which the program noticed after 180 ms.
        let queued = [0, 1].map(|submitted| QueuedBatch {
            steps: 1,
            submission: sim.queue.submit(None),
            submitted: after(submitted),
            finished: Arc::new(OnceLock::from(after(180 + submitted))),
        });
        let mut pacer = BatchPacer::new();
        pacer.queued.extend(queued);
        for _ in 0..2 {
            pacer.make_room(&sim.device).expect("room");
            pacer.submitted(&sim.queue, sim.queue.submit(None), 1);
        }
        assert_eq!(pacer.steps(), 1);
    }
}
