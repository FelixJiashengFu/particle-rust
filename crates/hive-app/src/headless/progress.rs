//! Progress of a `run` on the error stream.

use std::time::{Duration, Instant};

/// Shorter runs print no progress at all.
const SHORTEST: Duration = Duration::from_secs(5);
/// Longest silence, however long the run already takes.
const LONGEST: Duration = Duration::from_secs(60);

/// Reports how far a run is. The reports become rarer with time, so that log files stay short.
pub(super) struct Progress {
    steps: u64,
    /// Where this process started, which is not the beginning for a resumed run.
    first_step: u64,
    started: Instant,
    /// Time of the last report since `started`.
    last: Duration,
}

impl Progress {
    pub(super) fn new(steps: u64, first_step: u64) -> Self {
        Self {
            steps,
            first_step,
            started: Instant::now(),
            last: Duration::ZERO,
        }
    }

    /// Prints a line if one is due.
    pub(super) fn report(&mut self, done: u64) {
        let elapsed = self.started.elapsed();
        if done < self.steps && elapsed >= self.last + interval(elapsed) {
            self.last = elapsed;
            eprintln!("{}", self.line(done, elapsed));
        }
    }

    fn line(&self, done: u64, elapsed: Duration) -> String {
        let percent = 100.0 * done as f64 / self.steps.max(1) as f64;
        let here = done.saturating_sub(self.first_step).max(1) as f64;
        let left = elapsed.as_secs_f64() * (self.steps - done) as f64 / here;
        format!(
            "Step {done} of {} ({percent:.1} %), about {} left",
            self.steps,
            duration(left)
        )
    }
}

fn interval(elapsed: Duration) -> Duration {
    (elapsed / 20).clamp(SHORTEST, LONGEST)
}

/// Two units are precise enough for an estimate.
fn duration(seconds: f64) -> String {
    let seconds = seconds.ceil() as u64;
    let (minutes, hours, days) = (seconds / 60, seconds / 3600, seconds / 86_400);
    if days > 0 {
        format!("{days} d {} h", hours % 24)
    } else if hours > 0 {
        format!("{hours} h {} min", minutes % 60)
    } else if minutes > 0 {
        format!("{minutes} min {} s", seconds % 60)
    } else {
        format!("{seconds} s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_estimate_counts_only_the_steps_of_this_process() {
        let fresh = Progress::new(1000, 0);
        let after = Duration::from_secs(10);
        assert_eq!(
            fresh.line(250, after),
            "Step 250 of 1000 (25.0 %), about 30 s left"
        );
        // 50 steps in 10 seconds, 250 to go.
        let resumed = Progress::new(1000, 700);
        assert_eq!(
            resumed.line(750, after),
            "Step 750 of 1000 (75.0 %), about 50 s left"
        );
    }

    #[test]
    fn short_runs_are_silent_and_long_runs_report_less_often() {
        let every = |seconds| interval(Duration::from_secs(seconds)).as_secs();
        assert_eq!([0, 60, 200, 1200, 100_000].map(every), [5, 5, 10, 60, 60]);
        assert_eq!(duration(0.2), "1 s");
        assert_eq!(duration(61.0), "1 min 1 s");
        assert_eq!(duration(7260.0), "2 h 1 min");
        assert_eq!(duration(100_000.0), "1 d 3 h");
    }
}
