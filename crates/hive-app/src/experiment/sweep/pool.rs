//! Runs the jobs of a sweep side by side and keeps a failure to the run that caused it.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

use super::run::execute_sweep_job;
use super::*;

/// Number of runs at a time if the user does not say.
pub(super) fn default_workers(backend: BackendChoice) -> usize {
    match backend {
        BackendChoice::Cpu => std::thread::available_parallelism().map_or(1, usize::from),
        BackendChoice::Gpu => 1,
    }
}

/// Outcome of a run, with the GPU that computed it.
pub(super) type Outcome = Result<Option<String>>;

/// Executes `jobs` and passes the outcome of each to `finished`, from any thread. An error of
/// `finished` stops the sweep, an error of a run does not.
pub(super) fn run_jobs(
    ctx: &SweepExecContext<'_>,
    jobs: &[SweepJob],
    workers: usize,
    max_particles: usize,
    finished: impl Fn(&SweepJob, Outcome) -> Result<()> + Sync,
) -> Result<()> {
    match ctx.backend {
        BackendChoice::Cpu => run_on_cpu(ctx, jobs, workers, finished),
        BackendChoice::Gpu => run_on_gpu(ctx, jobs, max_particles, finished),
    }
}

fn run_on_cpu(
    ctx: &SweepExecContext<'_>,
    jobs: &[SweepJob],
    workers: usize,
    finished: impl Fn(&SweepJob, Outcome) -> Result<()> + Sync,
) -> Result<()> {
    let workers = workers.min(jobs.len());
    if workers == 0 {
        return Ok(());
    }
    // Every worker has threads of its own. In a shared pool, a run that waits for its threads
    // would start another run in the meantime. The results do not depend on the threads.
    let threads = (default_workers(BackendChoice::Cpu) / workers).max(1);
    let pools = (0..workers)
        .map(|_| rayon::ThreadPoolBuilder::new().num_threads(threads).build())
        .collect::<Result<Vec<_>, _>>()?;
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let fatal = Mutex::new(None);
    std::thread::scope(|scope| {
        for pool in &pools {
            scope.spawn(|| {
                while !stopped.load(Ordering::Relaxed) {
                    let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let outcome = isolated(|| pool.install(|| execute_sweep_job(ctx, job, None)));
                    if let Err(err) = finished(job, outcome.map(|()| None)) {
                        stopped.store(true, Ordering::Relaxed);
                        fatal
                            .lock()
                            .expect("no panic while locked")
                            .get_or_insert(err);
                    }
                }
            });
        }
    });
    let fatal = fatal.into_inner().expect("no panic while locked");
    fatal.map_or(Ok(()), Err)
}

fn run_on_gpu(
    ctx: &SweepExecContext<'_>,
    jobs: &[SweepJob],
    max_particles: usize,
    finished: impl Fn(&SweepJob, Outcome) -> Result<()>,
) -> Result<()> {
    let mut engine: Option<GpuSimulation> = None;
    for job in jobs {
        let gpu = match &mut engine {
            Some(gpu) => gpu,
            none => {
                let gpu = GpuSimulation::new_headless_with_capacity(
                    ctx.base_cfg,
                    job.seed,
                    max_particles,
                )?;
                println!("Using GPU adapter: {}", gpu.adapter_name());
                none.insert(gpu)
            }
        };
        let adapter = gpu_label(gpu);
        let outcome = isolated(|| execute_sweep_job(ctx, job, Some(gpu)));
        if outcome.is_err() {
            // The device may be lost.
            engine = None;
        }
        finished(job, outcome.map(|()| Some(adapter)))?;
    }
    Ok(())
}

/// Name of the GPU with its graphics interface.
fn gpu_label(gpu: &GpuSimulation) -> String {
    let info = gpu.adapter_info();
    let name = info.name.chars().filter(|c| !c.is_control());
    format!("{} ({})", String::from_iter(name.take(60)), info.backend)
}

/// Turns a panic into an error.
fn isolated(run: impl FnOnce() -> Result<()>) -> Result<()> {
    catch_unwind(AssertUnwindSafe(run)).unwrap_or_else(|payload| {
        let text = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or("unknown reason");
        bail!("the run crashed: {text}")
    })
}

/// Tells on stderr how far a longer sweep has got.
pub(super) struct Progress {
    total: usize,
    done: usize,
    started: Instant,
    last_line: Instant,
}

impl Progress {
    pub(super) fn new(total: usize) -> Self {
        let now = Instant::now();
        Self {
            total,
            done: 0,
            started: now,
            last_line: now,
        }
    }

    pub(super) fn advance(&mut self) {
        self.done += 1;
        if self.last_line.elapsed() < Duration::from_secs(5) || self.done == self.total {
            return;
        }
        self.last_line = Instant::now();
        let left = self.started.elapsed().as_secs_f64() * (self.total - self.done) as f64
            / self.done as f64;
        eprintln!(
            "{} of {} runs finished, about {} left",
            self.done,
            self.total,
            format_duration(left)
        );
    }
}

fn format_duration(seconds: f64) -> String {
    match seconds {
        s if s < 90.0 => format!("{s:.0} s"),
        s if s < 5400.0 => format!("{:.0} min", s / 60.0),
        s => format!("{:.1} h", s / 3600.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_becomes_an_error_with_its_message() {
        let err = isolated(|| panic!("cell {} is empty", 7)).unwrap_err();
        assert_eq!(err.to_string(), "the run crashed: cell 7 is empty");
        assert!(isolated(|| Ok(())).is_ok());
    }

    #[test]
    fn durations_are_short_to_read() {
        assert_eq!(format_duration(12.4), "12 s");
        assert_eq!(format_duration(600.0), "10 min");
        assert_eq!(format_duration(9000.0), "2.5 h");
    }
}
