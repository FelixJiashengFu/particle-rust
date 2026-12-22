use super::{Event, Settings, Task};
#[cfg(test)]
mod tests;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

// Fixed code only. No path, option or other user input is interpolated into this program.
const CHECK: &str = r#"import sys, importlib, importlib.metadata as md, logging
logging.getLogger('pymbar').setLevel(logging.ERROR)
print(sys.executable, sys.version.split()[0])
failed = sys.version_info < (3, 12)
for package in ('particle-hive-tools','openmm','MDAnalysis','mdtraj','pymbar','numpy','scipy'):
    try:
        print(package, md.version(package))
        if package != 'particle-hive-tools':
            importlib.import_module(package)
    except Exception as error:
        failed = True
        print(package, str(error))
for module in ('umbrella_windows','umbrella_dimer','trajectory_distance','umbrella_reference','umbrella_benchmark','umbrella_study','landscape_cv','landscape_demo','landscape_frames','landscape_coverage'):
    try:
        importlib.import_module(module)
    except Exception as error:
        failed = True
        print(module, str(error))
sys.exit(1 if failed else 0)
"#;

pub(super) struct Job {
    pub rx: mpsc::Receiver<Result<Outcome>>,
    pub started: Instant,
    pub task: Task,
    cancel: Arc<AtomicBool>,
}

impl Job {
    pub fn start(
        ctx: &egui::Context,
        settings: Settings,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) -> Result<Self> {
        let (tx, rx) = mpsc::channel();
        let job = Job {
            rx,
            started: Instant::now(),
            task: settings.task,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let cancel = job.cancel.clone();
        let wake = ctx.clone();
        let request = Request {
            settings,
            input: input.map(Path::to_owned),
            profile: profile.map(Path::to_owned),
            grid,
        };
        std::thread::Builder::new()
            .name("umbrella-tools".into())
            .spawn(move || {
                let _ = tx.send(request.run(&cancel));
                wake.request_repaint();
            })?;
        Ok(job)
    }

    pub fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn stopping(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(super) struct Outcome {
    pub task: Task,
    pub event: Option<Event>,
    pub ok: bool,
    pub cancelled: bool,
    pub log: String,
    pub path: Option<PathBuf>,
    pub summary: Value,
}

struct Request {
    settings: Settings,
    input: Option<PathBuf>,
    profile: Option<PathBuf>,
    grid: (f64, f64, usize),
}

fn interpreter(text: &str) -> Result<Command> {
    // Do not canonicalize a virtual environment's python symlink to its base interpreter.
    let path = Path::new(text);
    ensure!(
        path.is_absolute() && path.is_file(),
        "Select an absolute Python interpreter path"
    );
    let filename = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let stem = if cfg!(windows) {
        filename.strip_suffix(".exe").unwrap_or_default()
    } else {
        &filename
    };
    ensure!(
        stem.strip_prefix("python")
            .is_some_and(|suffix| suffix.bytes().all(|x| x.is_ascii_digit() || x == b'.')),
        "Select python, python3 or python.exe from a trusted environment"
    );
    let mut cmd = Command::new(path);
    cmd.args(["-I", "-X", "utf8", "-u"]).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    Ok(cmd)
}

pub(super) fn source(path: &Path) -> Result<PathBuf> {
    ensure!(path.is_file(), "Missing input file {}", path.display());
    Ok(std::path::absolute(path)?)
}

fn sidecar(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".json");
    PathBuf::from(name)
}

fn scale(text: &str) -> Result<f64> {
    let value: f64 = text
        .trim()
        .parse()
        .context("Specify both unit conversions")?;
    ensure!(
        value.is_finite() && value > 0.0,
        "Scale factors must be positive and finite"
    );
    Ok(value)
}

impl Request {
    fn input(&self) -> Result<PathBuf> {
        source(self.input.as_deref().context("Load a window CSV first")?)
    }

    fn configure(&self, cmd: &mut Command, dir: &Path) -> Result<Option<PathBuf>> {
        let s = &self.settings;
        let task = s.task;
        let target = match task {
            Task::External | Task::Rotors | Task::SurfaceCheck | Task::Frames | Task::Coverage => {
                return s.surface.command(task, cmd, dir).map(Some);
            }
            Task::Check => {
                cmd.args(["-c", CHECK]);
                return Ok(None);
            }
            Task::Well | Task::Pair => {
                let pair = task == Task::Pair;
                let model = if pair { "dimer" } else { "openmm" };
                let cfg = &s.simulation[usize::from(pair)];
                cmd.args(["-m", "umbrella_windows", model])
                    .arg("--seed")
                    .arg(cfg.seed.to_string())
                    .arg("--samples")
                    .arg(cfg.samples.to_string())
                    .arg("--equil-steps")
                    .arg(cfg.equil.to_string())
                    .arg("--stride")
                    .arg(cfg.stride.to_string());
                if pair && cfg.half {
                    cmd.arg("--half-step");
                }
                dir.join("windows.csv")
            }
            Task::Plumed => {
                cmd.args(["-m", "umbrella_windows", "plumed"])
                    .arg(source(Path::new(&s.manifest))?);
                dir.join("windows.csv")
            }
            Task::Distance => {
                ensure!(s.ids[0] != s.ids[1], "Choose two distinct particle IDs");
                cmd.args(["-m", "trajectory_distance"])
                    .arg(source(Path::new(&s.trajectory))?)
                    .arg("--ids")
                    .args(s.ids.map(|id| id.to_string()))
                    .arg("--nm-per-unit")
                    .arg(scale(&s.nm)?.to_string())
                    .arg("--ps-per-unit")
                    .arg(scale(&s.ps)?.to_string())
                    .arg("--start-step")
                    .arg(s.start.to_string());
                if let Some(stop) = s.stop {
                    ensure!(stop >= s.start, "Stop step precedes start step");
                    cmd.arg("--stop-step").arg(stop.to_string());
                }
                dir.join("COLVAR")
            }
            Task::Mbar | Task::Thin => {
                self.configure_mbar(cmd, dir)?;
                dir.join("mbar.json")
            }
            Task::Benchmark => {
                let profile = source(self.profile.as_deref().context("Run native WHAM first")?)?;
                cmd.args(["-m", "umbrella_benchmark"])
                    .arg(profile)
                    .arg(source(&sidecar(&self.input()?))?)
                    .arg("--max-rmse")
                    .arg(s.analytic_rmse.to_string())
                    .arg("--max-barrier-error")
                    .arg(s.barrier.to_string());
                dir.join("benchmark.json")
            }
            Task::Study => {
                let path = dir.join("study");
                cmd.args(["-m", "umbrella_study", "--binary"])
                    .arg(std::env::current_exe()?)
                    .arg("--out")
                    .arg(&path);
                if s.reuse {
                    ensure!(
                        Path::new(&s.saved).is_dir(),
                        "Choose the folder containing saved windows"
                    );
                    cmd.arg("--saved").arg(std::path::absolute(&s.saved)?);
                }
                if let Some(case) = s.case {
                    cmd.arg("--case").arg(case);
                }
                return Ok(Some(path.join("study.json")));
            }
        };
        cmd.arg("--output").arg(&target);
        Ok(Some(target))
    }

    fn configure_mbar(&self, cmd: &mut Command, dir: &Path) -> Result<()> {
        let (lo, hi, bins) = self.grid;
        let s = &self.settings;
        cmd.args(["-m", "umbrella_reference"])
            .arg(self.input()?)
            .arg(format!("--min={lo}"))
            .arg(format!("--max={hi}"))
            .arg("--bins")
            .arg(bins.to_string());
        if s.task == Task::Thin {
            cmd.arg("--decorrelate").arg(dir.join("thinned.csv"));
        } else {
            let profile = self
                .profile
                .as_deref()
                .context("Run native WHAM with current settings first")?;
            cmd.arg("--native").arg(source(profile)?);
            if let Some(value) = s.rmse {
                cmd.arg("--max-rmse").arg(value.to_string());
            }
            if let Some(value) = s.tv {
                cmd.arg("--max-tv").arg(value.to_string());
            }
            if s.iid {
                cmd.arg("--assume-independent");
            }
        }
        Ok(())
    }

    fn run(self, cancel: &AtomicBool) -> Result<Outcome> {
        let task = self.settings.task;
        let mut cmd = interpreter(&self.settings.python)?;
        let mut builder = tempfile::Builder::new();
        builder.prefix("Particle-umbrella-");
        let temp = if task == Task::Check {
            builder.tempdir()?
        } else {
            let parent = Path::new(&self.settings.folder);
            ensure!(
                parent.is_absolute() && parent.is_dir(),
                "Select an existing output folder"
            );
            builder.tempdir_in(parent)?
        };
        let path = self.configure(&mut cmd, temp.path())?;
        let log = temp.path().join("run.log");
        let file = File::create_new(&log)?;
        cmd.current_dir(temp.path())
            .stdout(file.try_clone()?)
            .stderr(file);
        let mut child = cmd.spawn().context("Could not start Python")?;
        if task != Task::Check {
            let _ = temp.keep();
        }
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) if cancel.load(Ordering::Relaxed) => {
                    let _ = child.kill();
                    child.wait()?;
                    break None;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(80)),
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(error.into());
                }
            }
        };
        let mut file = File::open(&log)?;
        let offset = file.metadata()?.len().saturating_sub(8192);
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = Vec::new();
        file.take(8192).read_to_end(&mut bytes)?;
        let mut result = Outcome {
            task,
            log: String::from_utf8_lossy(&bytes).trim().to_owned(),
            path,
            event: None,
            summary: Value::Null,
            ok: status.is_some_and(|v| v.success()),
            cancelled: status.is_none(),
        };
        if let Some(status) = status {
            result.collect(status, self.profile.is_some())?;
        }
        Ok(result)
    }
}

impl Outcome {
    fn collect(&mut self, status: ExitStatus, has_profile: bool) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if !self.ok && (status.code() != Some(1) || !path.is_file()) {
            return Ok(());
        }
        let data = match self.task {
            Task::Well
            | Task::Pair
            | Task::Plumed
            | Task::Distance
            | Task::External
            | Task::Rotors => sidecar(path),
            _ => path.clone(),
        };
        let file =
            File::open(&data).with_context(|| format!("Missing result {}", data.display()))?;
        ensure!(
            file.metadata()?.len() <= 64 * 1024 * 1024,
            "Tool result exceeds 64 MiB"
        );
        let mut raw = Vec::new();
        file.take(64 * 1024 * 1024 + 1).read_to_end(&mut raw)?;
        self.summary = serde_json::from_slice(&raw)?;
        let report = &self.summary;
        self.event = match self.task {
            Task::External | Task::Rotors if self.ok => {
                ensure!(
                    report["schema"] == "particle-landscape-input/1",
                    "Unexpected 2D coordinate metadata"
                );
                Some(Event::Landscape(path.clone()))
            }
            Task::SurfaceCheck => {
                ensure!(
                    report["schema"] == "particle-landscape-benchmark/1",
                    "Unexpected 2D benchmark report"
                );
                Some(Event::SurfaceCheck(path.clone()))
            }
            Task::Coverage => {
                ensure!(
                    report["schema"] == "particle-landscape-coverage/1",
                    "Unexpected coverage report"
                );
                None
            }
            Task::Frames => {
                ensure!(
                    report["schema"] == "particle-landscape-frames/1",
                    "Unexpected representative report"
                );
                ensure!(
                    ["A.pdb", "B.pdb"]
                        .iter()
                        .all(|name| path.with_file_name(name).is_file()),
                    "Missing representative PDB"
                );
                None
            }
            Task::Well | Task::Pair | Task::Plumed if self.ok => Some(Event::Csv(path.clone())),
            Task::Thin if self.ok => Some(Event::Thinned(path.with_file_name("thinned.csv"))),
            Task::Mbar if has_profile && report["schema"] == "particle-umbrella-mbar/1" => {
                Some(Event::Mbar(path.clone()))
            }
            Task::Benchmark if report["schema"] == "particle-umbrella-benchmark/1" => {
                Some(Event::Benchmark(path.clone()))
            }
            Task::Study if report["schema"] != "particle-umbrella-study/1" => {
                bail!("Invalid study output")
            }
            _ => None,
        };
        Ok(())
    }
}
