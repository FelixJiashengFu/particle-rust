//! Checkpoints of a `run`. A run that was killed continues from the last one, and its results are
//! those of a run that was never interrupted.
//!
//! The file starts with one line of text that has the format version and the SHA-256 of the binary
//! content after it. A new file replaces the old one only when it is complete on the disk, and the
//! one before it is kept as `<name>.previous`.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::{MsdTracker, OrderCutoffCache, ThermoHistory};
use hive_core::EngineState;

use super::backend::SimBackend;
use super::driver::RunRecord;
use super::outputs::has_content;
use crate::cli::RestartArgs;
use crate::study_bundle::sha256_hex;

mod codec;
mod identity;

use codec::{put_all, Raw};
pub(super) use identity::{RunIdentity, Sampling};

const MAGIC: &str = "particle-dance-checkpoint";
const FORMAT: &str = "1";
/// Time between two checkpoints unless `--checkpoint-every` gives a number of steps.
const DEFAULT_INTERVAL: Duration = Duration::from_secs(300);
/// Part of the trajectory that is compared before a checkpoint is continued.
const TAIL_BYTES: u64 = 64 * 1024;

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = OsString::from(path);
    name.push(suffix);
    name.into()
}

fn previous_file(path: &Path) -> PathBuf {
    with_suffix(path, ".previous")
}

/// Whether an earlier run left a checkpoint at `path`.
pub(super) fn exists(path: &Path) -> bool {
    path.exists() || previous_file(path).exists()
}

/// Keeps a second process from working on the same run, which would mix the frames of both. The
/// system gives up the lock when the process ends in any way.
pub(super) struct RunLock {
    path: PathBuf,
    _file: File,
}

impl RunLock {
    pub(super) fn acquire(checkpoint: &Path) -> Result<Self> {
        let path = with_suffix(checkpoint, ".lock");
        // Windows can only lock a file that is open for writing, and not just for appending.
        let mut options = OpenOptions::new();
        let file = options.write(true).create(true).truncate(false).open(&path);
        let file = file.with_context(|| format!("cannot write {}", path.display()))?;
        // Some network drives cannot lock files. This must not stop the only process there.
        ensure!(
            !matches!(file.try_lock(), Err(TryLockError::WouldBlock)),
            "another process is still working on the run of {}. If none is, delete {}.",
            checkpoint.display(),
            path.display()
        );
        Ok(Self { path, _file: file })
    }
}

impl Drop for RunLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Length of the trajectory at a checkpoint, with a hash that tells another file apart.
struct TrajectoryMark {
    bytes: u64,
    tail_sha256: String,
}

impl TrajectoryMark {
    fn empty() -> Self {
        Self {
            bytes: 0,
            tail_sha256: sha256_hex(&[]),
        }
    }

    fn at(path: &Path, bytes: u64) -> Result<Self> {
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(bytes.saturating_sub(TAIL_BYTES)))?;
        let mut tail = Vec::new();
        file.take(bytes.min(TAIL_BYTES)).read_to_end(&mut tail)?;
        Ok(Self {
            bytes,
            tail_sha256: sha256_hex(&tail),
        })
    }

    /// Marks the present end, after everything up to there has reached the disk.
    fn end_of(path: &Path) -> Result<Self> {
        let file = OpenOptions::new().append(true).open(path)?;
        sync(&file)?;
        Self::at(path, file.metadata()?.len())
    }

    /// Cuts off the frames that were written after the checkpoint.
    fn rewind(&self, path: &Path) -> Result<()> {
        if self.bytes == 0 && !path.exists() {
            return Ok(());
        }
        let length = fs::metadata(path)?.len();
        ensure!(
            length >= self.bytes,
            "it has {length} bytes and had {} at the checkpoint",
            self.bytes
        );
        ensure!(
            Self::at(path, self.bytes)?.tail_sha256 == self.tail_sha256,
            "its content is not that of the interrupted run"
        );
        OpenOptions::new()
            .write(true)
            .open(path)?
            .set_len(self.bytes)?;
        Ok(())
    }
}

/// What a checkpoint says about its run.
struct Head {
    identity: String,
    hardware: String,
    planned_steps: u64,
    run_step: u64,
    /// `--out-xyz` as it was given.
    out_xyz: Option<String>,
    /// Its end, if it receives frames during the run.
    trajectory: Option<TrajectoryMark>,
}

impl Head {
    /// Refuses a file full of frames that may come from another run. A trajectory that had frames
    /// at the checkpoint is recognized by them, everything else only by its name.
    fn ensure_own_frames(&self, out_xyz: Option<&Path>) -> Result<()> {
        let Some(path) = out_xyz.filter(|path| has_content(path)) else {
            return Ok(());
        };
        let name = path.to_string_lossy();
        let recognizable = self.trajectory.as_ref().is_some_and(|mark| mark.bytes > 0);
        ensure!(
            recognizable || self.out_xyz.as_deref() == Some(&*name),
            "{name} already holds frames, but the interrupted run wrote {}. Repeat its --out-xyz, or choose a new name.",
            self.out_xyz.as_deref().unwrap_or("no trajectory")
        );
        Ok(())
    }
}

/// Where a run was interrupted, and what it had collected by then.
pub(super) struct Checkpoint {
    head: Head,
    record: RunRecord,
    engine: EngineState,
}

/// Everything after the line of text at the top of the file.
fn encode(head: &Head, record: &RunRecord, engine: &EngineState) -> Vec<u8> {
    let mut out = Vec::new();
    head.put(&mut out);
    put_record(record, &mut out);
    engine.append_to(&mut out);
    out
}

fn first_line(content: &[u8]) -> String {
    format!("{MAGIC} {FORMAT} {}\n", sha256_hex(content))
}

impl Checkpoint {
    /// Steps since the start of the run. The engine counts on from the frame it started from.
    pub(super) fn run_step(&self) -> u64 {
        self.head.run_step
    }

    pub(super) fn planned_steps(&self) -> u64 {
        self.head.planned_steps
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let end = bytes.iter().take(256).position(|&byte| byte == b'\n');
        let (line, mut content) = bytes.split_at(end.map_or(0, |end| end + 1));
        let line = std::str::from_utf8(line).unwrap_or_default();
        let mut words = line.split_whitespace();
        ensure!(words.next() == Some(MAGIC), "it is not a checkpoint");
        let format = words.next().unwrap_or_default();
        ensure!(
            format == FORMAT,
            "it has checkpoint format {format}, and this version reads format {FORMAT}"
        );
        ensure!(
            line == first_line(content),
            "it is damaged or incomplete, because its SHA-256 is wrong"
        );
        let input = &mut content;
        Ok(Self {
            head: Raw::get(input)?,
            record: get_record(input)?,
            engine: EngineState::from_bytes(input)?,
        })
    }

    fn read(path: &Path) -> Result<Self> {
        fs::read(path)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| Self::from_bytes(&bytes))
            .with_context(|| format!("cannot use the checkpoint {}", path.display()))
    }

    /// Puts engine and trajectory back to this checkpoint and returns what was collected by then.
    pub(super) fn restore(
        self,
        sim: &mut SimBackend<'_>,
        trajectory: Option<&Path>,
    ) -> Result<(u64, RunRecord)> {
        let hardware = sim.hardware();
        if hardware != self.head.hardware {
            eprintln!(
                "Warning: the run was started on `{}` and continues on `{hardware}`. Rounding can differ between them, so the rest of the run is equivalent but not bit for bit the same.",
                self.head.hardware
            );
        }
        sim.restore_engine_state(&self.engine)?;
        if let (Some(mark), Some(path)) = (&self.head.trajectory, trajectory) {
            mark.rewind(path)
                .with_context(|| format!("cannot continue the trajectory {}", path.display()))?;
        }
        Ok((self.head.run_step, self.record))
    }
}

fn put_record(record: &RunRecord, out: &mut Vec<u8>) {
    let RunRecord {
        history,
        msd,
        order_history,
        order_cache,
        last_xyz_step,
        wall_secs,
    } = record;
    put_all(history.points(), out);
    put_all(history.health().frames(), out);
    msd.origin().put(out);
    put_all(msd.history(), out);
    order_history.put(out);
    order_cache.state().put(out);
    last_xyz_step.put(out);
    wall_secs.put(out);
}

fn get_record(input: &mut &[u8]) -> Result<RunRecord> {
    let mut history = ThermoHistory::new(usize::MAX);
    for point in Vec::get(input)? {
        history.push(point);
    }
    history.restore_health(Vec::get(input)?);
    Ok(RunRecord {
        history,
        msd: MsdTracker::restored(Raw::get(input)?, Raw::get(input)?, usize::MAX),
        order_history: Raw::get(input)?,
        order_cache: OrderCutoffCache::restored(Raw::get(input)?),
        last_xyz_step: Raw::get(input)?,
        wall_secs: Raw::get(input)?,
    })
}

/// Reads the checkpoint at `path`, or the one before it if that file is damaged or missing.
/// Returns it with its file.
fn load(path: &Path) -> Result<(Checkpoint, PathBuf)> {
    let problem = match Checkpoint::read(path) {
        Ok(checkpoint) => return Ok((checkpoint, path.to_path_buf())),
        Err(problem) => problem,
    };
    let previous = previous_file(path);
    let Ok(checkpoint) = Checkpoint::read(&previous) else {
        return Err(problem);
    };
    if path.exists() {
        eprintln!("Warning: {problem:#}. Continuing from the one before it.");
    }
    Ok((checkpoint, previous))
}

/// Writes the checkpoints of one run.
pub(super) struct Checkpointer {
    path: PathBuf,
    /// Steps between two checkpoints, or a fixed time if not given.
    pub every: Option<u64>,
    identity: String,
    planned_steps: u64,
    out_xyz: Option<PathBuf>,
    /// Whether `out_xyz` receives frames during the run.
    has_trajectory: bool,
    /// Step and time of the last one.
    last: Option<(u64, Instant)>,
}

impl Checkpointer {
    /// Prepares the checkpoints that `args` asks for, and reads the one to continue from.
    pub(super) fn open(
        args: &RestartArgs,
        identity: &RunIdentity<'_>,
        planned_steps: u64,
        out_xyz: Option<&Path>,
    ) -> Result<Option<(Self, Option<Checkpoint>)>> {
        let Some(path) = &args.checkpoint else {
            return Ok(None);
        };
        let mut checkpointer = Self {
            path: path.clone(),
            every: args.checkpoint_every,
            identity: identity.to_text()?,
            planned_steps,
            out_xyz: out_xyz.map(Path::to_path_buf),
            has_trajectory: identity.sampling.xyz_every.is_some(),
            last: None,
        };
        if !args.resume || !exists(path) {
            return Ok(Some((checkpointer, None)));
        }
        let (checkpoint, file) = load(path)?;
        identity::ensure_same_run(&checkpoint.head.identity, &checkpointer.identity)
            .with_context(|| format!("cannot continue {}", path.display()))?;
        checkpoint.head.ensure_own_frames(out_xyz)?;
        let run_step = checkpoint.run_step();
        if run_step > planned_steps {
            bail!(
                "cannot continue {}: it is at step {run_step}, beyond --steps {planned_steps}",
                path.display()
            );
        }
        if file != *path {
            // The next checkpoint would otherwise push the damaged file into the place of this one.
            fs::rename(&file, path)?;
        }
        checkpointer.last = Some((run_step, Instant::now()));
        Ok(Some((checkpointer, Some(checkpoint))))
    }

    /// The first checkpoint is due at once: from then on `--resume` recognizes the output files.
    /// The last one keeps the results if they cannot be exported.
    pub(super) fn is_due(&self, run_step: u64, finished: bool) -> bool {
        let Some((step, time)) = self.last else {
            return true;
        };
        step != run_step
            && (finished
                || self.every.map_or_else(
                    || time.elapsed() >= DEFAULT_INTERVAL,
                    |every| run_step.is_multiple_of(every),
                ))
    }

    /// Saves the run before it samples `run_step`. A failure is an error only at the first time.
    /// Later on the run is worth more than one checkpoint, and the ones before stay intact.
    pub(super) fn save(
        &mut self,
        sim: &SimBackend<'_>,
        run_step: u64,
        record: &RunRecord,
    ) -> Result<()> {
        let written = self.write(sim, run_step, record).with_context(|| {
            format!(
                "cannot write the checkpoint {} at step {run_step}",
                self.path.display()
            )
        });
        match written {
            Err(err) if self.last.is_some() => eprintln!("Warning: {err:#}"),
            written => written?,
        }
        self.last = Some((run_step, Instant::now()));
        Ok(())
    }

    fn write(&self, sim: &SimBackend<'_>, run_step: u64, record: &RunRecord) -> Result<()> {
        let trajectory = match self.out_xyz.as_ref().filter(|_| self.has_trajectory) {
            Some(path) if record.last_xyz_step.is_some() => Some(TrajectoryMark::end_of(path)?),
            Some(_) => Some(TrajectoryMark::empty()),
            None => None,
        };
        let head = Head {
            identity: self.identity.clone(),
            hardware: sim.hardware(),
            planned_steps: self.planned_steps,
            run_step,
            out_xyz: (self.out_xyz.as_ref()).map(|path| path.to_string_lossy().into_owned()),
            trajectory,
        };
        let content = encode(&head, record, &sim.engine_state()?);
        let new = with_suffix(&self.path, ".new");
        self.replace(&new, &content).inspect_err(|_| {
            // On a full disk, the results need the space of an unfinished file.
            let _ = fs::remove_file(&new);
        })?;
        Ok(())
    }

    /// Puts `content` in the place of the last checkpoint, by way of the file `new`.
    fn replace(&self, new: &Path, content: &[u8]) -> io::Result<()> {
        let mut file = File::create(new)?;
        file.write_all(first_line(content).as_bytes())?;
        file.write_all(content)?;
        sync(&file)?;
        drop(file);
        let previous = previous_file(&self.path);
        if self.last.is_none() {
            // Whatever is there comes from an earlier run that `--overwrite` replaces.
            if previous.exists() {
                fs::remove_file(previous)?;
            }
        } else if self.path.exists() {
            fs::rename(&self.path, previous)?;
        }
        fs::rename(new, &self.path)?;
        if cfg!(unix) {
            // Makes the renaming itself durable.
            let parent = self.path.parent().filter(|dir| !dir.as_os_str().is_empty());
            sync(&File::open(parent.unwrap_or(Path::new(".")))?)?;
        }
        Ok(())
    }
}

/// Waits until `file` is on the disk. Some network drives have no such operation.
fn sync(file: &File) -> io::Result<()> {
    match file.sync_all() {
        Err(err) if matches!(err.kind(), ErrorKind::Unsupported | ErrorKind::InvalidInput) => {
            Ok(())
        }
        result => result,
    }
}

#[cfg(test)]
mod tests;
