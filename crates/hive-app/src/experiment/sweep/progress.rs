//! The working directory of a sweep: finished runs and a journal that vouches for them.
//!
//! A run counts as finished when its line is in the journal and its files still have the recorded
//! checksums. A process that dies loses only the runs it was working on.

use serde::{Deserialize, Serialize};

use super::plan::SweepPlan;
use super::*;
use crate::process_lock::ProcessLock;
use crate::study_bundle::is_macos_extra;

pub(crate) const JOURNAL_FILENAME: &str = "sweep_runs.jsonl";
pub(super) const CONFIG_FILENAME: &str = "config.yml";

/// One line of the journal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct RunRecord {
    pub(super) condition_index: usize,
    pub(super) params: BTreeMap<String, f32>,
    pub(super) seed: u64,
    /// Files of the run with their SHA-256 digests.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(super) files: BTreeMap<String, String>,
    /// The GPU that computed the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) gpu: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) error: Option<String>,
}

impl RunRecord {
    fn is_intact(&self, dir: &Path) -> bool {
        !self.files.is_empty()
            && self.files.iter().all(|(name, digest)| {
                self.owns(name) && sha256_file(&dir.join(name)).is_ok_and(|found| found == *digest)
            })
    }

    /// Whether `name` is a file of this run, in the study directory or in the run's own directory.
    fn owns(&self, name: &str) -> bool {
        let plain = |part: &str| {
            part.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        };
        name.strip_prefix(&run_stem(self.condition_index, self.seed))
            .is_some_and(|rest| match rest.split_once('/') {
                Some(("", file)) => plain(file) && !file.is_empty() && !file.starts_with('.'),
                Some(_) => false,
                None => plain(rest) && rest.starts_with(['.', '_']),
            })
    }
}

/// Common beginning of the names of all files of a run.
pub(super) fn run_stem(condition_index: usize, seed: u64) -> String {
    format!("run_c{condition_index:03}_s{seed}")
}

/// Identifies a run across sweeps that number their conditions differently.
type RunKey = (Vec<(String, u32)>, u64);

fn run_key(params: &BTreeMap<String, f32>, seed: u64) -> RunKey {
    let bits = params
        .iter()
        .map(|(path, value)| (path.clone(), value.to_bits()));
    (bits.collect(), seed)
}

/// Lines that a dying process left incomplete are skipped, because their runs are unfinished. Such
/// a line can end within a character.
fn read_journal(dir: &Path) -> Result<Vec<RunRecord>> {
    let path = dir.join(JOURNAL_FILENAME);
    match fs::read(&path) {
        Ok(bytes) => Ok(bytes
            .split(|&byte| byte == b'\n')
            .filter_map(|line| serde_json::from_slice(line).ok())
            .collect()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(err) => Err(err).with_context(|| format!("failed to read {}", path.display())),
    }
}

/// A file that takes its name when it is complete. It is as readable as any other new file.
pub(super) fn new_file_in(dir: &Path) -> Result<tempfile::NamedTempFile> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::Permissions::from_mode(0o666);
        tempfile::Builder::new()
            .permissions(mode)
            .tempfile_in(dir)?
    };
    #[cfg(not(unix))]
    let file = tempfile::NamedTempFile::new_in(dir)?;
    Ok(file)
}

/// Those files in `names` that no longer are what the journal of `dir` vouches for.
pub(crate) fn changed_files(dir: &Path, names: &[String]) -> Result<Vec<String>> {
    let records = read_journal(dir)?;
    let digests: BTreeMap<&String, &String> = records.iter().flat_map(|run| &run.files).collect();
    let changed = names.par_iter().filter_map(|name| {
        let digest = digests.get(name)?;
        match sha256_file(&dir.join(name)) {
            Ok(found) => (found != **digest).then(|| Ok(name.clone())),
            Err(err) => Some(Err(err)),
        }
    });
    changed.collect()
}

/// Writes the journal of `dir` into `stage` with new checksums for the summaries in `changed`,
/// which are in `stage` too. Returns whether there is a journal.
pub(crate) fn renew_journal(dir: &Path, stage: &Path, changed: &[String]) -> Result<bool> {
    let mut records = read_journal(dir)?;
    for name in changed {
        let owner = records.iter_mut().find_map(|run| run.files.get_mut(name));
        if let Some(digest) = owner {
            *digest = sha256_file(&stage.join(name))?;
        }
    }
    if !records.is_empty() {
        write_journal(
            BufWriter::new(File::create(stage.join(JOURNAL_FILENAME))?),
            &records,
        )?;
    }
    Ok(!records.is_empty())
}

fn write_journal<'a>(
    mut out: impl Write,
    records: impl IntoIterator<Item = &'a RunRecord>,
) -> Result<()> {
    for record in records {
        serde_json::to_writer(&mut out, record)?;
        writeln!(out)?;
    }
    Ok(out.flush()?)
}

/// Removes what `trajectory --sweep-dir` has added to the summary of a run. New runs do not have
/// it, and averages must cover all seeds.
fn remove_trajectory_analyses(summary: &Path) -> Result<bool> {
    let text = read_study_json_bounded_no_follow(summary, "run summary")?;
    let mut run: Value = serde_json::from_str(&text)
        .with_context(|| format!("invalid run summary `{}`", summary.display()))?;
    let analyses = run.as_object_mut().and_then(|run| run.remove("trajectory"));
    if let Some(provenance) = run.get_mut("provenance").and_then(Value::as_object_mut) {
        provenance.remove("trajectory_analyses");
    }
    if analyses.is_some() {
        write_finite_json_pretty(summary, &run)?;
    }
    Ok(analyses.is_some())
}

pub(super) struct Workspace {
    dir: PathBuf,
    journal: Option<File>,
    lock: ProcessLock,
    done: BTreeMap<(usize, u64), RunRecord>,
    failed: BTreeMap<(usize, u64), RunRecord>,
}

impl Workspace {
    /// Directory that collects the runs until the sweep is complete.
    pub(super) fn path_for(out_dir: &Path) -> PathBuf {
        let mut name = out_dir.file_name().unwrap_or_default().to_os_string();
        name.push(".partial");
        out_dir.with_file_name(name)
    }

    /// Creates the working directory, or continues in the one of an interrupted sweep.
    pub(super) fn open(
        out_dir: &Path,
        plan: &SweepPlan,
        conditions: &[Condition],
        config_yaml: &str,
        resume: bool,
    ) -> Result<Self> {
        let dir = Self::path_for(out_dir);
        ensure_parent_dir(&dir)?;
        let lock = ProcessLock::acquire(&dir)?;
        // The process that held the lock before may have published its study in the meantime.
        validate_output_dir(out_dir, true)?;
        let exists = dir.join(plan::PLAN_FILENAME).is_file();
        if exists && !resume {
            let finished = read_journal(&dir)?
                .iter()
                .filter(|r| r.error.is_none())
                .count();
            bail!(
                "`{}` holds an unfinished sweep with {finished} finished run(s). Add --resume to continue it, or delete that directory to start again.",
                dir.display()
            );
        }
        if !exists && !never_started(&dir) {
            validate_output_dir(&dir, true)?;
        }
        fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
        let mut records = Vec::new();
        if exists {
            let earlier = SweepPlan::read(&dir)?;
            plan.ensure_same_recipe(&earlier, &dir)?;
            ensure!(
                plan.axes == earlier.axes && plan.shard == earlier.shard,
                "`{}` was started with other parameter axes or another --shard. To reuse its runs in a new sweep, choose another --out-dir and add --reuse {}",
                dir.display(),
                dir.display()
            );
            if let Some(seed) = earlier.seeds.iter().find(|s| !plan.seeds.contains(s)) {
                bail!("the interrupted sweep includes seed {seed}. Seeds can be added when it continues, but not removed.");
            }
            records = read_journal(&dir)?;
        }
        // The recipe vouches for this text. A copy left by a dying process may be incomplete.
        fs::write(dir.join(CONFIG_FILENAME), config_yaml)?;
        plan.write(&dir)?;

        let mut done = BTreeMap::new();
        let mut failed = BTreeMap::new();
        let entered = records.iter().filter(|run| run.error.is_none()).count();
        let checked: Vec<_> = records
            .into_par_iter()
            .filter(|record| {
                let condition = conditions.get(record.condition_index);
                condition.is_some_and(|condition| condition.params == record.params)
                    && (record.error.is_some() || record.is_intact(&dir))
            })
            .collect();
        for record in checked {
            let key = (record.condition_index, record.seed);
            if record.error.is_some() {
                failed.insert(key, record);
            } else {
                failed.remove(&key);
                done.insert(key, record);
            }
        }
        if done.len() < entered {
            eprintln!(
                "Warning: files of {} finished run(s) are missing or changed. These runs are computed again.",
                entered - done.len()
            );
        }
        let mut workspace = Self {
            journal: None,
            dir,
            lock,
            done,
            failed,
        };
        workspace.remove_unfinished_files()?;
        workspace.rewrite_journal()?;
        Ok(workspace)
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(super) fn finished_runs(&self) -> usize {
        self.done.len()
    }

    pub(super) fn finished(&self, condition_index: usize, seed: u64) -> Option<&RunRecord> {
        self.done.get(&(condition_index, seed))
    }

    /// The GPUs that computed the finished runs.
    pub(super) fn gpus(&self) -> impl Iterator<Item = &str> {
        self.done.values().filter_map(|run| run.gpu.as_deref())
    }

    pub(super) fn failures(&self) -> impl Iterator<Item = &RunRecord> {
        self.failed.values()
    }

    /// Forgets the failures, so that these runs are tried again.
    pub(super) fn retry_failures(&mut self) {
        self.failed.clear();
    }

    pub(super) fn has_failed(&self, condition_index: usize, seed: u64) -> bool {
        self.failed.contains_key(&(condition_index, seed))
    }

    /// Enters a run into the journal. The files of a failed run are removed.
    pub(super) fn record(&mut self, record: RunRecord) -> Result<()> {
        let mut line = serde_json::to_string(&record)?;
        line.push('\n');
        self.journal
            .as_mut()
            .context("the journal is closed")?
            .write_all(line.as_bytes())
            .with_context(|| format!("failed to write {JOURNAL_FILENAME}"))?;
        let key = (record.condition_index, record.seed);
        if record.error.is_some() {
            self.remove_files_of(key.0, key.1)?;
            self.failed.insert(key, record);
        } else {
            self.failed.remove(&key);
            self.done.insert(key, record);
        }
        Ok(())
    }

    /// Copies the runs of another sweep that `wanted` asks for and that are still missing here.
    /// Returns how many there were.
    pub(super) fn adopt(
        &mut self,
        source: &Path,
        plan: &SweepPlan,
        wanted: &[SweepJob],
    ) -> Result<usize> {
        plan.ensure_same_recipe(&SweepPlan::read(source)?, source)?;
        let missing: BTreeMap<RunKey, &SweepJob> = wanted
            .iter()
            .filter(|job| self.finished(job.condition_index, job.seed).is_none())
            .map(|job| (run_key(&job.params, job.seed), job))
            .collect();
        let mut found = BTreeMap::new();
        for record in read_journal(source)? {
            let key = run_key(&record.params, record.seed);
            if record.error.is_none() && missing.contains_key(&key) {
                found.insert(key, record);
            }
        }
        let copies: Vec<RunRecord> = found
            .into_par_iter()
            .map(|(key, record)| self.copy_run(source, &record, missing[&key].condition_index))
            .collect::<Result<_>>()?;
        let before = self.done.len();
        for record in copies {
            self.record(record)?;
        }
        Ok(self.done.len() - before)
    }

    fn copy_run(
        &self,
        source: &Path,
        record: &RunRecord,
        condition_index: usize,
    ) -> Result<RunRecord> {
        let mut copy = RunRecord {
            condition_index,
            files: BTreeMap::new(),
            ..record.clone()
        };
        let old_stem = run_stem(record.condition_index, record.seed);
        let new_stem = run_stem(condition_index, record.seed);
        for (name, digest) in &record.files {
            let from = source.join(name);
            ensure!(
                record.owns(name),
                "unexpected file name `{name}` in {JOURNAL_FILENAME}"
            );
            let new_name = name.replacen(&old_stem, &new_stem, 1);
            let to = self.dir.join(&new_name);
            ensure_parent_dir(&to)?;
            // Write protection of the source stays behind, because the summary may be edited here.
            let copied = File::open(&from)
                .and_then(|mut input| std::io::copy(&mut input, &mut File::create(&to)?));
            copied.with_context(|| format!("failed to copy {}", from.display()))?;
            ensure!(
                sha256_file(&to)? == *digest,
                "`{}` was changed after its sweep, so its run cannot be reused",
                from.display()
            );
            copy.files.insert(new_name, digest.clone());
        }
        let summary = sweep_run_filename(condition_index, record.seed);
        let path = self.dir.join(&summary);
        if copy.files.contains_key(&summary) && remove_trajectory_analyses(&path)? {
            copy.files.insert(summary, sha256_file(&path)?);
        }
        Ok(copy)
    }

    /// Checksums of everything that a run has written.
    pub(super) fn describe_run(
        dir: &Path,
        job: &SweepJob,
        gpu: Option<String>,
    ) -> Result<RunRecord> {
        let stem = run_stem(job.condition_index, job.seed);
        let mut paths = Vec::new();
        for entry in job.files() {
            if entry.is_dir() {
                for child in fs::read_dir(entry)? {
                    let child = child?;
                    if !is_macos_extra(&child.file_name().to_string_lossy()) {
                        paths.push(child.path());
                    }
                }
            } else {
                paths.push(entry.to_path_buf());
            }
        }
        let mut files = BTreeMap::new();
        for path in paths {
            let name = path
                .strip_prefix(dir)
                .ok()
                .and_then(Path::to_str)
                .map(|name| name.replace('\\', "/"))
                .filter(|name| name.starts_with(&stem))
                .with_context(|| format!("unexpected output file {}", path.display()))?;
            files.insert(name, sha256_file(&path)?);
        }
        Ok(RunRecord {
            condition_index: job.condition_index,
            params: job.params.clone(),
            seed: job.seed,
            files,
            gpu,
            error: None,
        })
    }

    /// Puts the journal in order and gives away the directory. The lock has to be kept until the
    /// study is in its final place.
    pub(super) fn close(mut self) -> Result<(PathBuf, ProcessLock)> {
        self.rewrite_journal()?;
        let Self { dir, lock, .. } = self;
        Ok((dir, lock))
    }

    /// Writes one line per run in the order of the study.
    fn rewrite_journal(&mut self) -> Result<()> {
        let mut file = new_file_in(&self.dir)?;
        write_journal(&mut file, self.done.values().chain(self.failed.values()))?;
        let path = self.dir.join(JOURNAL_FILENAME);
        // Windows cannot replace an open file.
        self.journal = None;
        file.persist(&path)?;
        self.journal = Some(File::options().append(true).open(path)?);
        Ok(())
    }

    fn remove_files_of(&self, condition_index: usize, seed: u64) -> Result<()> {
        let stem = run_stem(condition_index, seed);
        self.remove_matching(|name| {
            name.strip_prefix(&stem)
                .is_some_and(|rest| !rest.starts_with(|c: char| c.is_ascii_digit()))
        })
    }

    /// Removes what runs without a line in the journal have left behind.
    fn remove_unfinished_files(&self) -> Result<()> {
        let kept: BTreeSet<&str> = self
            .done
            .values()
            .flat_map(|record| record.files.keys())
            .map(|name| name.split('/').next().unwrap_or(name))
            .collect();
        self.remove_matching(|name| {
            (name.starts_with("run_c") && !kept.contains(name)) || name.starts_with(".tmp")
        })
    }

    fn remove_matching(&self, matches: impl Fn(&str) -> bool) -> Result<()> {
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if !entry.file_name().to_str().is_some_and(&matches) {
                continue;
            }
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                fs::remove_dir_all(&path)
            } else {
                fs::remove_file(&path)
            }
            .with_context(|| format!("failed to remove {}", path.display()))?;
        }
        Ok(())
    }
}

/// Whether `dir` has at most what a sweep leaves behind that dies before its plan is written.
fn never_started(dir: &Path) -> bool {
    let is_dir = fs::symlink_metadata(dir).is_ok_and(|meta| meta.is_dir());
    let ours = |entry: fs::DirEntry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        name == CONFIG_FILENAME || name.starts_with(".tmp") || is_macos_extra(&name)
    };
    is_dir && fs::read_dir(dir).is_ok_and(|mut entries| entries.all(|e| e.is_ok_and(ours)))
}
