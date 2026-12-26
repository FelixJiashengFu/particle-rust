//! A partial directory may also contain files placed there by its owner.

use super::*;
use crate::export_helpers::paths::BUNDLE_FILES;

impl SweepJob {
    /// Work only with the exact paths we assigned to this job, including its
    /// optional outputs. A longer name with the same prefix could be user data.
    pub(in crate::experiment::sweep) fn remove_partial_outputs(&self) -> Result<()> {
        for path in self.files() {
            if path.try_exists()? {
                self.remove_output(path)?;
            }
        }
        Ok(())
    }

    fn remove_output(&self, path: &Path) -> Result<()> {
        if self.bundle_dir.as_deref() == Some(path) {
            remove_bundle(path)
        } else {
            fs::remove_file(path).with_context(|| format!("failed to remove {}", path.display()))
        }
    }
}

impl Workspace {
    pub(super) fn remove_unfinished_files(
        &self,
        args: &SweepArgs,
        conditions: &[Condition],
        seeds: &[u64],
    ) -> Result<()> {
        let seeds: BTreeSet<_> = seeds.iter().copied().collect();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let path = entry.path();
            if is_sweep_temp(&name) && entry.file_type()?.is_file() {
                fs::remove_file(path)?;
                continue;
            }
            if !name.starts_with("run_c") {
                continue;
            }
            // Only an exact output path for a requested run may be replaced.
            let unknown = || {
                anyhow::anyhow!(
                    "unexpected file in the unfinished sweep: {}. Move it aside before resuming",
                    path.display()
                )
            };
            let (index, seed) = run_id(&name).ok_or_else(unknown)?;
            let condition = conditions.get(index).ok_or_else(unknown)?;
            ensure!(seeds.contains(&seed), unknown());
            if let Some(record) = self.done.get(&(index, seed)) {
                if record.files.contains_key(name.as_ref()) || name == run_stem(index, seed) {
                    continue;
                }
                return Err(unknown());
            }
            let job = SweepJob::new(args, &self.dir, condition, seed);
            ensure!(job.files().any(|p| p == path), unknown());
            job.remove_output(&path)?;
        }
        Ok(())
    }
}

fn run_id(name: &str) -> Option<(usize, u64)> {
    let (index, rest) = name.strip_prefix("run_c")?.split_once("_s")?;
    let seed = rest.split(['.', '_']).next()?;
    Some((index.parse().ok()?, seed.parse().ok()?))
}

/// A bundle is flat. Never recursively delete unexpected contents.
fn remove_bundle(path: &Path) -> Result<()> {
    ensure!(
        fs::symlink_metadata(path)?.is_dir(),
        "expected a run directory at {}",
        path.display()
    );
    let mut files = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        ensure!(
            entry.file_type()?.is_file()
                && (BUNDLE_FILES.iter().any(|(file, _)| *file == name) || is_macos_extra(&name)),
            "unexpected file in unfinished bundle: {}",
            entry.path().display()
        );
        files.push(entry.path());
    }
    for file in files {
        fs::remove_file(file)?;
    }
    Ok(fs::remove_dir(path)?)
}

/// `new_file_in` uses tempfile's default prefix and six random characters.
fn is_sweep_temp(name: &str) -> bool {
    name.strip_prefix(".tmp")
        .is_some_and(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_alphanumeric()))
}

/// Whether `dir` has at most what a sweep leaves behind that dies before its plan is written.
pub(super) fn never_started(dir: &Path) -> bool {
    let is_dir = fs::symlink_metadata(dir).is_ok_and(|meta| meta.is_dir());
    let ours = |entry: fs::DirEntry| {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        entry.file_type().is_ok_and(|t| t.is_file())
            && (name == CONFIG_FILENAME || is_sweep_temp(&name) || is_macos_extra(&name))
    };
    is_dir && fs::read_dir(dir).is_ok_and(|mut entries| entries.all(|e| e.is_ok_and(ours)))
}
