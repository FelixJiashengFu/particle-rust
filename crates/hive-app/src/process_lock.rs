//! Keeps two processes from working on the same results.

use std::ffi::OsString;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use same_file::Handle;

/// A locked file `<target>.lock` next to `target`. The system gives up the lock when the process
/// ends in any way, so that a file left behind does no harm.
pub(crate) struct ProcessLock {
    path: PathBuf,
    _file: File,
}

impl ProcessLock {
    pub(crate) fn acquire(target: &Path) -> Result<Self> {
        let mut path = OsString::from(target);
        path.push(".lock");
        let path = PathBuf::from(path);
        loop {
            // Windows can only lock a file that is open for writing, and not just for appending.
            let mut options = OpenOptions::new();
            let file = options.write(true).create(true).truncate(false).open(&path);
            let file = file.with_context(|| format!("cannot write {}", path.display()))?;
            // Some network drives cannot lock files. This must not stop the only process there.
            ensure!(
                !matches!(file.try_lock(), Err(TryLockError::WouldBlock)),
                "another process is still working on {}. If none is, delete {}.",
                target.display(),
                path.display()
            );
            // The process before may have removed the file after it was opened here. A third one can
            // then have a new file at the same path.
            let opened = Handle::from_file(file.try_clone()?)?;
            if Handle::from_path(&path).is_ok_and(|present| present == opened) {
                return Ok(Self { path, _file: file });
            }
        }
    }
}

impl Drop for ProcessLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}
