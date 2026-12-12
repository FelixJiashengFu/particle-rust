pub mod compare;
pub mod grid;
pub mod manifest;
pub mod sweep;

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};

pub use compare::cmd_compare;
pub use sweep::cmd_sweep;

/// Maximum byte size allowed for a single JSON summary or sweep manifest file in `compare`.
pub const MAX_SUMMARY_JSON_BYTES: usize = 16 * 1024 * 1024;

pub(super) fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    Ok(())
}

/// Reads a JSON summary or sweep manifest file from disk while enforcing `MAX_SUMMARY_JSON_BYTES`,
/// rejecting non-regular files and oversized inputs without exhausting memory.
pub(super) fn read_json_file_bounded(path: &Path, label: &str) -> Result<String> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to inspect {label} JSON `{}`", path.display()))?;
    if !meta.is_file() {
        bail!("{label} JSON `{}` is not a regular file.", path.display());
    }
    let file = File::open(path)
        .with_context(|| format!("failed to open {label} JSON `{}`", path.display()))?;
    if !file
        .metadata()
        .with_context(|| format!("failed to inspect {label} JSON `{}`", path.display()))?
        .is_file()
    {
        bail!("{label} JSON `{}` is not a regular file.", path.display());
    }
    let mut buf = Vec::new();
    let limit = (MAX_SUMMARY_JSON_BYTES as u64).saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {label} JSON `{}`", path.display()))?;
    if buf.len() > MAX_SUMMARY_JSON_BYTES {
        bail!(
            "{label} JSON `{}` exceeds maximum allowed size of {} bytes.",
            path.display(),
            MAX_SUMMARY_JSON_BYTES
        );
    }
    String::from_utf8(buf)
        .with_context(|| format!("{label} JSON `{}` is not valid UTF-8", path.display()))
}
