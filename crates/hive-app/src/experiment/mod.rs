pub mod compare;
pub mod grid;
pub mod manifest;
pub mod sweep;

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

pub use compare::cmd_compare;
pub use sweep::cmd_sweep;

pub(super) fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    Ok(())
}
