//! Path-containment and bounded file-reading helpers for `hive-study/2` bundles.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};

/// Safely resolves a relative manifest path inside `bundle_root`, rejecting absolute paths,
/// parent traversal (`..`), and any symlink or target escaping `bundle_root`.
pub fn resolve_bundle_relative_path(bundle_root: &Path, rel: &str) -> Result<PathBuf> {
    ensure!(!rel.is_empty(), "Bundle manifest contains an empty path");
    ensure!(
        !rel.contains('\0'),
        "Bundle manifest path contains NUL byte"
    );
    let rel_path = Path::new(rel);
    ensure!(
        !rel_path.is_absolute(),
        "Bundle manifest path `{rel}` must be relative"
    );

    let canon_root = fs::canonicalize(bundle_root).with_context(|| {
        format!(
            "Cannot resolve bundle directory `{}`",
            bundle_root.display()
        )
    })?;
    let mut current = canon_root.clone();
    let mut component_count = 0usize;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => {
                component_count += 1;
                current.push(part);
                let meta = fs::symlink_metadata(&current).with_context(|| {
                    format!(
                        "Bundle file `{rel}` not found in `{}`",
                        bundle_root.display()
                    )
                })?;
                ensure!(
                    !meta.file_type().is_symlink(),
                    "Bundle path `{rel}` must not traverse a symbolic link"
                );
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("Bundle manifest path `{rel}` contains forbidden path traversal");
            }
        }
    }
    ensure!(
        component_count > 0,
        "Bundle manifest path `{rel}` does not name a file"
    );
    let canon_target = fs::canonicalize(&current)
        .with_context(|| format!("Cannot resolve bundle file `{rel}`"))?;
    ensure!(
        canon_target.starts_with(&canon_root),
        "Bundle path `{rel}` resolves outside the bundle directory"
    );
    let meta = fs::symlink_metadata(&canon_target)
        .with_context(|| format!("Cannot inspect bundle file `{rel}`"))?;
    ensure!(
        !meta.file_type().is_symlink() && meta.is_file(),
        "Bundle path `{rel}` must be a regular file"
    );
    Ok(canon_target)
}

pub(super) fn read_text_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<String> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("Cannot inspect {label} `{}`", path.display()))?;
    ensure!(
        !meta.file_type().is_symlink() && meta.is_file(),
        "{label} `{}` must be a regular file",
        path.display()
    );
    ensure!(
        meta.len() <= max_bytes,
        "{label} `{}` exceeds size limit ({max_bytes} bytes)",
        path.display()
    );
    let file =
        File::open(path).with_context(|| format!("Cannot open {label} `{}`", path.display()))?;
    let mut buf = Vec::new();
    let limit = max_bytes.saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("Cannot read {label} `{}`", path.display()))?;
    ensure!(
        buf.len() as u64 <= max_bytes,
        "{label} `{}` exceeds size limit ({max_bytes} bytes)",
        path.display()
    );
    String::from_utf8(buf)
        .with_context(|| format!("{label} `{}` is not valid UTF-8", path.display()))
}
