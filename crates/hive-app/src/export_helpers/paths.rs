//! Check file destinations before an export can replace its inputs or another output.

use std::path::{Component, Path, PathBuf};

use anyhow::{ensure, Context, Result};
use same_file::Handle;

/// Flat files produced by AnalyticsExportBundle::write_bundle_dir.
pub(crate) const BUNDLE_FILES: [(&str, Option<&str>); 13] = [
    ("manifest.json", None),
    ("summary.json", Some("--out-json")),
    ("thermodynamics.csv", Some("--out-csv")),
    ("velocity_histogram.csv", Some("--out-speeds")),
    ("msd.csv", Some("--out-msd")),
    ("order_history.csv", None),
    ("rdf.csv", Some("--out-rdf")),
    ("structure_factor.csv", Some("--out-sq")),
    ("density_profile.csv", Some("--out-density")),
    ("clusters.csv", Some("--out-clusters")),
    ("bonds.csv", None),
    ("materials.csv", Some("--out-materials")),
    ("mixing.csv", Some("--out-mixing")),
];

/// A standalone export may name the same data set in its own bundle, but not a
/// different data set. Check the implicit filenames against the sources as well.
pub(crate) fn check_bundle(
    dir: &Path,
    outputs: &[(&str, &Path)],
    inputs: &[(&str, &Path)],
) -> Result<()> {
    let explicit = outputs
        .iter()
        .chain(inputs)
        .map(Destination::new)
        .collect::<Result<Vec<_>>>()?;
    let paths = BUNDLE_FILES.map(|(name, _)| dir.join(name));
    let targets = paths.each_ref().map(|path| ("--out-dir", path.as_path()));
    ensure_distinct_paths(&targets, &[])?;
    for (target, (_, matching_flag)) in targets.iter().zip(BUNDLE_FILES) {
        let bundle_file = Destination::new(target)?;
        for other in &explicit {
            if Some(other.flag) != matching_flag || other.resolved != bundle_file.resolved {
                bundle_file.check(other, false)?;
            }
        }
    }
    Ok(())
}

struct Destination<'a> {
    flag: &'a str,
    path: &'a Path,
    resolved: PathBuf,
    file: Option<Handle>,
}

impl<'a> Destination<'a> {
    fn new(&(flag, path): &(&'a str, &'a Path)) -> Result<Self> {
        // Resolve existing symlinks first, then account for any ".." in the new suffix.
        let absolute = std::path::absolute(path)?;
        let (base, mut resolved) = absolute
            .ancestors()
            .find_map(|base| base.canonicalize().ok().map(|p| (base, p)))
            .with_context(|| format!("cannot resolve {flag} {}", path.display()))?;
        for part in absolute.strip_prefix(base)?.components() {
            if part == Component::ParentDir {
                resolved.pop();
            } else {
                resolved.push(part);
            }
        }
        #[cfg(windows)]
        if let Some(name) = resolved.to_str() {
            resolved = PathBuf::from(name.to_lowercase());
        }
        // A hard link can have a different canonical name. Never open a pipe for this check.
        let file = if path.is_file() {
            Handle::from_path(path).ok()
        } else {
            None
        };
        Ok(Self {
            flag,
            path,
            resolved,
            file,
        })
    }

    fn check(&self, other: &Self, other_is_output: bool) -> Result<()> {
        let linked = self.file.is_some() && self.file == other.file;
        let conflict = linked
            || other.resolved.starts_with(&self.resolved)
            || (other_is_output && self.resolved.starts_with(&other.resolved));
        ensure!(
            !conflict,
            "{} {} conflicts with {} {}. Choose separate output paths.",
            self.flag,
            self.path.display(),
            other.flag,
            other.path.display()
        );
        Ok(())
    }
}

/// Every output must be a separate file. An input can be a directory containing outputs.
/// Only the (usually few) outputs stay open while checking a long list of inputs.
pub(crate) fn ensure_distinct_paths(
    outputs: &[(&str, &Path)],
    inputs: &[(&str, &Path)],
) -> Result<()> {
    if outputs.is_empty() {
        return Ok(());
    }
    let outputs = outputs
        .iter()
        .map(Destination::new)
        .collect::<Result<Vec<_>>>()?;
    for (i, output) in outputs.iter().enumerate() {
        for other in &outputs[..i] {
            output.check(other, true)?;
        }
    }
    for input in inputs {
        let input = Destination::new(input)?;
        for output in &outputs {
            output.check(&input, false)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_can_contain_outputs_but_an_output_file_cannot() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("new");
        let b = a.join("summary.json");
        let files = [("one", a.as_path()), ("two", b.as_path())];
        ensure_distinct_paths(&files[1..], &[("directory", dir.path())]).unwrap();
        assert!(ensure_distinct_paths(&files, &[]).is_err());
        assert!(ensure_distinct_paths(&[files[1], files[0]], &[]).is_err());
        assert!(!a.exists());
    }

    #[test]
    fn a_hard_link_to_an_input_is_not_a_separate_output() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input");
        let link = dir.path().join("link");
        std::fs::write(&input, "results").unwrap();
        if std::fs::hard_link(&input, &link).is_err() {
            // Some filesystems used for studies (notably exFAT) do not support hard links.
            return;
        }
        assert!(ensure_distinct_paths(&[("output", &link)], &[("source", &input)]).is_err());
    }
}
