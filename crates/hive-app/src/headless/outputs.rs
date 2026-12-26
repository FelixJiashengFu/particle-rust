//! Checks the output paths of a `run` before its first step, so that a typo does not cost the
//! results, and collects the errors of all exports at its end.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::path::Path;

use anyhow::{ensure, Context, Result};

use super::checkpoint;
use crate::cli::RunArgs;
use crate::export_helpers::paths::ensure_distinct_paths;

/// Errors of single outputs, which must not keep the others from being written.
#[derive(Debug, Default)]
pub(crate) struct Failures(Vec<anyhow::Error>);

impl Failures {
    pub(crate) fn record(&mut self, result: Result<()>) {
        match result.map_err(|err| err.downcast::<Self>()) {
            Ok(()) => {}
            Err(Ok(several)) => self.0.extend(several.0),
            Err(Err(single)) => self.0.push(single),
        }
    }

    /// Announces the file that `result` is about, or keeps the error.
    pub(crate) fn finish(&mut self, what: &str, path: &Path, result: Result<()>) {
        if result.is_ok() {
            println!("Wrote {what}: {}", path.display());
        }
        self.record(result.with_context(|| format!("cannot write {}", path.display())));
    }

    /// A single error stays as it is. Several become one that lists them all.
    pub(crate) fn into_result(mut self) -> Result<()> {
        match self.0.len() {
            0 => Ok(()),
            1 => Err(self.0.remove(0)),
            _ => Err(self.into()),
        }
    }
}

impl std::error::Error for Failures {}

impl fmt::Display for Failures {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} outputs could not be written:", self.0.len())?;
        self.0.iter().try_for_each(|err| write!(f, "\n  {err:#}"))
    }
}

/// Makes sure that every requested output can be written and that nothing of value is replaced.
/// `continues` is true if the run goes on from a checkpoint and owns the files it finds.
pub(super) fn check_outputs(args: &RunArgs, continues: bool) -> Result<()> {
    if !continues && !args.restart.overwrite {
        refuse_replacing(args)?;
    }
    let files = [
        ("--out-xyz", &args.out_xyz),
        ("--out-csv", &args.out_csv),
        ("--out-json", &args.out_json),
        ("--out-speeds", &args.out_speeds),
        ("--out-rdf", &args.out_rdf),
        ("--out-msd", &args.out_msd),
        ("--out-clusters", &args.out_clusters),
        ("--out-sq", &args.out_sq),
        ("--out-density", &args.out_density),
        ("--out-materials", &args.out_materials),
        ("--out-mixing", &args.out_mixing),
        ("--render-png", &args.render_png),
        ("--checkpoint", &args.restart.checkpoint),
    ];
    let files: Vec<_> = files
        .into_iter()
        .filter_map(|(flag, path)| path.as_deref().map(|path| (flag, path)))
        .collect();
    check_destinations(args, &files)?;
    let mut failures = Failures::default();
    let mut check = |flag: &str, path: &Path, result: Result<()>| {
        failures.record(result.with_context(|| format!("cannot write {flag} {}", path.display())));
    };
    for (flag, path) in files {
        check(flag, path, check_file(path));
    }
    if let Some(dir) = &args.out_dir {
        check("--out-dir", dir, check_directory(dir));
    }
    failures.into_result()
}

/// A checkpoint, its working files and the trajectory must survive the final exports.
/// Even --overwrite only replaces an earlier run, never another output of this run.
fn check_destinations(args: &RunArgs, files: &[(&str, &Path)]) -> Result<()> {
    let mut outputs = files.to_vec();
    let sidecars = args.restart.checkpoint.as_ref().map(|path| {
        [".new", ".previous", ".lock"].map(|suffix| checkpoint::with_suffix(path, suffix))
    });
    if let Some(paths) = &sidecars {
        outputs.extend(paths.iter().map(|path| ("--checkpoint", path.as_path())));
    }
    let inputs: Vec<_> = [
        ("CONFIG_YML", &args.source.config),
        ("--start-from", &args.start_from),
        ("--out-dir", &args.out_dir),
    ]
    .into_iter()
    .filter_map(|(flag, path)| path.as_deref().map(|path| (flag, path)))
    .collect();
    ensure_distinct_paths(&outputs, &inputs)?;
    if let Some(dir) = &args.out_dir {
        crate::export_helpers::paths::check_bundle(dir, &outputs, &inputs)?;
    }
    Ok(())
}

/// The trajectory grows while a run advances. It and the checkpoint are all that is left of a run
/// that was killed, so they are not replaced by a command that is repeated without thinking. The
/// other files come from finished runs and are replaced as before.
fn refuse_replacing(args: &RunArgs) -> Result<()> {
    if let Some(path) = &args.restart.checkpoint {
        ensure!(
            !checkpoint::exists(path),
            "an earlier run left the checkpoint {}. Add --resume to continue that run, or --overwrite to start over.",
            path.display()
        );
    }
    let Some(path) = &args.out_xyz else {
        return Ok(());
    };
    let used = has_content(path);
    ensure!(
        !(used && args.restart.resume),
        "there is no checkpoint to resume from, but {} already holds frames. Check the paths, or start over with --overwrite instead of --resume.",
        path.display()
    );
    ensure!(
        !used,
        "{} already holds the frames of another run. Choose another name for --out-xyz, or add --overwrite to replace the file.",
        path.display()
    );
    Ok(())
}

pub(super) fn has_content(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

fn check_file(path: &Path) -> Result<()> {
    // Opening a pipe could wait for its reader forever.
    if fs::metadata(path).is_ok_and(|meta| !meta.is_file() && !meta.is_dir()) {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).context("cannot create its directory")?;
    }
    let leftover = fs::symlink_metadata(path).is_err();
    OpenOptions::new().append(true).create(true).open(path)?;
    if leftover {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn check_directory(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    tempfile::tempfile_in(dir)?;
    Ok(())
}
