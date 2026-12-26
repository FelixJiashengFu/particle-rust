//! Stage a comparison's reports beside their destinations. Render every format before
//! publishing any of them, so a failed CSV or Markdown write preserves earlier reports.

use super::*;
use crate::export_helpers::paths::ensure_distinct_paths;
use tempfile::TempPath;

pub(crate) struct Reports<'a> {
    pub json: Option<TempPath>,
    pub csv: Option<TempPath>,
    pub md: Option<TempPath>,
    targets: [Option<&'a Path>; 3],
}

impl<'a> Reports<'a> {
    pub(super) fn for_compare<'b>(
        args: &'a CompareArgs,
        files: impl Iterator<Item = &'b PathBuf>,
    ) -> Result<Self> {
        let targets = [&args.out_json, &args.out_csv, &args.out_md].map(Option::as_deref);
        let dirs = args
            .baseline
            .iter()
            .chain(&args.against)
            .filter(|p| p.is_dir());
        Self::stage(targets, dirs, files.cloned())
    }

    pub(crate) fn stage<'b>(
        targets: [Option<&'a Path>; 3],
        dirs: impl Iterator<Item = &'b PathBuf>,
        runs: impl Iterator<Item = PathBuf>,
    ) -> Result<Self> {
        let outputs: Vec<_> = ["JSON", "CSV", "Markdown"]
            .into_iter()
            .zip(targets)
            .filter_map(|(label, path)| path.map(|p| (label, p)))
            .collect();
        // New destinations cannot alias existing inputs. Avoid reopening every run in
        // large studies when printing to the terminal or writing a fresh report.
        if outputs.iter().any(|(_, p)| p.exists()) {
            let metadata: Vec<_> = dirs
                .flat_map(|dir| {
                    [
                        SWEEP_SUMMARY_FILENAME,
                        "manifest.json",
                        DIAGNOSTICS_FILENAME,
                        "sweep_table.csv",
                        "SHA256SUMS.txt",
                        "config.yml",
                        "sweep_plan.json",
                        SWEEP_JOURNAL_FILENAME,
                        SWEEP_REPORT_FILENAME,
                        "ro-crate-metadata.json",
                    ]
                    .map(|name| dir.join(name))
                })
                .filter(|p| p.is_file())
                .collect();
            let sources: Vec<_> = runs.chain(metadata).collect();
            let inputs: Vec<_> = sources.iter().map(|p| ("input", p.as_path())).collect();
            ensure_distinct_paths(&outputs, &inputs)?;
        } else {
            ensure_distinct_paths(&outputs, &[])?;
        }
        let prepare = |path: &Path| -> Result<TempPath> {
            ensure!(!path.is_dir(), "{} is a directory", path.display());
            ensure_parent_dir(path)?;
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let file = tempfile::NamedTempFile::new_in(parent)
                .with_context(|| format!("stage report for {}", path.display()))?;
            Ok(file.into_temp_path())
        };
        let [json, csv, md] = targets.map(|path| path.map(prepare).transpose());
        Ok(Self {
            json: json?,
            csv: csv?,
            md: md?,
            targets,
        })
    }

    pub(crate) fn publish(self, announce: bool) -> Result<()> {
        for ((name, staged), target) in ["JSON", "CSV", "Markdown"]
            .into_iter()
            .zip([self.json, self.csv, self.md])
            .zip(self.targets)
        {
            if let (Some(temp), Some(path)) = (staged, target) {
                temp.persist(path)
                    .map_err(|err| err.error)
                    .with_context(|| format!("publish comparison {}", path.display()))?;
                if announce {
                    println!("Wrote Comparison {name}: {}", path.display());
                }
            }
        }
        Ok(())
    }
}
