use super::*;

#[derive(Debug)]
pub(super) struct CompareInputFile {
    pub(super) path: PathBuf,
    pub(super) required: bool,
}

pub(crate) fn format_available_conditions(
    manifest: &SweepManifest,
    include_params: bool,
) -> String {
    manifest
        .conditions
        .iter()
        .map(|c| {
            if !include_params {
                return c.condition_index.to_string();
            }
            let params = c
                .params
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(", ");
            if params.is_empty() {
                c.condition_index.to_string()
            } else {
                format!("{} ({params})", c.condition_index)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn validate_unique_conditions(
    manifest: &SweepManifest,
    manifest_path: &Path,
    label: Option<&str>,
) -> Result<BTreeSet<usize>> {
    let mut ids = BTreeSet::new();
    for cond in &manifest.conditions {
        if !ids.insert(cond.condition_index) {
            match label {
                Some(label) => bail!(
                    "Duplicate {label} condition {} in `{}`.",
                    cond.condition_index,
                    manifest_path.display()
                ),
                None => bail!(
                    "Duplicate condition {} in `{}`.",
                    cond.condition_index,
                    manifest_path.display()
                ),
            }
        }
    }
    Ok(ids)
}

/// Loads `sweep_summary.json` using bounded JSON reading and validates unique condition indices.
pub(crate) fn load_sweep_manifest_bounded(
    dir: &Path,
    label: Option<&str>,
) -> Result<(PathBuf, SweepManifest, BTreeSet<usize>)> {
    let manifest_path = dir.join(SWEEP_SUMMARY_FILENAME);
    let read_label = match label {
        Some(l) => format!("{l} sweep manifest"),
        None => "sweep manifest".to_string(),
    };
    let manifest_text = read_json_file_bounded(&manifest_path, &read_label)?;
    let manifest: SweepManifest = serde_json::from_str(&manifest_text)
        .with_context(|| format!("Invalid {read_label} `{}`", manifest_path.display()))?;
    let ids = validate_unique_conditions(&manifest, &manifest_path, label)?;
    Ok((manifest_path, manifest, ids))
}

/// Loads `sweep_summary.json` using strict regular-file (`O_NOFOLLOW`) bounded reading.
pub(crate) fn load_sweep_manifest_strict(dir: &Path) -> Result<SweepManifest> {
    hive_analytics::sweep::read_json_file(&dir.join(SWEEP_SUMMARY_FILENAME))
}

/// Finds a unique condition by `condition_index` in a parsed sweep manifest.
pub(crate) fn find_manifest_condition(
    manifest: &SweepManifest,
    index: usize,
) -> Result<&ManifestCondition> {
    let mut matches = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index == index);
    let condition = matches.next().with_context(|| {
        let available = format_available_conditions(manifest, false);
        if available.is_empty() {
            format!("missing sweep condition {index} (sweep manifest contains no conditions)")
        } else {
            format!("missing sweep condition {index} (available condition indices: {available})")
        }
    })?;
    if matches.next().is_some() {
        bail!("duplicate condition {index}");
    }
    Ok(condition)
}

fn scan_unmanifested_json_files(dir: &Path) -> Result<Vec<CompareInputFile>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file()
            && path.extension().is_some_and(|ext| ext == "json")
            && path.file_name().is_some_and(|name| name != "manifest.json")
        {
            files.push(CompareInputFile {
                path,
                required: false,
            });
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

fn resolve_manifest_condition_files(
    dir: &Path,
    label: &str,
    cond: &ManifestCondition,
    canonical_dir: &Path,
) -> Result<Vec<CompareInputFile>> {
    if cond.run_files.is_empty() {
        bail!(
            "{label} condition {} in `{}` has no run files.",
            cond.condition_index,
            dir.display()
        );
    }
    let mut files = Vec::with_capacity(cond.run_files.len());
    for name in &cond.run_files {
        let name = Path::new(name);
        if name.components().any(|c| {
            !matches!(
                c,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )
        }) {
            bail!(
                "{label} condition {} references a path outside its sweep directory: `{}`.",
                cond.condition_index,
                name.display()
            );
        }
        let path = dir.join(name);
        let canonical = path.canonicalize().with_context(|| {
            format!(
                "{label} condition {} references missing run file `{}`.",
                cond.condition_index,
                path.display()
            )
        })?;
        if !canonical.starts_with(canonical_dir) || !canonical.is_file() {
            bail!(
                "{label} condition {} must reference a run file inside its sweep directory: `{}`.",
                cond.condition_index,
                path.display()
            );
        }
        files.push(CompareInputFile {
            path,
            required: true,
        });
    }
    Ok(files)
}

pub(super) fn resolve_directory_summary_files(
    dir: &Path,
    label: &str,
    condition: Option<usize>,
    pool: bool,
) -> Result<Vec<CompareInputFile>> {
    let manifest_path = dir.join(SWEEP_SUMMARY_FILENAME);
    if !manifest_path.try_exists()? {
        if let Some(idx) = condition {
            bail!(
                "{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.",
                dir.display()
            );
        }
        return scan_unmanifested_json_files(dir);
    }

    let (manifest_path, manifest, ids) = load_sweep_manifest_bounded(dir, Some(label))?;
    if ids.is_empty() {
        bail!(
            "{label} sweep manifest `{}` contains no conditions.",
            manifest_path.display()
        );
    }
    if let Some(id) = condition {
        if !ids.contains(&id) {
            bail!(
                "{label} condition {id} not found in `{}`. Available conditions: [{}].",
                manifest_path.display(),
                format_available_conditions(&manifest, true)
            );
        }
    } else if ids.len() > 1 && !pool {
        bail!(
            "{label} directory `{}` contains a multi-condition sweep. Available conditions: [{}]. Specify `--baseline-condition <INDEX>` / `--against-condition <INDEX>` or pass `--pool-conditions`.",
            dir.display(),
            format_available_conditions(&manifest, true)
        );
    }

    let canonical_dir = dir.canonicalize()?;
    let mut files = Vec::new();
    for cond in manifest
        .conditions
        .iter()
        .filter(|c| condition.is_none_or(|id| id == c.condition_index))
    {
        files.extend(resolve_manifest_condition_files(
            dir,
            label,
            cond,
            &canonical_dir,
        )?);
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

pub(super) fn resolve_summary_json_files(
    inputs: &[PathBuf],
    label: &str,
    condition: Option<usize>,
    pool: bool,
) -> Result<Vec<CompareInputFile>> {
    let mut files = Vec::new();
    for path in inputs {
        let meta = fs::metadata(path)
            .with_context(|| format!("failed to inspect {label} input `{}`", path.display()))?;
        if meta.is_dir() {
            files.extend(resolve_directory_summary_files(
                path, label, condition, pool,
            )?);
        } else if meta.is_file() {
            if let Some(idx) = condition {
                bail!(
                    "{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` is a file.",
                    path.display()
                );
            }
            files.push(CompareInputFile {
                path: path.clone(),
                required: true,
            });
        } else {
            bail!(
                "{label} input `{}` is not a regular file or directory.",
                path.display()
            );
        }
    }
    Ok(files)
}
