use super::*;
#[derive(Debug)]
pub(super) struct CompareInputFile {
    pub(super) path: PathBuf,
    pub(super) required: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn resolve_directory_summary_files(
    dir: &Path,
    label: &str,
    condition: Option<usize>,
    pool: bool,
) -> Result<Vec<CompareInputFile>> {
    let manifest_path = dir.join(SWEEP_SUMMARY_FILENAME);
    if !manifest_path.try_exists()? {
        if let Some(idx) = condition {
            bail!("{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.", dir.display());
        }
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
        return Ok(files);
    }

    let manifest_text = read_json_file_bounded(&manifest_path, &format!("{label} sweep manifest"))?;
    let manifest: SweepManifest = serde_json::from_str(&manifest_text).with_context(|| {
        format!(
            "Invalid {label} sweep manifest `{}`",
            manifest_path.display()
        )
    })?;
    let mut ids = BTreeSet::new();
    for cond in &manifest.conditions {
        if !ids.insert(cond.condition_index) {
            bail!(
                "Duplicate {label} condition {} in `{}`.",
                cond.condition_index,
                manifest_path.display()
            );
        }
    }
    let available = || {
        manifest
            .conditions
            .iter()
            .map(|c| {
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
    };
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
                available()
            );
        }
    } else if ids.len() > 1 && !pool {
        bail!("{label} directory `{}` contains a multi-condition sweep. Available conditions: [{}]. Specify `--baseline-condition <INDEX>` / `--against-condition <INDEX>` or pass `--pool-conditions`.", dir.display(), available());
    }
    let canonical_dir = dir.canonicalize()?;
    let mut files = Vec::new();
    for cond in manifest
        .conditions
        .iter()
        .filter(|c| condition.is_none_or(|id| id == c.condition_index))
    {
        if cond.run_files.is_empty() {
            bail!(
                "{label} condition {} in `{}` has no run files.",
                cond.condition_index,
                dir.display()
            );
        }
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
            if !canonical.starts_with(&canonical_dir) || !canonical.is_file() {
                bail!("{label} condition {} must reference a run file inside its sweep directory: `{}`.", cond.condition_index, path.display());
            }
            files.push(CompareInputFile {
                path,
                required: true,
            });
        }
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
                bail!("{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` is a file.", path.display());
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

pub(super) fn format_overrides_for_error(overrides: &BTreeMap<String, f32>) -> String {
    if overrides.is_empty() {
        return "no overrides".to_string();
    }
    overrides
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn format_optional_fixed(value: Option<f64>, decimals: usize) -> String {
    value.map(|v| format!("{v:.decimals$}")).unwrap_or_default()
}

pub(super) fn sweep_potential_series(
    seed: u64,
    thermo_file_name: &str,
    history: &hive_analytics::ThermoHistory,
    discard: f64,
) -> DiagnosticSeriesInput {
    let points = history.points();
    DiagnosticSeriesInput {
        seed,
        file: thermo_file_name.to_string(),
        steps: points.iter().map(|p| p.step).collect(),
        times: points.iter().map(|p| p.time).collect(),
        values: points.iter().map(|p| p.potential_energy as f64).collect(),
        discard,
    }
}

pub(super) fn write_sweep_diagnostics(
    stage_dir: &Path,
    conditions: &[BTreeMap<String, f32>],
    outcomes: &[super::sweep::SweepRunOutcome],
) -> Result<()> {
    let diag_conditions: Vec<ConditionDiagnosticInput> = conditions
        .iter()
        .enumerate()
        .map(|(idx, params)| ConditionDiagnosticInput {
            condition_index: idx,
            params: params.iter().map(|(k, &v)| (k.clone(), v as f64)).collect(),
            series: outcomes
                .iter()
                .filter(|o| o.condition_index == idx)
                .map(|o| o.potential_series.clone())
                .collect(),
        })
        .collect();
    let doc = build_native_diagnostics(StudyKind::Sweep, "potential_energy", &diag_conditions);
    write_diagnostics_json(stage_dir, &doc)
}
