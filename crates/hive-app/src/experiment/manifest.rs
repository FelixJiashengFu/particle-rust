use super::*;
#[derive(Debug)]
pub(super) struct CompareInputFile {
    pub(super) path: PathBuf,
    pub(super) required: bool,
    pub(super) no_follow: bool,
}

/// Validates and loads `sweep_summary.json` from `dir`, rejecting symlinks (including dangling
/// symlinks) and any path resolving outside `canonical_dir`. Returns `Ok(None)` only when
/// `sweep_summary.json` does not exist at all.
pub(super) fn load_contained_sweep_manifest(
    dir: &Path,
    canonical_dir: &Path,
    label: &str,
) -> Result<Option<(PathBuf, SweepManifest)>> {
    let manifest_path = dir.join(SWEEP_SUMMARY_FILENAME);
    let meta = match fs::symlink_metadata(&manifest_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| {
                format!("failed to inspect {label} `{}`", manifest_path.display())
            });
        }
    };
    if meta.file_type().is_symlink() {
        bail!(
            "{label} `{}` must be a regular file inside `{}`, not a symlink.",
            manifest_path.display(),
            dir.display()
        );
    }
    if !meta.file_type().is_file() {
        bail!(
            "{label} `{}` is not a regular file.",
            manifest_path.display()
        );
    }
    let canonical_manifest = manifest_path.canonicalize().with_context(|| {
        format!(
            "failed to canonicalize {label} `{}`",
            manifest_path.display()
        )
    })?;
    if !canonical_manifest.starts_with(canonical_dir) || !canonical_manifest.is_file() {
        bail!(
            "{label} `{}` must resolve to a regular file inside `{}`.",
            manifest_path.display(),
            dir.display()
        );
    }
    let manifest_text = read_json_file_bounded_no_follow(&manifest_path, label)?;
    let manifest: SweepManifest = serde_json::from_str(&manifest_text)
        .with_context(|| format!("Invalid {label} `{}`", manifest_path.display()))?;
    Ok(Some((manifest_path, manifest)))
}

/// Validates and loads `sweep_summary.json` from a required sweep directory.
pub(super) fn load_required_sweep_manifest(
    sweep_dir: &Path,
    missing_context: &str,
) -> Result<(PathBuf, SweepManifest)> {
    let canonical_dir = sweep_dir.canonicalize().with_context(|| {
        format!(
            "failed to canonicalize sweep directory `{}`",
            sweep_dir.display()
        )
    })?;
    load_contained_sweep_manifest(sweep_dir, &canonical_dir, "sweep manifest")?.ok_or_else(|| {
        anyhow::anyhow!(
            "{missing_context} requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.",
            sweep_dir.display()
        )
    })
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
    let canonical_dir = dir.canonicalize().with_context(|| {
        format!(
            "failed to canonicalize {label} directory `{}`",
            dir.display()
        )
    })?;
    let Some((manifest_path, manifest)) =
        load_contained_sweep_manifest(dir, &canonical_dir, &format!("{label} sweep manifest"))?
    else {
        if let Some(idx) = condition {
            bail!("{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.", dir.display());
        }
        let mut files = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "json")
                && path.file_name().is_some_and(|name| name != "manifest.json")
            {
                let meta = fs::symlink_metadata(&path).with_context(|| {
                    format!("failed to inspect {label} input `{}`", path.display())
                })?;
                if meta.file_type().is_symlink() {
                    bail!(
                        "{label} directory `{}` contains symlinked JSON file `{}`; symlinks are not allowed in directory scans.",
                        dir.display(),
                        path.display()
                    );
                }
                if meta.file_type().is_file() {
                    let canonical = path.canonicalize().with_context(|| {
                        format!("failed to canonicalize {label} input `{}`", path.display())
                    })?;
                    if !canonical.starts_with(&canonical_dir) {
                        bail!(
                            "{label} input `{}` resolves outside its directory `{}`.",
                            path.display(),
                            dir.display()
                        );
                    }
                    files.push(CompareInputFile {
                        path,
                        required: false,
                        no_follow: true,
                    });
                }
            }
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        return Ok(files);
    };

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
            let meta = fs::symlink_metadata(&path).with_context(|| {
                format!(
                    "{label} condition {} references missing run file `{}`.",
                    cond.condition_index,
                    path.display()
                )
            })?;
            if meta.file_type().is_symlink() {
                bail!(
                    "{label} condition {} must reference a regular run file inside its sweep directory, not a symlink: `{}`.",
                    cond.condition_index,
                    path.display()
                );
            }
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
                no_follow: true,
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
                no_follow: false,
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

pub(super) struct SweepThermoSeries {
    pub(super) seed: u64,
    pub(super) file: String,
    pub(super) steps: Vec<u64>,
    pub(super) times: Vec<f64>,
    pub(super) potential_energy: Vec<f64>,
    pub(super) temperature: Vec<f64>,
    pub(super) pressure: Vec<f64>,
    pub(super) kinetic_energy: Vec<f64>,
    pub(super) discard: f64,
}

impl SweepThermoSeries {
    fn to_series(&self, values: &[f64]) -> DiagnosticSeriesInput {
        DiagnosticSeriesInput {
            seed: self.seed,
            file: self.file.clone(),
            steps: self.steps.clone(),
            times: self.times.clone(),
            values: values.to_vec(),
            discard: self.discard,
        }
    }
}

pub(super) fn sweep_thermo_series(
    seed: u64,
    thermo_file_name: &str,
    history: &hive_analytics::ThermoHistory,
    discard: f64,
) -> SweepThermoSeries {
    let points = history.points();
    SweepThermoSeries {
        seed,
        file: thermo_file_name.to_string(),
        steps: points.iter().map(|p| p.step).collect(),
        times: points.iter().map(|p| p.time).collect(),
        potential_energy: points.iter().map(|p| p.potential_energy as f64).collect(),
        temperature: points.iter().map(|p| p.temperature as f64).collect(),
        pressure: points.iter().map(|p| p.pressure as f64).collect(),
        kinetic_energy: points.iter().map(|p| p.kinetic_energy as f64).collect(),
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
        .map(|(idx, params)| {
            let cond_outcomes: Vec<&super::sweep::SweepRunOutcome> = outcomes
                .iter()
                .filter(|o| o.condition_index == idx)
                .collect();
            let potential: Vec<DiagnosticSeriesInput> = cond_outcomes
                .iter()
                .map(|o| o.thermo_series.to_series(&o.thermo_series.potential_energy))
                .collect();
            let mut observables = BTreeMap::new();
            observables.insert("potential_energy".to_string(), potential.clone());
            observables.insert(
                "temperature".to_string(),
                cond_outcomes
                    .iter()
                    .map(|o| o.thermo_series.to_series(&o.thermo_series.temperature))
                    .collect(),
            );
            observables.insert(
                "pressure".to_string(),
                cond_outcomes
                    .iter()
                    .map(|o| o.thermo_series.to_series(&o.thermo_series.pressure))
                    .collect(),
            );
            observables.insert(
                "kinetic_energy".to_string(),
                cond_outcomes
                    .iter()
                    .map(|o| o.thermo_series.to_series(&o.thermo_series.kinetic_energy))
                    .collect(),
            );
            ConditionDiagnosticInput {
                condition_index: idx,
                params: params.iter().map(|(k, &v)| (k.clone(), v as f64)).collect(),
                series: potential,
                observables,
            }
        })
        .collect();
    let doc = build_native_diagnostics(StudyKind::Sweep, "potential_energy", &diag_conditions);
    write_diagnostics_json(stage_dir, &doc)
}
