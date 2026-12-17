use super::super::*;

pub(in crate::experiment) struct EnsembleInput {
    pub(in crate::experiment) files: Vec<PathBuf>,
    pub(in crate::experiment) observables: BTreeMap<String, Vec<f64>>,
    pub(in crate::experiment) blocked_sems: BTreeMap<String, Vec<f64>>,
    pub(in crate::experiment) metadata: Vec<RunMetadata>,
}

pub(in crate::experiment) struct ConditionComparison {
    pub(in crate::experiment) diagnostics: ComparisonDiagnostics,
    pub(in crate::experiment) condition_index: usize,
    pub(in crate::experiment) params: BTreeMap<String, Value>,
    pub(in crate::experiment) candidate_files: Vec<PathBuf>,
    pub(in crate::experiment) rows: Vec<ObservableComparison>,
    pub(in crate::experiment) matched_count: usize,
    pub(in crate::experiment) total_shared: usize,
}

pub(in crate::experiment) fn load_ensemble_observables(
    files: Vec<CompareInputFile>,
    label: &str,
) -> Result<EnsembleInput> {
    let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut blocked_sems: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut valid_files = Vec::new();
    let mut metadata = Vec::new();
    let mut seen = BTreeSet::new();
    for CompareInputFile { path, required } in files {
        let text = read_json_file_bounded(&path, label)?;
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {label} JSON `{}`", path.display()))?;
        if !val.get("thermodynamics").is_some_and(Value::is_object) {
            if required || val.get("thermodynamics").is_some() {
                bail!(
                    "Invalid {label} run summary `{}`: expected a thermodynamics object.",
                    path.display()
                );
            }
            continue;
        }
        if !seen.insert(path.canonicalize()?) {
            bail!("Duplicate {label} run file `{}`.", path.display());
        }
        let observables = extract_numeric_observables(&val);
        if observables.is_empty() {
            bail!(
                "Invalid {label} run summary `{}`: no numeric observables.",
                path.display()
            );
        }
        valid_files.push(path);
        metadata.push(RunMetadata::from_summary(&val));
        for (k, v) in observables {
            acc.entry(k).or_default().push(v);
        }
        for (k, sem) in extract_blocked_thermo_sems(&val) {
            blocked_sems.entry(k).or_default().push(sem);
        }
    }
    if valid_files.is_empty() {
        bail!("No valid run summary JSON files (containing `thermodynamics`) found for {label}.");
    }
    Ok(EnsembleInput {
        files: valid_files,
        observables: acc,
        blocked_sems,
        metadata,
    })
}

pub(in crate::experiment) fn glob_match_chars(text: &[char], pat: &[char]) -> bool {
    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < text.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == text[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

pub(in crate::experiment) fn matches_filter_pattern(observable: &str, pattern: &str) -> bool {
    let obs_lower = observable.to_ascii_lowercase();
    let pat_lower = pattern.to_ascii_lowercase();
    if pat_lower.contains('*') || pat_lower.contains('?') {
        let text_chars: Vec<char> = obs_lower.chars().collect();
        let pat_chars: Vec<char> = pat_lower.chars().collect();
        glob_match_chars(&text_chars, &pat_chars)
    } else {
        obs_lower.contains(&pat_lower)
    }
}

pub(in crate::experiment) fn sort_key_for_row(
    row: &ObservableComparison,
    sort_by: CompareSortBy,
) -> Option<f64> {
    match sort_by {
        CompareSortBy::Name => None,
        CompareSortBy::AbsZ => row.z_score.map(f64::abs),
        CompareSortBy::AbsDelta => Some(row.delta.abs()),
        CompareSortBy::AbsRelDelta => row.rel_delta.map(f64::abs),
    }
}

pub(in crate::experiment) fn filter_sort_truncate_rows(
    mut rows: Vec<ObservableComparison>,
    filters: &[String],
    sort_by: CompareSortBy,
    top: Option<usize>,
) -> Result<(Vec<ObservableComparison>, usize, usize)> {
    let total_shared = rows.len();
    let available_sections: BTreeSet<String> = rows
        .iter()
        .map(|r| {
            r.observable
                .split('.')
                .next()
                .unwrap_or(&r.observable)
                .to_string()
        })
        .collect();

    if !filters.is_empty() {
        rows.retain(|r| {
            filters
                .iter()
                .any(|pat| matches_filter_pattern(&r.observable, pat))
        });
        if rows.is_empty() {
            let patterns_desc = filters.join(", ");
            let sections_desc = available_sections
                .into_iter()
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "No shared observables matched `--filter` [{patterns_desc}]. \
                 Available top-level observable sections: [{sections_desc}]."
            );
        }
    }

    let matched_count = rows.len();

    match sort_by {
        CompareSortBy::Name => rows.sort_by(|a, b| a.observable.cmp(&b.observable)),
        CompareSortBy::AbsZ | CompareSortBy::AbsDelta | CompareSortBy::AbsRelDelta => {
            rows.sort_by(|a, b| {
                match (sort_key_for_row(a, sort_by), sort_key_for_row(b, sort_by)) {
                    (Some(va), Some(vb)) => vb
                        .total_cmp(&va)
                        .then_with(|| a.observable.cmp(&b.observable)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => a.observable.cmp(&b.observable),
                }
            });
        }
    }

    if let Some(limit) = top {
        if limit == 0 {
            bail!("`--top` must be >= 1.");
        }
        rows.truncate(limit);
    }

    Ok((rows, matched_count, total_shared))
}

pub(super) fn validate_all_conditions_args(args: &CompareArgs) -> Result<&Path> {
    if !args.against.is_empty() {
        bail!("`--all-conditions` compares conditions within a single sweep directory; do not pass `--against`.");
    }
    if args.against_condition.is_some() {
        bail!("`--against-condition` cannot be combined with `--all-conditions`.");
    }
    if args.pool_conditions {
        bail!("`--pool-conditions` cannot be combined with `--all-conditions`.");
    }
    if args.baseline.len() != 1 {
        bail!(
            "`--all-conditions` expects a single sweep directory path, got {}.",
            args.baseline.len()
        );
    }
    let sweep_dir = &args.baseline[0];
    if !sweep_dir.is_dir() {
        bail!(
            "`--all-conditions` requires a sweep directory containing `sweep_summary.json`, but `{}` is not a directory.",
            sweep_dir.display()
        );
    }
    let manifest_path = sweep_dir.join(SWEEP_SUMMARY_FILENAME);
    if !manifest_path.try_exists()? {
        bail!(
            "`--all-conditions` requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.",
            sweep_dir.display()
        );
    }
    Ok(sweep_dir)
}

pub(super) fn execute_all_condition_comparisons(
    sweep_dir: &Path,
    manifest: &SweepManifest,
    baseline_cond_idx: usize,
    args: &CompareArgs,
) -> Result<(EnsembleInput, Vec<ConditionComparison>)> {
    let base_files =
        resolve_directory_summary_files(sweep_dir, "baseline", Some(baseline_cond_idx), false)?;
    let base_ensemble = load_ensemble_observables(base_files, "baseline")?;

    let mut other_conditions: Vec<&ManifestCondition> = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index != baseline_cond_idx)
        .collect();
    other_conditions.sort_by_key(|c| c.condition_index);

    let mut comparisons = Vec::with_capacity(other_conditions.len());
    for cond in other_conditions {
        let cand_files = resolve_directory_summary_files(
            sweep_dir,
            "candidate",
            Some(cond.condition_index),
            false,
        )?;
        let cand_ensemble = load_ensemble_observables(cand_files, "candidate")?;
        let diagnostics = comparison_diagnostics(
            &base_ensemble.metadata,
            &cand_ensemble.metadata,
            args.strict,
        )?;
        let raw_rows = compare_ensembles(
            &base_ensemble.observables,
            &base_ensemble.blocked_sems,
            &cand_ensemble.observables,
            &cand_ensemble.blocked_sems,
        )?;
        let (rows, matched_count, total_shared) =
            filter_sort_truncate_rows(raw_rows, &args.filter, args.sort_by, args.top)?;
        comparisons.push(ConditionComparison {
            diagnostics,
            condition_index: cond.condition_index,
            params: cond.params.clone(),
            candidate_files: cand_ensemble.files,
            rows,
            matched_count,
            total_shared,
        });
    }

    Ok((base_ensemble, comparisons))
}
