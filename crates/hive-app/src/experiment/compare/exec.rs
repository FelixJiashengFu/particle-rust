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
    for input in files {
        let text = if input.no_follow {
            read_json_file_bounded_no_follow(&input.path, label)?
        } else {
            read_json_file_bounded(&input.path, label)?
        };
        let CompareInputFile { path, required, .. } = input;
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

pub(in crate::experiment) fn comparison_rows_to_json(
    rows: &[ObservableComparison],
) -> Result<Vec<Value>> {
    rows.iter()
        .map(|row| {
            let mut value = to_finite_json_value(row)?;
            value["sem_source"] = Value::from(row.sem_source());
            Ok(value)
        })
        .collect()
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
    Ok(sweep_dir.as_path())
}

pub(super) fn build_condition_comparisons(
    sweep_dir: &Path,
    base_ensemble: &EnsembleInput,
    other_conditions: &[&ManifestCondition],
    args: &CompareArgs,
) -> Result<Vec<ConditionComparison>> {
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
    Ok(comparisons)
}

pub(super) fn print_all_conditions_comparisons(
    base_manifest_cond: &ManifestCondition,
    base_count: usize,
    comparisons: &[ConditionComparison],
    args: &CompareArgs,
) {
    let baseline_cond_idx = base_manifest_cond.condition_index;
    let base_params_str = format_condition_params(&base_manifest_cond.params);
    let show_footer = args.top.is_some();
    for (idx, comp) in comparisons.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let cand_params_str = format_condition_params(&comp.params);
        let base_label = if base_params_str.is_empty() {
            format!("condition {baseline_cond_idx}")
        } else {
            format!("condition {baseline_cond_idx} ({base_params_str})")
        };
        let cand_label = if cand_params_str.is_empty() {
            format!("condition {}", comp.condition_index)
        } else {
            format!("condition {} ({cand_params_str})", comp.condition_index)
        };
        println!(
            "Comparing baseline {base_label} (n={base_count}) vs {cand_label} (n={}) across {} matched observables (sort={}):",
            comp.candidate_files.len(),
            comp.matched_count,
            args.sort_by.as_str()
        );
        print_diagnostics_terminal(&comp.diagnostics);
        print_compare_table(
            &comp.rows,
            comp.matched_count,
            comp.total_shared,
            show_footer,
        );
    }
}

pub(super) fn write_all_conditions_json(
    json_path: &Path,
    sweep_dir: &Path,
    base_manifest_cond: &ManifestCondition,
    base_files: &[PathBuf],
    comparisons: &[ConditionComparison],
    args: &CompareArgs,
) -> Result<()> {
    let comparisons_json: Vec<Value> = comparisons
        .iter()
        .map(|c| {
            Ok(json!({
                "condition_index": c.condition_index,
                "compatibility_warnings": c.diagnostics.compatibility_warnings,
                "baseline_caveats": c.diagnostics.baseline_caveats,
                "candidate_caveats": c.diagnostics.candidate_caveats,
                "params": c.params,
                "candidate_files": c.candidate_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "candidate_count": c.candidate_files.len(),
                "total_shared": c.total_shared,
                "matched_count": c.matched_count,
                "observables": comparison_rows_to_json(&c.rows)?,
            }))
        })
        .collect::<Result<_>>()?;
    let mut report = serde_json::Map::new();
    report.insert(
        "sweep_dir".to_string(),
        json!(sweep_dir.display().to_string()),
    );
    report.insert(
        "baseline_condition".to_string(),
        json!(base_manifest_cond.condition_index),
    );
    report.insert(
        "baseline_params".to_string(),
        json!(base_manifest_cond.params),
    );
    report.insert(
        "baseline_files".to_string(),
        json!(base_files
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()),
    );
    report.insert("baseline_count".to_string(), json!(base_files.len()));
    report.insert("filter".to_string(), json!(args.filter));
    report.insert("sort_by".to_string(), json!(args.sort_by.as_str()));
    if let Some(top) = args.top {
        report.insert("top".to_string(), json!(top));
    }
    report.insert("comparisons".to_string(), Value::Array(comparisons_json));
    write_finite_json_pretty(json_path, &Value::Object(report))
}
