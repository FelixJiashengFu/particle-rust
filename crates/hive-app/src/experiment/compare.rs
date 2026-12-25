use super::*;
pub(super) struct EnsembleInput {
    pub(super) files: Vec<PathBuf>,
    pub(super) observables: BTreeMap<String, Vec<f64>>,
    pub(super) blocked_sems: BTreeMap<String, Vec<f64>>,
    pub(super) metadata: Vec<RunMetadata>,
    pub(super) unconverged: BTreeSet<String>,
}

pub(super) fn load_ensemble_observables(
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
        unconverged: BTreeSet::new(),
    })
}

pub(super) fn glob_match_chars(text: &[char], pat: &[char]) -> bool {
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

pub(super) fn matches_filter_pattern(observable: &str, pattern: &str) -> bool {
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

pub(super) fn sort_key_for_row(row: &ObservableComparison, sort_by: CompareSortBy) -> Option<f64> {
    match sort_by {
        CompareSortBy::Name => None,
        CompareSortBy::AbsZ => row.z_score.map(f64::abs),
        CompareSortBy::AbsDelta => Some(row.delta.abs()),
        CompareSortBy::AbsRelDelta => row.rel_delta.map(f64::abs),
    }
}

pub(super) fn filter_sort_truncate_rows(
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

pub(super) fn comparison_rows_to_json(rows: &[ObservableComparison]) -> Result<Vec<Value>> {
    rows.iter()
        .map(|row| {
            let mut value = to_finite_json_value(row)?;
            value["sem_source"] = Value::from(row.sem_source());
            Ok(value)
        })
        .collect()
}

pub(super) struct ConditionComparison {
    pub(super) diagnostics: ComparisonDiagnostics,
    pub(super) condition_index: usize,
    pub(super) params: BTreeMap<String, Value>,
    pub(super) candidate_files: Vec<PathBuf>,
    pub(super) rows: Vec<ObservableComparison>,
    pub(super) matched_count: usize,
    pub(super) total_shared: usize,
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn cmd_compare_all_conditions(args: CompareArgs) -> Result<()> {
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
    let (manifest_path, manifest) = load_required_sweep_manifest(sweep_dir, "`--all-conditions`")?;
    let mut ids = BTreeSet::new();
    for cond in &manifest.conditions {
        if !ids.insert(cond.condition_index) {
            bail!(
                "Duplicate condition {} in `{}`.",
                cond.condition_index,
                manifest_path.display()
            );
        }
    }
    if let Some(note) = manifest.left_out_note() {
        eprintln!("Warning: {note}");
    }
    if ids.len() < 2 {
        bail!(
            "`--all-conditions` requires at least 2 conditions in `{}`, found {}.",
            manifest_path.display(),
            ids.len()
        );
    }

    let baseline_cond_idx = args.baseline_condition.unwrap_or(0);
    let Some(base_manifest_cond) = manifest
        .conditions
        .iter()
        .find(|c| c.condition_index == baseline_cond_idx)
    else {
        if let Some(note) = manifest.failure_note(baseline_cond_idx) {
            bail!("baseline {note}, see `{}`.", manifest_path.display());
        }
        let available = list_some(manifest.conditions.iter().map(|c| c.condition_index));
        bail!(
            "baseline condition {baseline_cond_idx} not found in `{}`. Available conditions: [{available}].",
            manifest_path.display()
        );
    };

    let canonical_dir = sweep_dir.canonicalize()?;
    let base_files =
        condition_run_files(sweep_dir, &canonical_dir, "baseline", base_manifest_cond)?;
    let mut base_ensemble = load_ensemble_observables(base_files, "baseline")?;
    base_ensemble.unconverged = manifest.unconverged_observables(|id| id == baseline_cond_idx);

    let mut other_conditions: Vec<&ManifestCondition> = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index != baseline_cond_idx)
        .collect();
    other_conditions.sort_by_key(|c| c.condition_index);

    let mut comparisons = Vec::with_capacity(other_conditions.len());
    for cond in other_conditions {
        let cand_files = condition_run_files(sweep_dir, &canonical_dir, "candidate", cond)?;
        let mut cand_ensemble = load_ensemble_observables(cand_files, "candidate")?;
        cand_ensemble.unconverged =
            manifest.unconverged_observables(|id| id == cond.condition_index);
        let diagnostics =
            comparison_diagnostics(&base_ensemble, &cand_ensemble, false, args.strict)?;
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

    let condition_label = |index: usize, params: &SweepParams| {
        let params = format_condition_params(params);
        if params.is_empty() {
            format!("condition {index}")
        } else {
            format!("condition {index} ({params})")
        }
    };
    let base_label = condition_label(baseline_cond_idx, &base_manifest_cond.params);
    let show_footer = args.top.is_some();
    for (idx, comp) in comparisons.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let cand_label = condition_label(comp.condition_index, &comp.params);
        println!(
            "Comparing baseline {base_label} (n={}) vs {cand_label} (n={}) across {} matched observables (sort={}):",
            base_ensemble.files.len(),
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

    if let Some(json_path) = &args.out_json {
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
        report.insert("baseline_condition".to_string(), json!(baseline_cond_idx));
        report.insert(
            "baseline_params".to_string(),
            json!(base_manifest_cond.params),
        );
        report.insert(
            "baseline_files".to_string(),
            json!(base_ensemble
                .files
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()),
        );
        report.insert(
            "baseline_count".to_string(),
            json!(base_ensemble.files.len()),
        );
        report.insert("filter".to_string(), json!(args.filter));
        report.insert("sort_by".to_string(), json!(args.sort_by.as_str()));
        if let Some(top) = args.top {
            report.insert("top".to_string(), json!(top));
        }
        if !manifest.failed_runs.is_empty() {
            report.insert("failed_runs".to_string(), json!(manifest.failed_runs));
        }
        report.insert("comparisons".to_string(), Value::Array(comparisons_json));
        write_finite_json_pretty(json_path, &Value::Object(report))?;
        println!("Wrote Comparison JSON: {}", json_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        write_multi_condition_compare_csv(csv_path, &comparisons)?;
        println!("Wrote Comparison CSV: {}", csv_path.display());
    }

    if let Some(md_path) = &args.out_md {
        let view = CompareViewOpts {
            filters: &args.filter,
            sort_by: args.sort_by,
            top: args.top,
        };
        write_multi_condition_compare_markdown(
            md_path,
            sweep_dir,
            baseline_cond_idx,
            &base_manifest_cond.params,
            base_ensemble.files.len(),
            &comparisons,
            &view,
        )?;
        println!("Wrote Comparison Markdown: {}", md_path.display());
    }

    Ok(())
}

/// Executes the `compare` subcommand.
pub fn cmd_compare(args: CompareArgs) -> Result<()> {
    if args.all_conditions {
        return cmd_compare_all_conditions(args);
    }

    let pool = args.pool_conditions;
    let load = |inputs: &[PathBuf], label: &str, condition: Option<usize>| {
        let files = resolve_summary_json_files(inputs, label, condition, pool)?;
        let mut ensemble = load_ensemble_observables(files, label)?;
        ensemble.unconverged = recorded_unconverged(inputs, condition)?;
        anyhow::Ok(ensemble)
    };
    let base_ensemble = load(&args.baseline, "baseline", args.baseline_condition)?;
    let cand_ensemble = load(&args.against, "candidate", args.against_condition)?;

    let diagnostics = comparison_diagnostics(&base_ensemble, &cand_ensemble, pool, args.strict)?;
    let raw_rows = compare_ensembles(
        &base_ensemble.observables,
        &base_ensemble.blocked_sems,
        &cand_ensemble.observables,
        &cand_ensemble.blocked_sems,
    )?;
    let (rows, matched_count, total_shared) =
        filter_sort_truncate_rows(raw_rows, &args.filter, args.sort_by, args.top)?;

    println!(
        "Comparing baseline (n={}) vs candidate (n={}) across {} shared observables:",
        base_ensemble.files.len(),
        cand_ensemble.files.len(),
        matched_count
    );
    print_diagnostics_terminal(&diagnostics);
    print_compare_table(&rows, matched_count, total_shared, args.top.is_some());

    if let Some(json_path) = &args.out_json {
        let obs_json = comparison_rows_to_json(&rows)?;
        let report = json!({
            "baseline_files": base_ensemble.files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "candidate_files": cand_ensemble.files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "baseline_count": base_ensemble.files.len(),
            "candidate_count": cand_ensemble.files.len(),
            "compatibility_warnings": diagnostics.compatibility_warnings,
            "baseline_caveats": diagnostics.baseline_caveats,
            "candidate_caveats": diagnostics.candidate_caveats,
            "observables": obs_json,
        });
        write_finite_json_pretty(json_path, &report)?;
        println!("Wrote Comparison JSON: {}", json_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        write_compare_csv(csv_path, &rows, &diagnostics)?;
        println!("Wrote Comparison CSV: {}", csv_path.display());
    }

    if let Some(md_path) = &args.out_md {
        let view = CompareViewOpts {
            filters: &args.filter,
            sort_by: args.sort_by,
            top: args.top,
        };
        write_compare_markdown(
            md_path,
            base_ensemble.files.len(),
            cand_ensemble.files.len(),
            &rows,
            matched_count,
            total_shared,
            &view,
            &diagnostics,
        )?;
        println!("Wrote Comparison Markdown: {}", md_path.display());
    }

    Ok(())
}
