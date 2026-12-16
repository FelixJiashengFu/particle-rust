use super::*;
pub(super) struct EnsembleInput {
    pub(super) files: Vec<PathBuf>,
    pub(super) observables: BTreeMap<String, Vec<f64>>,
    pub(super) blocked_sems: BTreeMap<String, Vec<f64>>,
    pub(super) metadata: Vec<RunMetadata>,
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

pub(super) fn format_optional(value: Option<f64>, decimals: usize) -> String {
    value
        .map(|v| {
            if v != 0.0 && v.abs() < 10f64.powi(-(decimals as i32)) {
                format!("{v:.decimals$e}")
            } else {
                format!("{v:.decimals$}")
            }
        })
        .unwrap_or_default()
}

pub(super) fn write_compare_csv(path: &Path, rows: &[ObservableComparison]) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier"
    )?;
    for r in rows {
        let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
        let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
        writeln!(
            w,
            "{},{},{:.8},{},{},{},{:.8},{},{},{:.8},{},{},{},{},{},{},{},{},{},{}",
            format_csv_field(&r.observable),
            r.baseline.n,
            r.baseline.mean,
            format_optional(r.baseline.std, 8),
            format_optional(r.baseline.sem, 8),
            r.candidate.n,
            r.candidate.mean,
            format_optional(r.candidate.std, 8),
            format_optional(r.candidate.sem, 8),
            r.delta,
            rel,
            format_optional(r.combined_sem, 8),
            z,
            r.sem_source(),
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str(),
            format_optional(r.welch_df, 6),
            format_optional(r.p_value, 6),
            format_optional(r.fdr_q_value, 6),
            r.observable_tier.as_str()
        )?;
    }
    w.flush()?;
    Ok(())
}

pub(super) fn format_condition_params(params: &BTreeMap<String, Value>) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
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

pub(super) fn print_compare_table(
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    show_footer: bool,
) {
    println!(
        "{:<42} {:>22} {:>22} {:>13} {:>10} {:>12} {:>10} {:<18}",
        "OBSERVABLE",
        "BASELINE (mean±sem)",
        "CANDIDATE (mean±sem)",
        "DELTA",
        "REL %",
        "COMB SEM",
        "Z-SCORE",
        "SEM SRC (base/cand)"
    );
    println!("{}", "-".repeat(156));
    for r in rows {
        let base_str = format!(
            "{:.4} ± {}",
            r.baseline.mean,
            r.baseline
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into())
        );
        let cand_str = format!(
            "{:.4} ± {}",
            r.candidate.mean,
            r.candidate
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into())
        );
        let rel_str = match r.rel_delta {
            Some(v) => format!("{:+.2}%", v * 100.0),
            None => "n/a".to_string(),
        };
        let z_str = match r.z_score {
            Some(v) => format!("{v:+.2}"),
            None => "n/a".to_string(),
        };
        println!(
            "{:<42} {:>22} {:>22} {:>+13.4} {:>10} {:>12} {:>10} {}",
            r.observable,
            base_str,
            cand_str,
            r.delta,
            rel_str,
            r.combined_sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into()),
            z_str,
            format_args!(
                "{}/{}",
                r.baseline_sem_source.as_str(),
                r.candidate_sem_source.as_str(),
            )
        );
    }
    if show_footer {
        if matched_count < total_shared {
            println!(
                "Showing {} of {} matched observables ({} total shared).",
                rows.len(),
                matched_count,
                total_shared
            );
        } else {
            println!(
                "Showing {} of {} matched observables.",
                rows.len(),
                matched_count
            );
        }
    }
}

pub(super) fn format_compare_markdown_table(rows: &[ObservableComparison]) -> String {
    let mut md = String::from(
        "| observable | baseline (mean ± SEM) | candidate (mean ± SEM) | delta | rel % | comb SEM | z-score | SEM source |\n\
         |:---|---:|---:|---:|---:|---:|---:|:---|\n",
    );
    for r in rows {
        let base_str = format!(
            "{:.4} ± {}",
            r.baseline.mean,
            r.baseline
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into())
        );
        let cand_str = format!(
            "{:.4} ± {}",
            r.candidate.mean,
            r.candidate
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into())
        );
        let rel_str = match r.rel_delta {
            Some(v) => format!("{:+.2}%", v * 100.0),
            None => "—".to_string(),
        };
        let comb_str = r
            .combined_sem
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".into());
        let z_str = match r.z_score {
            Some(v) => format!("{v:+.2}"),
            None => "—".to_string(),
        };
        md.push_str(&format!(
            "| `{}` | {} | {} | {:+.4} | {} | {} | {} | {}/{} |\n",
            r.observable,
            base_str,
            cand_str,
            r.delta,
            rel_str,
            comb_str,
            z_str,
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str()
        ));
    }
    md
}

pub(super) struct CompareViewOpts<'a> {
    pub(super) filters: &'a [String],
    pub(super) sort_by: CompareSortBy,
    pub(super) top: Option<usize>,
}

pub(super) fn format_compare_metadata_lines(view: &CompareViewOpts<'_>) -> String {
    let filter_desc = if view.filters.is_empty() {
        "none".to_string()
    } else {
        view.filters.join(", ")
    };
    let top_desc = view
        .top
        .map(|n| n.to_string())
        .unwrap_or_else(|| "all".to_string());
    format!(
        "- **Filter**: `{filter_desc}`\n- **Sort**: `{}`\n- **Top**: `{top_desc}`\n",
        view.sort_by.as_str()
    )
}

pub(super) fn write_compare_markdown(
    path: &Path,
    baseline_count: usize,
    candidate_count: usize,
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    view: &CompareViewOpts<'_>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut md = String::new();
    md.push_str("# Observable Comparison\n\n");
    md.push_str(&format!(
        "- **Runs**: baseline `n={baseline_count}` vs candidate `n={candidate_count}`\n"
    ));
    md.push_str(&format_compare_metadata_lines(view));
    md.push('\n');
    md.push_str(&format_compare_markdown_table(rows));
    md.push_str(&format!(
        "\nShowing {} of {} matched observables ({} shared).\n",
        rows.len(),
        matched_count,
        total_shared
    ));
    fs::write(path, md).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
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

pub(super) fn write_multi_condition_compare_csv(
    path: &Path,
    comparisons: &[ConditionComparison],
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "condition_index,condition_params,observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier"
    )?;
    for comp in comparisons {
        let params_cell = format_csv_field(&format_condition_params(&comp.params));
        for r in &comp.rows {
            let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
            let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
            writeln!(
                w,
                "{},{},{},{},{:.8},{},{},{},{:.8},{},{},{:.8},{},{},{},{},{},{},{},{},{},{}",
                comp.condition_index,
                params_cell,
                format_csv_field(&r.observable),
                r.baseline.n,
                r.baseline.mean,
                format_optional(r.baseline.std, 8),
                format_optional(r.baseline.sem, 8),
                r.candidate.n,
                r.candidate.mean,
                format_optional(r.candidate.std, 8),
                format_optional(r.candidate.sem, 8),
                r.delta,
                rel,
                format_optional(r.combined_sem, 8),
                z,
                r.sem_source(),
                r.baseline_sem_source.as_str(),
                r.candidate_sem_source.as_str(),
                format_optional(r.welch_df, 8),
                format_optional(r.p_value, 8),
                format_optional(r.fdr_q_value, 8),
                r.observable_tier.as_str()
            )?;
        }
    }
    w.flush()?;
    Ok(())
}

pub(super) fn write_multi_condition_compare_markdown(
    path: &Path,
    sweep_dir: &Path,
    baseline_condition: usize,
    baseline_params: &BTreeMap<String, Value>,
    baseline_count: usize,
    comparisons: &[ConditionComparison],
    view: &CompareViewOpts<'_>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut md = String::new();
    let base_params_str = format_condition_params(baseline_params);
    md.push_str("# Multi-Condition Sweep Comparison\n\n");
    md.push_str(&format!(
        "- **Sweep directory**: `{}`\n",
        sweep_dir.display()
    ));
    if base_params_str.is_empty() {
        md.push_str(&format!(
            "- **Baseline condition**: `{baseline_condition}` (`n={baseline_count}`)\n"
        ));
    } else {
        md.push_str(&format!(
            "- **Baseline condition**: `{baseline_condition}` ({base_params_str}, `n={baseline_count}`)\n"
        ));
    }
    md.push_str(&format!(
        "- **Compared conditions**: `{}`\n",
        comparisons.len()
    ));
    md.push_str(&format_compare_metadata_lines(view));

    for comp in comparisons {
        let params_str = format_condition_params(&comp.params);
        if params_str.is_empty() {
            md.push_str(&format!(
                "\n## Condition {} (n={} vs baseline n={})\n\n",
                comp.condition_index,
                comp.candidate_files.len(),
                baseline_count
            ));
        } else {
            md.push_str(&format!(
                "\n## Condition {} ({params_str}; n={} vs baseline n={})\n\n",
                comp.condition_index,
                comp.candidate_files.len(),
                baseline_count
            ));
        }
        md.push_str(&format_compare_markdown_table(&comp.rows));
        md.push_str(&format!(
            "\nShowing {} of {} matched observables ({} shared).\n",
            comp.rows.len(),
            comp.matched_count,
            comp.total_shared
        ));
    }
    fs::write(path, md).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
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
    let manifest_path = sweep_dir.join(SWEEP_SUMMARY_FILENAME);
    if !manifest_path.try_exists()? {
        bail!(
            "`--all-conditions` requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.",
            sweep_dir.display()
        );
    }
    let manifest_text = read_json_file_bounded(&manifest_path, "sweep manifest")?;
    let manifest: SweepManifest = serde_json::from_str(&manifest_text)
        .with_context(|| format!("Invalid sweep manifest `{}`", manifest_path.display()))?;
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
        let available = manifest
            .conditions
            .iter()
            .map(|c| c.condition_index.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        bail!(
            "baseline condition {baseline_cond_idx} not found in `{}`. Available conditions: [{available}].",
            manifest_path.display()
        );
    };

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
            "Comparing baseline {base_label} (n={}) vs {cand_label} (n={}) across {} matched observables (sort={}):",
            base_ensemble.files.len(),
            comp.candidate_files.len(),
            comp.matched_count,
            args.sort_by.as_str()
        );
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

    let base_files = resolve_summary_json_files(
        &args.baseline,
        "baseline",
        args.baseline_condition,
        args.pool_conditions,
    )?;
    let cand_files = resolve_summary_json_files(
        &args.against,
        "candidate",
        args.against_condition,
        args.pool_conditions,
    )?;

    let base_ensemble = load_ensemble_observables(base_files, "baseline")?;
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

    println!(
        "Comparing baseline (n={}) vs candidate (n={}) across {} shared observables:",
        base_ensemble.files.len(),
        cand_ensemble.files.len(),
        matched_count
    );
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
        write_compare_csv(csv_path, &rows)?;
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
        )?;
        println!("Wrote Comparison Markdown: {}", md_path.display());
    }

    Ok(())
}
