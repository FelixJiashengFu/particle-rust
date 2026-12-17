use super::super::*;
use super::exec::ConditionComparison;

pub(in crate::experiment) struct CompareViewOpts<'a> {
    pub(in crate::experiment) filters: &'a [String],
    pub(in crate::experiment) sort_by: CompareSortBy,
    pub(in crate::experiment) top: Option<usize>,
}

pub(in crate::experiment) fn format_condition_params(params: &BTreeMap<String, Value>) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(in crate::experiment) fn print_compare_table(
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

pub(super) fn print_all_conditions_tables(
    baseline_cond_idx: usize,
    baseline_params: &BTreeMap<String, Value>,
    baseline_count: usize,
    comparisons: &[ConditionComparison],
    sort_by: CompareSortBy,
    show_footer: bool,
) {
    let base_params_str = format_condition_params(baseline_params);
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
            baseline_count,
            comp.candidate_files.len(),
            comp.matched_count,
            sort_by.as_str()
        );
        print_compare_table(
            &comp.rows,
            comp.matched_count,
            comp.total_shared,
            show_footer,
        );
    }
}

pub(in crate::experiment) fn format_compare_markdown_table(
    rows: &[ObservableComparison],
) -> String {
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

pub(in crate::experiment) fn format_compare_metadata_lines(view: &CompareViewOpts<'_>) -> String {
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

pub(in crate::experiment) fn write_compare_markdown(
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

pub(in crate::experiment) fn write_multi_condition_compare_markdown(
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
