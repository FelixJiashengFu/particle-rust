use std::fmt::Write as FmtWrite;

use super::compare::ConditionComparison;
use super::*;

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

fn format_stat_display(value: Option<f64>, decimals: usize, missing: &str) -> String {
    match value {
        Some(v) if v != 0.0 && v.abs() < 10f64.powi(-(decimals as i32)) => {
            format!("{v:.2e}")
        }
        Some(v) => format!("{v:.decimals$}"),
        None => missing.to_string(),
    }
}

fn format_mean_sem(mean: f64, sem: Option<f64>, missing: &str) -> String {
    match sem {
        Some(v) => format!("{mean:.4} ± {v:.4}"),
        None => format!("{mean:.4} ± {missing}"),
    }
}

/// Parameters have single precision. Shown as such, 0.004 does not become 0.004000000189989805.
pub(super) fn format_condition_params(params: &BTreeMap<String, Value>) -> String {
    let number = |v: &Value| match v.as_f64() {
        Some(value) => (value as f32).to_string(),
        None => v.to_string(),
    };
    params
        .iter()
        .map(|(k, v)| format!("{k}={}", number(v)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn write_csv_row<W: Write>(
    w: &mut W,
    prefix: Option<(usize, &str)>,
    r: &ObservableComparison,
    stat_decimals: usize,
    compat_count: usize,
    caveat_count: usize,
    summary_cell: &str,
) -> Result<()> {
    if let Some((cond_idx, params_cell)) = prefix {
        write!(w, "{cond_idx},{params_cell},")?;
    }
    let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
    let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
    writeln!(
        w,
        "{},{},{:.8},{},{},{},{:.8},{},{},{:.8},{},{},{},{},{},{},{},{},{},{},{},{},{}",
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
        format_optional(r.welch_df, stat_decimals),
        format_optional(r.p_value, stat_decimals),
        format_optional(r.fdr_q_value, stat_decimals),
        r.observable_tier.as_str(),
        compat_count,
        caveat_count,
        summary_cell
    )?;
    Ok(())
}

pub(super) fn write_compare_csv(
    path: &Path,
    rows: &[ObservableComparison],
    diagnostics: &ComparisonDiagnostics,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier,compatibility_warning_count,caveat_warning_count,diagnostics_summary"
    )?;
    let compat_count = diagnostics.compatibility_warnings.len();
    let caveat_count = diagnostics.caveat_warnings.len();
    let summary_cell = format_csv_field(&diagnostics.diagnostics_summary());
    for r in rows {
        write_csv_row(
            &mut w,
            None,
            r,
            6,
            compat_count,
            caveat_count,
            &summary_cell,
        )?;
    }
    w.flush()?;
    Ok(())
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
        "condition_index,condition_params,observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier,compatibility_warning_count,caveat_warning_count,diagnostics_summary"
    )?;
    for comp in comparisons {
        let params_cell = format_csv_field(&format_condition_params(&comp.params));
        let compat_count = comp.diagnostics.compatibility_warnings.len();
        let caveat_count = comp.diagnostics.caveat_warnings.len();
        let summary_cell = format_csv_field(&comp.diagnostics.diagnostics_summary());
        for r in &comp.rows {
            write_csv_row(
                &mut w,
                Some((comp.condition_index, &params_cell)),
                r,
                8,
                compat_count,
                caveat_count,
                &summary_cell,
            )?;
        }
    }
    w.flush()?;
    Ok(())
}

pub(super) fn format_compare_table(
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    show_footer: bool,
) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<42} {:>22} {:>22} {:>13} {:>10} {:>12} {:>10} {:>10} {:>10} {:>11} {:<25} {:<18}",
        "OBSERVABLE",
        "BASELINE (mean±sem)",
        "CANDIDATE (mean±sem)",
        "DELTA",
        "REL %",
        "COMB SEM",
        "Z-SCORE",
        "WELCH_DF",
        "P_VALUE",
        "FDR_Q_VALUE",
        "OBSERVABLE_TIER",
        "SEM SRC (base/cand)"
    );
    let _ = writeln!(out, "{}", "-".repeat(216));
    for r in rows {
        let base_str = format_mean_sem(r.baseline.mean, r.baseline.sem, "n/a");
        let cand_str = format_mean_sem(r.candidate.mean, r.candidate.sem, "n/a");
        let rel_str = r
            .rel_delta
            .map(|v| format!("{:+.2}%", v * 100.0))
            .unwrap_or_else(|| "n/a".into());
        let z_str = r
            .z_score
            .map(|v| format!("{v:+.2}"))
            .unwrap_or_else(|| "n/a".into());
        let df_str = format_stat_display(r.welch_df, 2, "n/a");
        let p_str = format_stat_display(r.p_value, 4, "n/a");
        let q_str = format_stat_display(r.fdr_q_value, 4, "n/a");
        let _ = writeln!(
            out,
            "{:<42} {:>22} {:>22} {:>+13.4} {:>10} {:>12} {:>10} {:>10} {:>10} {:>11} {:<25} {}/{}",
            r.observable,
            base_str,
            cand_str,
            r.delta,
            rel_str,
            r.combined_sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into()),
            z_str,
            df_str,
            p_str,
            q_str,
            r.observable_tier.as_str(),
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str(),
        );
    }
    if show_footer {
        if matched_count < total_shared {
            let _ = writeln!(
                out,
                "Showing {} of {} matched observables ({} total shared).",
                rows.len(),
                matched_count,
                total_shared
            );
        } else {
            let _ = writeln!(
                out,
                "Showing {} of {} matched observables.",
                rows.len(),
                matched_count
            );
        }
    }
    out
}

pub(super) fn print_compare_table(
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    show_footer: bool,
) {
    print!(
        "{}",
        format_compare_table(rows, matched_count, total_shared, show_footer)
    );
}

pub(super) fn format_diagnostics_terminal(diagnostics: &ComparisonDiagnostics) -> String {
    let mut out = String::new();
    let compat_n = diagnostics.compatibility_warnings.len();
    let caveat_n = diagnostics.caveat_warnings.len();
    if compat_n == 0 && caveat_n == 0 {
        let _ = writeln!(
            out,
            "Diagnostics and Caveats: clean (0 compatibility warnings, 0 caveat warnings; baseline canonical={}, candidate canonical={}).",
            diagnostics.baseline_caveats.canonical_fluctuations,
            diagnostics.candidate_caveats.canonical_fluctuations
        );
        return out;
    }
    let _ = writeln!(
        out,
        "Diagnostics and Caveats ({compat_n} compatibility warning(s), {caveat_n} caveat warning(s)):"
    );
    for w in &diagnostics.compatibility_warnings {
        let _ = writeln!(out, "  - [{}] {}", w.code, w.message);
    }
    for msg in &diagnostics.caveat_warnings {
        let _ = writeln!(out, "  - [caveat] {msg}");
    }
    out
}

pub(super) fn print_diagnostics_terminal(diagnostics: &ComparisonDiagnostics) {
    print!("{}", format_diagnostics_terminal(diagnostics));
}

pub(super) fn format_compare_markdown_table(rows: &[ObservableComparison]) -> String {
    let mut md = String::from(
        "| observable | baseline (mean ± SEM) | candidate (mean ± SEM) | delta | rel % | comb SEM | z-score | welch_df | p_value | fdr_q_value | observable_tier | SEM source |\n\
         |:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|:---|\n",
    );
    for r in rows {
        let base_str = format_mean_sem(r.baseline.mean, r.baseline.sem, "—");
        let cand_str = format_mean_sem(r.candidate.mean, r.candidate.sem, "—");
        let rel_str = r
            .rel_delta
            .map(|v| format!("{:+.2}%", v * 100.0))
            .unwrap_or_else(|| "—".into());
        let comb_str = r
            .combined_sem
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".into());
        let z_str = r
            .z_score
            .map(|v| format!("{v:+.2}"))
            .unwrap_or_else(|| "—".into());
        let df_str = format_stat_display(r.welch_df, 2, "—");
        let p_str = format_stat_display(r.p_value, 4, "—");
        let q_str = format_stat_display(r.fdr_q_value, 4, "—");
        let _ = writeln!(
            md,
            "| `{}` | {} | {} | {:+.4} | {} | {} | {} | {} | {} | {} | `{}` | {}/{} |",
            r.observable,
            base_str,
            cand_str,
            r.delta,
            rel_str,
            comb_str,
            z_str,
            df_str,
            p_str,
            q_str,
            r.observable_tier.as_str(),
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str()
        );
    }
    md
}

fn format_caveat_summary_line(label: &str, caveats: &CaveatsSummary) -> String {
    let omitted = if caveats.omitted_observables.is_empty() {
        "none".to_string()
    } else {
        caveats.omitted_observables.join(", ")
    };
    format!(
        "- **{label} caveats**: runs=`{}`, canonical_fluctuations=`{}`, non_canonical_runs=`{}`, runs_with_drift=`{}`, omitted_observables=`{}`, missing_caveats_runs=`{}`\n",
        caveats.total_runs,
        caveats.canonical_fluctuations,
        caveats.non_canonical_runs,
        caveats.runs_with_drift,
        omitted,
        caveats.missing_caveats_runs
    )
}

pub(super) fn format_diagnostics_markdown(
    diagnostics: &ComparisonDiagnostics,
    heading_prefix: &str,
) -> String {
    let mut md = format!("{heading_prefix} Diagnostics and Caveats\n\n");
    md.push_str(&format_caveat_summary_line(
        "Baseline",
        &diagnostics.baseline_caveats,
    ));
    md.push_str(&format_caveat_summary_line(
        "Candidate",
        &diagnostics.candidate_caveats,
    ));

    if diagnostics.compatibility_warnings.is_empty() {
        md.push_str("- **Compatibility warnings**: none\n");
    } else {
        let _ = writeln!(
            md,
            "- **Compatibility warnings** (`{}`):",
            diagnostics.compatibility_warnings.len()
        );
        for w in &diagnostics.compatibility_warnings {
            let _ = writeln!(
                md,
                "  - `{}` ({}/{}): {}",
                w.code, w.scope, w.field, w.message
            );
        }
    }

    if diagnostics.caveat_warnings.is_empty() {
        md.push_str("- **Caveat warnings**: none\n");
    } else {
        let _ = writeln!(
            md,
            "- **Caveat warnings** (`{}`):",
            diagnostics.caveat_warnings.len()
        );
        for msg in &diagnostics.caveat_warnings {
            let _ = writeln!(md, "  - {msg}");
        }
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

#[allow(clippy::too_many_arguments)]
pub(super) fn write_compare_markdown(
    path: &Path,
    baseline_count: usize,
    candidate_count: usize,
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    view: &CompareViewOpts<'_>,
    diagnostics: &ComparisonDiagnostics,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut md = String::new();
    md.push_str("# Observable Comparison\n\n");
    md.push_str(&format!(
        "- **Runs**: baseline `n={baseline_count}` vs candidate `n={candidate_count}`\n"
    ));
    md.push_str(&format_compare_metadata_lines(view));
    md.push('\n');
    md.push_str(&format_diagnostics_markdown(diagnostics, "##"));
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
        md.push_str(&format_diagnostics_markdown(&comp.diagnostics, "###"));
        md.push('\n');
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
