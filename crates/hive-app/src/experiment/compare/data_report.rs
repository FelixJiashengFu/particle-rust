use super::super::*;
use super::exec::ConditionComparison;
use super::text_report::format_condition_params;

pub(in crate::experiment) fn format_optional(value: Option<f64>, decimals: usize) -> String {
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

pub(in crate::experiment) fn write_compare_csv(
    path: &Path,
    rows: &[ObservableComparison],
) -> Result<()> {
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

pub(in crate::experiment) fn write_multi_condition_compare_csv(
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

pub(super) fn write_single_compare_json(
    json_path: &Path,
    baseline_files: &[PathBuf],
    candidate_files: &[PathBuf],
    diagnostics: &ComparisonDiagnostics,
    rows: &[ObservableComparison],
) -> Result<()> {
    let obs_json = comparison_rows_to_json(rows)?;
    let report = json!({
        "baseline_files": baseline_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "candidate_files": candidate_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "baseline_count": baseline_files.len(),
        "candidate_count": candidate_files.len(),
        "compatibility_warnings": diagnostics.compatibility_warnings,
        "baseline_caveats": diagnostics.baseline_caveats,
        "candidate_caveats": diagnostics.candidate_caveats,
        "observables": obs_json,
    });
    write_finite_json_pretty(json_path, &report)
}

pub(super) fn write_multi_condition_compare_json(
    json_path: &Path,
    sweep_dir: &Path,
    baseline_cond_idx: usize,
    baseline_params: &BTreeMap<String, Value>,
    baseline_files: &[PathBuf],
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
    report.insert("baseline_condition".to_string(), json!(baseline_cond_idx));
    report.insert("baseline_params".to_string(), json!(baseline_params));
    report.insert(
        "baseline_files".to_string(),
        json!(baseline_files
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()),
    );
    report.insert("baseline_count".to_string(), json!(baseline_files.len()));
    report.insert("filter".to_string(), json!(args.filter));
    report.insert("sort_by".to_string(), json!(args.sort_by.as_str()));
    if let Some(top) = args.top {
        report.insert("top".to_string(), json!(top));
    }
    report.insert("comparisons".to_string(), Value::Array(comparisons_json));
    write_finite_json_pretty(json_path, &Value::Object(report))
}
