use super::*;

mod exec;

#[cfg(test)]
pub(super) use exec::matches_filter_pattern;
pub(super) use exec::{
    comparison_rows_to_json, filter_sort_truncate_rows, load_ensemble_observables,
    ConditionComparison,
};

pub(super) fn cmd_compare_all_conditions(args: CompareArgs) -> Result<()> {
    let sweep_dir = exec::validate_all_conditions_args(&args)?;
    let (manifest_path, manifest) = load_required_sweep_manifest(sweep_dir, "`--all-conditions`")?;
    let ids = validate_unique_condition_ids(&manifest, &manifest_path, None)?;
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
        let available = format_available_conditions(&manifest, false);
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

    let comparisons =
        exec::build_condition_comparisons(sweep_dir, &base_ensemble, &other_conditions, &args)?;
    exec::print_all_conditions_comparisons(
        base_manifest_cond,
        base_ensemble.files.len(),
        &comparisons,
        &args,
    );

    if let Some(json_path) = &args.out_json {
        exec::write_all_conditions_json(
            json_path,
            sweep_dir,
            base_manifest_cond,
            &base_ensemble.files,
            &comparisons,
            &args,
        )?;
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
