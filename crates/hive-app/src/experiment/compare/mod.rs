use super::*;

mod data_report;
mod exec;
mod text_report;

#[cfg(test)]
pub(super) use data_report::comparison_rows_to_json;
#[cfg(test)]
pub(super) use exec::{filter_sort_truncate_rows, matches_filter_pattern};

pub(super) use data_report::write_compare_csv;
use data_report::{
    write_multi_condition_compare_csv, write_multi_condition_compare_json,
    write_single_compare_json,
};
#[cfg(not(test))]
use exec::filter_sort_truncate_rows;
pub(super) use exec::load_ensemble_observables;
use exec::{execute_all_condition_comparisons, validate_all_conditions_args};
use text_report::{
    print_all_conditions_tables, print_compare_table, write_compare_markdown,
    write_multi_condition_compare_markdown, CompareViewOpts,
};

pub(super) fn cmd_compare_all_conditions(args: CompareArgs) -> Result<()> {
    let sweep_dir = validate_all_conditions_args(&args)?;
    let (manifest_path, manifest, ids) = load_sweep_manifest_bounded(sweep_dir, None)?;
    if ids.len() < 2 {
        bail!(
            "`--all-conditions` requires at least 2 conditions in `{}`, found {}.",
            manifest_path.display(),
            ids.len()
        );
    }

    let baseline_cond_idx = args.baseline_condition.unwrap_or(0);
    let base_manifest_cond = find_manifest_condition(&manifest, baseline_cond_idx).map_err(|_| {
        let available = format_available_conditions(&manifest, false);
        anyhow::anyhow!(
            "baseline condition {baseline_cond_idx} not found in `{}`. Available conditions: [{available}].",
            manifest_path.display()
        )
    })?;

    let (base_ensemble, comparisons) =
        execute_all_condition_comparisons(sweep_dir, &manifest, baseline_cond_idx, &args)?;

    print_all_conditions_tables(
        baseline_cond_idx,
        &base_manifest_cond.params,
        base_ensemble.files.len(),
        &comparisons,
        args.sort_by,
        args.top.is_some(),
    );

    if let Some(json_path) = &args.out_json {
        write_multi_condition_compare_json(
            json_path,
            sweep_dir,
            baseline_cond_idx,
            &base_manifest_cond.params,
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
    print_compare_table(&rows, matched_count, total_shared, args.top.is_some());

    if let Some(json_path) = &args.out_json {
        write_single_compare_json(
            json_path,
            &base_ensemble.files,
            &cand_ensemble.files,
            &diagnostics,
            &rows,
        )?;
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
