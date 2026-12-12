use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use hive_analytics::{
    compare_ensembles, extract_blocked_thermo_sems, extract_numeric_observables,
    ObservableComparison,
};
use serde_json::{json, Value};

use crate::cli::CompareArgs;
use crate::export_helpers::save_summary_json;

use super::manifest::{resolve_summary_json_files, CompareInputFile};
use super::{ensure_parent_dir, read_json_file_bounded};

pub(super) struct EnsembleInput {
    pub(super) files: Vec<PathBuf>,
    pub(super) observables: BTreeMap<String, Vec<f64>>,
    pub(super) blocked_sems: BTreeMap<String, Vec<f64>>,
}

pub(super) fn load_ensemble_observables(
    files: Vec<CompareInputFile>,
    label: &str,
) -> Result<EnsembleInput> {
    let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut blocked_sems: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut valid_files = Vec::new();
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
    })
}

fn format_optional(value: Option<f64>, decimals: usize) -> String {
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

fn write_compare_csv(path: &Path, rows: &[ObservableComparison]) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source"
    )?;
    for r in rows {
        let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
        let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
        writeln!(
            w,
            "{},{},{:.8},{:.8},{},{},{:.8},{:.8},{},{:.8},{},{},{},{},{},{}",
            r.observable,
            r.baseline.n,
            r.baseline.mean,
            r.baseline.std,
            format_optional(r.baseline.sem, 8),
            r.candidate.n,
            r.candidate.mean,
            r.candidate.std,
            format_optional(r.candidate.sem, 8),
            r.delta,
            rel,
            format_optional(r.combined_sem, 8),
            z,
            r.sem_source(),
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str()
        )?;
    }
    w.flush()?;
    Ok(())
}

fn print_comparison_table(base_count: usize, cand_count: usize, rows: &[ObservableComparison]) {
    println!(
        "Comparing baseline (n={base_count}) vs candidate (n={cand_count}) across {} shared observables:",
        rows.len()
    );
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
                r.candidate_sem_source.as_str()
            )
        );
    }
}

fn write_comparison_json(
    path: &Path,
    base_files: &[PathBuf],
    cand_files: &[PathBuf],
    rows: &[ObservableComparison],
) -> Result<()> {
    let obs_json: Vec<Value> = rows
        .iter()
        .map(|r| {
            json!({
                "observable": r.observable,
                "baseline": r.baseline,
                "candidate": r.candidate,
                "delta": r.delta,
                "rel_delta": r.rel_delta,
                "combined_sem": r.combined_sem,
                "z_score": r.z_score,
                "sem_source": r.sem_source(),
                "baseline_sem_source": r.baseline_sem_source,
                "candidate_sem_source": r.candidate_sem_source,
            })
        })
        .collect();
    let report = json!({
        "baseline_files": base_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "candidate_files": cand_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
        "baseline_count": base_files.len(),
        "candidate_count": cand_files.len(),
        "observables": obs_json,
    });
    save_summary_json(path, &report)
}

/// Executes the `compare` subcommand.
pub fn cmd_compare(args: CompareArgs) -> Result<()> {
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

    let baseline = load_ensemble_observables(base_files, "baseline")?;
    let candidate = load_ensemble_observables(cand_files, "candidate")?;

    let rows = compare_ensembles(
        &baseline.observables,
        &baseline.blocked_sems,
        &candidate.observables,
        &candidate.blocked_sems,
    )?;
    if rows.is_empty() {
        bail!("No shared numeric observables found between baseline and candidate summaries.");
    }

    print_comparison_table(baseline.files.len(), candidate.files.len(), &rows);

    if let Some(json_path) = &args.out_json {
        write_comparison_json(json_path, &baseline.files, &candidate.files, &rows)?;
        println!("Wrote Comparison JSON: {}", json_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        write_compare_csv(csv_path, &rows)?;
        println!("Wrote Comparison CSV: {}", csv_path.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use crate::cli::{AnalysisWindowArgs, BackendChoice, SweepArgs};
    use crate::experiment::{cmd_sweep, MAX_SUMMARY_JSON_BYTES};

    use super::*;

    #[test]
    fn sweep_and_compare_end_to_end_cpu() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_compare_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");
        let base_dir = tmp_root.join("base");
        let cand_dir = tmp_root.join("cand");
        let diff_json = tmp_root.join("diff.json");
        let diff_csv = tmp_root.join("diff.csv");

        // 2 values x 2 seeds = 4 runs on CPU
        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec!["simulation.targetVelocity=1.0,4.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 20,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep");

        assert!(sweep_dir.join("run_c000_s1.json").is_file());
        assert!(sweep_dir.join("run_c000_s2.json").is_file());
        assert!(sweep_dir.join("run_c001_s1.json").is_file());
        assert!(sweep_dir.join("run_c001_s2.json").is_file());
        assert!(sweep_dir.join("sweep_summary.json").is_file());
        assert!(sweep_dir.join("sweep_table.csv").is_file());

        let summary_val: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("sweep_summary.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(summary_val["total_runs"], 4);
        assert_eq!(summary_val["conditions"].as_array().unwrap().len(), 2);
        let cond0_obs = summary_val["conditions"][0]["observables"]
            .as_object()
            .unwrap();
        for expected_obs in [
            "statistics.diffusion.d",
            "statistics.diffusion.alpha",
            "density_profile.segregation",
            "velocity_histogram.mean_speed",
            "velocity_histogram.rms_speed",
            "order_history.latest.value",
            "order_parameters.psi6_local_mean",
            "order_parameters.mean_neighbors",
        ] {
            assert!(
                cond0_obs.contains_key(expected_obs),
                "sweep_summary.json missing observable `{expected_obs}`"
            );
        }

        let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
        let csv_lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(csv_lines.len(), 3); // header + 2 conditions
        let header_cols: Vec<&str> = csv_lines[0].split(',').collect();
        let row0_cols: Vec<&str> = csv_lines[1].split(',').collect();
        for expected_col in [
            "statistics.diffusion.d_mean",
            "statistics.diffusion.alpha_mean",
            "density_profile.segregation_mean",
            "velocity_histogram.mean_speed_mean",
            "velocity_histogram.rms_speed_mean",
            "order_history.latest.value_mean",
        ] {
            let col_idx = header_cols
                .iter()
                .position(|&h| h == expected_col)
                .unwrap_or_else(|| panic!("sweep_table.csv missing column `{expected_col}`"));
            assert!(
                !row0_cols[col_idx].is_empty(),
                "sweep_table.csv column `{expected_col}` should be non-empty"
            );
        }

        // Copy condition 0 runs to base_dir and condition 1 runs to cand_dir, then run compare
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();
        fs::copy(
            sweep_dir.join("run_c000_s1.json"),
            base_dir.join("run_c000_s1.json"),
        )
        .unwrap();
        fs::copy(
            sweep_dir.join("run_c000_s2.json"),
            base_dir.join("run_c000_s2.json"),
        )
        .unwrap();
        fs::copy(
            sweep_dir.join("run_c001_s1.json"),
            cand_dir.join("run_c001_s1.json"),
        )
        .unwrap();
        fs::copy(
            sweep_dir.join("run_c001_s2.json"),
            cand_dir.join("run_c001_s2.json"),
        )
        .unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![base_dir],
            against: vec![cand_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(diff_json.clone()),
            out_csv: Some(diff_csv.clone()),
        })
        .expect("cmd_compare");

        let cmp_val: Value =
            serde_json::from_str(&fs::read_to_string(&diff_json).unwrap()).unwrap();
        assert_eq!(cmp_val["baseline_count"], 2);
        assert_eq!(cmp_val["candidate_count"], 2);
        let obs = cmp_val["observables"].as_array().unwrap();
        let obs_names: BTreeSet<&str> = obs
            .iter()
            .filter_map(|o| o["observable"].as_str())
            .collect();
        for required in [
            "thermodynamics.temperature",
            "statistics.diffusion.d",
            "density_profile.segregation",
            "velocity_histogram.mean_speed",
            "velocity_histogram.rms_speed",
            "order_history.latest.value",
            "order_parameters.psi4_global",
            "order_parameters.psi6_global",
            "order_parameters.q4_global",
            "order_parameters.q6_global",
            "order_parameters.psi4_local_mean",
            "order_parameters.psi6_local_mean",
            "order_parameters.q4_local_mean",
            "order_parameters.q6_local_mean",
            "order_parameters.cutoff_used",
            "order_parameters.qualified_fraction",
            "order_parameters.mean_neighbors",
            "materials.pair_count",
        ] {
            assert!(
                obs_names.contains(required),
                "compare missing observable `{required}`"
            );
        }
        for forbidden in [
            "density_profile.axis",
            "density_profile.bins",
            "density_profile.species_count",
            "velocity_histogram.bins",
            "order_history.latest.time",
            "statistics.msd_fit_skip",
            "statistics.equilibration_discard",
            "materials.species_a",
            "materials.species_b",
            "materials.axis_min",
            "materials.axis_length",
            "materials.species_a_id",
            "materials.species_b_id",
            "materials.cutoff",
            "materials.bins",
        ] {
            assert!(
                !obs_names.contains(forbidden),
                "compare should exclude non-observable metadata `{forbidden}`"
            );
        }
        assert!(diff_csv.is_file());

        // Multi-condition sweep directory without condition flags must fail fast with condition list.
        let unpooled_err = cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .unwrap_err();
        let unpooled_msg = unpooled_err.to_string();
        assert!(
            unpooled_msg.contains("0")
                && unpooled_msg.contains("1")
                && unpooled_msg.contains("--baseline-condition")
                && unpooled_msg.contains("--against-condition")
                && unpooled_msg.contains("--pool-conditions"),
            "unexpected multi-condition rejection message: {unpooled_msg}"
        );

        // Selecting condition 0 vs condition 1 directly on sweep_dir must match manually separated dirs.
        let cond_diff_json = tmp_root.join("cond_diff.json");
        let cond_diff_csv = tmp_root.join("cond_diff.csv");
        cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: Some(0),
            against_condition: Some(1),
            pool_conditions: false,
            out_json: Some(cond_diff_json.clone()),
            out_csv: Some(cond_diff_csv.clone()),
        })
        .expect("cmd_compare with --baseline-condition 0 --against-condition 1");
        let cond_cmp_val: Value =
            serde_json::from_str(&fs::read_to_string(&cond_diff_json).unwrap()).unwrap();
        assert_eq!(cond_cmp_val["baseline_count"], 2);
        assert_eq!(cond_cmp_val["candidate_count"], 2);
        assert_eq!(cond_cmp_val["observables"], cmp_val["observables"]);
        for row in cond_cmp_val["observables"].as_array().unwrap() {
            assert_eq!(row["sem_source"], "ensemble");
        }
        assert!(cond_diff_csv.is_file());
        let cond_csv_text = fs::read_to_string(&cond_diff_csv).unwrap();
        assert!(
            cond_csv_text
                .lines()
                .next()
                .unwrap()
                .ends_with(",sem_source,baseline_sem_source,candidate_sem_source"),
            "CSV header should include sem_source"
        );
        assert!(cond_csv_text.contains("density_profile.segregation,"));
        assert!(cond_csv_text.contains("velocity_histogram.mean_speed,"));
        assert!(cond_csv_text.contains("velocity_histogram.rms_speed,"));
        assert!(cond_csv_text.contains("order_history.latest.value,"));

        // Invalid condition index must fail with available condition indices.
        let bad_cond_err = cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: Some(9),
            against_condition: Some(1),
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .unwrap_err();
        let bad_cond_msg = bad_cond_err.to_string();
        assert!(
            bad_cond_msg.contains("9") && bad_cond_msg.contains("0") && bad_cond_msg.contains("1"),
            "unexpected invalid condition error: {bad_cond_msg}"
        );

        // Explicit --pool-conditions allows pooling all runs in a multi-condition sweep directory.
        let pooled_json = tmp_root.join("pooled_diff.json");
        cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: true,
            out_json: Some(pooled_json.clone()),
            out_csv: None,
        })
        .expect("cmd_compare with --pool-conditions");
        let pooled_val: Value =
            serde_json::from_str(&fs::read_to_string(&pooled_json).unwrap()).unwrap();
        assert_eq!(pooled_val["baseline_count"], 4);
        assert_eq!(pooled_val["candidate_count"], 4);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_maintains_backward_compatibility_with_legacy_summary_json() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_legacy_compare_compat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let legacy_path = tmp_root.join("legacy.json");
        let v2_path = tmp_root.join("v2.json");
        let out_json = tmp_root.join("diff.json");

        let legacy = json!({
            "name": "legacy_run",
            "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
            "order_parameters": { "psi6_global": 0.25 },
            "statistics": { "number_density": 0.4, "equilibration_discard": 0.2, "msd_fit_skip": 0.3 },
            "clusters": { "num_clusters": 2 }
        });
        let v2 = json!({
            "schema_version": "2.0.0",
            "name": "v2_run",
            "thermodynamics": { "temperature": 1.5, "pressure": 0.7 },
            "order_parameters": { "psi6_global": 0.35, "psi6_local_mean": 0.4 },
            "density_profile": { "axis": 0, "bins": 40, "segregation": 0.2, "species_count": 2 },
            "velocity_histogram": { "mean_speed": 1.2, "rms_speed": 1.4, "bins": 32 },
            "order_history": { "metric": "psi6", "samples_recorded": 5, "latest": { "time": 1.0, "value": 0.35 } },
            "statistics": { "number_density": 0.4, "equilibration_discard": 0.2, "msd_fit_skip": 0.3 },
            "clusters": { "num_clusters": 3 }
        });

        fs::write(&legacy_path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();
        fs::write(&v2_path, serde_json::to_string_pretty(&v2).unwrap()).unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![legacy_path],
            against: vec![v2_path],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(out_json.clone()),
            out_csv: None,
        })
        .expect("compare legacy vs v2");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let obs_names: BTreeSet<&str> = cmp_val["observables"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|o| o["observable"].as_str())
            .collect();
        assert!(obs_names.contains("thermodynamics.temperature"));
        assert!(obs_names.contains("order_parameters.psi6_global"));
        assert!(obs_names.contains("clusters.num_clusters"));
        assert!(!obs_names.contains("statistics.msd_fit_skip"));

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_single_run_uses_blocked_sem_fallback_and_validates_sems() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_compare_blocked_sem_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let run_a_path = tmp_root.join("run_a.json");
        let run_b_path = tmp_root.join("run_b.json");
        let out_json = tmp_root.join("single_diff.json");
        let out_csv = tmp_root.join("single_diff.csv");

        let run_a = json!({
            "schema_version": "2.0.0",
            "name": "run_a",
            "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
            "density_profile": { "axis": 0, "bins": 32, "segregation": 0.15, "species_count": 2 },
            "velocity_histogram": { "mean_speed": 1.1, "rms_speed": 1.3, "bins": 24 },
            "order_history": { "metric": "psi6", "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.42 } },
            "statistics": {
                "number_density": 0.5,
                "thermo": {
                    "temperature": { "n": 20, "mean": 1.0, "std": 0.2, "sem": 0.03 },
                    "pressure": { "n": 20, "mean": 0.5, "std": 0.1, "sem": -0.05 }
                }
            }
        });
        let run_b = json!({
            "schema_version": "2.0.0",
            "name": "run_b",
            "thermodynamics": { "temperature": 1.6, "pressure": 0.9 },
            "density_profile": { "axis": 0, "bins": 32, "segregation": 0.35, "species_count": 2 },
            "velocity_histogram": { "mean_speed": 1.5, "rms_speed": 1.8, "bins": 24 },
            "order_history": { "metric": "psi6", "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.61 } },
            "statistics": {
                "number_density": 0.5,
                "thermo": {
                    "temperature": { "n": 20, "mean": 1.6, "std": 0.25, "sem": 0.04 },
                    "pressure": { "n": 20, "mean": 0.9, "std": 0.12, "sem": -0.02 }
                }
            }
        });

        fs::write(&run_a_path, serde_json::to_string_pretty(&run_a).unwrap()).unwrap();
        fs::write(&run_b_path, serde_json::to_string_pretty(&run_b).unwrap()).unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![run_a_path.clone()],
            against: vec![run_b_path.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(out_json.clone()),
            out_csv: Some(out_csv.clone()),
        })
        .expect("compare two single v2.0.0 runs");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let obs = cmp_val["observables"].as_array().unwrap();

        let temp_row = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.temperature.mean")
            .expect("temperature mean row");
        assert_eq!(temp_row["sem_source"], "blocked_single_run");
        assert!((temp_row["baseline"]["sem"].as_f64().unwrap() - 0.03).abs() < 1e-12);
        assert!((temp_row["candidate"]["sem"].as_f64().unwrap() - 0.04).abs() < 1e-12);
        // combined_sem = sqrt(0.03^2 + 0.04^2) = 0.05; delta = 0.6; z_score = 12.0
        assert!((temp_row["combined_sem"].as_f64().unwrap() - 0.05).abs() < 1e-12);
        assert!((temp_row["z_score"].as_f64().unwrap() - 12.0).abs() < 1e-9);

        // Negative blocked SEMs must not be substituted.
        let pressure_row = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.pressure.mean")
            .expect("pressure mean row");
        assert_eq!(pressure_row["sem_source"], "unavailable");
        assert!(pressure_row["combined_sem"].is_null());
        assert!(pressure_row["z_score"].is_null());

        // Single-run observables without a blocked SEM have unavailable uncertainty.
        for key in [
            "density_profile.segregation",
            "velocity_histogram.mean_speed",
            "velocity_histogram.rms_speed",
            "order_history.latest.value",
        ] {
            let row = obs
                .iter()
                .find(|o| o["observable"] == key)
                .unwrap_or_else(|| panic!("missing observable `{key}`"));
            assert_eq!(row["sem_source"], "unavailable");
        }

        // CSV output must carry sem_source and computed z_score for temperature mean.
        let csv_text = fs::read_to_string(&out_csv).unwrap();
        let temp_csv_line = csv_text
            .lines()
            .find(|l| l.starts_with("statistics.thermo.temperature.mean,"))
            .expect("temperature mean CSV line");
        assert!(
            temp_csv_line.ends_with(
                ",0.05000000,12.000000,blocked_single_run,blocked_single_run,blocked_single_run"
            ),
            "unexpected temperature mean CSV row: {temp_csv_line}"
        );

        // The sides can use different uncertainty estimators. Missing uncertainty on
        // one side must never turn the other side's SEM into a comparison z-score.
        let compare = |against: Vec<PathBuf>| {
            cmd_compare(CompareArgs {
                baseline: vec![run_a_path.clone()],
                against,
                baseline_condition: None,
                against_condition: None,
                pool_conditions: false,
                out_json: Some(out_json.clone()),
                out_csv: None,
            })
            .unwrap();
            let report: Value = serde_json::from_slice(&fs::read(&out_json).unwrap()).unwrap();
            report["observables"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["observable"] == "statistics.thermo.temperature.mean")
                .unwrap()
                .clone()
        };
        let change_sem = |sem: Value| {
            let mut run = run_b.clone();
            run["statistics"]["thermo"]["temperature"]["sem"] = sem;
            fs::write(&run_b_path, serde_json::to_vec(&run).unwrap()).unwrap();
        };
        change_sem(Value::Null);
        let missing = compare(vec![run_b_path.clone()]);
        assert_eq!(missing["baseline_sem_source"], "blocked_single_run");
        assert_eq!(missing["candidate_sem_source"], "unavailable");
        assert_eq!(missing["sem_source"], "mixed");
        assert!(missing["candidate"]["sem"].is_null());
        assert!(missing["combined_sem"].is_null());
        assert!(missing["z_score"].is_null());
        change_sem(json!(0.0));
        let zero = compare(vec![run_b_path.clone()]);
        assert_eq!(zero["candidate"]["sem"], 0.0);
        assert_eq!(zero["combined_sem"], 0.03);
        assert_eq!(zero["candidate_sem_source"], "blocked_single_run");
        let other = tmp_root.join("replicate.json");
        let mut replicate = run_b.clone();
        replicate["statistics"]["thermo"]["temperature"]["mean"] = json!(2.0);
        fs::write(&other, serde_json::to_vec(&replicate).unwrap()).unwrap();
        let mixed = compare(vec![run_b_path.clone(), other]);
        assert_eq!(mixed["candidate_sem_source"], "ensemble");
        assert_eq!(mixed["baseline_sem_source"], "blocked_single_run");
        assert_eq!(mixed["sem_source"], "mixed");
        assert!((mixed["candidate"]["sem"].as_f64().unwrap() - 0.2).abs() < 1e-10);

        // Requesting a condition index on an explicit file must error clearly.
        let file_cond_err = cmd_compare(CompareArgs {
            baseline: vec![run_a_path],
            against: vec![run_b_path],
            baseline_condition: Some(0),
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .unwrap_err();
        assert!(file_cond_err
            .to_string()
            .contains("requires a sweep directory"));

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_enforces_bounded_json_reads_and_regular_files() {
        let root =
            std::env::temp_dir().join(format!("hive_compare_bounded_json_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let valid_path = root.join("valid.json");
        fs::write(&valid_path, r#"{"thermodynamics":{"temperature":1.5}}"#).unwrap();

        // 1. Valid summary JSON file succeeds.
        let text = read_json_file_bounded(&valid_path, "baseline").expect("valid summary JSON");
        assert!(text.contains("temperature"));
        let resolved =
            resolve_summary_json_files(std::slice::from_ref(&valid_path), "baseline", None, false)
                .expect("resolve valid file");
        let loaded = load_ensemble_observables(resolved, "baseline").expect("load valid file");
        assert_eq!(loaded.files, vec![valid_path.clone()]);

        // 2. Oversized summary JSON file (> MAX_SUMMARY_JSON_BYTES) is rejected cleanly.
        let oversized_path = root.join("oversized.json");
        let oversized_bytes = vec![b' '; MAX_SUMMARY_JSON_BYTES + 1];
        fs::write(&oversized_path, &oversized_bytes).unwrap();

        let read_err = read_json_file_bounded(&oversized_path, "baseline")
            .expect_err("oversized JSON should be rejected");
        assert!(
            read_err
                .to_string()
                .contains("exceeds maximum allowed size"),
            "unexpected oversized read error: {read_err:#}"
        );

        let compare_err = cmd_compare(CompareArgs {
            baseline: vec![oversized_path.clone()],
            against: vec![valid_path.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .expect_err("cmd_compare should reject oversized summary JSON");
        assert!(
            compare_err
                .to_string()
                .contains("exceeds maximum allowed size"),
            "unexpected oversized compare error: {compare_err:#}"
        );

        // 3. Oversized sweep_summary.json manifest is also rejected cleanly.
        let sweep_dir = root.join("oversized_sweep");
        fs::create_dir_all(&sweep_dir).unwrap();
        fs::write(sweep_dir.join("sweep_summary.json"), &oversized_bytes).unwrap();
        let manifest_err =
            resolve_summary_json_files(std::slice::from_ref(&sweep_dir), "baseline", None, false)
                .expect_err("oversized sweep manifest should be rejected");
        assert!(
            manifest_err
                .to_string()
                .contains("exceeds maximum allowed size"),
            "unexpected oversized manifest error: {manifest_err:#}"
        );

        // 4. Non-regular path (e.g., directory passed to read_json_file_bounded) is rejected cleanly.
        let dir_err = read_json_file_bounded(&sweep_dir, "baseline")
            .expect_err("directory should be rejected by read_json_file_bounded");
        assert!(
            dir_err.to_string().contains("not a regular file"),
            "unexpected directory error: {dir_err:#}"
        );

        #[cfg(unix)]
        {
            // Symlink pointing to a valid regular JSON file remains supported.
            let valid_link = root.join("valid_link.json");
            std::os::unix::fs::symlink(&valid_path, &valid_link).unwrap();
            let link_resolved = resolve_summary_json_files(
                std::slice::from_ref(&valid_link),
                "baseline",
                None,
                false,
            )
            .expect("symlink to valid regular file should resolve");
            assert_eq!(
                load_ensemble_observables(link_resolved, "baseline")
                    .expect("symlink to valid regular file should load")
                    .files,
                vec![valid_link]
            );

            // Non-regular device file (/dev/zero) is rejected cleanly without reading unbounded data.
            let dev_zero = PathBuf::from("/dev/zero");
            if dev_zero.exists() {
                let resolve_err = resolve_summary_json_files(
                    std::slice::from_ref(&dev_zero),
                    "baseline",
                    None,
                    false,
                )
                .expect_err("/dev/zero must be rejected by resolve_summary_json_files");
                assert!(
                    resolve_err.to_string().contains("not a regular file"),
                    "unexpected /dev/zero resolve error: {resolve_err:#}"
                );

                let direct_err = read_json_file_bounded(&dev_zero, "baseline")
                    .expect_err("/dev/zero must be rejected by read_json_file_bounded");
                assert!(
                    direct_err.to_string().contains("not a regular file"),
                    "unexpected /dev/zero read error: {direct_err:#}"
                );

                let cmd_err = cmd_compare(CompareArgs {
                    baseline: vec![dev_zero],
                    against: vec![valid_path.clone()],
                    baseline_condition: None,
                    against_condition: None,
                    pool_conditions: false,
                    out_json: None,
                    out_csv: None,
                })
                .expect_err("cmd_compare must reject /dev/zero");
                assert!(
                    cmd_err.to_string().contains("not a regular file"),
                    "unexpected /dev/zero cmd_compare error: {cmd_err:#}"
                );
            }
        }

        let _ = fs::remove_dir_all(&root);
    }
}
