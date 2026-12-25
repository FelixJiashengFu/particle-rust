use super::super::compare::*;
use super::super::*;
use hive_analytics::{AnalyticsParams, DriftSignificance, ExportCaveats, RunProvenanceInit};

fn base_analytics_params() -> AnalyticsParams {
    AnalyticsParams {
        stats_discard: 0.2,
        msd_fit_skip: 0.3,
        rdf_r_max: 12.0,
        rdf_bins: 80,
        sq_q_points: 140,
        density_axis: 0,
        density_bins: 40,
        velocity_bins: 32,
        dbscan_radius: 3.5,
        dbscan_min_points: 3,
        dbscan_species_filter: Some(vec![0]),
        order_species_filter: None,
        order_min_neighbors: None,
        max_heavy_particles: 20_000,
        materials: Some(MaterialsOptions {
            species_a: 0,
            species_b: 1,
            cutoff: 2.5,
            axis: 1,
            bins: 24,
        }),
        materials_pairs: vec![MaterialsOptions {
            species_a: 0,
            species_b: 1,
            cutoff: 2.5,
            axis: 1,
            bins: 24,
        }],
    }
}

fn clean_caveats() -> ExportCaveats {
    ExportCaveats {
        canonical_fluctuations: true,
        non_canonical_reason: None,
        drift_significant: Some(DriftSignificance {
            temperature: false,
            kinetic: false,
            potential: false,
            total: false,
            pressure: false,
            density: false,
        }),
        omitted_reason: None,
        omitted_observables: Vec::new(),
        health: Default::default(),
    }
}

fn write_summary_run(
    path: &Path,
    seed: u64,
    temp: f64,
    params: AnalyticsParams,
    caveats: Option<ExportCaveats>,
    kinetic_step: Option<u64>,
) {
    let mut prov = RunProvenance::new(RunProvenanceInit {
        app_version: "0.1.0".to_string(),
        seed,
        preset_id: Some("01_morse_liquids".to_string()),
        config_path: None,
        dt: 0.002,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: params,
    });
    prov.kinetic_only_pressure_through_step = kinetic_step;

    let mut obj = json!({
        "schema_version": "2.0.0",
        "provenance": prov,
        "thermodynamics": { "temperature": temp, "pressure": 0.5 },
        "statistics": {
            "equilibration_discard": 0.2,
            "msd_fit_skip": 0.3,
            "thermo": {
                "temperature": { "mean": temp, "std": 0.05, "sem": 0.01 }
            }
        }
    });
    if let Some(c) = caveats {
        obj["caveats"] = serde_json::to_value(c).unwrap();
    }
    fs::write(path, serde_json::to_vec(&obj).unwrap()).unwrap();
}

fn run_compare_args(
    baseline: Vec<PathBuf>,
    against: Vec<PathBuf>,
    strict: bool,
    out_json: Option<PathBuf>,
    out_csv: Option<PathBuf>,
    out_md: Option<PathBuf>,
) -> CompareArgs {
    CompareArgs {
        baseline,
        against,
        baseline_condition: None,
        against_condition: None,
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json,
        out_csv,
        out_md,
        strict,
    }
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            cols.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    cols.push(cur);
    cols
}

#[test]
fn compare_strict_fails_on_all_four_reproduction_cases() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    let clean_path = root.join("clean.json");
    write_summary_run(
        &clean_path,
        1,
        1.0,
        base_analytics_params(),
        Some(clean_caveats()),
        None,
    );

    // Control: matching clean runs pass --strict.
    let clean2_path = root.join("clean2.json");
    write_summary_run(
        &clean2_path,
        2,
        1.1,
        base_analytics_params(),
        Some(clean_caveats()),
        None,
    );
    cmd_compare(run_compare_args(
        vec![clean_path.clone()],
        vec![clean2_path],
        true,
        None,
        None,
        None,
    ))
    .expect("clean matching runs should pass --strict");

    // Case 1: Live vs trajectory-hydrated (kinetic_only_pressure_through_step).
    let hydrated_path = root.join("hydrated.json");
    write_summary_run(
        &hydrated_path,
        2,
        1.1,
        base_analytics_params(),
        Some(clean_caveats()),
        Some(250),
    );
    let err1 = cmd_compare(run_compare_args(
        vec![clean_path.clone()],
        vec![hydrated_path],
        true,
        None,
        None,
        None,
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err1.contains("kinetic_only_pressure_mismatch") && err1.contains("kinetic-only pressure"),
        "expected kinetic-only pressure failure, got: {err1}"
    );

    // Case 2: Omitted observables.
    let omitted_path = root.join("omitted.json");
    let mut omitted_cav = clean_caveats();
    omitted_cav.omitted_observables = vec!["rdf".to_string(), "sq".to_string()];
    omitted_cav.omitted_reason = Some("particle count exceeded max_heavy_particles".to_string());
    write_summary_run(
        &omitted_path,
        2,
        1.1,
        base_analytics_params(),
        Some(omitted_cav),
        None,
    );
    let err2 = cmd_compare(run_compare_args(
        vec![clean_path.clone()],
        vec![omitted_path],
        true,
        None,
        None,
        None,
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err2.contains("omitted observables")
            && err2.contains("rdf")
            && err2.contains("particle count exceeded max_heavy_particles"),
        "expected omitted observables failure, got: {err2}"
    );

    // Case 3: Mismatched AnalyticsParams (rdf_r_max, dbscan_radius, velocity_bins).
    let mismatched_path = root.join("mismatched.json");
    let mut altered = base_analytics_params();
    altered.rdf_r_max = 19.5;
    altered.dbscan_radius = 6.25;
    altered.velocity_bins = 64;
    write_summary_run(
        &mismatched_path,
        2,
        1.1,
        altered,
        Some(clean_caveats()),
        None,
    );
    let err3 = cmd_compare(run_compare_args(
        vec![clean_path.clone()],
        vec![mismatched_path],
        true,
        None,
        None,
        None,
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err3.contains("rdf_r_max_mismatch")
            && err3.contains("dbscan_radius_mismatch")
            && err3.contains("velocity_bins_mismatch"),
        "expected AnalyticsParams mismatch failure, got: {err3}"
    );

    // Case 4: Missing caveats block.
    let no_caveats_path = root.join("no_caveats.json");
    write_summary_run(
        &no_caveats_path,
        2,
        1.1,
        base_analytics_params(),
        None,
        None,
    );
    let err4 = cmd_compare(run_compare_args(
        vec![clean_path],
        vec![no_caveats_path],
        true,
        None,
        None,
        None,
    ))
    .unwrap_err()
    .to_string();
    assert!(
        err4.contains("omit `caveats` metadata"),
        "expected missing caveats failure, got: {err4}"
    );
}

#[test]
fn compare_markdown_csv_and_terminal_preserve_diagnostics_and_stats_columns() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();

    let (b1, b2) = (root.join("b1.json"), root.join("b2.json"));
    let (c1, c2) = (root.join("c1.json"), root.join("c2.json"));
    write_summary_run(
        &b1,
        1,
        1.0,
        base_analytics_params(),
        Some(clean_caveats()),
        None,
    );
    write_summary_run(
        &b2,
        2,
        1.2,
        base_analytics_params(),
        Some(clean_caveats()),
        None,
    );

    let mut cand_params = base_analytics_params();
    cand_params.rdf_r_max = 18.0;
    let mut cand_cav = clean_caveats();
    cand_cav.omitted_observables = vec!["rdf".to_string()];
    cand_cav.omitted_reason = Some("too many particles".to_string());
    write_summary_run(
        &c1,
        1,
        2.0,
        cand_params.clone(),
        Some(cand_cav.clone()),
        Some(100),
    );
    write_summary_run(&c2, 2, 2.4, cand_params, Some(cand_cav), Some(100));

    let (out_md, out_csv, out_json) = (
        root.join("report.md"),
        root.join("report.csv"),
        root.join("report.json"),
    );
    cmd_compare(run_compare_args(
        vec![b1.clone(), b2.clone()],
        vec![c1.clone(), c2.clone()],
        false,
        Some(out_json),
        Some(out_csv.clone()),
        Some(out_md.clone()),
    ))
    .expect("non-strict compare with warnings should succeed");

    // Verify Markdown report
    let md = fs::read_to_string(&out_md).unwrap();
    assert!(md.contains("## Diagnostics and Caveats"));
    assert!(md.contains("rdf_r_max_mismatch"));
    assert!(md.contains("kinetic_only_pressure_mismatch"));
    assert!(md.contains("omitted observables [rdf] (too many particles)"));
    assert!(md.contains("Baseline caveats"));
    assert!(md.contains("Candidate caveats"));
    assert!(md.contains("| welch_df | p_value | fdr_q_value | observable_tier |"));
    assert!(md.contains("`equilibrated_mean`"));
    assert!(md.contains("`instantaneous_final_frame`"));

    // Verify CSV report (RFC 4180, no `#` comments, valid column count per row)
    let csv = fs::read_to_string(&out_csv).unwrap();
    assert!(!csv.lines().any(|l| l.starts_with('#')));
    let mut lines = csv.lines();
    let header = parse_csv_row(lines.next().unwrap());
    let expected_tail = [
        "welch_df",
        "p_value",
        "fdr_q_value",
        "observable_tier",
        "compatibility_warning_count",
        "caveat_warning_count",
        "diagnostics_summary",
    ];
    assert_eq!(&header[header.len() - expected_tail.len()..], expected_tail);
    let first_row = parse_csv_row(lines.next().unwrap());
    assert_eq!(first_row.len(), header.len());
    assert_eq!(first_row[header.len() - 3], "2");
    assert_eq!(first_row[header.len() - 2], "2");
    assert!(first_row[header.len() - 1].contains("rdf_r_max_mismatch"));
    assert!(first_row[header.len() - 1].contains("kinetic-only pressure"));

    // Verify terminal formatting helpers directly
    let req = |p: PathBuf| CompareInputFile {
        path: p,
        required: true,
        no_follow: false,
    };
    let base_ens = load_ensemble_observables(vec![req(b1), req(b2)], "baseline").unwrap();
    let cand_ens = load_ensemble_observables(vec![req(c1), req(c2)], "candidate").unwrap();
    let diag = comparison_diagnostics(&base_ens, &cand_ens, false, false).unwrap();
    let rows = compare_ensembles(
        &base_ens.observables,
        &base_ens.blocked_sems,
        &cand_ens.observables,
        &cand_ens.blocked_sems,
    )
    .unwrap();

    let term_diag = format_diagnostics_terminal(&diag);
    assert!(term_diag.contains("Diagnostics and Caveats"));
    assert!(term_diag.contains("rdf_r_max_mismatch"));
    assert!(term_diag.contains("kinetic-only pressure"));

    let term_table = format_compare_table(&rows, rows.len(), rows.len(), false);
    assert!(term_table.contains("WELCH_DF"));
    assert!(term_table.contains("P_VALUE"));
    assert!(term_table.contains("FDR_Q_VALUE"));
    assert!(term_table.contains("OBSERVABLE_TIER"));
    assert!(term_table.contains("equilibrated_mean"));
    assert!(term_table.contains("instantaneous_final_frame"));
}

#[test]
fn compare_all_conditions_markdown_and_csv_include_diagnostics_and_stats() {
    let tmp = tempfile::tempdir().unwrap();
    let sweep_dir = tmp.path().join("sweep");
    fs::create_dir_all(&sweep_dir).unwrap();

    let mut cond1_params = base_analytics_params();
    cond1_params.dbscan_radius = 7.5;
    for seed in [1u64, 2] {
        write_summary_run(
            &sweep_dir.join(format!("run_c000_s{seed}.json")),
            seed,
            1.0 + 0.1 * seed as f64,
            base_analytics_params(),
            Some(clean_caveats()),
            None,
        );
        write_summary_run(
            &sweep_dir.join(format!("run_c001_s{seed}.json")),
            seed,
            2.0 + 0.1 * seed as f64,
            cond1_params.clone(),
            None,
            Some(400),
        );
    }
    let manifest = json!({
        "steps": 40,
        "seeds": [1, 2],
        "fixed_overrides": {},
        "conditions": [
            { "condition_index": 0, "params": { "temp": 1.0 }, "run_files": ["run_c000_s1.json", "run_c000_s2.json"] },
            { "condition_index": 1, "params": { "temp": 2.0 }, "run_files": ["run_c001_s1.json", "run_c001_s2.json"] }
        ],
        "runs": [
            { "condition_index": 0, "seed": 1, "file": "run_c000_s1.json" },
            { "condition_index": 0, "seed": 2, "file": "run_c000_s2.json" },
            { "condition_index": 1, "seed": 1, "file": "run_c001_s1.json" },
            { "condition_index": 1, "seed": 2, "file": "run_c001_s2.json" }
        ]
    });
    fs::write(
        sweep_dir.join(SWEEP_SUMMARY_FILENAME),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();

    let (out_md, out_csv) = (tmp.path().join("all.md"), tmp.path().join("all.csv"));
    cmd_compare(CompareArgs {
        baseline: vec![sweep_dir],
        against: vec![],
        baseline_condition: Some(0),
        against_condition: None,
        pool_conditions: false,
        all_conditions: true,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: None,
        out_csv: Some(out_csv.clone()),
        out_md: Some(out_md.clone()),
        strict: false,
    })
    .expect("all-conditions compare should succeed in non-strict mode");

    let md = fs::read_to_string(&out_md).unwrap();
    assert!(md.contains("### Diagnostics and Caveats"));
    assert!(md.contains("dbscan_radius_mismatch"));
    assert!(md.contains("kinetic_only_pressure_mismatch"));
    assert!(md.contains("omit `caveats` metadata"));
    assert!(md.contains("| welch_df | p_value | fdr_q_value | observable_tier |"));

    let csv = fs::read_to_string(&out_csv).unwrap();
    assert!(!csv.lines().any(|l| l.starts_with('#')));
    let mut lines = csv.lines();
    let header = parse_csv_row(lines.next().unwrap());
    assert_eq!(header[header.len() - 3], "compatibility_warning_count");
    assert_eq!(header[header.len() - 2], "caveat_warning_count");
    assert_eq!(header[header.len() - 1], "diagnostics_summary");
    let row = parse_csv_row(lines.next().unwrap());
    assert_eq!(row.len(), header.len());
    assert!(row[header.len() - 1].contains("dbscan_radius_mismatch"));
    assert!(row[header.len() - 1].contains("kinetic-only pressure"));
}
