#![allow(clippy::too_many_lines)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_particle-hive-rs")
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn run_ok(args: &[&str]) -> String {
    let output = Command::new(bin())
        .current_dir(repo_root())
        .args(args)
        .output()
        .expect("failed to execute particle-hive-rs");
    assert!(
        output.status.success(),
        "command {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("stdout must be UTF-8")
}

fn parse_csv(text: &str) -> (Vec<&str>, Vec<Vec<&str>>) {
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .expect("missing CSV header")
        .split(',')
        .collect();
    let rows: Vec<Vec<&str>> = lines
        .filter(|line| !line.is_empty())
        .map(|line| line.split(',').collect())
        .collect();
    for row in &rows {
        assert_eq!(row.len(), header.len(), "row width mismatch: {row:?}");
    }
    (header, rows)
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    let diff = (actual - expected).abs();
    let tol = 1e-11_f64.max(1e-9 * actual.abs().max(expected.abs()));
    assert!(
        diff <= tol,
        "{label}: actual={actual} expected={expected} diff={diff} tol={tol}"
    );
}

#[test]
fn gallery_silicon_order_and_tracer_dynamics_csv_contract() {
    let gallery_path = "docs/phase-gallery/frames/silicon-cycle.xyz.gz";

    // 1. silicon-order summary
    let summary_csv = run_ok(&["trajectory", "silicon-order", gallery_path]);
    let (header, rows) = parse_csv(&summary_csv);
    assert_eq!(
        header,
        vec![
            "step",
            "time",
            "particles",
            "mean_tetrahedral_q",
            "mean_coordination",
            "under_four_fraction",
            "four_neighbors_fraction",
            "over_four_fraction",
            "previous_step",
            "mean_gained",
            "mean_lost",
        ]
    );
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][0], "2000");
    assert_eq!(rows[0][2], "512");
    assert_eq!(rows[0][8], "");
    assert_eq!(rows[0][9], "");
    assert_eq!(rows[0][10], "");
    assert_close(
        rows[0][3].parse().unwrap(),
        0.692951729086474,
        "step 2000 q",
    );
    assert_close(
        rows[1][3].parse().unwrap(),
        0.43599870274006425,
        "step 4000 q",
    );
    assert_close(
        rows[2][3].parse().unwrap(),
        0.7455972566223847,
        "step 6000 q",
    );
    assert_close(rows[2][4].parse().unwrap(), 4.1640625, "step 6000 coord");
    assert_close(
        rows[2][6].parse().unwrap(),
        0.587890625,
        "step 6000 four_frac",
    );
    assert_eq!(rows[1][8], "2000");
    assert_eq!(rows[2][8], "4000");

    // 2. silicon-order --per-site --start-step 4000
    let site_csv = run_ok(&[
        "trajectory",
        "silicon-order",
        gallery_path,
        "--per-site",
        "--start-step",
        "4000",
    ]);
    let (site_header, site_rows) = parse_csv(&site_csv);
    assert_eq!(
        site_header,
        vec![
            "step",
            "time",
            "id",
            "coordination",
            "tetrahedral_q",
            "fourth_distance",
            "previous_step",
            "gained",
            "lost",
        ]
    );
    assert_eq!(site_rows.len(), 1024);
    assert_eq!(site_rows[0][0], "4000");
    assert_eq!(site_rows[0][6], "");
    assert_eq!(site_rows[0][7], "");
    assert_eq!(site_rows[0][8], "");
    assert_eq!(site_rows[512][0], "6000");
    assert_eq!(site_rows[512][6], "4000");
    assert!(!site_rows[512][7].is_empty());
    assert!(!site_rows[512][8].is_empty());

    // 3. tracer-dynamics --species Si --max-lag 2
    let dyn_csv = run_ok(&[
        "trajectory",
        "tracer-dynamics",
        gallery_path,
        "--species",
        "Si",
        "--max-lag",
        "2",
    ]);
    let (dyn_header, dyn_rows) = parse_csv(&dyn_csv);
    assert_eq!(
        dyn_header,
        vec![
            "lag_frames",
            "lag_time",
            "origins",
            "particles",
            "dimensions",
            "msd",
            "fourth_moment",
            "alpha2",
            "vacf",
            "normalized_vacf",
            "diffusion_vacf_running",
            "diffusion_msd_lag",
        ]
    );
    assert_eq!(dyn_rows.len(), 3);
    assert_eq!(dyn_rows[0][0], "0");
    assert_eq!(dyn_rows[0][3], "512");
    assert_eq!(dyn_rows[0][4], "3");
    assert_eq!(dyn_rows[0][7], "");
    assert_eq!(dyn_rows[0][11], "");
    assert_close(
        dyn_rows[0][9].parse().unwrap(),
        1.0,
        "normalized vacf lag 0",
    );
    let expected_vacf0 =
        3.0 * (0.11144809881652018 + 1.9750666332507738 + 0.045353343797751945) / 3.0;
    assert_close(
        dyn_rows[0][8].parse().unwrap(),
        expected_vacf0,
        "vacf lag 0",
    );
}

#[test]
fn contact_survival_and_charge_transport_cli_and_error_path() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ions.xyz");
    let mut text = String::new();
    for t in 0..3usize {
        text.push_str("2\n");
        text.push_str(&format!(
            "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3 Step={t} Time={}\n",
            t as f64 / 2.0
        ));
        let x = 9.5 - (t % 2) as f64;
        let rows = [
            format!("9 A {x} 0 0 {x} 0 0"),
            "2 B 0.5 0 0 0.5 0 0".to_owned(),
        ];
        if t == 1 {
            text.push_str(&rows[1]);
            text.push('\n');
            text.push_str(&rows[0]);
            text.push('\n');
        } else {
            text.push_str(&rows[0]);
            text.push('\n');
            text.push_str(&rows[1]);
            text.push('\n');
        }
    }
    fs::write(&path, &text).unwrap();
    let path_str = path.to_str().unwrap();

    let contact_csv = run_ok(&[
        "trajectory",
        "contact-survival",
        path_str,
        "--tracer",
        "A",
        "--site",
        "B",
        "--cutoff",
        "1",
        "--max-lag",
        "2",
    ]);
    assert_eq!(
        contact_csv,
        "\
lag_frames,lag_time,origins,pair_origins,continuous_pairs,endpoint_pairs,survival,endpoint_probability
0,0,3,2,2,2,1,1
1,0.5,2,1,0,0,0,0
2,1,1,1,0,1,0,1
"
    );

    let charge_csv = run_ok(&[
        "trajectory",
        "charge-transport",
        path_str,
        "--charge",
        "A=1",
        "--charge",
        "B=-1",
        "--kbt",
        "0.5",
        "--max-lag",
        "2",
    ]);
    assert_eq!(
        charge_csv,
        "\
lag_frames,lag_time,origins,dimensions,cell_measure,kbt,charged_particles,collective_msd,self_msd,distinct_msd,collective_over_self,sigma_collective_lag,sigma_self_lag
1,0.5,2,2,100,0.5,2,1,1,0,1,0.01,0.01
2,1,1,2,100,0.5,2,0,0,0,,0,0
"
    );

    // Missing unwrapped_pos must fail cleanly.
    fs::write(&path, text.replace("unwrapped_pos", "other")).unwrap();
    let status = Command::new(bin())
        .current_dir(repo_root())
        .args([
            "trajectory",
            "charge-transport",
            path_str,
            "--charge",
            "A=1",
            "--charge",
            "B=-1",
            "--kbt",
            "0.5",
        ])
        .output()
        .unwrap();
    assert!(!status.status.success());
}

#[test]
fn paired_sweep_cli_end_to_end_and_tamper_detection() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().to_str().unwrap();
    run_ok(&[
        "sweep",
        "presets/17_dynamic_ion_traps.yml",
        "--param",
        "interactions.morse.Li-Site.De=0,6",
        "--seeds",
        "73,17,42",
        "--steps",
        "20",
        "--out-dir",
        folder,
    ]);

    let metric = "statistics.thermo.potential.mean";
    let stdout = run_ok(&[
        "paired-sweep",
        folder,
        "--baseline",
        "0",
        "--candidate",
        "1",
        "--metric",
        metric,
    ]);
    let report: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["schema_version"], 2);
    let top_keys: BTreeSet<&str> = report
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    let expected_top_keys = BTreeSet::from([
        "baseline_condition",
        "baseline_params",
        "candidate_conditions",
        "caveats",
        "comparison_count",
        "comparisons",
        "metrics",
        "p_adjust_method",
        "power",
        "schema_version",
        "skipped_metrics",
        "steps",
    ]);
    assert_eq!(top_keys, expected_top_keys);
    assert_eq!(report["comparison_count"], 1);
    assert_eq!(report["power"]["seed_count"], 3);
    assert_eq!(report["power"]["low_seed_power"], true);
    assert_eq!(report["power"]["min_sign_test_p"], 0.25);
    assert!(report["power"]["warnings"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!("low_seed_power")));

    let comparisons = report["comparisons"].as_array().unwrap();
    assert_eq!(comparisons.len(), 1);
    let comp = &comparisons[0];
    assert_eq!(comp["metric"], metric);
    assert_eq!(comp["observable_tier"], "equilibrated_mean");
    let summary_keys: BTreeSet<&str> = comp["summary"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(
        summary_keys,
        BTreeSet::from([
            "ci95",
            "mean_delta",
            "median_delta",
            "n",
            "negative",
            "p_underflow",
            "positive",
            "sd_delta",
            "sem_delta",
            "sign_test_p",
            "sign_test_p_adjusted",
            "sign_test_p_bh",
            "sign_test_p_holm",
            "t_df",
            "t_stat",
            "t_test_p",
            "t_test_p_adjusted",
            "t_test_p_bh",
            "t_test_p_holm",
            "ties",
        ])
    );

    let pairs = comp["pairs"].as_array().unwrap();
    assert_eq!(pairs.len(), 3);
    assert_eq!(
        pairs
            .iter()
            .map(|p| p["seed"].as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![17, 42, 73]
    );
    for pair in pairs {
        let b = pair["baseline"].as_f64().unwrap();
        let c = pair["candidate"].as_f64().unwrap();
        let d = pair["delta"].as_f64().unwrap();
        assert_close(d, c - b, "delta = candidate - baseline");
    }

    // Verify --all-conditions --all-metrics with --out, --out-csv, and --out-md emits the same v2 envelope.
    let out_json = dir.path().join("all_metrics.json");
    let out_csv = dir.path().join("all_metrics.csv");
    let out_md = dir.path().join("all_metrics.md");
    run_ok(&[
        "paired-sweep",
        folder,
        "--baseline",
        "0",
        "--all-conditions",
        "--all-metrics",
        "--out",
        out_json.to_str().unwrap(),
        "--out-csv",
        out_csv.to_str().unwrap(),
        "--out-md",
        out_md.to_str().unwrap(),
    ]);
    let batch_report: Value =
        serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
    let batch_top_keys: BTreeSet<&str> = batch_report
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(batch_top_keys, expected_top_keys);
    assert_eq!(batch_report["schema_version"], 2);
    assert!(batch_report["comparison_count"].as_u64().unwrap() > 1);
    let csv_text = fs::read_to_string(&out_csv).unwrap();
    assert!(csv_text.starts_with("baseline_condition,candidate_condition,"));
    assert!(csv_text.contains("equilibrated_mean"));
    let md_text = fs::read_to_string(&out_md).unwrap();
    assert!(md_text.contains("# Paired Sweep Comparison"));
    assert!(md_text.contains("| Candidate | Metric | Tier |"));

    // Strip caveats from one run and verify --fail-on-caveats writes the report and exits non-zero.
    let run_path = Path::new(folder).join("run_c001_s17.json");
    let mut data: Value = serde_json::from_str(&fs::read_to_string(&run_path).unwrap()).unwrap();
    data.as_object_mut().unwrap().remove("caveats");
    fs::write(&run_path, serde_json::to_vec(&data).unwrap()).unwrap();
    let missing_caveats_out = dir.path().join("missing_caveats.json");
    let missing_caveats_run = Command::new(bin())
        .current_dir(repo_root())
        .args([
            "paired-sweep",
            folder,
            "--baseline",
            "0",
            "--candidate",
            "1",
            "--metric",
            metric,
            "--out",
            missing_caveats_out.to_str().unwrap(),
            "--fail-on-caveats",
        ])
        .output()
        .unwrap();
    assert!(!missing_caveats_run.status.success());
    let missing_report: Value =
        serde_json::from_str(&fs::read_to_string(&missing_caveats_out).unwrap()).unwrap();
    assert_eq!(missing_report["caveats"]["has_caveats"], true);
    assert_eq!(missing_report["caveats"]["missing_caveats_count"], 1);
    // Runs this short also drift, which flags other files.
    let flagged = &missing_report["caveats"]["flagged_runs"];
    let missing = |r: &Value| r["reasons"] == serde_json::json!(["missing_caveats"]);
    assert!(flagged.as_array().unwrap().iter().any(missing));

    // Tamper with seed metadata in one run file and ensure paired-sweep rejects it.
    data["provenance"]["seed"] = serde_json::json!(88);
    fs::write(&run_path, serde_json::to_vec(&data).unwrap()).unwrap();

    let tampered = Command::new(bin())
        .current_dir(repo_root())
        .args([
            "paired-sweep",
            folder,
            "--baseline",
            "0",
            "--candidate",
            "1",
            "--metric",
            metric,
        ])
        .output()
        .unwrap();
    assert!(!tampered.status.success());
}

#[test]
fn trajectory_bundle_emits_stderr_deprecation_and_matches_analyze() {
    let gallery_path = "docs/phase-gallery/frames/silicon-cycle.xyz.gz";
    let tmp = tempfile::tempdir().expect("tempdir");
    let analyze_json = tmp.path().join("analyze.json");
    let bundle_json = tmp.path().join("bundle.json");

    // `trajectory --help` documents the deprecation note for `bundle`.
    let help_out = run_ok(&["trajectory", "--help"]);
    assert!(
        help_out.contains("Deprecated") && help_out.contains("analyze"),
        "expected deprecation note in `trajectory --help`, got:\n{help_out}"
    );

    // `analyze --frame 0 --rdf-bins 32`
    let analyze_out = Command::new(bin())
        .current_dir(repo_root())
        .args([
            "analyze",
            gallery_path,
            "--frame",
            "0",
            "--rdf-bins",
            "32",
            "--out-json",
            analyze_json.to_str().unwrap(),
        ])
        .output()
        .expect("run analyze");
    assert!(
        analyze_out.status.success(),
        "analyze failed: {}",
        String::from_utf8_lossy(&analyze_out.stderr)
    );
    let analyze_stderr = String::from_utf8_lossy(&analyze_out.stderr);
    assert!(
        !analyze_stderr.contains("deprecated"),
        "analyze must not emit deprecation warning, got: {analyze_stderr}"
    );

    // `trajectory bundle --frame 0 --rdf-bins 32` emits deprecation warning on stderr only.
    let bundle_out = Command::new(bin())
        .current_dir(repo_root())
        .args([
            "trajectory",
            "bundle",
            gallery_path,
            "--frame",
            "0",
            "--rdf-bins",
            "32",
            "--out-json",
            bundle_json.to_str().unwrap(),
        ])
        .output()
        .expect("run trajectory bundle");
    assert!(
        bundle_out.status.success(),
        "trajectory bundle failed: {}",
        String::from_utf8_lossy(&bundle_out.stderr)
    );
    let bundle_stdout = String::from_utf8_lossy(&bundle_out.stdout);
    let bundle_stderr = String::from_utf8_lossy(&bundle_out.stderr);
    assert!(
        bundle_stderr.contains("deprecated") && bundle_stderr.contains("analyze"),
        "expected deprecation warning on stderr, got: {bundle_stderr}"
    );
    assert!(
        !bundle_stdout.contains("deprecated"),
        "deprecation warning must not leak to stdout, got: {bundle_stdout}"
    );

    let sum_analyze: Value =
        serde_json::from_str(&fs::read_to_string(&analyze_json).unwrap()).unwrap();
    let sum_bundle: Value =
        serde_json::from_str(&fs::read_to_string(&bundle_json).unwrap()).unwrap();
    assert_eq!(sum_analyze["step"], 2000);
    assert_eq!(sum_analyze["thermodynamics"]["samples_recorded"], 1);
    assert_eq!(sum_analyze["msd"]["samples_recorded"], 1);
    assert_eq!(
        sum_analyze["provenance"]["analytics_params"]["rdf_bins"],
        32
    );
    assert_eq!(sum_analyze["step"], sum_bundle["step"]);
    assert_eq!(sum_analyze["thermodynamics"], sum_bundle["thermodynamics"]);
    assert_eq!(
        sum_analyze["provenance"]["analytics_params"],
        sum_bundle["provenance"]["analytics_params"]
    );
}
