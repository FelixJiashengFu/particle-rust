#![allow(clippy::too_many_lines)]

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    process::{Command, Output},
};

use serde_json::Value;

fn run_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .args(args)
        .output()
        .expect("invoke particle-hive-rs")
}

fn assert_ok(out: Output, label: &str) -> String {
    assert!(
        out.status.success(),
        "{label} failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8(out.stdout).expect("utf-8 stdout")
}

fn verify_sha256sums(dir: &Path) -> usize {
    let text = fs::read_to_string(dir.join("SHA256SUMS.txt")).expect("read SHA256SUMS.txt");
    let mut count = 0usize;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (hex, rel) = line
            .split_once("  ")
            .unwrap_or_else(|| panic!("invalid SHA256SUMS line: {line}"));
        assert_eq!(hex.len(), 64, "invalid SHA-256 hex length");
        assert!(dir.join(rel).is_file(), "missing hashed file {rel}");
        count += 1;
    }
    assert!(count > 0, "SHA256SUMS.txt should not be empty");
    if let Ok(out) = Command::new("sha256sum")
        .current_dir(dir)
        .args(["-c", "SHA256SUMS.txt"])
        .output()
    {
        assert!(
            out.status.success(),
            "sha256sum -c failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    count
}

fn run_sweep_xyz(preset: &str, seeds: &str, extra: &[&str], out_dir: &Path, label: &str) {
    let out_str = out_dir.to_str().unwrap();
    let mut args = vec![
        "sweep",
        "--preset",
        preset,
        "--set",
        "simulation.count=32",
        "--seeds",
        seeds,
        "--steps",
        "20",
        "--out-xyz",
        "--xyz-every",
        "10",
        "--out-dir",
        out_str,
    ];
    args.extend_from_slice(extra);
    assert_ok(run_cli(&args), label);
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn extract_report_payload(dir: &Path) -> Value {
    let html = fs::read_to_string(dir.join("index.html")).expect("read index.html");
    let marker = r#"<script id="data" type="application/json">"#;
    let (_, rest) = html.split_once(marker).expect("missing report data script");
    let (json_str, _) = rest.split_once("</script>").expect("unclosed data script");
    serde_json::from_str(json_str).expect("parse embedded report JSON")
}

fn snapshot_dir_bytes(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| {
            let e = e.ok()?;
            let p = e.path();
            p.is_file().then(|| {
                (
                    e.file_name().to_string_lossy().into_owned(),
                    fs::read(p).unwrap(),
                )
            })
        })
        .collect()
}

#[test]
fn end_to_end_sweep_xyz_enrichment_compare_and_paired_sweep() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sweep_dir = tmp.path().join("sweep");
    let sweep_str = sweep_dir.to_str().unwrap();

    // 1. sweep --out-xyz --xyz-every 10
    run_sweep_xyz(
        "01_morse_liquids",
        "1,2",
        &["--param", "simulation.targetVelocity=1.0,3.0"],
        &sweep_dir,
        "sweep --out-xyz",
    );

    for cond in 0..2 {
        for seed in [1u64, 2] {
            let xyz = format!("run_c{cond:03}_s{seed}.xyz.gz");
            assert!(sweep_dir.join(&xyz).is_file(), "missing {xyz}");
        }
    }
    let summary_before = read_json(&sweep_dir.join("sweep_summary.json"));
    for run in summary_before["runs"].as_array().unwrap() {
        assert!(run["xyz_file"].as_str().unwrap().ends_with(".xyz.gz"));
    }
    for cond in summary_before["conditions"].as_array().unwrap() {
        assert_eq!(cond["xyz_files"].as_array().unwrap().len(), 2);
    }
    let manifest = read_json(&sweep_dir.join("manifest.json"));
    for cond in manifest["conditions"].as_array().unwrap() {
        assert_eq!(cond["xyz_files"].as_array().unwrap().len(), 2);
    }
    verify_sha256sums(&sweep_dir);

    // 2. Enrich with structure-factor, mixing, contact-survival, tracer-dynamics.
    assert_ok(
        run_cli(&[
            "trajectory",
            "structure-factor",
            "--sweep-dir",
            sweep_str,
            "--k-max",
            "4.0",
            "--bins",
            "24",
        ]),
        "trajectory structure-factor --sweep-dir",
    );
    assert_ok(
        run_cli(&[
            "trajectory",
            "mixing",
            "--sweep-dir",
            sweep_str,
            "--cutoff",
            "3.5",
        ]),
        "trajectory mixing --sweep-dir",
    );
    assert_ok(
        run_cli(&[
            "trajectory",
            "contact-survival",
            "--sweep-dir",
            sweep_str,
            "--tracer",
            "ligand",
            "--site",
            "monomer",
            "--cutoff",
            "3.5",
        ]),
        "trajectory contact-survival --sweep-dir",
    );
    assert_ok(
        run_cli(&[
            "trajectory",
            "tracer-dynamics",
            "--sweep-dir",
            sweep_str,
            "--species",
            "ligand",
        ]),
        "trajectory tracer-dynamics --sweep-dir",
    );

    // Verify per-run JSON, sweep_summary.json, sweep_table.csv, index.html, ro-crate-metadata.json, SHA256SUMS.
    let run0 = read_json(&sweep_dir.join("run_c000_s1.json"));
    assert!(run0["trajectory"]["structure_factor"]["s_k_peak"]
        .as_f64()
        .is_some_and(f64::is_finite));
    assert!(run0["trajectory"]["structure_factor"]["k_peak"]
        .as_f64()
        .is_some_and(f64::is_finite));
    assert!(run0["trajectory"]["mixing"]["mean_unlike_fraction"]
        .as_f64()
        .is_some_and(f64::is_finite));
    assert!(run0["trajectory"]["contact_survival"]
        .as_object()
        .unwrap()
        .values()
        .any(|v| v.as_f64().is_some_and(f64::is_finite)));
    assert!(run0["trajectory"]["tracer_dynamics"]
        .as_object()
        .unwrap()
        .values()
        .any(|v| v.as_f64().is_some_and(f64::is_finite)));

    let ta = run0["provenance"]["trajectory_analyses"]
        .as_object()
        .unwrap();
    for key in [
        "structure_factor",
        "mixing",
        "contact_survival",
        "tracer_dynamics",
    ] {
        assert!(
            ta.contains_key(key),
            "missing provenance.trajectory_analyses.{key}"
        );
    }

    let summary_after = read_json(&sweep_dir.join("sweep_summary.json"));
    let cond0_obs = summary_after["conditions"][0]["observables"]
        .as_object()
        .unwrap();
    assert!(cond0_obs.contains_key("trajectory.structure_factor.s_k_peak"));
    assert!(cond0_obs.contains_key("trajectory.mixing.mean_unlike_fraction"));

    let csv_header = fs::read_to_string(sweep_dir.join("sweep_table.csv"))
        .unwrap()
        .lines()
        .next()
        .unwrap()
        .to_string();
    assert!(csv_header.contains("trajectory.structure_factor.s_k_peak_mean"));
    assert!(csv_header.contains("trajectory.mixing.mean_unlike_fraction_mean"));

    let report_after = extract_report_payload(&sweep_dir);
    let report_obs: Vec<&str> = report_after["observables"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for key in [
        "trajectory.structure_factor.s_k_peak",
        "trajectory.mixing.mean_unlike_fraction",
    ] {
        assert!(report_obs.contains(&key), "index.html missing {key}");
        let html_stat = &report_after["conditions"][0]["observables"][key];
        assert!(html_stat["mean"].as_f64().is_some_and(f64::is_finite));
        assert_eq!(html_stat["mean"], cond0_obs[key]["mean"]);
        assert_eq!(html_stat["n"], cond0_obs[key]["n"]);
    }

    let crate_meta = read_json(&sweep_dir.join("ro-crate-metadata.json"));
    let graph = crate_meta["@graph"].as_array().unwrap();
    let html_len = fs::metadata(sweep_dir.join("index.html"))
        .unwrap()
        .len()
        .to_string();
    assert!(graph
        .iter()
        .any(|n| n["@id"] == "index.html" && n["contentSize"] == html_len));
    verify_sha256sums(&sweep_dir);

    // 3. compare --all-conditions reports trajectory.* alongside thermodynamics.
    let cmp_json = tmp.path().join("compare.json");
    assert_ok(
        run_cli(&[
            "compare",
            "--all-conditions",
            sweep_str,
            "--out-json",
            cmp_json.to_str().unwrap(),
        ]),
        "compare --all-conditions",
    );
    let cmp_val = read_json(&cmp_json);
    let obs_rows = cmp_val["comparisons"][0]["observables"].as_array().unwrap();
    let sf_row = obs_rows
        .iter()
        .find(|r| r["observable"] == "trajectory.structure_factor.s_k_peak")
        .expect("compare should include trajectory.structure_factor.s_k_peak");
    assert!(sf_row["baseline"]["mean"]
        .as_f64()
        .is_some_and(f64::is_finite));
    assert!(sf_row["candidate"]["mean"]
        .as_f64()
        .is_some_and(f64::is_finite));
    assert!(sf_row.get("z_score").is_some());
    assert!(sf_row.get("fdr_q_value").is_some());
    assert_eq!(sf_row["observable_tier"], "equilibrated_mean");
    assert!(obs_rows.iter().any(|r| r["observable"]
        .as_str()
        .unwrap()
        .starts_with("thermodynamics.")));

    // 4. paired-sweep --baseline 0 --all-conditions --metric trajectory.structure_factor.s_k_peak
    let paired_json = tmp.path().join("paired.json");
    assert_ok(
        run_cli(&[
            "paired-sweep",
            sweep_str,
            "--baseline",
            "0",
            "--all-conditions",
            "--metric",
            "trajectory.structure_factor.s_k_peak",
            "--out",
            paired_json.to_str().unwrap(),
        ]),
        "paired-sweep trajectory metric",
    );
    let paired_val = read_json(&paired_json);
    assert_eq!(paired_val["baseline_condition"], 0);
    let p_comp = &paired_val["comparisons"][0];
    assert_eq!(p_comp["candidate_condition"], 1);
    assert_eq!(p_comp["metric"], "trajectory.structure_factor.s_k_peak");
    assert_eq!(p_comp["pairs"].as_array().unwrap().len(), 2);
    assert!(p_comp["summary"].get("sign_test_p_adjusted").is_some());
    assert!(p_comp.get("caveats").is_some());

    // 5. Parameter mismatch detection in both compare --strict and paired-sweep.
    for seed in [1u64, 2] {
        let p = sweep_dir.join(format!("run_c001_s{seed}.json"));
        let mut doc = read_json(&p);
        doc["provenance"]["trajectory_analyses"]["structure_factor"]["k_max"] =
            serde_json::json!(9.9);
        fs::write(&p, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    }
    let strict_out = run_cli(&[
        "compare",
        "--strict",
        sweep_str,
        "--against",
        sweep_str,
        "--baseline-condition",
        "0",
        "--against-condition",
        "1",
    ]);
    assert!(!strict_out.status.success());
    let strict_err = String::from_utf8_lossy(&strict_out.stderr);
    assert!(
        strict_err.contains("trajectory_analysis_params_mismatch"),
        "expected trajectory_analysis_params_mismatch, got: {strict_err}"
    );

    let paired_mismatch = tmp.path().join("paired_mismatch.json");
    assert_ok(
        run_cli(&[
            "paired-sweep",
            sweep_str,
            "--baseline",
            "0",
            "--all-conditions",
            "--metric",
            "trajectory.structure_factor.s_k_peak",
            "--out",
            paired_mismatch.to_str().unwrap(),
        ]),
        "paired-sweep with mismatched params",
    );
    let pm_val = read_json(&paired_mismatch);
    assert_eq!(
        pm_val["comparisons"][0]["caveats"]["analytics_params_mismatch"],
        true
    );
}

#[test]
fn charge_transport_and_silicon_order_sweep_dir_work() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let ionic_dir = tmp.path().join("ionic_sweep");
    let ionic_str = ionic_dir.to_str().unwrap();
    run_sweep_xyz("07_ionic_nacl_crystal", "1", &[], &ionic_dir, "ionic sweep");
    // Simulate an older sweep directory lacking index.html; enrichment must recreate and seal it.
    fs::remove_file(ionic_dir.join("index.html")).unwrap();
    assert_ok(
        run_cli(&[
            "trajectory",
            "charge-transport",
            "--sweep-dir",
            ionic_str,
            "--charge",
            "Na=1",
            "--charge",
            "Cl=-1",
            "--kbt",
            "1.0",
        ]),
        "trajectory charge-transport --sweep-dir",
    );
    assert_ok(
        run_cli(&[
            "trajectory",
            "silicon-order",
            "--sweep-dir",
            ionic_str,
            "--species",
            "Na",
            "--cutoff",
            "4.5",
        ]),
        "trajectory silicon-order --sweep-dir",
    );
    let ionic_run = read_json(&ionic_dir.join("run_c000_s1.json"));
    assert!(ionic_run["trajectory"]["charge_transport"]
        .as_object()
        .unwrap()
        .values()
        .any(|v| v.as_f64().is_some_and(f64::is_finite)));
    assert!(ionic_run["trajectory"]["silicon_order"]
        .as_object()
        .unwrap()
        .values()
        .any(|v| v.as_f64().is_some_and(f64::is_finite)));
    let ionic_report = extract_report_payload(&ionic_dir);
    let ionic_obs = ionic_report["conditions"][0]["observables"]
        .as_object()
        .unwrap();
    assert!(ionic_obs
        .iter()
        .any(|(k, v)| k.starts_with("trajectory.charge_transport.")
            && v["mean"].as_f64().is_some_and(f64::is_finite)));
    assert!(ionic_obs
        .iter()
        .any(|(k, v)| k.starts_with("trajectory.silicon_order.")
            && v["mean"].as_f64().is_some_and(f64::is_finite)));
    verify_sha256sums(&ionic_dir);
}

#[test]
fn multi_replicate_mixing_and_single_trajectory_backward_compat() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sweep_dir = tmp.path().join("mix_sweep");
    run_sweep_xyz("01_morse_liquids", "1,2", &[], &sweep_dir, "mixing sweep");
    let f1 = sweep_dir.join("run_c000_s1.xyz.gz");
    let f2 = sweep_dir.join("run_c000_s2.xyz.gz");

    let single_json = assert_ok(
        run_cli(&[
            "trajectory",
            "mixing",
            f1.to_str().unwrap(),
            "--cutoff",
            "3.5",
            "--format",
            "json",
        ]),
        "single-trajectory mixing json",
    );
    let single_val: Value = serde_json::from_str(&single_json).unwrap();
    assert!(single_val["frames"].is_array());

    let multi_json = assert_ok(
        run_cli(&[
            "trajectory",
            "mixing",
            f1.to_str().unwrap(),
            f2.to_str().unwrap(),
            "--cutoff",
            "3.5",
            "--format",
            "json",
        ]),
        "multi-replicate mixing json",
    );
    let multi_val: Value = serde_json::from_str(&multi_json).unwrap();
    assert_eq!(multi_val["replicates"].as_array().unwrap().len(), 2);
    assert!(multi_val["summary"]["mean_unlike_fraction"]["mean"]
        .as_f64()
        .is_some_and(f64::is_finite));
}

#[test]
fn analyze_and_bundle_record_provenance_flags_and_pass_strict_compare() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cfg = tmp.path().join("canonical.yml");
    fs::write(
        &cfg,
        r#"name: "Canonical Langevin Test"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 2.0
  targetVelocityStrength: 4.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: langevin
  initTemperature: 1.5
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 5.0, a: 1.2, re: 2.5 }
"#,
    )
    .unwrap();
    let cfg_str = cfg.to_str().unwrap();
    let traj = tmp.path().join("sample.xyz.gz");
    assert_ok(
        run_cli(&[
            "run",
            cfg_str,
            "--set",
            "simulation.count=32",
            "--seed",
            "42",
            "--steps",
            "20",
            "--out-xyz",
            traj.to_str().unwrap(),
            "--xyz-every",
            "10",
            "--backend",
            "cpu",
        ]),
        "run trajectory",
    );

    let a1 = tmp.path().join("analyze_1.json");
    let a2 = tmp.path().join("analyze_2.json");
    for (out_path, seed) in [(&a1, "42"), (&a2, "43")] {
        assert_ok(
            run_cli(&[
                "analyze",
                traj.to_str().unwrap(),
                "--config",
                cfg_str,
                "--rdf-bins",
                "32",
                "--dbscan-radius",
                "2.5",
                "--seed",
                seed,
                "--set",
                "simulation.count=32",
                "--out-json",
                out_path.to_str().unwrap(),
            ]),
            "analyze with provenance flags",
        );
    }
    let a1_val = read_json(&a1);
    assert_eq!(a1_val["provenance"]["seed"], 42);
    assert_eq!(
        a1_val["provenance"]["overrides"]["params"]["simulation.count"],
        32.0
    );
    assert_eq!(a1_val["provenance"]["analytics_params"]["rdf_bins"], 32);
    assert_eq!(
        a1_val["provenance"]["analytics_params"]["dbscan_radius"],
        2.5
    );

    // Trajectory hydration has no interaction virial, so `analyze` outputs always carry the
    // kinetic-only-pressure caveat. Strict compare may flag that caveat, but the provenance flags
    // (seed, overrides, analytics params) must not introduce any compatibility mismatch.
    let strict_out = run_cli(&[
        "compare",
        "--strict",
        a1.to_str().unwrap(),
        "--against",
        a2.to_str().unwrap(),
    ]);
    if !strict_out.status.success() {
        let strict_err = String::from_utf8_lossy(&strict_out.stderr);
        let issues: Vec<&str> = strict_err
            .lines()
            .filter(|l| l.trim_start().starts_with("- ["))
            .collect();
        assert!(
            !issues.is_empty()
                && issues
                    .iter()
                    .all(|l| l.contains("[caveat]") && l.contains("kinetic-only pressure")),
            "compare --strict on analyze outputs failed for reasons other than the \
             kinetic-only pressure caveat:\n{strict_err}"
        );
    }

    let bdir = tmp.path().join("bundle");
    assert_ok(
        run_cli(&[
            "trajectory",
            "bundle",
            traj.to_str().unwrap(),
            "--config",
            cfg_str,
            "--rdf-bins",
            "32",
            "--dbscan-radius",
            "2.5",
            "--seed",
            "42",
            "--set",
            "simulation.count=32",
            "--out-dir",
            bdir.to_str().unwrap(),
        ]),
        "trajectory bundle with provenance flags",
    );
    let b_summary = read_json(&bdir.join("summary.json"));
    assert_eq!(b_summary["provenance"]["seed"], 42);
    assert_eq!(
        b_summary["provenance"]["overrides"]["params"]["simulation.count"],
        32.0
    );
    assert_eq!(b_summary["provenance"]["analytics_params"]["rdf_bins"], 32);
}

#[test]
fn sweep_dir_rejects_symlinks_path_escape_and_preserves_dir_on_failure() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sweep_dir = tmp.path().join("atomic_sweep");
    let sweep_str = sweep_dir.to_str().unwrap();
    run_sweep_xyz(
        "01_morse_liquids",
        "1",
        &[],
        &sweep_dir,
        "sweep for atomicity test",
    );

    let before = snapshot_dir_bytes(&sweep_dir);

    // 1. Failing analysis (invalid species) must leave sweep_dir byte-for-byte unchanged.
    let fail_out = run_cli(&[
        "trajectory",
        "contact-survival",
        "--sweep-dir",
        sweep_str,
        "--tracer",
        "NO_SUCH_SPECIES",
        "--site",
        "monomer",
        "--cutoff",
        "3.5",
    ]);
    assert!(!fail_out.status.success());
    assert_eq!(before, snapshot_dir_bytes(&sweep_dir));

    // 2. Symlinked trajectory file must be rejected cleanly on Unix.
    #[cfg(unix)]
    {
        let xyz = sweep_dir.join("run_c000_s1.xyz.gz");
        let moved = tmp.path().join("outside.xyz.gz");
        fs::rename(&xyz, &moved).unwrap();
        std::os::unix::fs::symlink(&moved, &xyz).unwrap();
        let sym_out = run_cli(&["trajectory", "structure-factor", "--sweep-dir", sweep_str]);
        assert!(!sym_out.status.success());
        let sym_err = String::from_utf8_lossy(&sym_out.stderr);
        assert!(sym_err.contains("symbolic link"), "got: {sym_err}");
        fs::remove_file(&xyz).unwrap();
        fs::rename(&moved, &xyz).unwrap();
    }

    // 3. Path escape in sweep_summary.json xyz_file must be rejected cleanly.
    let summary_path = sweep_dir.join("sweep_summary.json");
    let mut manifest = read_json(&summary_path);
    manifest["runs"][0]["xyz_file"] = serde_json::json!("../escape.xyz.gz");
    fs::write(
        &summary_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let esc_out = run_cli(&["trajectory", "structure-factor", "--sweep-dir", sweep_str]);
    assert!(!esc_out.status.success());
    let esc_err = String::from_utf8_lossy(&esc_out.stderr);
    assert!(
        esc_err.contains("path") || esc_err.contains("traversal") || esc_err.contains("relative"),
        "expected path validation error, got: {esc_err}"
    );
}
