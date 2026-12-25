//! Every command that reads a sweep must read a large one, and one with failed runs.

use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Output},
};

use serde_json::{json, Value};

const SUMMARY: &str = "sweep_summary.json";
/// The former limit of every reader, which is still the limit of a run summary.
const RUN_LIMIT: usize = 16 * 1024 * 1024;

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .args(args)
        .output()
        .expect("start particle-hive-rs")
}

fn succeed(args: &[&str]) -> (String, String) {
    let out = cli(args);
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{args:?}: {stderr}");
    (String::from_utf8(out.stdout).unwrap(), stderr)
}

fn fail(args: &[&str]) -> String {
    let out = cli(args);
    assert!(!out.status.success(), "{args:?} must fail");
    String::from_utf8(out.stderr).unwrap()
}

fn read_summary(dir: &Path) -> Value {
    serde_json::from_slice(&fs::read(dir.join(SUMMARY)).unwrap()).unwrap()
}

/// Turns a finished sweep into one where seed 2 of condition 1 failed, with a large summary.
fn fail_condition_and_enlarge(dir: &Path) {
    let mut summary = read_summary(dir);
    let is_kept = |entry: &Value| entry["condition_index"] != 1;
    for key in ["conditions", "runs"] {
        summary[key].as_array_mut().unwrap().retain(is_kept);
    }
    summary["failed_runs"] =
        json!([{ "condition_index": 1, "seed": 2, "error": "particles overlap" }]);
    let mut file = fs::File::create(dir.join(SUMMARY)).unwrap();
    serde_json::to_writer(&mut file, &summary).unwrap();
    file.write_all(&vec![b' '; RUN_LIMIT]).unwrap();
}

#[test]
fn readers_accept_a_large_sweep_with_a_failed_condition() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("sweep");
    let sweep = dir.to_str().unwrap();
    let grid = "simulation.targetVelocity=1,2,3";
    succeed(&[
        "sweep",
        "--preset",
        "01_morse_liquids",
        "--set",
        "simulation.count=32",
        "--param",
        grid,
        "--seeds",
        "1,2",
        "--steps",
        "20",
        "--out-xyz",
        "--xyz-every",
        "10",
        "--out-dir",
        sweep,
    ]);
    fail_condition_and_enlarge(&dir);

    let note = "1 sweep condition(s) left out because of failed runs: 1";
    let reason =
        "condition 1 was left out because 1 of its runs failed (seed 2: particles overlap)";
    let pair = [
        "paired-sweep",
        sweep,
        "--metric",
        "thermodynamics.temperature",
        "--baseline",
    ];
    let (report, warning) = succeed(&[&pair[..], &["0", "--all-conditions"]].concat());
    let report: Value = serde_json::from_str(&report).unwrap();
    assert_eq!(report["candidate_conditions"], json!([2]));
    assert_eq!(report["failed_runs"][0]["seed"], 2);
    assert!(warning.contains(note), "{warning}");
    let error = fail(&[&pair[..], &["0", "--candidate", "1"]].concat());
    assert!(error.contains(reason), "{error}");

    let json_path = tmp.path().join("compare.json");
    let out_json = json_path.to_str().unwrap();
    let all = ["compare", sweep, "--all-conditions", "--out-json", out_json];
    let (table, warning) = succeed(&all);
    assert!(table.contains("vs condition 2"), "{table}");
    assert!(warning.contains(note), "{warning}");
    let report: Value = serde_json::from_slice(&fs::read(&json_path).unwrap()).unwrap();
    assert_eq!(report["failed_runs"][0]["condition_index"], 1);
    let run = dir.join("run_c000_s1.json");
    let run = run.to_str().unwrap();
    let (_, warning) = succeed(&["compare", sweep, "--pool-conditions", "--against", run]);
    assert!(warning.contains(note), "{warning}");
    let error = fail(&[
        "compare",
        sweep,
        "--all-conditions",
        "--baseline-condition",
        "1",
    ]);
    assert!(error.contains(reason), "{error}");
    let error = fail(&[
        "compare",
        sweep,
        "--baseline-condition",
        "0",
        "--against",
        sweep,
        "--against-condition",
        "1",
    ]);
    assert!(error.contains(reason), "{error}");

    succeed(&[
        "trajectory",
        "mixing",
        "--sweep-dir",
        sweep,
        "--cutoff",
        "3.5",
    ]);
    let enriched = read_summary(&dir);
    assert_eq!(enriched["failed_runs"][0]["seed"], 2);
    assert_eq!(enriched["conditions"][1]["condition_index"], 2);
    let observables = enriched["conditions"][1]["observables"]
        .as_object()
        .unwrap();
    assert!(observables
        .keys()
        .any(|key| key.starts_with("trajectory.mixing")));
    let table = fs::read_to_string(dir.join("sweep_table.csv")).unwrap();
    assert!(table.lines().nth(2).unwrap().starts_with("2,3,"), "{table}");
}
