//! An exploding condition cannot pass any gate of a sweep.

use super::super::*;
use clap::Parser;

/// Condition 0 runs with the time step of the preset, condition 1 with a hundred times as much.
fn exploding_sweep(dir: &Path) {
    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.dT=0.004,0.4".to_string()],
        set: vec!["simulation.count=100".to_string()],
        seeds: Some(vec![1, 2]),
        steps: 400,
        out_dir: dir.to_path_buf(),
        ..Default::default()
    })
    .expect("an unstable condition does not stop the sweep");
}

fn run_paired(dir: &Path, output: &str) -> Result<()> {
    #[derive(Parser)]
    struct Paired {
        #[command(flatten)]
        args: crate::paired_sweep::Args,
    }
    let paired = Paired::parse_from([
        "paired-sweep",
        dir.to_str().unwrap(),
        "--baseline=0",
        "--candidate=1",
        "--metric=statistics.thermo.temperature.mean",
        "--fail-on-caveats",
        output,
    ]);
    crate::paired_sweep::run(paired.args)
}

fn read_json(path: PathBuf) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn an_exploding_condition_is_marked_in_every_output_of_a_sweep() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("sweep");
    exploding_sweep(&dir);

    let summary = read_json(dir.join(SWEEP_SUMMARY_FILENAME));
    let caveats = |condition: usize| &summary["conditions"][condition]["caveats"];
    assert!(caveats(0).get("unstable_runs").is_none(), "{}", caveats(0));
    assert_eq!(caveats(1)["unstable_runs"], 2);
    assert_eq!(caveats(1)["temperature_off_target_runs"], 2);

    let healthy = read_json(dir.join("run_c000_s1.json"));
    assert!(healthy["caveats"].get("instability").is_none());
    let exploded = read_json(dir.join("run_c001_s1.json"));
    let found = &exploded["caveats"]["instability"];
    assert!(found["capped"].as_u64() > Some(found["checked"].as_u64().unwrap() / 100));

    let table = fs::read_to_string(dir.join("sweep_table.csv")).unwrap();
    let mut rows = table.lines().map(|row| row.split(',').collect::<Vec<_>>());
    let header = rows.next().unwrap();
    let column = header.iter().position(|name| *name == "unstable_runs");
    let unstable: Vec<&str> = rows.map(|row| row[column.unwrap()]).collect();
    assert_eq!(unstable, ["0", "2"]);

    let html = fs::read_to_string(dir.join("index.html")).unwrap();
    assert!(html.contains("\"unstableRuns\":2"));
}

#[test]
fn strict_gates_refuse_an_exploding_condition() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("sweep");
    exploding_sweep(&dir);

    let refused = cmd_compare(CompareArgs {
        baseline: vec![dir.clone()],
        against: vec![dir.clone()],
        baseline_condition: Some(0),
        against_condition: Some(1),
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: None,
        out_csv: None,
        out_md: None,
        strict: true,
    })
    .expect_err("--strict must fail")
    .to_string();
    assert!(refused.contains("candidate: 2/2 run(s) are unstable"));
    assert!(!refused.contains("baseline: 2/2 run(s) are unstable"));

    let out = tmp.path().join("paired.json");
    run_paired(&dir, &format!("--out={}", out.display())).expect_err("--fail-on-caveats must fail");
    let report = read_json(out);
    assert_eq!(report["caveats"]["unstable_runs"], 2);
    let flagged = report["caveats"]["flagged_runs"].as_array().unwrap();
    let unstable: Vec<bool> = flagged
        .iter()
        .map(|run| {
            run["reasons"]
                .as_array()
                .unwrap()
                .contains(&json!("unstable"))
        })
        .collect();
    assert_eq!(unstable, [false, false, true, true]);
}

#[test]
fn the_gates_find_what_the_sweep_recorded_as_unconverged() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("sweep");
    exploding_sweep(&dir);
    let path = dir.join(SWEEP_SUMMARY_FILENAME);
    let mut summary = read_json(path.clone());
    summary["conditions"][0]["caveats"]["unconverged_observables"] = json!(["potential"]);
    summary["conditions"][1]["caveats"]["unconverged_observables"] = json!([]);
    fs::write(&path, summary.to_string()).unwrap();

    let sides = |condition| recorded_unconverged(std::slice::from_ref(&dir), condition).unwrap();
    let potential = BTreeSet::from(["potential".to_string()]);
    assert_eq!(sides(Some(0)), potential);
    assert_eq!(sides(Some(1)), BTreeSet::new());
    assert_eq!(sides(None), potential);
    // Run files alone say nothing about each other.
    let run = [dir.join("run_c000_s1.json")];
    assert_eq!(recorded_unconverged(&run, None).unwrap(), BTreeSet::new());

    let table = tmp.path().join("paired.csv");
    run_paired(&dir, &format!("--out-csv={}", table.display())).expect_err("caveats must fail");
    let table = fs::read_to_string(table).unwrap();
    assert!(
        table.contains("unconverged_observables: potential"),
        "{table}"
    );
}
