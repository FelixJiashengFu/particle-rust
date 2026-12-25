//! What could mix, lock away or damage the runs of a sweep.

mod common;

use std::fs;

use common::{assert_same_study, text, Lab, LJ};

const SHORT: [&str; 6] = [
    "--param",
    "simulation.targetVelocity=2.4,3.0",
    "--seeds",
    "1,2",
    "--steps",
    "200",
];

fn with<'a>(args: &[&'a str], more: &[&'a str]) -> Vec<&'a str> {
    [args, more].concat()
}

/// Puts a finished study back to where it was before it was published.
fn reopen(lab: &Lab, study: &str) {
    fs::rename(lab.path(study), lab.path(&format!("{study}.partial"))).unwrap();
}

#[test]
fn particle_counts_in_a_fixed_and_in_a_growing_box_are_not_mixed() {
    let lab = Lab::new();
    let fixed = ["--param", "simulation.count=64,125", "--steps", "5"];
    let growing = ["--sizes", "64,125", "--steps", "5"];
    for (study, first, second) in [("a", fixed, growing), ("b", growing, fixed)] {
        lab.sweep_ok(study, &first);
        reopen(&lab, study);
        let err = lab.sweep_err(study, &with(&second, &["--resume"]));
        assert!(err.contains("constant_density"), "{err}");
    }
}

#[test]
fn an_option_that_repeats_a_default_is_still_another_option() {
    let lab = Lab::new();
    let sizes = ["--sizes", "64,216", "--steps", "5"];
    lab.sweep_ok("study", &sizes);
    let default = lab.json("study/run_c000_s42.json")["provenance"]["analytics_params"].clone();
    let range = default["rdf_r_max"].to_string();
    let explicit = with(&sizes, &["--rdf-r-max", &range]);
    let err = lab.sweep_err("other", &with(&explicit, &["--reuse", "study"]));
    assert!(
        err.contains("analytics.rdf_r_max (there nothing, here"),
        "{err}"
    );
}

#[test]
fn a_repeated_value_is_refused() {
    let lab = Lab::new();
    for axis in [
        ["--param", "simulation.targetVelocity=2.5,3,3.0"],
        ["--linspace", "simulation.targetVelocity=3:3:2"],
        ["--sizes", "64,27,64"],
    ] {
        let err = lab.sweep_err("study", &axis);
        assert!(err.contains("more than once"), "{err}");
    }
}

/// A full disk or a power cut can end the journal anywhere, also within a character.
#[test]
fn a_journal_that_ends_within_a_character_keeps_its_other_lines() {
    let lab = Lab::new();
    lab.sweep_ok("study", &SHORT);
    lab.sweep_ok("whole", &SHORT);
    let journal = lab.path("study/sweep_runs.jsonl");
    let mut bytes = fs::read(&journal).unwrap();
    bytes.extend_from_slice("{\"condition_index\":1,\"error\":\"盘".as_bytes());
    bytes.pop();
    fs::write(&journal, bytes).unwrap();
    let output = lab.sweep_ok("reused", &with(&SHORT, &["--reuse", "study"]));
    assert!(output.contains("Reused 4 more run(s)"), "{output}");
    reopen(&lab, "study");
    let output = lab.sweep_ok("study", &with(&SHORT, &["--resume"]));
    assert!(
        output.contains("Continuing with 4 finished run(s)"),
        "{output}"
    );
    assert_same_study(&lab.path("whole"), &lab.path("study"));
}

#[test]
fn a_sweep_that_died_before_its_first_run_can_be_resumed() {
    let lab = Lab::new();
    let partial = lab.path("study.partial");
    fs::create_dir(&partial).unwrap();
    fs::write(partial.join("config.yml"), "half a conf").unwrap();
    fs::write(lab.path("study.partial.lock"), "").unwrap();
    lab.sweep_ok("study", &with(&SHORT, &["--resume"]));
    assert_eq!(
        fs::read_to_string(lab.path("study/config.yml")).unwrap(),
        LJ
    );
    assert!(!lab.path("study.partial.lock").exists());

    // Files of someone else are neither used nor removed.
    let foreign = lab.path("other.partial");
    fs::create_dir(&foreign).unwrap();
    fs::write(foreign.join("notes.txt"), "mine").unwrap();
    let err = lab.sweep_err("other", &with(&SHORT, &["--resume"]));
    assert!(err.contains("not empty"), "{err}");
    assert!(foreign.join("notes.txt").exists());
}

#[test]
fn a_changed_configuration_file_is_replaced_by_the_one_that_was_simulated() {
    let lab = Lab::new();
    lab.sweep_ok("study", &SHORT);
    reopen(&lab, "study");
    fs::write(lab.path("study.partial/config.yml"), "name: other").unwrap();
    lab.sweep_ok("study", &with(&SHORT, &["--resume"]));
    assert_eq!(
        fs::read_to_string(lab.path("study/config.yml")).unwrap(),
        LJ
    );
}

/// 8000 x 8000 pairs are more than the contact analysis accepts.
#[test]
fn seeds_are_not_added_to_a_condition_that_is_left_out() {
    let lab = Lab::new();
    let box_edges = ["width", "height", "depth"].map(|edge| format!("simulation.size.{edge}=30"));
    let mut args = vec!["--param", "simulation.count=64,8000", "--steps", "1"];
    args.extend(box_edges.iter().flat_map(|edge| ["--set", edge]));
    args.extend(["--out-materials", "--materials-cutoff", "40"]);
    args.extend(["--seeds", "1,2", "--allow-failures", "--max-seeds", "8"]);
    args.extend(["--target", "thermodynamics.pressure=1e-9"]);
    let output = lab.sweep("study", &args);
    assert!(output.status.success(), "{}", text(&output));
    let summary = lab.json("study/sweep_summary.json");
    assert_eq!(summary["conditions"][0]["n_seeds"], 8);
    let failed = summary["failed_runs"].as_array().unwrap();
    assert_eq!(failed.len(), 2, "{failed:?}");
}

#[test]
fn a_study_can_grow_after_a_trajectory_analysis() {
    let lab = Lab::new();
    let grid = with(&SHORT, &["--out-xyz", "--xyz-every", "50"]);
    lab.sweep_ok("study", &grid);
    let analysis = std::process::Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .current_dir(lab.path(""))
        .args(["trajectory", "structure-factor", "--k-max", "4"])
        .args(["--sweep-dir", "study"])
        .output()
        .unwrap();
    assert!(analysis.status.success(), "{}", text(&analysis));
    assert!(lab
        .json("study/run_c000_s1.json")
        .get("trajectory")
        .is_some());

    let mut larger = grid.clone();
    larger[3] = "1,2,3";
    let output = lab.sweep_ok("grown", &with(&larger, &["--reuse", "study"]));
    assert!(output.contains("Reused 4 more run(s)"), "{output}");
    lab.sweep_ok("fresh", &larger);
    assert_same_study(&lab.path("fresh"), &lab.path("grown"));
}

#[test]
fn a_study_is_named_after_its_file_and_readable_by_others() {
    let lab = Lab::new();
    lab.sweep_ok("study", &["--steps", "1"]);
    assert_eq!(lab.json("study/manifest.json")["name"], "lj");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |name: &str| {
            let meta = fs::metadata(lab.path("study").join(name)).unwrap();
            meta.permissions().mode()
        };
        for name in ["sweep_plan.json", "sweep_runs.jsonl"] {
            assert_eq!(mode(name), mode("manifest.json"), "{name}");
        }
    }
}

/// `compare` does not accept a run summary of this size, but the study must not be lost.
#[test]
fn curves_beyond_the_limit_of_one_run_do_not_stop_the_study() {
    let lab = Lab::new();
    let args = [
        "--steps",
        "24000",
        "--thermo-every",
        "1",
        "--include-curves",
    ];
    let output = lab.sweep("study", &with(&args, &["--set", "simulation.count=8"]));
    assert!(output.status.success(), "{}", text(&output));
    assert!(text(&output).contains("exceed 16 MiB"), "{}", text(&output));
}
