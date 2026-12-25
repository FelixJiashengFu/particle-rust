//! Interrupted, divided, extended and partly failing sweeps, through the command line.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

const LJ: &str = r#"
simulation:
  count: 64
  dT: 0.004
  size: { width: 4.6, height: 4.6, depth: 4.6 }
  threeDimensions: true
  boundary: periodic
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: 3.0
  minGridSize: 2.2
  initialLattice: true
particles:
  Ar: { color: "4fc3f7", mass: 1.0, radius: 0.5 }
interactions:
  lennardJones:
    Ar-Ar: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.2 }
"#;

struct Lab {
    dir: tempfile::TempDir,
}

impl Lab {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        fs::write(dir.path().join("lj.yml"), LJ).expect("write configuration");
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn command(&self, out: &str, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"));
        command.current_dir(self.dir.path());
        command
            .args(["sweep", "lj.yml", "--out-dir", out])
            .args(args);
        command
    }

    fn sweep(&self, out: &str, args: &[&str]) -> Output {
        self.command(out, args).output().expect("run sweep")
    }

    fn sweep_ok(&self, out: &str, args: &[&str]) -> String {
        let output = self.sweep(out, args);
        assert!(output.status.success(), "{}", text(&output));
        String::from_utf8(output.stdout).expect("UTF-8")
    }

    fn sweep_err(&self, out: &str, args: &[&str]) -> String {
        let output = self.sweep(out, args);
        assert!(!output.status.success(), "{}", text(&output));
        assert!(!self.path(out).exists(), "a failed sweep must not publish");
        String::from_utf8(output.stderr).expect("UTF-8")
    }

    fn json(&self, name: &str) -> Value {
        let text = fs::read_to_string(self.path(name)).expect(name);
        serde_json::from_str(&text).expect(name)
    }
}

fn text(output: &Output) -> String {
    format!(
        "{:?}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// Contents of a study without the times at which it was computed.
fn contents(dir: &Path) -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir).expect("study directory") {
        let path = entry.expect("entry").path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        // These repeat the other files or their checksums.
        if ["SHA256SUMS.txt", "ro-crate-metadata.json", "index.html"].contains(&name.as_str()) {
            continue;
        }
        let text = String::from_utf8_lossy(&fs::read(&path).expect("file")).into_owned();
        let keep =
            |line: &&str| !line.contains("\"wall_seconds\"") && !line.contains("\"timestamp_utc\"");
        let mut text: Vec<&str> = text.lines().filter(keep).collect();
        if name == "sweep_runs.jsonl" {
            text = text
                .iter()
                .map(|line| line.split("\"files\"").next().unwrap())
                .collect();
        }
        files.insert(name, text.join("\n"));
    }
    files
}

fn assert_same_study(a: &Path, b: &Path) {
    let (a, b) = (contents(a), contents(b));
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (name, text) in &a {
        assert!(*text == b[name], "{name} differs");
    }
}

const GRID: [&str; 6] = [
    "--param",
    "simulation.targetVelocity=2.4,3.0,3.6",
    "--seeds",
    "3,1,2",
    "--steps",
    "600",
];

fn with<'a>(args: &[&'a str], more: &[&'a str]) -> Vec<&'a str> {
    [args, more].concat()
}

#[test]
fn a_killed_sweep_continues_and_gives_the_same_study() {
    let lab = Lab::new();
    let grid = with(&GRID, &["--jobs", "2", "--out-xyz", "--xyz-every", "200"]);
    lab.sweep_ok("whole", &grid);

    let mut child = lab
        .command("cut", &grid)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("start sweep");
    let journal = lab.path("cut.partial/sweep_runs.jsonl");
    let started = Instant::now();
    let finished = || fs::read_to_string(&journal).map_or(0, |text| text.lines().count());
    while finished() < 3 && started.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(2));
    }
    child.kill().expect("kill the sweep");
    child.wait().expect("wait for the sweep");
    let kept = finished();
    assert!(
        (3..9).contains(&kept),
        "killed too late to test anything: {kept} runs"
    );

    // The computer may also have lost data that was not on the disk yet.
    let first: Value = serde_json::from_str(
        fs::read_to_string(&journal)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let damaged = first["files"]
        .as_object()
        .unwrap()
        .keys()
        .next()
        .unwrap()
        .clone();
    fs::write(lab.path("cut.partial").join(&damaged), "{").unwrap();
    let mut torn = fs::read_to_string(&journal).unwrap();
    torn.push_str("{\"condition_index\":2,\"par");
    fs::write(&journal, torn).unwrap();

    let refusal = lab.sweep_err("cut", &grid);
    assert!(refusal.contains("--resume"), "{refusal}");
    let output = lab.sweep_ok("cut", &with(&grid, &["--resume"]));
    let expected = format!("Continuing with {} finished run(s)", kept - 1);
    assert!(output.contains(&expected), "{output}");
    assert_same_study(&lab.path("whole"), &lab.path("cut"));
    assert!(!lab.path("cut.partial").exists());
}

#[test]
fn the_number_of_simultaneous_runs_does_not_change_the_study() {
    let lab = Lab::new();
    lab.sweep_ok("one", &with(&GRID, &["--jobs", "1", "--out-bundles"]));
    lab.sweep_ok("many", &with(&GRID, &["--jobs", "9", "--out-bundles"]));
    assert_same_study_with_bundles(&lab.path("one"), &lab.path("many"));
}

fn assert_same_study_with_bundles(a: &Path, b: &Path) {
    let runs = |dir: &Path| -> Vec<PathBuf> {
        let entries = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path());
        let mut runs: Vec<_> = entries.filter(|path| path.is_dir()).collect();
        runs.sort();
        runs
    };
    let (runs_a, runs_b) = (runs(a), runs(b));
    assert_eq!(runs_a.len(), 9);
    for (run_a, run_b) in runs_a.iter().zip(&runs_b) {
        assert_same_study(run_a, run_b);
    }
}

#[test]
fn parts_from_several_machines_make_the_whole_study() {
    let lab = Lab::new();
    lab.sweep_ok("whole", &GRID);
    let hint = lab.sweep_ok("part1", &with(&GRID, &["--shard", "1/2"]));
    assert!(hint.contains("--reuse"), "{hint}");
    lab.sweep_ok("part2", &with(&GRID, &["--shard", "2/2"]));
    assert!(
        !lab.path("part1/manifest.json").exists(),
        "a part is not a study"
    );

    let merged = lab.sweep_ok("merged", &with(&GRID, &["--reuse", "part1", "part2"]));
    assert!(
        merged.contains("Reused 5 more run(s) of `part1`"),
        "{merged}"
    );
    assert!(
        merged.contains("Reused 4 more run(s) of `part2`"),
        "{merged}"
    );
    assert_same_study(&lab.path("whole"), &lab.path("merged"));
}

#[test]
fn a_finished_study_grows_by_seeds_and_conditions() {
    let lab = Lab::new();
    lab.sweep_ok("small", &GRID);
    let larger = [
        "--param",
        "simulation.targetVelocity=1.8,3.6,2.4",
        "--seeds",
        "1,2,3,4",
        "--steps",
        "600",
    ];
    let output = lab.sweep_ok("grown", &with(&larger, &["--reuse", "small"]));
    assert!(output.contains("Reused 6 more run(s)"), "{output}");
    lab.sweep_ok("fresh", &larger);
    assert_same_study(&lab.path("fresh"), &lab.path("grown"));
}

#[test]
fn runs_that_were_computed_differently_or_changed_are_not_reused() {
    let lab = Lab::new();
    lab.sweep_ok("study", &GRID);
    let mut longer = GRID;
    longer[5] = "700";
    let err = lab.sweep_err("other", &with(&longer, &["--reuse", "study"]));
    assert!(err.contains("steps (there 600, here 700)"), "{err}");
    fs::remove_dir_all(lab.path("other.partial")).unwrap();

    let run = lab.path("study/run_c001_s1.json");
    fs::write(&run, fs::read_to_string(&run).unwrap().replace("0", "1")).unwrap();
    let err = lab.sweep_err("other", &with(&GRID, &["--reuse", "study"]));
    assert!(err.contains("was changed after its sweep"), "{err}");
}

/// The contact analysis of the second condition would have to look at 8000 x 8000 pairs.
const PARTLY_FAILING: [&str; 17] = [
    "--param",
    "simulation.count=64,8000",
    "--set",
    "simulation.size.width=30",
    "--set",
    "simulation.size.height=30",
    "--set",
    "simulation.size.depth=30",
    "--seeds",
    "1,2",
    "--steps",
    "1",
    "--out-materials",
    "--materials-cutoff",
    "40",
    "--jobs",
    "2",
];

#[test]
fn a_failed_run_costs_only_its_own_condition() {
    let lab = Lab::new();
    let err = lab.sweep_err("study", &PARTLY_FAILING);
    assert!(err.contains("2 run(s) failed, 2 finished"), "{err}");
    assert!(err.contains("condition 1 with seed"), "{err}");
    assert!(err.contains("25 million"), "{err}");

    lab.sweep_ok(
        "study",
        &with(&PARTLY_FAILING, &["--resume", "--allow-failures"]),
    );
    let summary = lab.json("study/sweep_summary.json");
    assert_eq!(summary["conditions"].as_array().unwrap().len(), 1);
    assert_eq!(summary["conditions"][0]["condition_index"], 0);
    assert_eq!(summary["failed_runs"].as_array().unwrap().len(), 2);
    let manifest = lab.json("study/manifest.json");
    assert_eq!(manifest["failed_runs"], summary["failed_runs"]);
    let html = std::fs::read_to_string(lab.path("study/index.html")).unwrap();
    assert!(html.contains("\"failedRuns\":2") && html.contains("\"leftOut\":\"1\""));
    assert_eq!(manifest["conditions"].as_array().unwrap().len(), 1);
    assert!(!lab.path("study/run_c001_s1.json").exists());
}

#[test]
fn seeds_are_added_until_the_interval_is_narrow_enough() {
    let lab = Lab::new();
    let metric = "statistics.thermo.pressure.mean";
    let args = ["--seeds", "1,2", "--steps", "600", "--max-seeds", "40"];
    let output = lab.sweep_ok(
        "coarse",
        &with(&args, &["--target", &format!("{metric}=0.5")]),
    );
    assert!(output.contains("is met with"), "{output}");
    let stats = &lab.json("coarse/sweep_summary.json")["conditions"][0]["observables"][metric];
    let n = stats["n"].as_u64().unwrap();
    assert!((5..=40).contains(&n), "{n} seeds");
    assert!(stats["sem"].as_f64().unwrap() * 2.0 < 0.5);

    let args = ["--seeds", "1,2", "--steps", "60", "--max-seeds", "6"];
    let output = lab.sweep(
        "fine",
        &with(&args, &["--target", &format!("{metric}=0.0001%")]),
    );
    assert!(output.status.success(), "{}", text(&output));
    assert!(
        text(&output).contains("still miss the target"),
        "{}",
        text(&output)
    );
    assert_eq!(
        lab.json("fine/sweep_summary.json")["seeds"],
        serde_json::json!([1, 2, 3, 4, 5, 6])
    );

    let err = lab.sweep_err(
        "typo",
        &with(&args, &["--target", "statistics.pressure=1%"]),
    );
    for message in ["Warning: the first run has no", "Error: no run has an"] {
        let message = format!("{message} observable `statistics.pressure`");
        assert!(err.contains(&message), "{err}");
    }
    assert!(err.contains(metric), "{err}");
}

#[test]
fn the_study_contains_the_configuration_that_was_simulated() {
    let lab = Lab::new();
    let mut child = lab
        .command("study", &GRID)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let copy = lab.path("study.partial/config.yml");
    let started = Instant::now();
    while !copy.exists() && started.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(2));
    }
    // Editing or losing the original while the sweep runs must not matter.
    fs::remove_file(lab.path("lj.yml")).unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(
        fs::read_to_string(lab.path("study/config.yml")).unwrap(),
        LJ
    );
    let sums = fs::read_to_string(lab.path("study/SHA256SUMS.txt")).unwrap();
    let recorded = lab.json("study/manifest.json")["config_sha256"].clone();
    assert!(
        sums.contains(&format!("{}  config.yml", recorded.as_str().unwrap())),
        "{sums}"
    );
}

#[test]
fn two_processes_do_not_share_a_working_directory() {
    let lab = Lab::new();
    let slow = ["--seeds", "1", "--steps", "400000"];
    let mut child = lab
        .command("study", &slow)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let plan = lab.path("study.partial/sweep_plan.json");
    let started = Instant::now();
    while !plan.exists() && started.elapsed() < Duration::from_secs(60) {
        std::thread::sleep(Duration::from_millis(2));
    }
    let err = lab.sweep_err("study", &with(&slow, &["--resume"]));
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(err.contains("another process"), "{err}");
}

#[test]
fn sizes_keep_the_density_and_time_steps_cover_the_same_time() {
    let lab = Lab::new();
    lab.sweep_ok("sizes", &["--sizes", "64,216,512", "--steps", "5"]);
    for (index, count) in [64.0, 216.0, 512.0].into_iter().enumerate() {
        let run = lab.json(&format!("sizes/run_c00{index}_s42.json"));
        assert_eq!(run["particle_count"], count);
        let edges = run["box_size"].as_array().unwrap();
        let volume: f64 = edges.iter().map(|edge| edge.as_f64().unwrap()).product();
        assert!((count / volume - 64.0 / 4.6_f64.powi(3)).abs() < 1e-5);
    }
    let steps = ["--param", "simulation.dT=0.002,0.004,0.005"];
    lab.sweep_ok("time", &with(&steps, &["--time", "0.4"]));
    for (index, count) in [200, 100, 80].into_iter().enumerate() {
        let run = lab.json(&format!("time/run_c00{index}_s42.json"));
        assert_eq!(run["step"], count);
        assert!((run["sim_time"].as_f64().unwrap() - 0.4).abs() < 1e-6);
    }
    let output = lab.sweep("uneven", &with(&steps, &["--steps", "5"]));
    assert!(text(&output).contains("Use --time"), "{}", text(&output));
    let output = lab.sweep(
        "denser",
        &["--param", "simulation.count=27,64", "--steps", "5"],
    );
    assert!(text(&output).contains("Use --sizes"), "{}", text(&output));
}
