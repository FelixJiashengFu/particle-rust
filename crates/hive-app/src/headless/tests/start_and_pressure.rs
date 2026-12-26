//! Runs that start from a saved frame, and output of runs at constant pressure.

use std::path::Path;

use hive_analytics::read_extended_xyz;
use serde_json::Value;

use super::cpu_run_args;
use crate::cli::{AnalyzeArgs, FrameSelector};
use crate::headless::{cmd_analyze, cmd_run};

const FLUID: &str = r"
name: Restart test
simulation:
  count: 125
  threeDimensions: true
  boundary: periodic
  initialLattice: true
  initTemperature: 1.2
  minGridSize: 2.5
  dT: 0.004
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: 3.6
  barostat: CellRescale
  targetPressure: 1.0
  compressibility: 0.5
  barostatTau: 0.5
  barostatEvery: 5
  size: { width: 6, height: 6, depth: 6 }
particles:
  A: { mass: 1, distribution: 2 }
  B: { mass: 2, distribution: 1 }
interactions:
  lennardJones:
    A-A: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
    A-B: { epsilon: 1.0, sigma: 0.9, shiftedForceCutoff: 2.5 }
    B-B: { epsilon: 0.8, sigma: 0.9, shiftedForceCutoff: 2.5 }
";

fn json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn a_continued_run_follows_the_uninterrupted_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("in.yml"), FLUID).unwrap();

    let mut straight = cpu_run_args(path("in.yml"), 60, path("straight.json"));
    straight.out_xyz = Some(path("straight.xyz"));
    straight.xyz_every = Some(30);
    straight.out_csv = Some(path("straight.csv"));
    cmd_run(straight).unwrap();

    let mut continued = cpu_run_args(path("in.yml"), 30, path("continued.json"));
    continued.start_from = Some(path("straight.xyz"));
    continued.start_frame = FrameSelector::Index(1);
    continued.out_xyz = Some(path("continued.xyz"));
    continued.xyz_every = Some(10);
    cmd_run(continued).unwrap();

    let frames = read_extended_xyz(&path("straight.xyz")).unwrap();
    let continued = read_extended_xyz(&path("continued.xyz")).unwrap();
    let steps: Vec<u64> = continued.iter().map(|frame| frame.step).collect();
    assert_eq!((frames.len(), steps), (3, vec![30, 40, 50, 60]));
    let last = &continued[3];
    assert_ne!(frames[0].box_size, frames[2].box_size);
    for k in 0..3 {
        assert!((last.box_size[k] - frames[2].box_size[k]).abs() < 1e-4);
    }
    let by_id = |snap: &hive_core::ParticleSnapshot| {
        let mut rows: Vec<_> = (0..snap.len())
            .map(|i| (snap.orig_ids[i], snap.types[i], snap.unwrapped_positions[i]))
            .collect();
        rows.sort_by_key(|r| r.0);
        rows
    };
    for (a, b) in by_id(last).iter().zip(by_id(&frames[2])) {
        assert_eq!((a.0, a.1), (b.0, b.1));
        for k in 0..3 {
            // Saved coordinates have six decimals.
            assert!((a.2[k] - b.2[k]).abs() < 1e-3, "{a:?} {b:?}");
        }
    }

    let start = &json(&path("continued.json"))["provenance"]["start_frame"];
    assert_eq!((&start["frame"], &start["step"]), (&1.into(), &30.into()));
    assert_eq!(start["sha256"].as_str().unwrap().len(), 64);
    assert!(json(&path("straight.json"))["provenance"]["start_frame"].is_null());
}

#[test]
fn a_trajectory_without_its_end_can_be_continued_and_analyzed() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("in.yml"), FLUID).unwrap();
    let mut first = cpu_run_args(path("in.yml"), 30, path("first.json"));
    first.out_xyz = Some(path("cut.xyz"));
    first.xyz_every = Some(10);
    cmd_run(first).unwrap();
    let whole = std::fs::read(path("cut.xyz")).unwrap();
    std::fs::write(path("cut.xyz"), &whole[..whole.len() - 500]).unwrap();

    let from = |frame| {
        let mut args = cpu_run_args(path("in.yml"), 5, path("next.json"));
        args.start_from = Some(path("cut.xyz"));
        args.start_frame = frame;
        cmd_run(args)
    };
    from(FrameSelector::Last).unwrap();
    let start = &json(&path("next.json"))["provenance"]["start_frame"];
    assert_eq!((&start["frame"], &start["step"]), (&2.into(), &20.into()));
    assert!(from(FrameSelector::Index(3)).is_err());

    cmd_analyze(AnalyzeArgs {
        trajectory: path("cut.xyz"),
        out_json: Some(path("analysis.json")),
        ..Default::default()
    })
    .unwrap();
    let analysis = json(&path("analysis.json"));
    assert_eq!(analysis["step"], 20);
    assert_eq!(analysis["thermodynamics"]["samples_recorded"], 3);
}

#[test]
fn a_continued_run_keeps_thermostat_overrides_and_its_source_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    // The schedule holds T = 1.2 for the whole run.
    let schedule = "annealing:\n  - { name: hold, duration_steps: 1000, start_target_v2: 3.6, end_target_v2: 3.6, strength: 1.0 }\n";
    let text = FLUID.replace("CellRescale", "None") + schedule;
    std::fs::write(path("in.yml"), text).unwrap();
    let mut first = cpu_run_args(path("in.yml"), 20, path("first.json"));
    first.out_xyz = Some(path("frames.xyz"));
    first.xyz_every = Some(10);
    cmd_run(first).unwrap();

    let mut hot = cpu_run_args(path("in.yml"), 200, path("hot.json"));
    hot.start_from = Some(path("frames.xyz"));
    hot.set = vec![
        "simulation.targetVelocity=12".into(),
        "simulation.langevinGamma=5".into(),
    ];
    cmd_run(hot).unwrap();
    let hot = json(&path("hot.json"));
    let temperature = hot["thermodynamics"]["temperature"].as_f64();
    assert!(temperature.is_some_and(|t| t > 2.8), "{temperature:?}");

    let before = std::fs::read(path("frames.xyz")).unwrap();
    let mut same = cpu_run_args(path("in.yml"), 10, path("same.json"));
    same.start_from = Some(path("frames.xyz"));
    same.out_xyz = Some(dir.path().join(".").join("frames.xyz"));
    let error = cmd_run(same).unwrap_err();
    assert!(error.to_string().contains("overwrite"), "{error:#}");
    assert_eq!(std::fs::read(path("frames.xyz")).unwrap(), before);
}

#[test]
fn constant_pressure_output_has_the_volume_and_density() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("npt.yml"), FLUID).unwrap();
    let fixed = FLUID.replace("CellRescale", "None");
    std::fs::write(path("nvt.yml"), fixed).unwrap();
    for name in ["npt", "nvt"] {
        let mut args = cpu_run_args(
            path(&format!("{name}.yml")),
            60,
            path(&format!("{name}.json")),
        );
        args.out_csv = Some(path(&format!("{name}.csv")));
        args.analysis.thermo_every = Some(5);
        cmd_run(args).unwrap();
    }
    let csv = |name: &str| std::fs::read_to_string(path(name)).unwrap();
    let npt = csv("npt.csv");
    assert!(npt.lines().next().unwrap().ends_with("B_count,volume"));
    assert!(!csv("nvt.csv").contains("volume"));
    let volumes: Vec<f64> = npt
        .lines()
        .skip(1)
        .map(|line| line.rsplit(',').next().unwrap().parse().unwrap())
        .collect();
    assert_eq!((volumes.len(), volumes[0]), (13, 216.0));
    assert!(volumes.windows(2).any(|w| w[0] != w[1]));

    let statistics = &json(&path("npt.json"))["statistics"];
    assert_eq!(statistics["ensemble"], "npt");
    assert!(statistics["thermo"]["cv_per_particle"].is_null());
    let density = statistics["thermo"]["density"]["mean"].as_f64().unwrap();
    let last = 125.0 / volumes[12];
    assert!((density / last - 1.0).abs() < 0.1, "{density} {last}");
    let fixed = &json(&path("nvt.json"))["statistics"];
    assert_eq!(fixed["ensemble"], "nvt");
    assert!(fixed["thermo"].get("density").is_none());
}

#[test]
fn a_start_frame_explicitly_at_rest_is_not_randomized() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("in.yml"), FLUID.replace("CellRescale", "None")).unwrap();
    let mut text = String::new();
    for (property, velocity) in [(":velocities:R:3", " 0 0 0"), ("", "")] {
        text += &format!(
            "64\nLattice=\"8 0 0 0 8 0 0 0 8\" pbc=\"T T T\" Properties=species:S:1:pos:R:3{property}\n"
        );
        for i in 0..64 {
            let at = |k: i32| f64::from(k) * 2.0 + 0.5;
            text += &format!(
                "B {} {} {}{velocity}\n",
                at(i % 4),
                at(i / 4 % 4),
                at(i / 16)
            );
        }
    }
    std::fs::write(path("frames.xyz"), text).unwrap();
    let mut args = cpu_run_args(path("in.yml"), 0, path("out.json"));
    args.start_from = Some(path("frames.xyz"));
    args.start_frame = FrameSelector::Index(0);
    args.out_xyz = Some(path("out.xyz"));
    args.restart.overwrite = true;
    cmd_run(args.clone()).unwrap();
    let at_rest = || {
        read_extended_xyz(&path("out.xyz")).unwrap()[0]
            .velocities
            .iter()
            .all(|v| *v == [0.0; 3])
    };
    assert!(at_rest());
    args.set = vec!["simulation.initTemperature=2".into()];
    let error = cmd_run(args.clone()).unwrap_err();
    assert!(error.to_string().contains("has no effect"), "{error:#}");
    args.start_frame = FrameSelector::Last;
    cmd_run(args).unwrap();
    assert!(!at_rest());
}

#[test]
fn frames_without_velocities_start_thermal_and_mismatches_are_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    std::fs::write(path("in.yml"), FLUID.replace("CellRescale", "None")).unwrap();
    let frame = |pbc: &str, species: &str| {
        let mut text = format!(
            "64\nLattice=\"8 0 0 0 8 0 0 0 8\" pbc=\"{pbc}\" Properties=species:S:1:pos:R:3\n"
        );
        for i in 0..64 {
            let at = |k: i32| f64::from(k) * 2.0 + 0.5;
            text += &format!("{species} {} {} {}\n", at(i % 4), at(i / 4 % 4), at(i / 16));
        }
        text
    };
    std::fs::write(path("start.xyz"), frame("T T T", "B")).unwrap();
    std::fs::write(path("open.xyz"), frame("F F F", "B")).unwrap();
    std::fs::write(path("other.xyz"), frame("T T T", "Xe")).unwrap();

    let run_with = |file: &str, set: &[&str]| {
        let mut args = cpu_run_args(path("in.yml"), 0, path("out.json"));
        args.start_from = Some(path(file));
        args.out_csv = Some(path("out.csv"));
        args.out_xyz = Some(path("out.xyz"));
        args.restart.overwrite = true;
        args.set = set.iter().map(|s| (*s).to_string()).collect();
        cmd_run(args)
    };
    let run = |file: &str| run_with(file, &[]);
    run("start.xyz").unwrap();
    assert_eq!(
        read_extended_xyz(&path("out.xyz")).unwrap()[0].box_size,
        [8.0; 3]
    );
    let csv = std::fs::read_to_string(path("out.csv")).unwrap();
    let row: Vec<f64> = csv
        .lines()
        .nth(1)
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    assert!((row[5] / 1.2 - 1.0).abs() < 0.3, "temperature {}", row[5]);
    assert_ne!(row[3], 0.0, "the forces were not evaluated");

    let error = run("open.xyz").unwrap_err();
    assert!(error.to_string().contains("periodic"), "{error:#}");
    let error = run("other.xyz").unwrap_err();
    assert!(error.to_string().contains("Xe"), "{error:#}");
    for pbc in ["T F T", "F T T", "T F F"] {
        std::fs::write(path("slab.xyz"), frame(pbc, "B")).unwrap();
        let error = run("slab.xyz").unwrap_err();
        assert!(
            error.to_string().contains("only some directions"),
            "{error:#}"
        );
    }

    // Without a box in the file, the configured one stays.
    let boxless = frame("T T T", "B").replace("Lattice=\"8 0 0 0 8 0 0 0 8\" ", "");
    std::fs::write(path("boxless.xyz"), boxless).unwrap();
    run_with("boxless.xyz", &["simulation.size.width=9"]).unwrap();
    let kept = read_extended_xyz(&path("out.xyz")).unwrap()[0].box_size;
    assert_eq!(kept, [9.0, 6.0, 6.0]);
    // A plain XYZ file says nothing about the box or the boundaries.
    let rows: Vec<String> = frame("", "B").lines().skip(2).map(String::from).collect();
    let plain = format!("64\nfrom another program\n{}\n", rows.join("\n"));
    std::fs::write(path("plain.xyz"), &plain).unwrap();
    run("plain.xyz").unwrap();

    // Walls do not move, so every particle has to start between them.
    let walls = FLUID
        .replace("CellRescale", "None")
        .replace("periodic", "softWall")
        .replace(
            "width: 6, height: 6, depth: 6",
            "width: 8, height: 8, depth: 8",
        );
    std::fs::write(path("in.yml"), walls).unwrap();
    run("plain.xyz").unwrap();
    std::fs::write(path("centered.xyz"), plain.replace("B 0.5 ", "B -3.5 ")).unwrap();
    let error = run("centered.xyz").unwrap_err();
    assert!(error.to_string().contains("outside the walls"), "{error:#}");
    std::fs::write(path("in.yml"), FLUID.replace("CellRescale", "None")).unwrap();

    // Settings that the frame decides are refused instead of being recorded without effect.
    for (set, accepted) in [
        ("simulation.count=8", false),
        ("simulation.size.width=9", false),
        ("simulation.initTemperature=2", true),
        ("particles.B.distribution=3", false),
    ] {
        let result = run_with("start.xyz", &[set]);
        assert_eq!(result.is_ok(), accepted, "{set}: {result:?}");
    }
}

#[test]
fn start_frames_bring_only_what_stays_true() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    // Names that the format cannot hold are written in another form.
    let yaml = FLUID
        .replace("CellRescale", "None")
        .replace("  A: { mass", "  \"A one\": { mass")
        .replace("    A-A:", "    A one-A one:")
        .replace("    A-B:", "    A one-B:");
    std::fs::write(path("in.yml"), yaml).unwrap();
    let mut first = cpu_run_args(path("in.yml"), 5, path("first.json"));
    first.out_xyz = Some(path("first.xyz"));
    cmd_run(first).unwrap();
    let saved = std::fs::read_to_string(path("first.xyz")).unwrap();
    assert!(saved.contains("cluster_id") && saved.contains("A_one"));

    let continued = |file: &str| {
        let mut args = cpu_run_args(path("in.yml"), 4, path("next.json"));
        args.start_from = Some(path(file));
        args.out_xyz = Some(path("next.xyz"));
        args.xyz_every = Some(2);
        cmd_run(args)
    };
    continued("first.xyz").unwrap();
    let next = std::fs::read_to_string(path("next.xyz")).unwrap();
    assert!(!next.contains("cluster_id"), "labels of the start frame");

    // The first particle row again, with its id.
    let mut lines: Vec<&str> = saved.lines().collect();
    lines[3] = lines[2];
    std::fs::write(path("twins.xyz"), lines.join("\n")).unwrap();
    let error = continued("twins.xyz").unwrap_err();
    assert!(error.to_string().contains("repeat"), "{error:#}");
}
