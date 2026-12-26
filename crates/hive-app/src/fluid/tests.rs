use std::path::{Path, PathBuf};

use clap::Parser;
use hive_analytics::fluid::Estimate;
use hive_analytics::read_extended_xyz;
use serde_json::Value;

use super::export::{thinned, with_error};
use super::Command;
use crate::cli::Cli;

const LJ: &str = r"
name: LJ test
simulation:
  count: 125
  threeDimensions: true
  boundary: periodic
  initialLattice: true
  minGridSize: 2.5
  dT: 0.004
  integrator: langevin
  langevinGamma: 2.0
  targetVelocity: 3.6
  maxVelocity: 1000
  maxForce: 1000000
  compressibility: 0.2
  barostatTau: 0.5
  size: { width: 6, height: 6, depth: 6 }
particles:
  A: { mass: 1, distribution: 1 }
  B: { mass: 2, distribution: 1 }
interactions:
  lennardJones:
    A-A: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
    A-B: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
    B-B: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
";

const IDEAL: &str = r"
name: Ideal gas
simulation:
  count: 64
  threeDimensions: false
  boundary: periodic
  minGridSize: 1.0
  dT: 0.02
  integrator: velocityVerlet
  langevinGamma: 5.0
  targetVelocity: 1.0
  compressibility: 2.0
  barostatTau: 0.1
  barostatEvery: 3
  size: { width: 8, height: 8, depth: 1 }
particles:
  A: { mass: 1, distribution: 1 }
";

struct Case {
    dir: tempfile::TempDir,
}

impl Case {
    fn new(yaml: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("in.yml"), yaml).unwrap();
        Self { dir }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    fn run(&self, study: &str, options: &str) -> anyhow::Result<()> {
        let config = self.path("in.yml");
        let out = self.path("out");
        let mut line = vec!["particle-dance", "fluid", study, config.to_str().unwrap()];
        line.extend(["--backend", "cpu", "--out", out.to_str().unwrap()]);
        line.extend(options.split_whitespace());
        match Cli::try_parse_from(line)?.command {
            Some(crate::cli::Command::Fluid(command)) => super::run(command),
            other => anyhow::bail!("unexpected command {other:?}"),
        }
    }

    fn summary(&self) -> Value {
        let text = std::fs::read_to_string(self.path("out/summary.json")).unwrap();
        serde_json::from_str(&text).unwrap()
    }
}

fn estimate(value: &Value) -> Estimate {
    serde_json::from_value(value.clone()).unwrap()
}

fn table(path: &Path) -> (Vec<String>, Vec<Vec<f64>>) {
    let mut reader = csv::Reader::from_path(path).unwrap();
    let header = reader.headers().unwrap().iter().map(String::from).collect();
    let rows = reader
        .records()
        .map(|r| r.unwrap().iter().map(|v| v.parse().unwrap()).collect())
        .collect();
    (header, rows)
}

#[test]
fn state_reports_the_exact_ideal_gas() {
    let case = Case::new(IDEAL);
    let options = "--pressure 0.5 --temperature 0.75 --seeds 3,4 --equilibrate 400 --steps 16000 --sample-every 8";
    // Waking other threads would cost far more than moving 64 particles.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    pool.unwrap()
        .install(|| case.run("state", options))
        .unwrap();

    let summary = case.summary();
    assert_eq!(summary["schema"], "particle-fluid-state/1");
    assert_eq!(summary["particles"], 64);
    assert_eq!(
        (&summary["temperature"], &summary["pressure"]),
        (&0.75.into(), &0.5.into())
    );
    let response = &summary["response"];
    for (name, exact) in [
        ("density", 64.0 * 0.5 / (65.0 * 0.75)),
        ("compressibility", 2.0),
        ("expansion", 1.0 / 0.75),
        ("heat_capacity", 2.0 + 1.0 / 64.0),
        ("internal_pressure", 0.5),
        ("kinetic_temperature", 0.75),
    ] {
        let e = estimate(&response[name]);
        assert!(
            e.deviation(exact).abs() < 4.5,
            "{name}: {e:?}, exact {exact}"
        );
        assert!(e.sem < 0.12 * exact, "{name}: {e:?}");
    }
    assert_eq!(summary["runs"].as_array().unwrap().len(), 2);
    assert!(summary["runs"][0]["accepted"].as_u64().unwrap() > 1000);

    let (header, rows) = table(&case.path("out/samples.csv"));
    assert_eq!(header[..5], ["seed", "step", "time", "volume", "density"]);
    assert_eq!(rows.len(), 4000);
    assert_eq!((rows[0][0], rows[0][1]), (3.0, 408.0));
    assert!((rows[0][3] * rows[0][4] - 64.0).abs() < 1e-9);
    // No volume move is due at the last step, which would come after its sample.
    let last = read_extended_xyz(&case.path("out/final_seed4.xyz")).unwrap();
    let area = f64::from(last[0].box_size[0]) * f64::from(last[0].box_size[1]);
    assert!((area / rows[3999][3] - 1.0).abs() < 1e-5);

    let page = std::fs::read_to_string(case.path("out/index.html")).unwrap();
    assert!(page.contains("恒压物态方程") && !page.contains("__REPORT__"));
    let sums = std::fs::read_to_string(case.path("out/SHA256SUMS.txt")).unwrap();
    assert!(["samples.csv", "config.yml", "final_seed3.xyz"]
        .iter()
        .all(|f| sums.contains(f)));
    let again = case.run("state", "--seeds 1 --steps 100").unwrap_err();
    assert!(again.to_string().contains("already exists"), "{again}");
}

#[test]
fn state_keeps_the_last_sample_and_flags_frozen_volume() {
    let case = Case::new(&IDEAL.replace("barostatEvery: 3", "barostatEvery: 1000"));
    case.run(
        "state",
        "--pressure 0.5 --seeds 1,2 --equilibrate 5 --steps 319 --sample-every 4",
    )
    .unwrap();
    let summary = case.summary();
    assert_eq!(summary["sampled_steps"], 319);
    assert_eq!(summary["response"]["samples"], 160);
    assert!(summary["response"]["volume_rhat"].is_null());
    assert!(summary["warnings"]
        .to_string()
        .contains("R-hat is unavailable"));
    let (_, rows) = table(&case.path("out/samples.csv"));
    assert_eq!((rows[0][1], rows[79][1]), (8.0, 324.0));
    let last = read_extended_xyz(&case.path("out/final_seed1.xyz")).unwrap();
    assert_eq!(last[0].step, 324);
}

#[test]
fn viscosity_samples_stress_through_the_final_partial_displacement_interval() {
    // 37 + 18 preparation steps, then 205 production steps. The last of the 41 stress
    // samples required for 20 lags falls one step after the last displacement frame.
    let case = Case::new(IDEAL);
    case.run(
        "viscosity",
        "--seeds 1,2 --equilibrate 37 --steps 205 --window 2 --diffusion-window 1.6",
    )
    .unwrap();
    let summary = case.summary();
    assert_eq!(summary["energy_averaging_steps"], 18);
    assert_eq!(summary["sampled_steps"], 205);
    let (_, rows) = table(&case.path("out/viscosity.csv"));
    assert_eq!(rows.len(), 21);
    let last = read_extended_xyz(&case.path("out/final_seed2.xyz")).unwrap();
    assert_eq!(last[0].step, 260);
}

#[test]
fn viscosity_study_is_consistent_with_its_tables() {
    let case = Case::new(LJ);
    case.run(
        "viscosity",
        "--density 0.55 --temperature 1.3 --seeds 1,2 --equilibrate 400 --steps 3000 --window 1.0 --diffusion-window 4",
    )
    .unwrap();
    let summary = case.summary();
    assert_eq!(summary["schema"], "particle-fluid-viscosity/1");
    assert!((summary["density"].as_f64().unwrap() - 0.55).abs() < 1e-5);
    let eta = estimate(&summary["viscosity"]);
    // Kinetic theory and simulations put this state near 0.6. A short run only has to get close.
    assert!((0.2..1.4).contains(&eta.value), "{eta:?}");
    for run in summary["runs"].as_array().unwrap() {
        let drift = run["energy_drift_per_kt"].as_f64().unwrap();
        let t = run["temperature"].as_f64().unwrap();
        assert!(drift.abs() < 0.01 && (t - 1.3).abs() < 0.15, "{run}");
    }

    let (header, rows) = table(&case.path("out/viscosity.csv"));
    assert_eq!(header[4..], ["seed_1", "seed_2"]);
    assert_eq!(rows.len(), 51);
    let row = &rows[50];
    assert!((row[0] - 1.0).abs() < 1e-6 && summary["correlation_window"] == row[0]);
    assert!((row[2] - eta.value).abs() < 1e-9 && (row[3] - eta.sem).abs() < 1e-9);
    assert!((0.5 * (row[4] + row[5]) - eta.value).abs() < 1e-9);

    let diffusion = summary["diffusion"].as_array().unwrap();
    assert_eq!(diffusion.len(), 2);
    for species in diffusion {
        let here = estimate(&species["periodic"]);
        assert!(here.value > 0.02, "{species}");
        // The correction is left out when a short run looks as if it was not diffusive yet.
        if !species["infinite"].is_null() {
            assert!(
                estimate(&species["infinite"]).value > here.value,
                "{species}"
            );
        }
    }
    let (header, rows) = table(&case.path("out/displacement.csv"));
    assert_eq!(header, ["time", "msd_A", "msd_B"]);
    assert_eq!((rows.len(), rows[0][1]), (21, 0.0));
    assert!(rows.windows(2).all(|w| w[1][1] > w[0][1]));
    let last = read_extended_xyz(&case.path("out/final_seed2.xyz")).unwrap();
    assert_eq!((last.len(), last[0].step), (1, 3600));
}

#[test]
fn a_gas_in_free_flight_has_no_diffusion_coefficient_yet() {
    let case = Case::new(LJ);
    let options = "--density 0.02 --seeds 1,2 --equilibrate 200 --steps 2000 --window 1.0";
    case.run("viscosity", options).unwrap();
    let summary = case.summary();
    let warnings = summary["warnings"].to_string();
    assert!(warnings.contains("--diffusion-window"), "{warnings}");
    assert!(summary["diffusion"][0]["infinite"].is_null());
}

#[test]
fn unsuitable_systems_are_refused_with_a_reason() {
    let walls = LJ.replace("periodic", "softWall");
    let annealing = format!(
        "{LJ}annealing:\n  - {{ name: cool, durationSteps: 10, startTargetV2: 3, endTargetV2: 1, strength: 1, enabled: true }}\n"
    );
    let gravity = LJ.replace(
        "  lennardJones:",
        "  gravity:\n    global: { x: 0, y: -1, z: 0 }\n  lennardJones:",
    );
    let yukawa = LJ
        .replace(
            "  lennardJones:",
            "  yukawa:\n    A-B: { strength: 1.0, kappa: 1.0, cutoff: 2.7 }\n  lennardJones:",
        )
        .replace("minGridSize: 2.5", "minGridSize: 2.7");
    // A potential without a cutoff must not hide the cutoff of another one.
    let with_morse = yukawa.replace(
        "  yukawa:",
        "  morse:\n    A-B: { De: 0.001, a: 6.0, re: 1.1 }\n  yukawa:",
    );
    let constant_pressure = LJ.replace(
        "  compressibility",
        "  barostat: CellRescale\n  targetPressure: 1.0\n  compressibility",
    );
    let isolated = LJ.replace("targetVelocity: 3.6", "targetVelocity: 0");
    for (yaml, study, options, expected) in [
        (walls.as_str(), "state", "--pressure 1", "boundary"),
        (walls.as_str(), "viscosity", "", "periodic"),
        (gravity.as_str(), "viscosity", "", "external forces"),
        (annealing.as_str(), "state", "--pressure 1", "annealing"),
        (LJ, "viscosity", "--seeds 5", "two seeds"),
        (LJ, "state", "--seeds 5,5", "distinct"),
        (LJ, "state", "--temperature 0", "--temperature"),
        (LJ, "viscosity", "--density=-1", "--density"),
        (
            LJ,
            "viscosity",
            "--steps 400 --window 5",
            "correlation windows",
        ),
        (
            LJ,
            "viscosity",
            "--diffusion-window 1e6",
            "--diffusion-window",
        ),
        (
            LJ,
            "state",
            "--pressure 1 --set simulation.size.width=4",
            "twice",
        ),
        (yukawa.as_str(), "viscosity", "--density 0.9", "twice"),
        (with_morse.as_str(), "viscosity", "--density 0.9", "twice"),
        (LJ, "state", "", "--pressure"),
        (constant_pressure.as_str(), "viscosity", "", "--density"),
        (isolated.as_str(), "viscosity", "", "--temperature"),
        (
            LJ,
            "viscosity",
            "--set simulation.langevinGamma=0",
            "langevinGamma",
        ),
        (LJ, "state", "--pressure 1 --steps 300", "use --steps 400"),
        (
            LJ,
            "viscosity",
            "--steps 2004 --window 4",
            "correlation windows",
        ),
        (LJ, "viscosity", "--window 1e90", "correlation windows"),
    ] {
        let error = Case::new(yaml).run(study, options).unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains(expected), "{study} {options}: {text}");
    }
}

#[test]
fn values_are_rounded_to_their_error() {
    let show = |value, sem| with_error(&Estimate { value, sem });
    assert_eq!(show(0.699_104, 0.000_99), "0.69910 ± 0.00099");
    assert_eq!(show(5.617, 0.5), "5.62 ± 0.50");
    assert_eq!(show(1234.5, 37.0), "1234 ± 37");
    assert_eq!(show(2.0, 0.0), "2.000000");
    let (x, y) = thinned(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 3.0, 5.0, 7.0, 9.0], 3);
    assert_eq!((x, y), (vec![1.5, 3.5, 5.0], vec![2.0, 6.0, 9.0]));
}

#[test]
fn both_studies_have_complete_help() {
    use clap::CommandFactory;
    Cli::command().debug_assert();
    for study in ["state", "viscosity"] {
        let help = Cli::try_parse_from(["particle-dance", "fluid", study, "--help"]).unwrap_err();
        assert!(help.to_string().contains("--equilibrate"));
    }
    assert!(
        Cli::try_parse_from(["particle-dance", "fluid", "state"]).is_err(),
        "--out is required"
    );
    let _: Option<Command> = None;
}
