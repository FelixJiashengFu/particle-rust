//! The health record of whole runs.

use hive_analytics::{health_warnings, RunHealth};
use hive_core::{parse_yaml_config, IntegratorMode, RuntimeOverrides, SimulationConfig};

use crate::cli::BackendChoice;
use crate::headless::driver::{
    drive_headless_simulation, HeadlessDriverOptions, HeadlessDriverOutput,
};
use crate::headless::SimBackend;

/// 64 particles of a relaxed Lennard-Jones fluid with a Langevin bath.
fn fluid(dt: f32) -> SimulationConfig {
    let yaml = r#"
name: "Shifted Lennard-Jones"
simulation:
  count: 64
  initialLattice: true
  threeDimensions: true
  size: { width: 6, height: 6, depth: 6 }
  minGridSize: 2.5
  boundary: periodic
  dT: 0.004
  initTemperature: 1.5
  integrator: langevin
  thermostat: none
  langevinGamma: 1.0
  targetVelocity: 4.5
  maxVelocity: 40
  maxForce: 100000
  conversionRate: 0
particles:
  A: { radius: 0.5, mass: 1, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
"#;
    let mut config = parse_yaml_config(yaml).expect("parse fluid");
    config.simulation.dt = dt;
    config
}

fn drive(config: &SimulationConfig, steps: u64, need_msd: bool) -> HeadlessDriverOutput {
    let overrides = RuntimeOverrides::default();
    let mut sim = SimBackend::try_new(config, BackendChoice::Cpu, 3, &overrides).expect("start");
    let options = HeadlessDriverOptions {
        steps,
        thermo_every: Some(10),
        order_every: None,
        need_thermo: true,
        need_msd,
        record_order_history: false,
        max_heavy_particles: 1000,
        out_xyz: None,
        xyz_stride: None,
        xyz_clusters: None,
    };
    drive_headless_simulation(&mut sim, config, &options).expect("run")
}

#[test]
fn an_exploded_fluid_is_unstable_and_a_relaxed_one_is_not() {
    let relaxed = fluid(0.004);
    let run = drive(&relaxed, 1000, true);
    let health = RunHealth::of(&run.history, &relaxed, false, 0.2);
    assert_eq!(health, RunHealth::default());
    assert!(health_warnings(&run.history, &relaxed, false, 0.2).is_empty());

    let coarse = fluid(0.05);
    let run = drive(&coarse, 400, true);
    let health = RunHealth::of(&run.history, &coarse, false, 0.2);
    let found = health.instability.expect("the time step is too large");
    // 40 frames after the start, less a fifth of them.
    assert_eq!(found.checked, 32 * 64);
    assert!(found.capped > found.checked / 10, "{found:?}");
    assert!(health.temperature_off_target);

    // Without the MSD only the last frame is read in full. It is enough.
    let run = drive(&coarse, 400, false);
    assert_eq!(run.full_readbacks, 1);
    let health = RunHealth::of(&run.history, &coarse, false, 0.2);
    assert_eq!(health.instability.map(|found| found.checked), Some(64));
}

#[test]
fn a_start_and_a_minimization_are_not_judged() {
    // A random start holds overlaps at the force cap.
    let mut random = fluid(0.004);
    random.simulation.initial_lattice = false;
    random.simulation.max_force = 100.0;
    let start = drive(&random, 0, true);
    let at_cap = |force: &[f32; 3]| force.iter().map(|c| c * c).sum::<f32>().sqrt() > 99.9;
    assert!(start.final_snap.forces.iter().any(at_cap));
    assert!(start.history.health().is_empty());

    random.simulation.integrator = IntegratorMode::Minimize;
    let minimized = drive(&random, 20, true);
    assert!(minimized.history.health().is_empty());
}
