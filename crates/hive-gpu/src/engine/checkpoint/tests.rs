use hive_core::{
    parse_yaml_config, BarostatMode, EngineState, IntegratorMode, SimulationConfig, ThermostatMode,
};

use super::super::GpuSimulation;

const FLUID: &str = r"
simulation:
  count: 216
  initialLattice: true
  dT: 0.002
  threeDimensions: true
  boundary: Periodic
  integrator: VelocityVerlet
  targetVelocity: 3.6
  langevinGamma: 1.0
  initTemperature: 1.2
  minGridSize: 2.45
  size: { width: 7.48, height: 7.48, depth: 7.48 }
  targetPressure: 1.0
  compressibility: 0.5
  barostatTau: 0.5
  barostatEvery: 10
particles:
  A: { mass: 1.0, distribution: 2.0 }
  B: { mass: 3.0, distribution: 1.0 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.4 }
    A-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.4 }
    B-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.4 }
";

fn fluid(change: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(FLUID).expect("yaml");
    change(&mut cfg);
    hive_core::ensure_valid_config(&cfg).expect("valid configuration");
    cfg
}

/// Runs `cfg` up to `at`, restores the state there in another engine and compares all of it.
/// Returns both engines, or nothing without a GPU.
fn restored(cfg: &SimulationConfig, at: u32) -> Option<[GpuSimulation; 2]> {
    let mut whole = GpuSimulation::new_headless(cfg, 5).ok()?;
    whole.step(at);
    let saved = whole.engine_state().expect("state").to_bytes();
    let mut continued = GpuSimulation::new_headless(cfg, 5).expect("second engine");
    // Whatever the engine did before must not matter.
    continued.step(3);
    let state = EngineState::from_bytes(&saved).expect("round trip");
    continued.restore_engine_state(&state).expect("restore");
    let after = continued.engine_state().expect("state").to_bytes();
    assert!(after == saved, "restoring changed the state");
    Some([whole, continued])
}

fn energy(sim: &GpuSimulation) -> f64 {
    let stats = sim.readback_stats().expect("stats");
    f64::from(stats.sum_ke) + f64::from(stats.sum_pe)
}

#[test]
fn a_restored_run_keeps_the_energy_and_the_trajectory() {
    let cfg = fluid(|cfg| cfg.simulation.thermostat = ThermostatMode::None);
    let Some([mut whole, mut continued]) = restored(&cfg, 200) else {
        return;
    };
    let before = energy(&whole);
    whole.step(20);
    continued.step(20);
    // No force is evaluated anew at the seam, so nothing beyond rounding can change.
    assert_eq!(continued.pre_step_force_refreshes, 0);
    let (a, b) = (
        whole.readback_snapshot().expect("snapshot"),
        continued.readback_snapshot().expect("snapshot"),
    );
    for (p, q) in a.unwrapped_positions.iter().zip(&b.unwrapped_positions) {
        for (x, y) in p.iter().zip(q) {
            assert!((x - y).abs() < 2e-4, "{p:?} {q:?}");
        }
    }
    continued.step(1000);
    let drift = (energy(&continued) - before) / 216.0;
    assert!(drift.abs() < 5e-3, "energy per particle changed by {drift}");
}

/// The restored engine starts from the same bits, so that it follows the original for as long as
/// the engine itself repeats a run.
#[test]
fn a_restored_run_repeats_the_uninterrupted_one_bit_for_bit() {
    for thermostat in [ThermostatMode::None, ThermostatMode::NoseHoover] {
        let cfg = fluid(|cfg| cfg.simulation.thermostat = thermostat);
        let Some([mut whole, mut continued]) = restored(&cfg, 100) else {
            return;
        };
        whole.step(400);
        continued.step(400);
        let bytes = |sim: &GpuSimulation| sim.engine_state().expect("state").to_bytes();
        assert!(bytes(&whole) == bytes(&continued), "{thermostat:?}");
    }
}

#[test]
fn a_restored_run_keeps_the_thermostat_and_the_box() {
    let nose_hoover = fluid(|cfg| cfg.simulation.thermostat = ThermostatMode::NoseHoover);
    let Some([mut whole, mut continued]) = restored(&nose_hoover, 150) else {
        return;
    };
    let xi = |sim: &GpuSimulation| sim.engine_state().expect("state").nose_hoover_xi;
    assert_ne!(xi(&whole), 0.0);
    whole.step(10);
    continued.step(10);
    let (a, b) = (xi(&whole), xi(&continued));
    assert!((a / b - 1.0).abs() < 1e-3, "{a} {b}");

    let pressure = fluid(|cfg| {
        cfg.simulation.integrator = IntegratorMode::Langevin;
        cfg.simulation.barostat = BarostatMode::CellRescale;
    });
    let [mut whole, mut continued] = restored(&pressure, 155).expect("the GPU is there");
    assert_eq!(whole.barostat_counts().attempted, 15);
    assert_ne!(whole.config().simulation.size, pressure.simulation.size);
    whole.step(10);
    continued.step(10);
    assert_eq!(whole.barostat_counts(), continued.barostat_counts());
    let edge = |sim: &GpuSimulation| sim.config().simulation.size.width;
    assert!((edge(&whole) / edge(&continued) - 1.0).abs() < 1e-4);
}
