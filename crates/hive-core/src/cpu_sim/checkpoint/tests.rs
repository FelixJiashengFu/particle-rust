use crate::config::{
    BarostatMode, BoundaryMode, IntegratorMode, RuntimeOverrides, SimulationConfig, ThermostatMode,
};
use crate::presets::find_preset;
use crate::state::EngineState;
use crate::yaml_compat::{ensure_valid_config, parse_yaml_config};

use super::CpuSimulation;

const FLUID: &str = r"
simulation:
  count: 216
  initialLattice: true
  initTemperature: 1.3
  threeDimensions: true
  boundary: Periodic
  integrator: VelocityVerlet
  dT: 0.004
  minGridSize: 2.5
  targetVelocity: 3.6
  targetVelocityStrength: 2.0
  langevinGamma: 1.0
  targetPressure: 1.0
  compressibility: 0.5
  barostatTau: 0.5
  barostatEvery: 3
  size: { width: 7.6, height: 7.6, depth: 7.6 }
particles:
  A: { mass: 1.0, distribution: 2.0 }
  B: { mass: 2.0, distribution: 1.0 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
    A-B: { sigma: 0.9, epsilon: 1.0, shiftedForceCutoff: 2.5 }
    B-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.5 }
";

fn fluid(change: impl FnOnce(&mut SimulationConfig)) -> SimulationConfig {
    let mut cfg = parse_yaml_config(FLUID).expect("yaml");
    change(&mut cfg);
    ensure_valid_config(&cfg).expect("valid configuration");
    cfg
}

fn preset(id: &str) -> SimulationConfig {
    parse_yaml_config(find_preset(id).expect("preset").yaml).expect("yaml")
}

fn started(cfg: &SimulationConfig, overrides: &RuntimeOverrides) -> CpuSimulation {
    let mut sim = CpuSimulation::new(cfg, 7);
    sim.update_overrides(overrides).expect("overrides");
    sim
}

/// Runs `cfg` in one piece and in two, and returns the state in the middle and at the end.
fn check(name: &str, cfg: &SimulationConfig, overrides: &RuntimeOverrides) -> [EngineState; 2] {
    let mut whole = started(cfg, overrides);
    whole.step(15);
    let middle = whole.engine_state();
    whole.step(20);
    let end = whole.engine_state();

    let mut continued = started(cfg, overrides);
    // Whatever the engine did before must not matter.
    continued.step(4);
    let saved = EngineState::from_bytes(&middle.to_bytes()).expect("round trip");
    continued.restore_engine_state(&saved).expect("restore");
    assert!(
        continued.engine_state().to_bytes() == middle.to_bytes(),
        "{name}: restoring changed the state"
    );
    continued.step(20);
    assert!(
        continued.engine_state().to_bytes() == end.to_bytes(),
        "{name}: the continued run differs"
    );
    assert_eq!(end.step, 35);
    [middle, end]
}

#[test]
fn a_restored_run_repeats_the_uninterrupted_one_bit_for_bit() {
    let none = RuntimeOverrides::default();
    for thermostat in [
        ThermostatMode::None,
        ThermostatMode::Berendsen,
        ThermostatMode::Langevin,
        ThermostatMode::NoseHoover,
    ] {
        let cfg = fluid(|cfg| cfg.simulation.thermostat = thermostat);
        let [middle, _] = check(&format!("{thermostat:?}"), &cfg, &none);
        let has_memory = middle.nose_hoover_xi != 0.0;
        assert_eq!(has_memory, thermostat == ThermostatMode::NoseHoover);
    }

    let langevin = fluid(|cfg| cfg.simulation.integrator = IntegratorMode::Langevin);
    check("Langevin integrator", &langevin, &none);
    let hotter = RuntimeOverrides {
        params: [("simulation.targetVelocity".to_string(), 9.0)].into(),
        ..Default::default()
    };
    check("override", &langevin, &hotter);

    let walls = fluid(|cfg| cfg.simulation.boundary = BoundaryMode::Reflect);
    check("walls", &walls, &none);

    for id in ["05_tersoff_covalent", "06_stillinger_weber_3d"] {
        check(id, &preset(id), &none);
    }
}

#[test]
fn a_restored_run_repeats_volume_moves_and_reactions() {
    let none = RuntimeOverrides::default();
    let pressure = fluid(|cfg| {
        cfg.simulation.integrator = IntegratorMode::Langevin;
        cfg.simulation.barostat = BarostatMode::CellRescale;
    });
    let [middle, end] = check("constant pressure", &pressure, &none);
    assert_ne!(middle.box_size, pressure.simulation.size);
    assert_ne!(middle.box_size, end.box_size);
    assert!(end.volume_moves.accepted > middle.volume_moves.accepted);
    assert_eq!(end.volume_moves.attempted, 11);

    let species = |state: &EngineState| {
        let mut types: Vec<_> = state
            .particles
            .iter()
            .map(|p| (p.meta[1], p.meta[0]))
            .collect();
        types.sort_unstable();
        types
    };
    let [middle, end] = check("reactions", &preset("09_catalytic_reaction"), &none);
    assert_ne!(species(&middle), species(&end), "nothing reacted");
}

#[test]
fn damaged_and_foreign_states_are_refused() {
    let mut sim = started(&fluid(|_| ()), &RuntimeOverrides::default());
    let bytes = sim.engine_state().to_bytes();
    for wrong in [&bytes[..bytes.len() - 1], &bytes[..40], &[]] {
        assert!(EngineState::from_bytes(wrong).is_err());
    }
    let mut state = EngineState::from_bytes(&bytes).unwrap();
    state.particles.pop();
    assert!(EngineState::from_bytes(&state.to_bytes()).is_err());
    state.aux.pop();
    let error = sim.restore_engine_state(&state).unwrap_err();
    assert!(error.to_string().contains("215"), "{error:#}");
    assert!(sim.engine_state().to_bytes() == bytes);
}
