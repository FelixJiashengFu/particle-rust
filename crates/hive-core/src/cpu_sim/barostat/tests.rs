use super::*;
use crate::config::{RuntimeOverrides, SimulationConfig};
use crate::yaml_compat::{ensure_valid_config, parse_yaml_config};

fn config(simulation: &str, interactions: &str) -> SimulationConfig {
    let yaml = format!(
        "simulation:\n  boundary: Periodic\n  integrator: Langevin\n  threeDimensions: true\n  barostat: CellRescale\n{simulation}particles:\n  A: {{ mass: 1.0, distribution: 1.0 }}\n{interactions}"
    );
    let cfg = parse_yaml_config(&yaml).expect("parse NPT config");
    ensure_valid_config(&cfg).expect("valid NPT config");
    cfg
}

fn lj_fluid(extra: &str) -> SimulationConfig {
    config(
        &format!(
            "  count: 216\n  initialLattice: true\n  dT: 0.004\n  minGridSize: 2.5\n  targetVelocity: 4.5\n  langevinGamma: 1.0\n  size: {{ width: 7.6, height: 7.6, depth: 7.6 }}\n{extra}"
        ),
        "interactions:\n  lennardJones:\n    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }\n",
    )
}

/// The full engine, thermostat included, against `V ~ Gamma(N+1, kT/P)`.
#[test]
fn ideal_gas_run_samples_the_exact_volume_distribution() {
    // Waking other threads would cost far more than moving 40 particles.
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    pool.expect("thread pool").install(sample_ideal_gas);
}

fn sample_ideal_gas() {
    for (every, three_dimensions) in [(2u32, true), (5, false)] {
        let mut cfg = config(
            "  count: 40\n  dT: 0.05\n  minGridSize: 2.0\n  targetVelocity: 3.0\n  langevinGamma: 5.0\n  targetPressure: 0.8\n  compressibility: 1.25\n  barostatTau: 0.3\n  size: { width: 4.0, height: 4.0, depth: 4.0 }\n",
            "",
        );
        cfg.simulation.three_dimensions = three_dimensions;
        cfg.simulation.barostat_every = every;
        let kt = if three_dimensions { 1.0 } else { 1.5 };
        let mut sim = CpuSimulation::new(&cfg, 11);
        sim.step(100 * every);
        let samples = 6_000;
        let (mut sum, mut square) = (0.0, 0.0);
        for _ in 0..samples {
            sim.step(every);
            let volume = sim.box_state().volume;
            sum += volume;
            square += volume * volume;
        }
        let mean = sum / f64::from(samples);
        let variance = square / f64::from(samples) - mean * mean;
        let unit = kt / 0.8;
        assert!(
            (mean / (41.0 * unit) - 1.0).abs() < 0.025,
            "every {every}: mean {mean}, expected {}",
            41.0 * unit
        );
        assert!(
            (variance / (41.0 * unit * unit) - 1.0).abs() < 0.15,
            "every {every}: variance {variance}, expected {}",
            41.0 * unit * unit
        );
        let counts = sim.barostat_counts();
        assert_eq!(counts.attempted, 6_100);
        assert_eq!(counts.too_small, 0);
        assert!(counts.acceptance().is_some_and(|a| a > 0.4), "{counts:?}");
    }
}

#[test]
fn rescaling_moves_the_box_but_not_the_accumulated_displacement() {
    let mut sim = CpuSimulation::new(&lj_fluid(""), 3);
    sim.step(25);
    let before = sim.snapshot();
    let size = sim.config().simulation.size;
    let factor = 1.03f32;
    sim.rescale(factor, size.scaled(factor, true));
    let after = sim.snapshot();

    let order: std::collections::BTreeMap<u32, usize> = after
        .orig_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    for (i, id) in before.orig_ids.iter().enumerate() {
        let j = order[id];
        assert_eq!(before.unwrapped_positions[i], after.unwrapped_positions[j]);
        for k in 0..3 {
            let expected = before.positions[i][k] * factor;
            assert!((after.positions[j][k] - expected).abs() < 1e-5);
            assert!(after.positions[j][k] < after.box_size[k]);
            assert!((after.velocities[j][k] * factor - before.velocities[i][k]).abs() < 1e-5);
        }
    }
    assert_eq!(after.box_size[0], size.width * factor);

    // Forces and virial belong to the new box: a run started there agrees with them.
    let moved = sim.box_state();
    sim.initialize_forces();
    let fresh = sim.box_state();
    assert_eq!(moved.volume, fresh.volume);
    assert!((moved.potential / fresh.potential - 1.0).abs() < 1e-6);
    assert!((moved.virial / fresh.virial - 1.0).abs() < 1e-6);
}

#[test]
fn a_refused_move_restores_the_configuration_exactly() {
    // Near balance at this density and pressure, a jump of several percent always costs energy.
    let mut cfg = lj_fluid("  targetPressure: 13.5\n  compressibility: 9000.0\n");
    cfg.simulation.size = BoxSize {
        width: 6.0,
        height: 6.0,
        depth: 6.0,
    };
    let mut sim = CpuSimulation::new(&cfg, 5);
    sim.step(9);
    let size = sim.config().simulation.size;
    let particles = bytemuck::cast_slice::<_, u8>(&sim.particles).to_vec();
    let aux = bytemuck::cast_slice::<_, u8>(&sim.aux).to_vec();
    let virial = sim.last_virial;
    for due in 1..=20 {
        sim.step = 10 * due;
        sim.apply_barostat();
    }
    let counts = sim.barostat_counts();
    assert_eq!((counts.attempted, counts.accepted), (20, 0), "{counts:?}");
    assert!(counts.too_small < 10, "most moves reach the energy test");
    assert_eq!(sim.config().simulation.size, size);
    assert_eq!(sim.last_virial, virial);
    assert!(bytemuck::cast_slice::<_, u8>(&sim.particles) == particles);
    assert!(bytemuck::cast_slice::<_, u8>(&sim.aux) == aux);
}

#[test]
fn box_stops_at_twice_the_interaction_range() {
    // A strong squeeze on a box that starts just above the limit.
    let cfg = config(
        "  count: 27\n  initialLattice: true\n  dT: 0.004\n  minGridSize: 2.5\n  targetVelocity: 3.0\n  targetPressure: 40.0\n  compressibility: 0.2\n  size: { width: 5.3, height: 5.3, depth: 5.3 }\n",
        "interactions:\n  lennardJones:\n    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }\n",
    );
    let mut sim = CpuSimulation::new(&cfg, 2);
    sim.step(3_000);
    assert!(sim.barostat_counts().too_small > 0);
    assert!(sim.config().simulation.size.shortest_edge(true) > 5.0);

    // A saved frame can hold a smaller box. It has to be able to leave it again.
    let mut frame = sim.snapshot();
    frame.box_size = [4.6; 3];
    let mut cfg = cfg;
    cfg.simulation.target_pressure = 0.01;
    let mut sim = CpuSimulation::from_snapshot(&cfg, &frame, 2).expect("small box");
    sim.step(2_000);
    assert!(sim.config().simulation.size.shortest_edge(true) > 5.0);
}

#[test]
fn live_box_survives_a_thermostat_change_and_switching_to_fixed_volume() {
    let mut sim = CpuSimulation::new(&lj_fluid("  targetPressure: 0.2\n"), 9);
    sim.step(200);
    let live = sim.config().simulation.size;
    assert_ne!(live, sim.base_config().simulation.size);

    let mut overrides = RuntimeOverrides::default();
    overrides.sim.target_velocity = Some(4.0);
    sim.update_overrides(&overrides).expect("new temperature");
    assert_eq!(sim.config().simulation.size, live);

    overrides.sim.barostat = Some(crate::BarostatMode::None);
    sim.update_overrides(&overrides).expect("fixed volume");
    sim.step(50);
    assert_eq!(sim.config().simulation.size, live);

    overrides.params.insert("simulation.size.width".into(), 9.0);
    sim.update_overrides(&overrides).expect("explicit size");
    assert_eq!(sim.config().simulation.size.width, 9.0);

    let base = sim.base_config().clone();
    sim.reload_config(&base, 9);
    assert_eq!(sim.barostat_counts(), BarostatCounts::default());
}
