use hive_core::{parse_yaml_config, ParticleSnapshot};

use super::super::GpuSimulation;

const FLUID: &str = r"
simulation:
  count: 216
  initialLattice: true
  dT: 0.004
  threeDimensions: true
  boundary: Periodic
  integrator: Langevin
  langevinGamma: 1.0
  targetVelocity: 3.6
  initTemperature: 1.2
  minGridSize: 2.45
  size: { width: 7.48, height: 7.48, depth: 7.48 }
  barostat: CellRescale
  targetPressure: 1.0
  compressibility: 0.00004
  barostatTau: 1.0
  barostatEvery: 1000000
particles:
  A: { mass: 1.0, distribution: 2.0 }
  B: { mass: 3.0, distribution: 1.0 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.4 }
    A-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.4 }
    B-B: { sigma: 0.9, epsilon: 0.8, shiftedForceCutoff: 2.4 }
";

fn state(sim: &GpuSimulation) -> (ParticleSnapshot, [u32; 4], u32) {
    let stats = sim.readback_stats().expect("stats");
    let bits = [stats.sum_v2, stats.sum_ke, stats.sum_pe, stats.sum_virial].map(f32::to_bits);
    (
        sim.readback_snapshot().expect("snapshot"),
        bits,
        sim.total_cells(),
    )
}

/// The moves are far too large on purpose, so many of them are refused. They also cross the edge
/// length of 7.35, where the grid changes from two to three cells per axis.
#[test]
fn a_refused_move_restores_every_buffer_and_the_box() {
    let cfg = parse_yaml_config(FLUID).expect("yaml");
    let Ok(mut sim) = GpuSimulation::new_headless(&cfg, 5) else {
        return;
    };
    sim.step(150);
    let plan = sim.prepare_step_plan();
    let active = sim.active_barostat().expect("barostat");
    let (mut refused, mut cells_changed) = (0, false);
    let mut edges = Vec::new();
    for attempt in 0..24 {
        sim.step_count = 10_000 + attempt;
        let before = state(&sim);
        let accepted = sim.barostat_counts().accepted;
        sim.try_volume_move(&plan, &active);
        let after = state(&sim);
        edges.push(after.0.box_size[0]);
        if sim.barostat_counts().accepted == accepted {
            refused += 1;
            assert_eq!(before.0.box_size, after.0.box_size);
            assert_eq!(before.0.positions, after.0.positions);
            assert_eq!(before.0.velocities, after.0.velocities);
            assert_eq!(before.0.forces, after.0.forces);
            assert_eq!(before.0.potential_energies, after.0.potential_energies);
            assert_eq!(before.0.unwrapped_positions, after.0.unwrapped_positions);
            assert_eq!((before.1, before.2), (after.1, after.2));
        } else {
            cells_changed |= before.2 != after.2;
            assert_ne!(before.0.box_size, after.0.box_size);
            // Displacements must not see the box motion.
            assert_eq!(before.0.unwrapped_positions, after.0.unwrapped_positions);
        }
    }
    let counts = sim.barostat_counts();
    assert_eq!(counts.attempted, 24);
    assert!(refused >= 4 && counts.accepted >= 4, "{counts:?}");
    assert!(counts.too_small < refused, "{counts:?}");
    assert!(
        cells_changed,
        "the cell grid never had to change: {edges:?}"
    );

    // The run continues from a consistent state.
    let reference = {
        let snap = sim.readback_snapshot().expect("snapshot");
        let mut fresh = GpuSimulation::new_headless_from_snapshot(sim.config(), &snap).unwrap();
        fresh.initialize_forces();
        fresh.readback_snapshot().expect("snapshot")
    };
    let live = sim.readback_snapshot().expect("snapshot");
    for (a, b) in live.forces.iter().zip(&reference.forces) {
        for k in 0..3 {
            assert!(
                (a[k] - b[k]).abs() < 2e-3 * (1.0 + b[k].abs()),
                "{a:?} {b:?}"
            );
        }
    }
}
