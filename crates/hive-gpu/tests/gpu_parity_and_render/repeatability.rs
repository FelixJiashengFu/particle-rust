//! The same seed on the same device gives the same bits.

use hive_core::{parse_yaml_config, ParticleSnapshot, SimulationConfig};
use hive_gpu::GpuSimulation;

/// A liquid of two species, large enough for many workgroups to compete for every cell.
fn liquid(simulation: &str) -> SimulationConfig {
    parse_yaml_config(&format!(
        r"
simulation:
  count: 1728
  initialLattice: true
  dT: 0.004
  threeDimensions: true
  boundary: Periodic
  initTemperature: 1.0
  minGridSize: 2.5
  maxVelocity: 100
  maxForce: 100000
  size: {{ width: 13.5, height: 13.5, depth: 13.5 }}
{simulation}
particles:
  A: {{ mass: 1.0, distribution: 2.0 }}
  B: {{ mass: 3.0, distribution: 1.0 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }}
    A-B: {{ sigma: 0.95, epsilon: 0.8, shiftedForceCutoff: 2.4 }}
    B-B: {{ sigma: 0.9, epsilon: 0.7, shiftedForceCutoff: 2.3 }}
"
    ))
    .expect("yaml")
}

/// Everything a run produces, as bits.
#[derive(PartialEq)]
struct Outcome {
    vectors: Vec<[u32; 3]>,
    energies: Vec<u32>,
    types: Vec<u32>,
    totals: [u32; 4],
    box_size: [u32; 3],
}

fn outcome(sim: &mut GpuSimulation) -> Outcome {
    let (snap, stats) = sim.readback_snapshot_with_stats().expect("readback");
    let ParticleSnapshot {
        positions,
        velocities,
        forces,
        unwrapped_positions,
        ..
    } = snap;
    Outcome {
        vectors: [positions, velocities, forces, unwrapped_positions]
            .concat()
            .into_iter()
            .map(|v| v.map(f32::to_bits))
            .collect(),
        energies: snap
            .potential_energies
            .iter()
            .map(|e| e.to_bits())
            .collect(),
        types: snap.types,
        totals: [stats.sum_v2, stats.sum_ke, stats.sum_pe, stats.sum_virial].map(f32::to_bits),
        box_size: snap.box_size.map(f32::to_bits),
    }
}

fn run(sim: &mut GpuSimulation, calls: &[u32]) -> Outcome {
    for &passes in calls {
        sim.step(passes);
    }
    outcome(sim)
}

/// Makes the same 150 steps again, divided differently, and on an engine that ran another seed.
fn assert_repeats(cfg: &SimulationConfig, name: &str) {
    let engine = |seed| GpuSimulation::new_headless(cfg, seed).expect("engine");
    let first = run(&mut engine(11), &[150]);
    let mut used = engine(12);
    used.step(30);
    used.reload_config(cfg, 11).expect("reload");
    for (case, other) in [
        ("a second run", run(&mut engine(11), &[150])),
        ("other batches", run(&mut engine(11), &[1, 70, 64, 5, 10])),
        ("a reused engine", run(&mut used, &[150])),
    ] {
        let different = first
            .vectors
            .iter()
            .zip(&other.vectors)
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            first == other,
            "{name}, {case}: {different} of {} vectors differ",
            first.vectors.len()
        );
    }
}

#[test]
fn constant_energy_runs_repeat() {
    assert_repeats(
        &liquid("  integrator: velocityVerlet\n  thermostat: none"),
        "NVE",
    );
}

#[test]
fn langevin_runs_repeat() {
    let langevin = "  integrator: Langevin\n  langevinGamma: 1.0\n  targetVelocity: 3.0";
    assert_repeats(&liquid(langevin), "Langevin");
}

#[test]
fn nose_hoover_runs_repeat() {
    let nose_hoover =
        "  integrator: velocityVerlet\n  thermostat: NoseHoover\n  targetVelocity: 3.0";
    assert_repeats(&liquid(nose_hoover), "Nose-Hoover");
}

#[test]
fn constant_pressure_runs_repeat() {
    let constant_pressure = "  integrator: Langevin
  langevinGamma: 1.0
  targetVelocity: 3.0
  barostat: CellRescale
  targetPressure: 1.0
  compressibility: 0.05
  barostatTau: 1.0
  barostatEvery: 10";
    assert_repeats(&liquid(constant_pressure), "constant pressure");
}

#[test]
fn stillinger_weber_runs_repeat() {
    let cfg = parse_yaml_config(
        r"
simulation:
  count: 1000
  initialLattice: true
  dT: 0.004
  threeDimensions: true
  boundary: Periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.05
  minGridSize: 3.78
  maxVelocity: 100
  maxForce: 100000
  size: { width: 27.2, height: 27.2, depth: 27.2 }
particles:
  Si: { mass: 1.0, distribution: 1 }
interactions:
  stillingerWeber:
    Si-Si-Si: { epsilon: 2.168, sigma: 2.0951, a: 1.80, A: 7.049556, B: 0.6022246, p: 4.0, q: 0.0, lambda: 21.0, gamma: 1.20, cosTheta0: -0.3333333 }
",
    )
    .expect("yaml");
    assert!(cfg.has_stillinger_weber());
    assert_repeats(&cfg, "Stillinger-Weber");
}

/// The order inside a cell depends on the frame alone and not on how the run got there.
#[test]
fn a_run_continued_from_a_snapshot_equals_the_uninterrupted_one() {
    let langevin = "  integrator: Langevin\n  langevinGamma: 1.0\n  targetVelocity: 3.0";
    let barostat = "\n  barostat: CellRescale\n  targetPressure: 1.0\n  compressibility: 0.05
  barostatTau: 1.0\n  barostatEvery: 10";
    for (name, cfg) in [
        ("Langevin", liquid(langevin)),
        (
            "constant pressure",
            liquid(&format!("{langevin}{barostat}")),
        ),
    ] {
        let mut whole = GpuSimulation::new_headless(&cfg, 11).expect("engine");
        whole.step(75);
        let frame = whole.readback_snapshot().expect("frame");
        whole.step(75);

        let mut continued =
            GpuSimulation::new_headless_from_snapshot(&cfg, &frame).expect("engine");
        continued
            .restart_from_snapshot(&cfg, &frame, 11)
            .expect("restart");
        continued.step(75);
        assert!(outcome(&mut whole) == outcome(&mut continued), "{name}");
    }
}

/// Every contact reacts, so nearly all particles compete for a partner within one step.
#[test]
fn a_saturated_reaction_step_pairs_every_particle_once_and_misses_no_pair() {
    let cfg = parse_yaml_config(
        r"
simulation:
  count: 4096
  initialLattice: true
  dT: 0.004
  threeDimensions: true
  boundary: Periodic
  integrator: velocityVerlet
  thermostat: none
  conversionRate: 1
  initTemperature: 1.0
  minGridSize: 2.5
  size: { width: 18.0, height: 18.0, depth: 18.0 }
particles:
  A: { mass: 1.0, distribution: 1.0 }
  B: { mass: 1.0, distribution: 0.0 }
  C: { mass: 2.0, distribution: 0.0 }
reactions:
  - { reactants: [A, A], products: [B, C], cutoff: 1.6, probability: 1.0 }
",
    )
    .expect("yaml");
    let mut sim = GpuSimulation::new_headless(&cfg, 3).expect("engine");
    sim.step(1);
    let snap = sim.readback_snapshot().expect("snapshot");
    let of_type =
        |t: u32| -> Vec<usize> { (0..snap.len()).filter(|&i| snap.types[i] == t).collect() };

    // A particle claimed by two partners would leave one of its pairs incomplete.
    let pairs = of_type(1).len();
    assert_eq!(pairs, of_type(2).len());
    assert!(pairs > 1800, "{pairs} pairs of 2048");

    let left = of_type(0);
    for (n, &i) in left.iter().enumerate() {
        for &j in &left[n + 1..] {
            let d = snap.min_image_delta(snap.positions[i], snap.positions[j]);
            let r = d.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(r > 1.5999, "A particles {i} and {j} did not react at {r}");
        }
    }
}

/// Half of the particles can react with each other at once, so many pairs compete for a partner.
#[test]
fn reacting_runs_repeat() {
    let mut cfg = liquid("  integrator: velocityVerlet\n  thermostat: none\n  conversionRate: 5");
    cfg.reactions = parse_yaml_config(
        r"
particles:
  A: { mass: 1.0 }
  B: { mass: 3.0 }
reactions:
  - { reactants: [A, A], products: [A, B], cutoff: 1.4, probability: 0.3 }
  - { reactants: [B, B], products: [A, A], cutoff: 1.4, probability: 0.5 }
",
    )
    .expect("yaml")
    .reactions;
    assert!(!cfg.reactions.is_empty());
    assert_repeats(&cfg, "reactions");
}
