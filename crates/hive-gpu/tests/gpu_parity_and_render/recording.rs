//! Totals recorded along a run are those that stopping at every sample would give.

use hive_core::{parse_yaml_config, CpuSimulation, PressureTensor, SimulationConfig, StatsSample};
use hive_gpu::GpuSimulation;

fn fluid(simulation: &str, reactions: &str) -> SimulationConfig {
    parse_yaml_config(&format!(
        r"
simulation:
  count: 1000
  initialLattice: true
  dT: 0.004
  threeDimensions: true
  boundary: Periodic
  initTemperature: 1.0
  targetVelocity: 3.0
  minGridSize: 2.5
  maxVelocity: 100
  maxForce: 100000
  size: {{ width: 11.3, height: 11.3, depth: 11.3 }}
{simulation}
particles:
  A: {{ mass: 1.0, distribution: 2.0 }}
  B: {{ mass: 3.0, distribution: 1.0 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }}
    A-B: {{ sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }}
    B-B: {{ sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }}
{reactions}
"
    ))
    .expect("yaml")
}

fn bits(sample: &StatsSample) -> (u64, u64, [u32; 4]) {
    let s = &sample.stats;
    (
        sample.step,
        sample.sim_time.to_bits(),
        [s.sum_v2, s.sum_ke, s.sum_pe, s.sum_virial].map(f32::to_bits),
    )
}

#[test]
fn recorded_totals_equal_those_read_after_stopping() {
    let verlet = "  integrator: velocityVerlet\n  thermostat: ";
    let reactions = "reactions:
  - { reactants: [A, A], products: [A, B], cutoff: 1.3, probability: 0.05 }";
    let cases = [
        ("NVE", fluid(&format!("{verlet}none"), "")),
        ("Nose-Hoover", fluid(&format!("{verlet}NoseHoover"), "")),
        ("Berendsen", fluid(&format!("{verlet}Berendsen"), "")),
        ("Langevin kicks", fluid(&format!("{verlet}Langevin"), "")),
        (
            "Langevin",
            fluid("  integrator: Langevin\n  langevinGamma: 1.0", ""),
        ),
        (
            "reactions",
            fluid(&format!("{verlet}none\n  conversionRate: 7"), reactions),
        ),
    ];
    for (name, cfg) in cases {
        let mut recorded = GpuSimulation::new_headless(&cfg, 6).expect("engine");
        let mut stopped = GpuSimulation::new_headless(&cfg, 6).expect("engine");
        // Neither the first nor the last step is a sample.
        recorded.step(3);
        stopped.step(3);
        let mut series = Vec::new();
        recorded
            .step_recording_stats(200, 7, &mut series)
            .expect("series");

        stopped.step(4);
        let mut expected = Vec::new();
        for step in (7..=203).step_by(7) {
            assert_eq!(stopped.step_count(), step);
            expected.push(StatsSample {
                step,
                sim_time: 0.0,
                box_size: cfg.simulation.size,
                stats: stopped.readback_stats().expect("stats"),
            });
            stopped.step(7.min(203 - step as u32));
        }
        assert_eq!(series.len(), 29, "{name}");
        for (got, want) in series.iter().zip(&expected) {
            assert_eq!(bits(got).0, bits(want).0, "{name}");
            assert_eq!(bits(got).2, bits(want).2, "{name}, step {}", want.step);
            let time = f64::from(cfg.simulation.dt) * got.step as f64;
            assert!((got.sim_time - time).abs() < 1e-9, "{name}: {got:?}");
        }
        // Recording changes nothing about the run.
        let (a, b) = (recorded.readback_snapshot(), stopped.readback_snapshot());
        assert_eq!(a.unwrap().positions, b.unwrap().positions, "{name}");
        assert_eq!(recorded.step_count(), 203);
    }
}

/// The pressure from the totals and the recorded box must equal the trace of the pressure tensor,
/// which comes from another shader and another recorder.
#[test]
fn recorded_totals_belong_to_the_box_before_a_volume_move() {
    let cfg = fluid(
        "  integrator: Langevin
  langevinGamma: 1.0
  barostat: CellRescale
  targetPressure: 3.0
  compressibility: 0.05
  barostatTau: 0.2
  barostatEvery: 5",
        "",
    );
    let engine = || GpuSimulation::new_headless(&cfg, 6).expect("engine");
    let mut totals = Vec::new();
    let mut run = engine();
    run.step_recording_stats(300, 5, &mut totals)
        .expect("totals");
    assert!(run.barostat_counts().accepted > 20);
    let mut tensors: Vec<PressureTensor> = Vec::new();
    engine()
        .step_recording_stress(300, 5, &mut tensors)
        .expect("tensors");
    assert_eq!((totals.len(), tensors.len()), (60, 60));
    for (sample, tensor) in totals.iter().zip(&tensors) {
        let volume = sample.box_size.volume_f64(true);
        let pressure =
            f64::from(2.0 * sample.stats.sum_ke + sample.stats.sum_virial) / (3.0 * volume);
        let trace = tensor.0[..3].iter().sum::<f64>() / 3.0;
        assert!(
            (pressure - trace).abs() < 2e-4 * (1.0 + trace.abs()),
            "step {}: {pressure} from the totals, {trace} from the tensor",
            sample.step
        );
    }
    let first = totals[0].box_size.width;
    assert_eq!(
        first, cfg.simulation.size.width,
        "the first move comes later"
    );
    assert!(totals
        .iter()
        .any(|s| (s.box_size.width - first).abs() > 1e-2));
}

#[test]
fn both_engines_record_the_same_steps() {
    let cfg = fluid("  integrator: velocityVerlet\n  thermostat: none", "");
    let mut on_cpu = Vec::new();
    let mut on_gpu = Vec::new();
    CpuSimulation::new(&cfg, 6).step_recording_stats(40, 10, &mut on_cpu);
    GpuSimulation::new_headless(&cfg, 6)
        .expect("engine")
        .step_recording_stats(40, 10, &mut on_gpu)
        .expect("series");
    assert_eq!((on_cpu.len(), on_gpu.len()), (4, 4));
    for (cpu, gpu) in on_cpu.iter().zip(&on_gpu) {
        assert_eq!(cpu.step, gpu.step);
        assert!((cpu.sim_time - gpu.sim_time).abs() < 1e-9);
        for (a, b) in [
            (cpu.stats.sum_ke, gpu.stats.sum_ke),
            (cpu.stats.sum_pe, gpu.stats.sum_pe),
        ] {
            assert!((a - b).abs() < 1e-3 * a.abs(), "step {}: {a} {b}", cpu.step);
        }
    }
}

#[test]
fn an_empty_system_still_gives_every_sample() {
    let mut cfg = fluid("  integrator: velocityVerlet\n  thermostat: none", "");
    cfg.simulation.count = 0;
    cfg.simulation.initial_lattice = false;
    let mut sim = GpuSimulation::new_headless(&cfg, 6).expect("engine");
    let mut series = Vec::new();
    sim.step_recording_stats(10, 4, &mut series)
        .expect("series");
    let steps: Vec<u64> = series.iter().map(|s| s.step).collect();
    assert_eq!(steps, [4, 8]);
}
