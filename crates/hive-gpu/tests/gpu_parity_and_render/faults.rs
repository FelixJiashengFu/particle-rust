//! A GPU that fails must end in an error, neither in a panic nor in wrong numbers.

use hive_core::{parse_yaml_config, PressureTensor, SimulationConfig};
use hive_gpu::GpuSimulation;

fn gas(extra: &str) -> SimulationConfig {
    parse_yaml_config(&format!(
        r"
simulation:
  count: 512
  initialLattice: true
  dT: 0.004
  threeDimensions: true
  boundary: Periodic
  integrator: Langevin
  langevinGamma: 1.0
  targetVelocity: 3.0
  initTemperature: 1.0
  minGridSize: 2.5
  size: {{ width: 12.0, height: 12.0, depth: 12.0 }}
{extra}
particles:
  A: {{ mass: 1.0, distribution: 1.0 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.4 }}
"
    ))
    .expect("yaml")
}

fn engine(cfg: &SimulationConfig) -> GpuSimulation {
    GpuSimulation::new_headless(cfg, 4).expect("engine")
}

#[test]
fn a_batch_that_the_gpu_dropped_fails_every_later_readback() {
    let cfg = gas("");
    let mut sim = engine(&cfg);
    sim.step(100);
    let _ = sim.readback_stats().expect("nothing went wrong yet");
    assert_eq!(sim.fault(), None);

    sim.lose_next_batch_for_test();
    // The batches after the lost one run, but on particles that miss some steps.
    sim.step(200);
    assert_eq!(sim.step_count(), 300, "the engine itself cannot know yet");
    let err = sim.readback_stats().expect_err("steps are missing");
    assert!(err.to_string().contains("GPU left out"), "{err}");
    assert_eq!(sim.fault(), Some(err.to_string()));
    assert!(sim.readback_snapshot().is_err());
    assert!(sim.readback_snapshot_with_stats().is_err());
    assert!(sim.pressure_tensor().is_err());

    // Stepping on does nothing.
    sim.step(50);
    assert_eq!(sim.step_count(), 300);

    // A complete new state is sound again and equals that of a new engine.
    sim.reload_config(&cfg, 4).expect("reload");
    assert_eq!(sim.fault(), None);
    let mut fresh = engine(&cfg);
    for sim in [&mut sim, &mut fresh] {
        sim.step(30);
    }
    assert_eq!(
        sim.readback_snapshot().expect("sound").positions,
        fresh.readback_snapshot().expect("sound").positions
    );
}

#[test]
fn snapshots_and_recordings_notice_a_dropped_batch_first() {
    let mut sim = engine(&gas(""));
    sim.lose_next_batch_for_test();
    sim.step(10);
    // The first batch of a system has one step.
    let err = sim.readback_snapshot().expect_err("a step is missing");
    assert!(err.to_string().contains("left out 1 step"), "{err}");

    let mut sim = engine(&gas(""));
    sim.lose_next_batch_for_test();
    let mut series: Vec<PressureTensor> = Vec::new();
    assert!(sim.step_recording_stress(10, 1, &mut series).is_err());
    assert!(series.is_empty(), "no sample of a step that did not run");

    let mut sim = engine(&gas(""));
    sim.lose_next_batch_for_test();
    sim.step(10);
    assert!(sim.request_snapshot_readback());
    while sim.has_inflight_snapshot_readback() {
        assert!(sim.poll_snapshot_readback().is_none());
    }
    assert!(sim.fault().is_some());
}

#[test]
fn a_dropped_batch_stops_a_constant_pressure_run() {
    let mut sim = engine(&gas("  barostat: CellRescale
  targetPressure: 1.0
  compressibility: 0.05
  barostatTau: 1.0
  barostatEvery: 10"));
    sim.step(20);
    assert_eq!(sim.barostat_counts().attempted, 2);
    sim.lose_next_batch_for_test();
    sim.step(1000);
    assert!(sim.fault().is_some());
    assert!(
        sim.step_count() <= 30,
        "stopped at step {}",
        sim.step_count()
    );
}

#[test]
fn a_lost_device_is_an_error_and_stays_one() {
    let cfg = gas("");
    let mut sim = engine(&cfg);
    sim.step(100);
    sim.device().destroy();
    sim.step(500);
    let err = sim.readback_snapshot_with_stats().expect_err("no device");
    assert!(sim.fault().is_some(), "{err}");
    let _ = sim.reload_config(&cfg, 4);
    sim.step(10);
    assert!(sim.readback_stats().is_err());
    assert!(sim.fault().is_some());
    // Another engine gets a device of its own.
    let mut next = engine(&cfg);
    next.step(10);
    assert!(next.readback_stats().is_ok());
}

#[test]
fn an_error_reported_by_wgpu_does_not_end_the_program() {
    let mut sim = engine(&gas(""));
    let _ = sim.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("too_large"),
        size: u64::MAX / 2,
        usage: wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let fault = sim.fault().expect("kept for the caller");
    assert!(fault.starts_with("GPU error"), "{fault}");
    sim.step(5);
    assert_eq!(sim.readback_stats().expect_err("fault").to_string(), fault);
}
