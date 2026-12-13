//! Integration tests for atomic GPU transitions, Stillinger-Weber buffer shrinking,
//! and limit-aware `spawn_particle` capacity clamping.

use std::sync::{Arc, Mutex};

use hive_core::{parse_yaml_config, BoundaryMode, ParticleSnapshot, RuntimeOverrides};
use hive_gpu::{GpuLimitsValidator, GpuSimulation};
use pollster::block_on;

static LOG_MESSAGES: Mutex<Vec<(log::Level, String)>> = Mutex::new(Vec::new());

struct TestLogger;

impl log::Log for TestLogger {
    fn enabled(&self, _metadata: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        if let Ok(mut msgs) = LOG_MESSAGES.lock() {
            msgs.push((record.level(), record.args().to_string()));
        }
    }

    fn flush(&self) {}
}

static TEST_LOGGER: TestLogger = TestLogger;

fn init_test_logger() {
    let _ = log::set_logger(&TEST_LOGGER);
    log::set_max_level(log::LevelFilter::Warn);
}

fn take_warnings() -> Vec<String> {
    let mut msgs = LOG_MESSAGES.lock().unwrap();
    let warnings = msgs
        .iter()
        .filter(|(lvl, _)| *lvl == log::Level::Warn)
        .map(|(_, msg)| msg.clone())
        .collect();
    msgs.clear();
    warnings
}

fn create_device_with_limits(limits: wgpu::Limits) -> (Arc<wgpu::Device>, Arc<wgpu::Queue>) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = hive_gpu::engine::request_headless_adapter(&instance)
        .expect("GPU or software fallback adapter required");
    let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("atomic_transitions_test_dev"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        experimental_features: Default::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .expect("GPU device required");
    (Arc::new(device), Arc::new(queue))
}

fn lj_config(count: u32, min_grid_size: f32) -> hive_core::SimulationConfig {
    let yaml = format!(
        r#"
simulation:
  count: {count}
  minGridSize: {min_grid_size}
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  size: {{ width: 80, height: 80, depth: 80 }}
particles:
  A: {{ color: "38bdf8", radius: 0.8, mass: 1.0, distribution: 1 }}
interactions:
  pairwise:
    A-A:
      type: lennard_jones
      epsilon: 1.0
      sigma: 1.0
      cutoff: 2.5
"#
    );
    parse_yaml_config(&yaml).expect("valid LJ yaml")
}

fn sw_config(count: u32, min_grid_size: f32) -> hive_core::SimulationConfig {
    let yaml = format!(
        r#"
simulation:
  count: {count}
  minGridSize: {min_grid_size}
  dT: 0.001
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  size: {{ width: 80, height: 80, depth: 80 }}
particles:
  Si: {{ color: "f59e0b", radius: 0.95, mass: 1.0, distribution: 1 }}
interactions:
  stillinger_weber:
    Si-Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      a: 1.80
      A: 7.049556
      B: 0.6022246
      p: 4.0
      q: 0.0
      lambda: 21.0
      gamma: 1.20
      cosTheta0: -0.3333333
"#
    );
    parse_yaml_config(&yaml).expect("valid SW yaml")
}

fn synthetic_snapshot(cfg: &hive_core::SimulationConfig, count: usize) -> ParticleSnapshot {
    let box_size = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    ParticleSnapshot {
        step: 10,
        sim_time: 0.02,
        box_size,
        is_3d: cfg.simulation.three_dimensions,
        boundary: BoundaryMode::Periodic,
        species_names: cfg.particles.iter().map(|s| s.name.clone()).collect(),
        species_masses: cfg.particles.iter().map(|s| s.def.mass).collect(),
        species_radii: cfg.particles.iter().map(|s| s.def.radius).collect(),
        positions: vec![[5.0, 5.0, 5.0]; count],
        velocities: vec![[0.0, 0.0, 0.0]; count],
        forces: vec![[0.0, 0.0, 0.0]; count],
        potential_energies: vec![0.0; count],
        unwrapped_positions: vec![[5.0, 5.0, 5.0]; count],
        types: vec![0; count],
        orig_ids: (0..count as u32).collect(),
        local_counts: vec![0.0; count],
        cluster_ids: None,
    }
}

#[test]
fn reload_from_200k_pairwise_to_4096_sw_succeeds_and_shrinks_particle_cap() {
    let limits = wgpu::Limits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 128 * 1024 * 1024,
        ..Default::default()
    };
    let (device, queue) = create_device_with_limits(limits);

    let lj_200k = lj_config(200_000, 10.0);
    let sw_4096 = sw_config(4_096, 8.0);
    let snap_200k = synthetic_snapshot(&lj_200k, 200_000);

    let mut sim = GpuSimulation::from_snapshot_with_device(device, queue, &lj_200k, &snap_200k)
        .expect("200k pairwise simulation should initialize");
    assert_eq!(sim.particle_count(), 200_000);
    assert_eq!(sim.particle_cap(), 200_000);
    assert!(!sim.has_sw_buffers());

    sim.reload_config(&sw_4096, 11)
        .expect("reloading from 200k pairwise to 4096 SW must shrink particle_cap and succeed");
    assert!(sim.has_sw_buffers());
    assert_eq!(sim.particle_count(), 4_096);
    assert_eq!(
        sim.particle_cap(),
        4_096,
        "particle_cap must shrink to fit Stillinger-Weber storage binding limits"
    );

    sim.step(1);
    let stats = sim.readback_stats().expect("stats readback after SW step");
    assert!(stats.sum_ke.is_finite());
    assert!(stats.sum_pe.is_finite());
}

#[test]
fn failed_reload_overrides_and_upload_preserve_gpu_state_and_spatial_hash() {
    // Use a 16 MiB storage binding limit so bond_instances (12 MiB) fits while
    // SW max_particle_cap is 16_384 (fast & deterministic).
    let limits = wgpu::Limits {
        max_buffer_size: 64 * 1024 * 1024,
        max_storage_buffer_binding_size: 16 * 1024 * 1024,
        ..Default::default()
    };
    assert_eq!(
        GpuLimitsValidator::new(limits.clone()).max_particle_cap(true),
        16_384
    );

    let (device, queue) = create_device_with_limits(limits.clone());
    let (ctrl_device, ctrl_queue) = create_device_with_limits(limits);

    let lj_128 = lj_config(128, 10.0);
    let mut sim = GpuSimulation::new_with_device(device, queue, &lj_128, 42).expect("init LJ sim");
    let mut ctrl = GpuSimulation::new_with_device(ctrl_device, ctrl_queue, &lj_128, 42)
        .expect("init control LJ sim");

    // Apply live overrides to both sim and control.
    let mut live_overrides = RuntimeOverrides::default();
    live_overrides.sim.dt = Some(0.0015);
    live_overrides.sim.target_velocity = Some(1.25);
    sim.update_overrides(&live_overrides)
        .expect("valid live overrides");
    ctrl.update_overrides(&live_overrides)
        .expect("valid live overrides");

    let expected_cells = sim.total_cells();
    let expected_cached = sim.prefix_sum_cached_count();
    let expected_cap = sim.particle_cap();
    let expected_gen = sim.buffer_generation();

    // 1. Failed reload_config with oversized SW config and DIFFERENT grid cell count.
    let sw_oversized = sw_config(20_000, 4.0);
    assert!(
        sim.reload_config(&sw_oversized, 99).is_err(),
        "20_000 SW particles must fail 16 MiB storage binding limit"
    );
    assert_eq!(sim.overrides(), &live_overrides);
    assert_eq!(sim.total_cells(), expected_cells);
    assert_eq!(sim.prefix_sum_cached_count(), expected_cached);
    assert_eq!(sim.particle_cap(), expected_cap);
    assert_eq!(sim.buffer_generation(), expected_gen);
    assert!(!sim.has_sw_buffers());

    // 2. Failed reload_config_with_overrides (passing default overrides) must NOT clobber live overrides.
    assert!(sim
        .reload_config_with_overrides(&sw_oversized, &RuntimeOverrides::default(), 99)
        .is_err());
    assert_eq!(sim.overrides(), &live_overrides);
    assert_eq!(sim.total_cells(), expected_cells);
    assert_eq!(sim.prefix_sum_cached_count(), expected_cached);

    // 3. Failed reload_config_with_snapshot must leave GPU state untouched.
    let bad_snap = synthetic_snapshot(&sw_oversized, 20_000);
    assert!(sim
        .reload_config_with_snapshot(&sw_oversized, &RuntimeOverrides::default(), &bad_snap)
        .is_err());
    assert_eq!(sim.overrides(), &live_overrides);
    assert_eq!(sim.total_cells(), expected_cells);
    assert_eq!(sim.prefix_sum_cached_count(), expected_cached);
    assert_eq!(sim.particle_count(), 128);

    // 4. Failed update_overrides (invalid dt = 0.0 and different grid size) must leave state untouched.
    let mut bad_ov = live_overrides.clone();
    bad_ov.sim.dt = Some(0.0);
    bad_ov
        .params
        .insert("simulation.minGridSize".to_string(), 4.0);
    assert!(sim.update_overrides(&bad_ov).is_err());
    assert_eq!(sim.overrides(), &live_overrides);
    assert_eq!(sim.total_cells(), expected_cells);
    assert_eq!(sim.prefix_sum_cached_count(), expected_cached);

    // 5. Verify spatial-hash and stepping still match the undisturbed control simulation.
    sim.step(3);
    ctrl.step(3);
    let snap_sim = sim.readback_snapshot().expect("readback sim");
    let snap_ctrl = ctrl.readback_snapshot().expect("readback ctrl");
    assert_eq!(snap_sim.positions.len(), snap_ctrl.positions.len());
    for (p1, p2) in snap_sim.positions.iter().zip(&snap_ctrl.positions) {
        for c in 0..3 {
            assert!(
                (p1[c] - p2[c]).abs() < 1e-4,
                "spatial-hash/step mismatch after failed transitions: {p1:?} vs {p2:?}"
            );
        }
    }

    // 6. Failed upload_snapshot on an SW simulation must preserve SW state and prefix-sum cache.
    let sw_128 = sw_config(128, 8.0);
    sim.reload_config_with_overrides(&sw_128, &RuntimeOverrides::default(), 7)
        .expect("128 SW config fits in 16 MiB");
    let sw_cells = sim.total_cells();
    let sw_cached = sim.prefix_sum_cached_count();
    let sw_cap = sim.particle_cap();
    let sw_gen = sim.buffer_generation();

    let oversized_sw_snap = synthetic_snapshot(&sw_128, 20_000);
    assert!(
        sim.upload_snapshot(&oversized_sw_snap).is_err(),
        "uploading 20_000 SW snapshot must fail 16 MiB storage binding limit"
    );
    assert_eq!(sim.total_cells(), sw_cells);
    assert_eq!(sim.prefix_sum_cached_count(), sw_cached);
    assert_eq!(sim.particle_cap(), sw_cap);
    assert_eq!(sim.buffer_generation(), sw_gen);
    assert_eq!(sim.particle_count(), 128);
}

#[test]
fn spawn_particle_clamps_sw_growth_past_65536_up_to_131072_and_warns_at_cap() {
    init_test_logger();
    let limits = wgpu::Limits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 128 * 1024 * 1024,
        ..Default::default()
    };
    let (device, queue) = create_device_with_limits(limits);

    // Start with 70,000 SW particles (> 65,536, so naive doubling to 140,000 would fail!).
    let sw_70k = sw_config(70_000, 10.0);
    let snap_70k = synthetic_snapshot(&sw_70k, 70_000);
    let mut sim = GpuSimulation::from_snapshot_with_device(device, queue, &sw_70k, &snap_70k)
        .expect("70k SW simulation should initialize under 128 MiB");
    assert_eq!(sim.particle_count(), 70_000);
    assert_eq!(sim.particle_cap(), 70_000);

    let spawned_id = sim.spawn_particle(0, [12.0, 12.0, 12.0], [0.0, 0.0, 0.0]);
    assert_eq!(
        spawned_id, 70_000,
        "spawning past 65,536 SW particles must clamp growth to 131,072 and succeed"
    );
    assert_eq!(sim.particle_count(), 70_001);
    assert_eq!(sim.particle_cap(), 131_072);

    // Upload a 131,071-particle snapshot so we can test hitting the exact 131,072 cap.
    let near_cap = synthetic_snapshot(&sw_70k, 131_071);
    sim.upload_snapshot(&near_cap)
        .expect("131,071-particle SW snapshot fits in 131,072 cap");
    assert_eq!(sim.particle_count(), 131_071);

    let last_ok = sim.spawn_particle(0, [15.0, 15.0, 15.0], [0.0, 0.0, 0.0]);
    assert_eq!(last_ok, 131_071, "131,072nd SW particle must succeed");
    assert_eq!(sim.particle_count(), 131_072);

    let _ = take_warnings();
    let rejected = sim.spawn_particle(0, [16.0, 16.0, 16.0], [0.0, 0.0, 0.0]);
    assert_eq!(rejected, 0, "131,073rd SW particle must be rejected");
    assert_eq!(sim.particle_count(), 131_072);

    let warnings = take_warnings();
    assert!(
        warnings
            .iter()
            .any(|msg| msg.contains("131072") && msg.contains("Stillinger-Weber")),
        "expected warning mentioning Stillinger-Weber limit 131072, got: {warnings:?}"
    );
}
