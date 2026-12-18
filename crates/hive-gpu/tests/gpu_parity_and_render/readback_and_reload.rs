#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

#[test]
fn async_snapshot_ring_reuse_generation_tagging_and_parity() {
    use std::time::{Duration, Instant};

    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 123).unwrap();
    gpu.step(15);

    // 1. Request async snapshot and poll non-blockingly until ready.
    assert!(gpu.request_snapshot_readback());
    let (cap_initial, slots_initial) = gpu.snapshot_ring_metrics();
    assert_eq!(slots_initial, hive_gpu::READBACK_RING_SLOTS);
    assert!(cap_initial >= 64);

    // Double-buffered ring allows 2 in-flight requests, then rejects a 3rd without blocking.
    assert!(gpu.request_snapshot_readback());
    assert!(
        !gpu.request_snapshot_readback(),
        "ring should refuse 3rd concurrent request when both slots are in-flight"
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    let raw = loop {
        if let Some(r) = gpu.poll_snapshot_readback() {
            break r;
        }
        assert!(
            Instant::now() < deadline,
            "timed out polling async snapshot"
        );
        std::thread::sleep(Duration::from_millis(1));
    };

    // Drain any remaining slot so both slots return to Idle and are reused.
    while gpu.has_inflight_snapshot_readback() {
        let _ = gpu.poll_snapshot_readback();
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }

    // Compare async raw snapshot -> build_particle_snapshot against sync readback_snapshot.
    let async_snap = hive_gpu::build_particle_snapshot(
        raw.particles,
        raw.aux,
        gpu.config(),
        raw.step,
        raw.sim_time,
    );
    let sync_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    let sync_stats = gpu.readback_stats().expect("GPU stats readback");

    assert_eq!(raw.buffer_generation, gpu.buffer_generation());
    assert_eq!(async_snap.orig_ids, sync_snap.orig_ids);
    assert_eq!(async_snap.positions, sync_snap.positions);
    assert_eq!(async_snap.velocities, sync_snap.velocities);
    assert_eq!(async_snap.forces, sync_snap.forces);
    assert_eq!(async_snap.potential_energies, sync_snap.potential_energies);
    assert_eq!(
        async_snap.unwrapped_positions,
        sync_snap.unwrapped_positions
    );
    assert_eq!(raw.stats.sum_virial, sync_stats.sum_virial);
    assert_eq!(gpu.snapshot_ring_metrics(), (cap_initial, slots_initial));

    // 2. Generation and epoch tagging on reload_config: in-flight readback is dropped safely.
    let gen_before = gpu.buffer_generation();
    let epoch_before = gpu.sim_epoch();
    assert!(gpu.request_snapshot_readback());
    gpu.reload_config(&cfg, 456)
        .expect("reload_config should succeed");
    assert_ne!(gpu.buffer_generation(), gen_before);
    assert_ne!(gpu.sim_epoch(), epoch_before);
    assert!(
        !gpu.has_inflight_snapshot_readback(),
        "reload_config must clear in-flight staging ring slots"
    );
    assert!(gpu.poll_snapshot_readback().is_none());

    // 3. Buffer growth on spawn_particle safely drops and resizes the staging ring
    // while keeping sim_epoch unchanged so live analytics remain continuous.
    let gen_before_grow = gpu.buffer_generation();
    let epoch_before_grow = gpu.sim_epoch();
    let spawned_oid = gpu.spawn_particle(0, [5.0, 5.0, 5.0], [0.1, 0.0, 0.0]);
    assert_eq!(spawned_oid, 64);
    assert_ne!(gpu.buffer_generation(), gen_before_grow);
    assert_eq!(
        gpu.sim_epoch(),
        epoch_before_grow,
        "spawn_particle buffer growth must not bump sim_epoch"
    );
    assert!(gpu.request_snapshot_readback());
    let (cap_grown, slots_grown) = gpu.snapshot_ring_metrics();
    assert!(cap_grown >= 65);
    assert_eq!(slots_grown, hive_gpu::READBACK_RING_SLOTS);
    let raw_grown = loop {
        if let Some(r) = gpu.poll_snapshot_readback() {
            break r;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(raw_grown.particles.len(), 65);
    assert_eq!(raw_grown.buffer_generation, gpu.buffer_generation());

    // 4. upload_snapshot increments both buffer_generation and sim_epoch.
    let gen_before_upload = gpu.buffer_generation();
    let epoch_before_upload = gpu.sim_epoch();
    gpu.upload_snapshot(&sync_snap)
        .expect("upload_snapshot should succeed");
    assert_ne!(gpu.buffer_generation(), gen_before_upload);
    assert_ne!(gpu.sim_epoch(), epoch_before_upload);
}

#[test]
fn targeted_single_particle_readback_matches_full_snapshot() {
    use std::time::{Duration, Instant};

    let yaml = r#"
simulation:
  count: 128
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.0
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 99).unwrap();
    // Advance enough steps so spatial hashing scatters particles out of orig_id order.
    gpu.step(25);
    let sync_snap = gpu.readback_snapshot().expect("GPU snapshot readback");

    let deadline = Instant::now() + Duration::from_secs(10);
    for &target_oid in &[0u32, 42, 127] {
        assert!(gpu.request_particle_readback(target_oid));
        let inspected = loop {
            if let Some(p) = gpu.poll_particle_readback() {
                break p;
            }
            assert!(
                Instant::now() < deadline,
                "timed out polling single particle {target_oid}"
            );
            std::thread::sleep(Duration::from_millis(1));
        };
        let idx = sync_snap
            .orig_ids
            .iter()
            .position(|&oid| oid == target_oid)
            .expect("orig_id in sync snapshot");
        assert_eq!(inspected.orig_id, target_oid);
        assert_eq!(inspected.buffer_generation, gpu.buffer_generation());
        assert_eq!(
            [
                inspected.particle.pos_radius[0],
                inspected.particle.pos_radius[1],
                inspected.particle.pos_radius[2]
            ],
            sync_snap.positions[idx]
        );
        assert_eq!(
            [
                inspected.particle.vel_inv_mass[0],
                inspected.particle.vel_inv_mass[1],
                inspected.particle.vel_inv_mass[2]
            ],
            sync_snap.velocities[idx]
        );
        assert_eq!(
            [
                inspected.particle.force_pot[0],
                inspected.particle.force_pot[1],
                inspected.particle.force_pot[2]
            ],
            sync_snap.forces[idx]
        );
        assert_eq!(
            inspected.particle.force_pot[3],
            sync_snap.potential_energies[idx]
        );
        assert_eq!(
            inspected.aux.unwrapped_local[3],
            sync_snap.local_counts[idx]
        );
    }

    // Requesting a nonexistent orig_id completes cleanly and returns None.
    assert!(gpu.request_particle_readback(999_999));
    while gpu.has_inflight_particle_readback() {
        assert!(gpu.poll_particle_readback().is_none());
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }

    // Double-buffered inspect ring allows READBACK_RING_SLOTS concurrent requests, then rejects
    // an additional request without blocking until a slot drains.
    for slot in 0..hive_gpu::READBACK_RING_SLOTS {
        assert!(gpu.request_particle_readback(slot as u32));
    }
    assert!(
        !gpu.request_particle_readback(42),
        "inspect ring should refuse 3rd concurrent request when both slots are in-flight"
    );
    let mut drained_any = false;
    while gpu.has_inflight_particle_readback() {
        if let Some(p) = gpu.poll_particle_readback() {
            assert_eq!(p.buffer_generation, gpu.buffer_generation());
            drained_any = true;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        drained_any,
        "draining saturated inspect ring should return a completed particle"
    );

    // Generation invalidation on reload_config drops in-flight inspect readbacks cleanly.
    let gen_before = gpu.buffer_generation();
    assert!(gpu.request_particle_readback(0));
    assert!(gpu.has_inflight_particle_readback());
    gpu.reload_config(&cfg, 199)
        .expect("reload_config should succeed");
    assert_ne!(gpu.buffer_generation(), gen_before);
    assert!(
        !gpu.has_inflight_particle_readback(),
        "reload_config must clear in-flight inspect ring slots"
    );
    assert!(gpu.poll_particle_readback().is_none());

    // Subsequent inspect readback after reload succeeds with the new buffer generation.
    assert!(gpu.request_particle_readback(0));
    let post_reload = loop {
        if let Some(p) = gpu.poll_particle_readback() {
            break p;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(post_reload.orig_id, 0);
    assert_eq!(post_reload.buffer_generation, gpu.buffer_generation());
}

#[test]
fn reload_config_with_snapshot_uploads_directly_and_preserves_state_on_error() {
    let base_yaml = r#"
simulation:
  count: 8
  minGridSize: 4.0
  dT: 0.005
  maxVelocity: 10.0
  maxForce: 1000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 1 }
particles:
  A: { color: "4da6ff", radius: 1.0, distribution: 1, mass: 2.0 }
"#;
    let base_cfg = parse_yaml_config(base_yaml).unwrap();
    let mut sim = GpuSimulation::new_headless(&base_cfg, 11).unwrap();
    let gen0 = sim.buffer_generation();
    let epoch0 = sim.sim_epoch();

    // Build a larger 3D snapshot (16 particles, triggering buffer growth) with known state.
    let target_yaml = r#"
simulation:
  count: 16
  minGridSize: 4.0
  dT: 0.005
  maxVelocity: 10.0
  maxForce: 1000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 24, height: 24, depth: 24 }
particles:
  A: { color: "4da6ff", radius: 1.25, distribution: 1, mass: 2.0 }
"#;
    let target_cfg = parse_yaml_config(target_yaml).unwrap();
    let mut positions = Vec::with_capacity(16);
    let mut velocities = Vec::with_capacity(16);
    let mut forces = Vec::with_capacity(16);
    let mut potential_energies = Vec::with_capacity(16);
    for i in 0..16 {
        positions.push([1.0 + i as f32, 2.0 + 0.5 * i as f32, 3.0 + 0.25 * i as f32]);
        velocities.push([1.5, -0.5, 0.25]);
        forces.push([0.0, 0.0, 0.0]);
        potential_energies.push(-0.75);
    }
    let snap = hive_core::ParticleSnapshot {
        positions: positions.clone(),
        velocities: velocities.clone(),
        forces,
        potential_energies,
        unwrapped_positions: positions.clone(),
        types: vec![0; 16],
        orig_ids: (100..116).collect(),
        local_counts: vec![0.0; 16],
        cluster_ids: None,
        step: 42,
        sim_time: 1.25,
        box_size: [24.0, 24.0, 24.0],
        is_3d: true,
        boundary: hive_core::BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![2.0].into(),
        species_radii: vec![1.25].into(),
    };

    sim.reload_config_with_snapshot(&target_cfg, &hive_core::RuntimeOverrides::default(), &snap)
        .expect("reload_config_with_snapshot should succeed");

    assert_eq!(sim.buffer_generation(), gen0 + 1);
    assert_eq!(sim.sim_epoch(), epoch0 + 1);
    assert_eq!(sim.particle_count(), 16);
    assert_eq!(sim.step_count(), 42);
    assert!((sim.sim_time() - 1.25).abs() < 1e-9);

    let stats = sim.readback_stats().expect("stats readback");
    let expected_v2_per_p = 1.5f32 * 1.5 + 0.5 * 0.5 + 0.25 * 0.25;
    let expected_ke = 16.0 * 0.5 * 2.0 * expected_v2_per_p;
    assert!((stats.sum_ke - expected_ke).abs() < 1e-3);
    assert!((stats.sum_pe - (-12.0)).abs() < 1e-3);

    let readback = sim.readback_snapshot().expect("snapshot readback");
    assert_eq!(readback.len(), 16);
    assert_eq!(readback.orig_ids, snap.orig_ids);
    assert!((readback.positions[5][0] - positions[5][0]).abs() < 1e-5);
    assert!((readback.velocities[5][0] - velocities[5][0]).abs() < 1e-5);

    // An invalid config must fail without mutating the running GPU simulation.
    let mut bad_cfg = target_cfg.clone();
    bad_cfg.simulation.dt = -1.0;
    let err =
        sim.reload_config_with_snapshot(&bad_cfg, &hive_core::RuntimeOverrides::default(), &snap);
    assert!(err.is_err(), "invalid config must be rejected");
    assert_eq!(sim.buffer_generation(), gen0 + 1);
    assert_eq!(sim.sim_epoch(), epoch0 + 1);
    assert_eq!(sim.particle_count(), 16);
    assert_eq!(sim.step_count(), 42);
}

#[test]
fn gpu_reload_config_with_overrides_matches_fresh_across_conditions_and_seeds() {
    let yaml = r#"
name: "GPU Reload Parity"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 2.0
  targetVelocityStrength: 4.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  initTemperature: 1.5
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 4.0, a: 1.2, re: 2.4 }
annealing:
  - name: quench
    durationSteps: 50
    startTargetV2: 0.5
    endTargetV2: 0.2
    strength: 6.0
    enabled: true
"#;
    let base_cfg = hive_core::parse_yaml_config(yaml).expect("valid yaml");
    let mut reused =
        GpuSimulation::new_headless_with_capacity(&base_cfg, 1, 96).expect("GPU headless init");
    let initial_id = reused.id();
    assert!(reused.particle_cap() >= 96);

    let mut cond0 = hive_core::RuntimeOverrides::default();
    cond0.params.insert("simulation.count".into(), 48.0);
    cond0
        .params
        .insert("simulation.target_velocity".into(), 1.5);
    cond0.params.insert("interactions.morse.A-A.De".into(), 6.0);

    let mut cond1 = hive_core::RuntimeOverrides::default();
    cond1.params.insert("simulation.count".into(), 96.0);
    cond1
        .params
        .insert("simulation.target_velocity".into(), 4.0);
    cond1.params.insert("simulation.size.x".into(), 48.0);

    let mut prev_gen = reused.buffer_generation();
    for (cond_idx, overrides) in [&cond0, &cond1].iter().enumerate() {
        let effective_cfg = base_cfg.apply_overrides(overrides);
        for seed in [11u64, 22, 33] {
            reused
                .reload_config_with_overrides(&base_cfg, overrides, seed)
                .expect("reload_config_with_overrides");
            assert_eq!(reused.id(), initial_id);
            assert_eq!(reused.particle_cap(), 96);
            assert!(reused.buffer_generation() > prev_gen);
            prev_gen = reused.buffer_generation();

            reused.step(12);
            let reused_snap = reused.readback_snapshot().expect("reused snapshot");
            let reused_stats = reused.readback_stats().expect("reused stats");

            let mut fresh =
                GpuSimulation::new_headless(&effective_cfg, seed).expect("fresh GPU init");
            fresh
                .update_overrides(overrides)
                .expect("valid reference overrides");
            fresh.step(12);
            let fresh_snap = fresh.readback_snapshot().expect("fresh snapshot");
            let fresh_stats = fresh.readback_stats().expect("fresh stats");

            let label = format!("cond={cond_idx} seed={seed}");
            assert_snapshots_match(&reused_snap, &fresh_snap, &label);
            assert_stats_match(reused_stats, fresh_stats, &label);
        }
    }
}

#[test]
fn gpu_reload_config_with_overrides_does_not_leak_previous_overrides() {
    let yaml = r#"
name: "GPU Override Isolation"
simulation:
  count: 40
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 1.0
  targetVelocityStrength: 5.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: noseHoover
  initTemperature: 1.0
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 3.0, a: 1.1, re: 2.5 }
annealing:
  - name: cool
    durationSteps: 40
    startTargetV2: 0.4
    endTargetV2: 0.1
    strength: 8.0
    enabled: true
"#;
    let base_cfg = hive_core::parse_yaml_config(yaml).expect("valid yaml");
    let mut reused = GpuSimulation::new_headless(&base_cfg, 1).expect("GPU headless init");

    // Condition 0 applies aggressive overrides to thermostat, force, and particle count.
    let mut cond0 = hive_core::RuntimeOverrides::default();
    cond0.params.insert("simulation.count".into(), 24.0);
    cond0
        .params
        .insert("simulation.target_velocity".into(), 8.0);
    cond0
        .params
        .insert("interactions.morse.A-A.De".into(), 25.0);
    reused
        .reload_config_with_overrides(&base_cfg, &cond0, 101)
        .expect("reload cond0");
    reused.step(10);

    // Condition 1 uses no overrides; state must match a fresh simulation from base_cfg.
    let empty_overrides = hive_core::RuntimeOverrides::default();
    reused
        .reload_config_with_overrides(&base_cfg, &empty_overrides, 202)
        .expect("reload cond1");
    reused.step(10);
    let reused_snap = reused.readback_snapshot().expect("reused cond1 snapshot");
    let reused_stats = reused.readback_stats().expect("reused cond1 stats");

    let mut fresh = GpuSimulation::new_headless(&base_cfg, 202).expect("fresh GPU init");
    fresh.step(10);
    let fresh_snap = fresh.readback_snapshot().expect("fresh cond1 snapshot");
    let fresh_stats = fresh.readback_stats().expect("fresh cond1 stats");

    assert_snapshots_match(&reused_snap, &fresh_snap, "override-isolation");
    assert_stats_match(reused_stats, fresh_stats, "override-isolation");
}

#[test]
fn gpu_reload_config_with_overrides_handles_sw_toggle_and_capacity_growth() {
    let lj_yaml = r#"
name: "LJ Small"
simulation:
  count: 16
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.0
  size: { width: 24, height: 24, depth: 24 }
particles:
  Si: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  lennardJones:
    Si-Si: { sigma: 2.0, epsilon: 0.5 }
"#;
    let sw_yaml = r#"
name: "SW Larger"
simulation:
  count: 80
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.0
  size: { width: 32, height: 32, depth: 32 }
particles:
  Si: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  stillingerWeber:
    Si-Si: { epsilon: 2.168, sigma: 2.095, A: 7.049, B: 0.602, p: 4.0, q: 0.0, a: 1.8, lambda: 21.0, gamma: 1.2, cosTheta0: -0.33333334 }
"#;
    let lj_cfg = hive_core::parse_yaml_config(lj_yaml).expect("valid lj yaml");
    let sw_cfg = hive_core::parse_yaml_config(sw_yaml).expect("valid sw yaml");
    let empty = hive_core::RuntimeOverrides::default();

    let mut reused = GpuSimulation::new_headless(&lj_cfg, 1).expect("GPU headless init");
    assert_eq!(reused.particle_cap(), 64);
    assert!(!reused.has_sw_buffers());

    // Grow beyond initial capacity (64 -> 80) and enable Stillinger-Weber buffers.
    reused
        .reload_config_with_overrides(&sw_cfg, &empty, 7)
        .expect("reload sw_cfg");
    assert!(reused.particle_cap() >= 80);
    assert!(reused.has_sw_buffers());
    reused.step(5);
    let reused_sw_snap = reused.readback_snapshot().expect("reused sw snapshot");

    let mut fresh_sw = GpuSimulation::new_headless(&sw_cfg, 7).expect("fresh sw GPU");
    fresh_sw.step(5);
    let fresh_sw_snap = fresh_sw.readback_snapshot().expect("fresh sw snapshot");
    assert_snapshots_match(&reused_sw_snap, &fresh_sw_snap, "sw-growth");

    // Toggle Stillinger-Weber back off without reallocating buffers.
    let cap_before = reused.particle_cap();
    reused
        .reload_config_with_overrides(&lj_cfg, &empty, 9)
        .expect("reload back to lj_cfg");
    assert_eq!(reused.particle_cap(), cap_before);
    assert!(!reused.has_sw_buffers());
    reused.step(5);
    let reused_lj_snap = reused.readback_snapshot().expect("reused lj snapshot");

    let mut fresh_lj = GpuSimulation::new_headless(&lj_cfg, 9).expect("fresh lj GPU");
    fresh_lj.step(5);
    let fresh_lj_snap = fresh_lj.readback_snapshot().expect("fresh lj snapshot");
    assert_snapshots_match(&reused_lj_snap, &fresh_lj_snap, "lj-toggle-off");
}

#[test]
fn sync_batched_readback_matches_sequential_and_reuses_staging() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.8 }
    A-B: { sigma: 2.0, epsilon: 0.8 }
    B-B: { sigma: 2.0, epsilon: 0.8 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 123).unwrap();
    assert_eq!(gpu.sync_readback_staging_metrics(), (0, 0));

    gpu.step(15);
    let (batched_snap, batched_stats) = gpu
        .readback_snapshot_with_stats()
        .expect("batched snapshot+stats readback");
    let (cap_initial, allocs_initial) = gpu.sync_readback_staging_metrics();
    assert!(cap_initial >= 64);
    assert_eq!(allocs_initial, 1);

    let seq_snap = gpu.readback_snapshot().expect("sequential snapshot");
    let seq_stats = gpu.readback_stats().expect("sequential stats");

    assert_eq!(batched_snap.step, seq_snap.step);
    assert_eq!(batched_snap.sim_time, seq_snap.sim_time);
    assert_eq!(batched_snap.orig_ids, seq_snap.orig_ids);
    assert_eq!(batched_snap.types, seq_snap.types);
    assert_eq!(batched_snap.positions, seq_snap.positions);
    assert_eq!(batched_snap.velocities, seq_snap.velocities);
    assert_eq!(batched_snap.forces, seq_snap.forces);
    assert_eq!(batched_snap.potential_energies, seq_snap.potential_energies);
    assert_eq!(
        batched_snap.unwrapped_positions,
        seq_snap.unwrapped_positions
    );
    assert_eq!(batched_snap.local_counts, seq_snap.local_counts);
    assert_eq!(batched_stats.sum_v2, seq_stats.sum_v2);
    assert_eq!(batched_stats.sum_ke, seq_stats.sum_ke);
    assert_eq!(batched_stats.sum_pe, seq_stats.sum_pe);
    assert_eq!(batched_stats.sum_virial, seq_stats.sum_virial);

    // Repeated samples at the same capacity and buffer generation reuse staging buffers with
    // zero reallocations.
    for _ in 0..5 {
        gpu.step(3);
        let (s, st) = gpu
            .readback_snapshot_with_stats()
            .expect("repeated batched readback");
        assert_eq!(s.len(), 64);
        assert!(st.sum_ke.is_finite());
        assert_eq!(gpu.sync_readback_staging_metrics(), (cap_initial, 1));
    }

    // Reloading config bumps buffer_generation and reallocates staging once on next readback.
    gpu.reload_config(&cfg, 456).expect("reload_config");
    let (reloaded_snap, _) = gpu
        .readback_snapshot_with_stats()
        .expect("post-reload batched readback");
    assert_eq!(reloaded_snap.len(), 64);
    assert_eq!(gpu.sync_readback_staging_metrics(), (cap_initial, 2));

    // Spawning past capacity grows particle_cap and reallocates staging once.
    let spawned_oid = gpu.spawn_particle(0, [5.0, 5.0, 5.0], [0.1, 0.0, 0.0]);
    assert_eq!(spawned_oid, 64);
    let (grown_snap, _) = gpu
        .readback_snapshot_with_stats()
        .expect("post-grow batched readback");
    let (cap_grown, allocs_grown) = gpu.sync_readback_staging_metrics();
    assert_eq!(grown_snap.len(), 65);
    assert!(cap_grown >= 65);
    assert_eq!(allocs_grown, 3);

    // Empty simulation performs no staging allocation.
    let empty_yaml = r#"
simulation:
  count: 0
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let empty_cfg = parse_yaml_config(empty_yaml).unwrap();
    let mut empty_gpu = GpuSimulation::new_headless(&empty_cfg, 1).unwrap();
    let (empty_snap, empty_stats) = empty_gpu
        .readback_snapshot_with_stats()
        .expect("empty batched readback");
    assert!(empty_snap.is_empty());
    assert_eq!(empty_stats.sum_v2, 0.0);
    assert_eq!(empty_stats.sum_ke, 0.0);
    assert_eq!(empty_stats.sum_pe, 0.0);
    assert_eq!(empty_stats.sum_virial, 0.0);
    assert_eq!(empty_gpu.sync_readback_staging_metrics(), (0, 0));
}

#[test]
fn gpu_metric_minmax_excludes_hidden_particles_and_falls_back_when_none_visible() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 100.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 7).unwrap();

    // Two slow species-A particles on the left, one fast species-B outlier on the right.
    gpu.spawn_particle(0, [5.0, 20.0, 0.0], [1.0, 0.0, 0.0]);
    gpu.spawn_particle(0, [8.0, 20.0, 0.0], [3.0, 0.0, 0.0]);
    gpu.spawn_particle(1, [35.0, 20.0, 0.0], [20.0, 0.0, 0.0]);

    let base_vis = VisualOptions {
        color_mode: ColorMode::Speed,
        ..Default::default()
    };

    // Unfiltered: includes all 3 particles -> [1.0, 20.0].
    let [lo, hi] = gpu
        .readback_metric_bounds_for_test(&base_vis)
        .expect("unfiltered bounds");
    assert!(
        (lo - 1.0).abs() < 1e-3 && (hi - 20.0).abs() < 1e-3,
        "got [{lo}, {hi}]"
    );

    // Hide species B -> only species A remains -> [1.0, 3.0].
    let species_hidden = VisualOptions {
        species_visibility_mask: 0b01,
        ..base_vis.clone()
    };
    let [lo, hi] = gpu
        .readback_metric_bounds_for_test(&species_hidden)
        .expect("species-filtered bounds");
    assert!(
        (lo - 1.0).abs() < 1e-3 && (hi - 3.0).abs() < 1e-3,
        "got [{lo}, {hi}]"
    );

    // Slab slice keeping x in [0, 20] excludes the outlier at x=35 -> [1.0, 3.0].
    let slab_sliced = VisualOptions {
        slab_axis_mask: 1,
        slab_min: [0.0, 0.0, 0.0],
        slab_max: [20.0, 40.0, 40.0],
        ..base_vis.clone()
    };
    let [lo, hi] = gpu
        .readback_metric_bounds_for_test(&slab_sliced)
        .expect("slab-filtered bounds");
    assert!(
        (lo - 1.0).abs() < 1e-3 && (hi - 3.0).abs() < 1e-3,
        "got [{lo}, {hi}]"
    );

    // ScalarFilterMode::Hide keeping speed <= 5.0 excludes the outlier -> [1.0, 3.0].
    let scalar_hide = VisualOptions {
        scalar_filter_mode: hive_gpu::ScalarFilterMode::Hide,
        scalar_filter_metric: ColorMode::Speed,
        scalar_filter_min: 0.0,
        scalar_filter_max: 5.0,
        ..base_vis.clone()
    };
    let [lo, hi] = gpu
        .readback_metric_bounds_for_test(&scalar_hide)
        .expect("scalar-hide bounds");
    assert!(
        (lo - 1.0).abs() < 1e-3 && (hi - 3.0).abs() < 1e-3,
        "got [{lo}, {hi}]"
    );

    // ScalarFilterMode::Dim keeps dimmed particles visible -> still [1.0, 20.0].
    let scalar_dim = VisualOptions {
        scalar_filter_mode: hive_gpu::ScalarFilterMode::Dim,
        ..scalar_hide
    };
    let [lo, hi] = gpu
        .readback_metric_bounds_for_test(&scalar_dim)
        .expect("scalar-dim bounds");
    assert!(
        (lo - 1.0).abs() < 1e-3 && (hi - 20.0).abs() < 1e-3,
        "got [{lo}, {hi}]"
    );

    // Zero visible particles -> safe finite fallback [0.0, 1.0].
    let none_visible = VisualOptions {
        species_visibility_mask: 0,
        ..base_vis
    };
    let [lo, hi] = gpu
        .readback_metric_bounds_for_test(&none_visible)
        .expect("zero-visible bounds");
    assert!(
        lo.is_finite() && hi.is_finite(),
        "non-finite bounds [{lo}, {hi}]"
    );
    assert!(
        (lo - 0.0).abs() < 1e-6 && (hi - 1.0).abs() < 1e-6,
        "expected [0, 1], got [{lo}, {hi}]"
    );
}

#[test]
fn readback_snapshot_reuses_sync_staging_and_matches_batched_with_stats() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.1
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.8 }
    A-B: { sigma: 2.0, epsilon: 0.8 }
    B-B: { sigma: 2.0, epsilon: 0.8 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 321).unwrap();
    assert_eq!(gpu.sync_readback_staging_metrics(), (0, 0));

    gpu.step(10);
    let snap0 = gpu.readback_snapshot().expect("initial readback_snapshot");
    let (cap_initial, allocs_initial) = gpu.sync_readback_staging_metrics();
    assert!(cap_initial >= 64);
    assert_eq!(allocs_initial, 1);

    for _ in 0..5 {
        let snap = gpu.readback_snapshot().expect("repeated readback_snapshot");
        assert_eq!(snap.positions, snap0.positions);
        assert_eq!(snap.velocities, snap0.velocities);
        assert_eq!(snap.forces, snap0.forces);
        assert_eq!(snap.orig_ids, snap0.orig_ids);
        assert_eq!(gpu.sync_readback_staging_metrics(), (cap_initial, 1));
    }

    let (batched_snap, _) = gpu
        .readback_snapshot_with_stats()
        .expect("batched snapshot+stats");
    assert_eq!(gpu.sync_readback_staging_metrics(), (cap_initial, 1));
    assert_eq!(snap0.step, batched_snap.step);
    assert_eq!(snap0.sim_time, batched_snap.sim_time);
    assert_eq!(snap0.orig_ids, batched_snap.orig_ids);
    assert_eq!(snap0.types, batched_snap.types);
    assert_eq!(snap0.positions, batched_snap.positions);
    assert_eq!(snap0.velocities, batched_snap.velocities);
    assert_eq!(snap0.forces, batched_snap.forces);
    assert_eq!(snap0.potential_energies, batched_snap.potential_energies);
    assert_eq!(snap0.unwrapped_positions, batched_snap.unwrapped_positions);
    assert_eq!(snap0.local_counts, batched_snap.local_counts);

    // Empty simulation performs 0 staging allocations on readback_snapshot.
    let empty_yaml = r#"
simulation:
  count: 0
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let empty_cfg = parse_yaml_config(empty_yaml).unwrap();
    let empty_gpu = GpuSimulation::new_headless(&empty_cfg, 1).unwrap();
    let empty_snap = empty_gpu
        .readback_snapshot()
        .expect("empty readback_snapshot");
    assert!(empty_snap.is_empty());
    assert_eq!(empty_gpu.sync_readback_staging_metrics(), (0, 0));
}

#[test]
fn spawn_particle_gpu_copy_growth_preserves_existing_particles_and_metadata() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.2, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.8 }
    A-B: { sigma: 2.0, epsilon: 0.8 }
    B-B: { sigma: 2.0, epsilon: 0.8 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 777).unwrap();
    assert_eq!(gpu.particle_count(), 64);
    assert_eq!(gpu.particle_cap(), 64);

    gpu.step(15);
    gpu.ensure_local_count();
    let before = gpu.readback_snapshot().expect("pre-grow snapshot");
    let gen_before = gpu.buffer_generation();
    let epoch_before = gpu.sim_epoch();

    let spawn_pos = [7.5, 8.5, 9.5];
    let spawn_vel = [0.25, -0.5, 0.75];
    let spawned_oid = gpu.spawn_particle(1, spawn_pos, spawn_vel);
    assert_eq!(spawned_oid, 64);
    assert_eq!(gpu.particle_count(), 65);
    assert!(gpu.particle_cap() >= 128);
    assert_ne!(gpu.buffer_generation(), gen_before);
    assert_eq!(gpu.sim_epoch(), epoch_before);

    let after = gpu.readback_snapshot().expect("post-grow snapshot");
    assert_eq!(after.len(), 65);
    assert_eq!(&after.orig_ids[..64], &before.orig_ids[..]);
    assert_eq!(&after.types[..64], &before.types[..]);
    assert_eq!(&after.positions[..64], &before.positions[..]);
    assert_eq!(&after.velocities[..64], &before.velocities[..]);
    assert_eq!(&after.forces[..64], &before.forces[..]);
    assert_eq!(
        &after.potential_energies[..64],
        &before.potential_energies[..]
    );
    assert_eq!(
        &after.unwrapped_positions[..64],
        &before.unwrapped_positions[..]
    );
    assert_eq!(&after.local_counts[..64], &before.local_counts[..]);

    assert_eq!(after.orig_ids[64], 64);
    assert_eq!(after.types[64], 1);
    assert_eq!(after.positions[64], spawn_pos);
    assert_eq!(after.velocities[64], spawn_vel);
    assert_eq!(after.unwrapped_positions[64], spawn_pos);
    assert_eq!(after.forces[64], [0.0, 0.0, 0.0]);
}

#[test]
fn ensure_local_count_before_batched_readback_preserves_stats_and_refreshes_neighbors() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.0
  size: { width: 14, height: 14, depth: 14 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.8 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 99).unwrap();
    gpu.step(1);
    let stats_before = gpu.readback_stats().expect("stats before local count");
    gpu.ensure_local_count();
    let (snap, stats_after) = gpu
        .readback_snapshot_with_stats()
        .expect("batched readback after ensure_local_count");

    assert_eq!(stats_after.sum_v2, stats_before.sum_v2);
    assert_eq!(stats_after.sum_ke, stats_before.sum_ke);
    assert_eq!(stats_after.sum_pe, stats_before.sum_pe);
    assert_eq!(stats_after.sum_virial, stats_before.sum_virial);
    assert!(
        snap.local_counts.iter().any(|&c| c > 0.0),
        "expected non-zero smooth neighbor counts after ensure_local_count"
    );
}
