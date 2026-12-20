use hive_core::{
    parse_yaml_config, CpuSimulation, ParticleSnapshot, RuntimeOverrides, ValidatedConfig,
};
use hive_gpu::{ColorMode, GpuSimulation, VisualOptions};

use crate::common::{assert_snapshots_match, assert_stats_match};

fn morse_yaml(integrator: &str) -> String {
    format!(
        r#"
simulation:
  count: 24
  minGridSize: 6.0
  dT: 0.004
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 1.5
  targetVelocityStrength: 2.0
  threeDimensions: true
  boundary: periodic
  integrator: {integrator}
  thermostat: none
  initTemperature: 0.4
  size: {{ width: 16, height: 16, depth: 16 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, mass: 1.5, distribution: 1 }}
interactions:
  morse:
    A-A: {{ De: 5.0, a: 1.4, re: 2.4 }}
"#
    )
}

fn zero_forces_and_pe(mut snap: ParticleSnapshot, sentinel_pe: f32) -> ParticleSnapshot {
    snap.forces.fill([0.0; 3]);
    snap.potential_energies.fill(sentinel_pe);
    snap
}

fn vec3_norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn assert_gpu_matches_cpu(gpu_snap: &ParticleSnapshot, cpu_snap: &ParticleSnapshot, label: &str) {
    assert_eq!(gpu_snap.len(), cpu_snap.len(), "{label}: count mismatch");
    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }
    for (g_idx, &oid) in gpu_snap.orig_ids.iter().enumerate() {
        let c_idx = cpu_by_orig[oid as usize];
        let dp = cpu_snap.min_image_delta(cpu_snap.positions[c_idx], gpu_snap.positions[g_idx]);
        assert!(
            vec3_norm(dp) < 1e-3,
            "{label}: pos mismatch for orig_id {oid}: cpu={:?} gpu={:?}",
            cpu_snap.positions[c_idx],
            gpu_snap.positions[g_idx]
        );
        for d in 0..3 {
            let dv = (cpu_snap.velocities[c_idx][d] - gpu_snap.velocities[g_idx][d]).abs();
            let vtol = 1e-3 + 1e-3 * cpu_snap.velocities[c_idx][d].abs();
            assert!(
                dv <= vtol,
                "{label}: vel[{d}] mismatch for orig_id {oid}: cpu={} gpu={}",
                cpu_snap.velocities[c_idx][d],
                gpu_snap.velocities[g_idx][d]
            );
            let df = (cpu_snap.forces[c_idx][d] - gpu_snap.forces[g_idx][d]).abs();
            let ftol = 1e-2 + 1e-3 * cpu_snap.forces[c_idx][d].abs();
            assert!(
                df <= ftol,
                "{label}: force[{d}] mismatch for orig_id {oid}: cpu={} gpu={}",
                cpu_snap.forces[c_idx][d],
                gpu_snap.forces[g_idx][d]
            );
        }
    }
}

#[test]
fn snapshot_upload_and_reload_first_step_match_fresh_across_integrators() {
    let seed = 42u64;
    for integrator in ["velocityVerlet", "langevin", "minimize"] {
        let cfg = ValidatedConfig::try_from(
            parse_yaml_config(&morse_yaml(integrator)).expect("valid yaml"),
        )
        .expect("validated");

        let mut cpu_ref = CpuSimulation::new(&cfg, seed);
        let mut gpu_ref = GpuSimulation::new_headless(&cfg, seed).expect("fresh gpu");
        let t0_true = gpu_ref.readback_snapshot().expect("t0 snapshot");
        let t0_zero = zero_forces_and_pe(t0_true.clone(), -0.5);

        cpu_ref.step(1);
        gpu_ref.step(1);
        let expected_gpu = gpu_ref.readback_snapshot().expect("ref step 1");
        let expected_stats = gpu_ref.readback_stats().expect("ref stats");
        let expected_cpu = cpu_ref.snapshot();

        // 1. upload_snapshot preserves uploaded PE before step and matches fresh after step(1).
        let mut sim_upload = GpuSimulation::new_headless(&cfg, seed).expect("upload gpu");
        sim_upload
            .upload_snapshot(&t0_zero)
            .expect("upload_snapshot");
        let pre_stats = sim_upload.readback_stats().expect("pre-step stats");
        let expected_sentinel_pe = -0.5 * (t0_zero.len() as f32);
        assert!(
            (pre_stats.sum_pe - expected_sentinel_pe).abs() < 1e-3,
            "{integrator}: upload_snapshot must preserve uploaded PE before step"
        );
        sim_upload.step(1);
        let actual_upload = sim_upload.readback_snapshot().expect("upload step 1");
        assert_snapshots_match(
            &actual_upload,
            &expected_gpu,
            &format!("{integrator}/upload_snapshot"),
        );
        assert_stats_match(
            sim_upload.readback_stats().expect("upload stats"),
            expected_stats,
            &format!("{integrator}/upload_snapshot stats"),
        );
        assert_gpu_matches_cpu(
            &actual_upload,
            &expected_cpu,
            &format!("{integrator}/upload_snapshot vs cpu"),
        );

        // 2. reload_config_with_snapshot & from_snapshot_with_device:
        // Compare against a snapshot-loaded baseline that already had true t=0 forces
        // (so Langevin uses the exact same snapshot-derived rng_seed).
        let mut snap_ref =
            GpuSimulation::new_headless_from_snapshot(&cfg, &t0_true).expect("snap_ref");
        snap_ref.step(1);
        let expected_snap_step1 = snap_ref.readback_snapshot().expect("snap_ref step 1");
        let expected_snap_stats = snap_ref.readback_stats().expect("snap_ref stats");

        let mut sim_reload = GpuSimulation::new_headless(&cfg, seed + 1).expect("reload gpu");
        sim_reload
            .reload_config_with_snapshot(&cfg, &RuntimeOverrides::default(), &t0_zero)
            .expect("reload_config_with_snapshot");
        let pre_reload_stats = sim_reload.readback_stats().expect("pre-reload stats");
        assert!(
            (pre_reload_stats.sum_pe - expected_sentinel_pe).abs() < 1e-3,
            "{integrator}: reload_config_with_snapshot must preserve uploaded PE before step"
        );
        sim_reload.step(1);
        let actual_reload = sim_reload.readback_snapshot().expect("reload step 1");
        assert_snapshots_match(
            &actual_reload,
            &expected_snap_step1,
            &format!("{integrator}/reload_config_with_snapshot"),
        );
        assert_stats_match(
            sim_reload.readback_stats().expect("reload stats"),
            expected_snap_stats,
            &format!("{integrator}/reload_config_with_snapshot stats"),
        );

        let mut sim_from_snap =
            GpuSimulation::new_headless_from_snapshot(&cfg, &t0_zero).expect("from_snapshot");
        let pre_from_stats = sim_from_snap.readback_stats().expect("pre-from stats");
        assert!(
            (pre_from_stats.sum_pe - expected_sentinel_pe).abs() < 1e-3,
            "{integrator}: from_snapshot_with_device must preserve uploaded PE before step"
        );
        sim_from_snap.step(1);
        let actual_from = sim_from_snap.readback_snapshot().expect("from step 1");
        assert_snapshots_match(
            &actual_from,
            &expected_snap_step1,
            &format!("{integrator}/from_snapshot_with_device"),
        );

        if integrator != "langevin" {
            assert_snapshots_match(
                &actual_reload,
                &expected_gpu,
                &format!("{integrator}/reload vs fresh"),
            );
            assert_snapshots_match(
                &actual_from,
                &expected_gpu,
                &format!("{integrator}/from_snapshot vs fresh"),
            );
            assert_gpu_matches_cpu(
                &actual_from,
                &expected_cpu,
                &format!("{integrator}/from_snapshot vs cpu"),
            );
        }
    }
}

#[test]
fn spawn_particle_refreshes_forces_for_pairwise_tersoff_and_stillinger_weber() {
    let cases = [
        (
            "morse",
            r#"
simulation:
  count: 0
  minGridSize: 5.0
  dT: 0.005
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 16, depth: 16 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 6.0, a: 1.5, re: 2.5 }
"#,
            vec![[8.0, 8.0, 8.0], [9.6, 8.0, 8.0], [8.8, 9.4, 8.0]],
        ),
        (
            "tersoff",
            r#"
simulation:
  count: 0
  minGridSize: 5.0
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 20000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  cutoffR: 3.0
  cutoffD: 0.2
  size: { width: 16, height: 16, depth: 1 }
particles:
  Si: { color: "38bdf8", radius: 1.1, mass: 1.0, distribution: 1 }
interactions:
  tersoff_simple:
    Si-Si: { beta: 0.33675, n: 22.956, A: 3264.7, B: 95.373, lambda1: 3.2394, lambda2: 1.3258 }
"#,
            vec![[8.0, 8.0, 0.0], [9.8, 8.0, 0.0], [8.9, 9.5, 0.0]],
        ),
        (
            "stillinger_weber",
            r#"
simulation:
  count: 0
  minGridSize: 4.5
  dT: 0.002
  maxVelocity: 10.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 16, depth: 16 }
particles:
  Si: { color: "f59e0b", radius: 0.95, mass: 1.0, distribution: 1 }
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
      cos_theta0: -0.3333333
"#,
            vec![[8.0, 8.0, 8.0], [10.1, 8.0, 8.0], [9.0, 9.7, 8.0]],
        ),
    ];

    for (name, yaml, coords) in cases {
        let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
            .expect("validated");

        // Start with the first two particles, step once so forces are established, then spawn #3 nearby.
        let mut sim = GpuSimulation::new_headless(&cfg, 1).expect("gpu init");
        sim.spawn_particle(0, coords[0], [0.0; 3]);
        sim.spawn_particle(0, coords[1], [0.0; 3]);
        sim.step(1);

        let before_spawn = sim.readback_snapshot().expect("before spawn");
        let spawned_id = sim.spawn_particle(0, coords[2], [0.0; 3]);
        assert_eq!(spawned_id, 2);

        // Build a matching snapshot with the 3 particles at their exact pre-step positions/velocities
        // and verify that stepping `sim` once matches a reference that refreshed forces first.
        let mut ref_snap = before_spawn.clone();
        ref_snap.positions.push(coords[2]);
        ref_snap.unwrapped_positions.push(coords[2]);
        ref_snap.velocities.push([0.0; 3]);
        ref_snap.forces.push([0.0; 3]);
        ref_snap.potential_energies.push(0.0);
        ref_snap.types.push(0);
        ref_snap.orig_ids.push(spawned_id);
        ref_snap.local_counts.push(0.0);

        sim.step(1);
        let after_step = sim.readback_snapshot().expect("after spawn step");

        // Both the newly spawned particle and its neighbors must have non-zero displacement & force
        // on the very first step (verlet_half must have seen non-zero initial force for spawned_id).
        let spawned_disp = after_step.min_image_delta(coords[2], after_step.positions[2]);
        assert!(
            vec3_norm(spawned_disp) > 1e-6,
            "{name}: spawned particle did not move on first step (initial force was zero!)"
        );
        for (i, &force) in after_step.forces.iter().enumerate().take(3) {
            assert!(
                vec3_norm(force) > 1e-3,
                "{name}: particle {i} has near-zero force after spawn+step: {:?}",
                force
            );
        }

        // Cross-check against a fresh snapshot-loaded GPU simulation (which also refreshes forces).
        let mut ref_gpu =
            GpuSimulation::new_headless_from_snapshot(&cfg, &ref_snap).expect("ref gpu");
        ref_gpu.step(1);
        let ref_after = ref_gpu.readback_snapshot().expect("ref after");
        assert_snapshots_match(&after_step, &ref_after, &format!("{name}/spawn vs ref"));
    }
}

#[test]
fn grid_refresh_from_local_count_or_visual_pass_does_not_skip_force_refresh() {
    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(&morse_yaml("velocityVerlet")).expect("valid yaml"),
    )
    .expect("validated");
    let seed = 99u64;

    let mut gpu_ref = GpuSimulation::new_headless(&cfg, seed).expect("ref gpu");
    let t0_zero = zero_forces_and_pe(gpu_ref.readback_snapshot().expect("t0"), 0.0);
    gpu_ref.step(1);
    let expected = gpu_ref.readback_snapshot().expect("expected step 1");

    // Case 1: upload_snapshot -> ensure_local_count (clears grid_dirty) -> step(1)
    let mut sim_local = GpuSimulation::new_headless(&cfg, seed).expect("sim_local");
    sim_local.upload_snapshot(&t0_zero).expect("upload");
    sim_local.ensure_local_count();
    sim_local.step(1);
    assert_snapshots_match(
        &sim_local.readback_snapshot().expect("sim_local step 1"),
        &expected,
        "upload + ensure_local_count + step",
    );

    // Case 2: upload_snapshot -> evaluate_visual_readback (clears grid_dirty) -> step(1)
    let mut sim_vis = GpuSimulation::new_headless(&cfg, seed).expect("sim_vis");
    sim_vis.upload_snapshot(&t0_zero).expect("upload");
    let vis_opts = VisualOptions {
        color_mode: ColorMode::Neighbors,
        ..VisualOptions::default()
    };
    let _ = sim_vis
        .evaluate_visual_readback(&vis_opts)
        .expect("visual readback");
    sim_vis.step(1);
    assert_snapshots_match(
        &sim_vis.readback_snapshot().expect("sim_vis step 1"),
        &expected,
        "upload + evaluate_visual_readback + step",
    );
}

#[test]
fn pre_step_force_refresh_preserves_uploaded_custom_mass() {
    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(&morse_yaml("velocityVerlet")).expect("valid yaml"),
    )
    .expect("validated");

    // Upload a 2-particle snapshot whose species mass (4.0) differs from config mass (1.5).
    // With zero initial velocity, dv after 1 step is proportional to 1/mass, so preserving
    // uploaded inv_mass = 1/4.0 produces a different velocity than config inv_mass = 1/1.5.
    let make_snap = |mass: f32| ParticleSnapshot {
        positions: vec![[8.0, 8.0, 8.0], [9.8, 8.0, 8.0]],
        velocities: vec![[0.0; 3]; 2],
        forces: vec![[0.0; 3]; 2],
        potential_energies: vec![0.0; 2],
        unwrapped_positions: vec![[8.0, 8.0, 8.0], [9.8, 8.0, 8.0]],
        types: vec![0, 0],
        orig_ids: vec![0, 1],
        local_counts: vec![0.0; 2],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [16.0, 16.0, 16.0],
        is_3d: true,
        boundary: hive_core::BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![mass].into(),
        species_radii: vec![1.75].into(),
    };

    let mut heavy = GpuSimulation::new_headless_from_snapshot(&cfg, &make_snap(4.0)).unwrap();
    let mut light = GpuSimulation::new_headless_from_snapshot(&cfg, &make_snap(1.5)).unwrap();
    heavy.step(1);
    light.step(1);

    let heavy_snap = heavy.readback_snapshot().unwrap();
    let light_snap = light.readback_snapshot().unwrap();
    let heavy_speed = vec3_norm(heavy_snap.velocities[0]);
    let light_speed = vec3_norm(light_snap.velocities[0]);
    assert!(heavy_speed > 1e-4 && light_speed > 1e-4);
    let ratio = light_speed / heavy_speed;
    let expected_ratio = 4.0 / 1.5;
    assert!(
        (ratio - expected_ratio).abs() < 0.05,
        "uploaded mass must be preserved through compute_forces_only: got speed ratio {ratio:.4}, expected ~{expected_ratio:.4}"
    );
}
