#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

#[test]
fn live_force_override_refreshes_the_first_half_kick_on_both_backends() {
    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(
            r#"
simulation:
  count: 1
  dT: 0.125
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40 }
particles:
  A: { color: "ffffff", radius: 1, mass: 1, distribution: 1 }
interactions:
  gravity:
    A: { fx: 0, fy: 0, fz: 0 }
"#,
        )
        .unwrap(),
    )
    .unwrap();

    let mut cpu = CpuSimulation::new(&cfg, 123);
    let mut gpu = GpuSimulation::new_headless(&cfg, 123).unwrap();
    let x0 = cpu.snapshot().positions[0][0];
    let mut overrides = RuntimeOverrides::default();
    overrides
        .params
        .insert("interactions.gravity.A.fx".into(), 4.0);
    cpu.update_overrides(&overrides).unwrap();
    gpu.update_overrides(&overrides).unwrap();

    assert_eq!(cpu.snapshot().forces[0][0], 4.0);
    assert_eq!(gpu.readback_snapshot().unwrap().forces[0][0], 4.0);
    cpu.step(1);
    gpu.step(1);

    // Starting at rest under acceleration 4, x - x0 = 1/2 * 4 * dt^2.
    for snap in [cpu.snapshot(), gpu.readback_snapshot().unwrap()] {
        assert!((snap.positions[0][0] - x0 - 0.03125).abs() < 1e-5);
        assert!((snap.velocities[0][0] - 0.5).abs() < 1e-6);
    }
}

#[test]
fn live_mass_override_gravity_and_thermo_parity() {
    let yaml = r#"
simulation:
  count: 1
  minGridSize: 10.0
  dT: 0.01
  maxVelocity: 100.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 50, height: 50, depth: 50 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  gravity:
    global: { gy: -9.8 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");
    let mut cpu = CpuSimulation::new(&cfg, 17);
    let mut gpu = GpuSimulation::new_headless(&cfg, 17).expect("GPU headless init");

    // Step first so the particle acquires non-zero velocity before the override.
    cpu.step(5);
    gpu.step(5);

    let mut overrides = RuntimeOverrides::default();
    overrides.params.insert("particles.A.mass".into(), 5.0);
    cpu.update_overrides(&overrides).unwrap();
    gpu.update_overrides(&overrides).unwrap();

    // Immediately after the override (before any step), GPU reduce_stats KE must match
    // CPU stats KE and snapshot compute_thermo KE (0.5 * m_new * v^2).
    let cpu_stats0 = cpu.stats();
    let gpu_stats0 = gpu.readback_stats().expect("GPU stats after override");
    let gpu_snap0 = gpu.readback_snapshot().expect("GPU snap after override");
    let vy_before = gpu_snap0.velocities[0][1];
    let expected_ke = 0.5
        * (gpu_snap0.species_masses[0] as f64)
        * ((gpu_snap0.velocities[0][0] as f64).powi(2)
            + (gpu_snap0.velocities[0][1] as f64).powi(2));
    assert!(
        (gpu_stats0.sum_ke as f64 - expected_ke).abs() <= 1e-4 * expected_ke.max(1.0),
        "GPU KE {} != thermo KE {}",
        gpu_stats0.sum_ke,
        expected_ke
    );
    assert!(
        (cpu_stats0.sum_ke - gpu_stats0.sum_ke).abs() <= 1e-4 * cpu_stats0.sum_ke.abs().max(1.0),
        "CPU KE {} != GPU KE {}",
        cpu_stats0.sum_ke,
        gpu_stats0.sum_ke
    );

    // Under gravity with a live mass override, vertical acceleration must equal g (-9.8),
    // not g * (m_new / m_old) (-49.0), on both CPU and GPU.
    let steps = 10u32;
    cpu.step(steps);
    gpu.step(steps);

    let cpu_snap1 = cpu.snapshot();
    let gpu_snap1 = gpu.readback_snapshot().expect("GPU snap after steps");
    let dt_total = steps as f32 * cfg.simulation.dt;
    let cpu_accel_y = (cpu_snap1.velocities[0][1] - vy_before) / dt_total;
    let gpu_accel_y = (gpu_snap1.velocities[0][1] - vy_before) / dt_total;
    assert!(
        (cpu_accel_y - (-9.8)).abs() < 1e-3,
        "CPU gravity accel {cpu_accel_y} != -9.8"
    );
    assert!(
        (gpu_accel_y - (-9.8)).abs() < 1e-3,
        "GPU gravity accel {gpu_accel_y} != -9.8"
    );
}

#[test]
fn live_mass_and_radius_override_parity_across_integrators() {
    let modes = [
        ("velocityVerlet", "none"),
        ("langevin", "none"),
        ("velocityVerlet", "langevin"),
        ("velocityVerlet", "noseHoover"),
    ];
    for (integrator, thermostat) in modes {
        let yaml = format!(
            r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: {integrator}
  thermostat: {thermostat}
  targetVelocity: 2.0
  targetVelocityStrength: 4.0
  langevinGamma: 1.5
  initTemperature: 1.0
  size: {{ width: 28, height: 28, depth: 28 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }}
  B: {{ color: "f97316", radius: 1.2, mass: 2.0, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 0.5 }}
    A-B: {{ sigma: 2.0, epsilon: 0.5 }}
    B-B: {{ sigma: 2.0, epsilon: 0.5 }}
  gravity:
    global: {{ gy: -1.5 }}
"#
        );
        let cfg = ValidatedConfig::try_from(parse_yaml_config(&yaml).expect("valid yaml"))
            .expect("validated yaml");
        let mut cpu = CpuSimulation::new(&cfg, 314);
        let mut gpu = GpuSimulation::new_headless(&cfg, 314).expect("GPU headless init");

        cpu.step(5);
        gpu.step(5);

        let mut overrides = RuntimeOverrides::default();
        overrides.params.insert("particles.A.mass".into(), 4.5);
        overrides.params.insert("particles.B.radius".into(), 2.2);
        cpu.update_overrides(&overrides).unwrap();
        gpu.update_overrides(&overrides).unwrap();

        // Immediate post-override stats parity before stepping.
        let cpu_stats0 = cpu.stats();
        let gpu_stats0 = gpu.readback_stats().expect("GPU stats post-override");
        assert!(
            (cpu_stats0.sum_ke - gpu_stats0.sum_ke).abs()
                <= 2e-3 * cpu_stats0.sum_ke.abs().max(1.0),
            "{integrator}/{thermostat} post-override KE mismatch: cpu={} gpu={}",
            cpu_stats0.sum_ke,
            gpu_stats0.sum_ke
        );

        // Step further and verify CPU/GPU parity.
        cpu.step(10);
        gpu.step(10);

        let cpu_snap = cpu.snapshot();
        let gpu_snap = gpu.readback_snapshot().expect("GPU snap post-steps");
        let cpu_stats = cpu.stats();
        let gpu_stats = gpu.readback_stats().expect("GPU stats post-steps");

        let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
        for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
            cpu_by_orig[oid as usize] = idx;
        }
        let mut max_pos_err = 0.0f32;
        for g_idx in 0..gpu_snap.len() {
            let oid = gpu_snap.orig_ids[g_idx] as usize;
            let c_idx = cpu_by_orig[oid];
            let delta =
                cpu_snap.min_image_delta(cpu_snap.positions[c_idx], gpu_snap.positions[g_idx]);
            let err = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            max_pos_err = max_pos_err.max(err);
        }
        assert!(
            max_pos_err < 2e-2,
            "{integrator}/{thermostat}: max position error {max_pos_err} exceeded tolerance"
        );
        assert!(
            (cpu_stats.sum_ke - gpu_stats.sum_ke).abs() <= 2e-2 * cpu_stats.sum_ke.abs().max(1.0),
            "{integrator}/{thermostat}: KE mismatch cpu={} gpu={}",
            cpu_stats.sum_ke,
            gpu_stats.sum_ke
        );
        assert!(
            (cpu_stats.sum_pe - gpu_stats.sum_pe).abs() <= 2e-2 * cpu_stats.sum_pe.abs().max(1.0),
            "{integrator}/{thermostat}: PE mismatch cpu={} gpu={}",
            cpu_stats.sum_pe,
            gpu_stats.sum_pe
        );
    }
}

#[test]
fn gpu_update_overrides_syncs_cached_mass_and_radius_without_reset() {
    let yaml = r#"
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
  initTemperature: 1.5
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.5, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
    let cfg = hive_core::ValidatedConfig::try_from(
        hive_core::parse_yaml_config(yaml).expect("valid yaml"),
    )
    .expect("validated yaml");
    let mut sim = GpuSimulation::new_headless(&cfg, 42).expect("GPU headless init");
    let raw_particles = |sim: &mut GpuSimulation| {
        assert!(sim.request_snapshot_readback());
        sim.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll GPU");
        sim.poll_snapshot_readback()
            .expect("mapped particle buffers")
            .particles
    };

    sim.step(3);
    let before_step = sim.step_count();
    let before_time = sim.sim_time();
    let before_raw = raw_particles(&mut sim);
    let mut before_by_orig = vec![([0.0f32; 3], [0.0f32; 3]); before_raw.len()];
    for p in &before_raw {
        let oid = p.meta[1] as usize;
        before_by_orig[oid] = (
            [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
            [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
        );
    }

    let mut overrides = hive_core::RuntimeOverrides::default();
    overrides.params.insert("particles.A.mass".into(), 4.0);
    overrides.params.insert("particles.B.radius".into(), 2.75);
    sim.update_overrides(&overrides).unwrap();

    assert_eq!(sim.step_count(), before_step);
    assert_eq!(sim.sim_time(), before_time);

    let after_raw = raw_particles(&mut sim);
    assert_eq!(after_raw.len(), before_raw.len());
    for p in &after_raw {
        let oid = p.meta[1] as usize;
        let (prev_pos, prev_vel) = before_by_orig[oid];
        assert_eq!(
            [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
            prev_pos
        );
        assert_eq!(
            [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
            prev_vel
        );
        match p.meta[0] {
            0 => {
                assert!((p.pos_radius[3] - 1.0).abs() < 1e-6);
                assert!((p.vel_inv_mass[3] - 0.25).abs() < 1e-6);
            }
            1 => {
                assert!((p.pos_radius[3] - 2.75).abs() < 1e-6);
                assert!((p.vel_inv_mass[3] - 0.5).abs() < 1e-6);
            }
            other => panic!("unexpected species id {other}"),
        }
    }

    // Verify mass floor clamping at 1e-4 -> inv_mass = 1e4.
    overrides.params.insert("particles.A.mass".into(), 0.0);
    sim.update_overrides(&overrides).unwrap();
    let clamped_raw = raw_particles(&mut sim);
    for p in &clamped_raw {
        if p.meta[0] == 0 {
            assert!(p.vel_inv_mass[3].is_finite());
            assert!((p.vel_inv_mass[3] - 1e4).abs() < 1e-1);
        }
    }
    // Imported values survive unrelated force refreshes. Changing one field
    // must also preserve the other field and the untouched species.
    sim.update_overrides(&hive_core::RuntimeOverrides::default())
        .unwrap();
    let mut imported = sim.readback_snapshot().unwrap();
    imported.species_masses = vec![8.0, 10.0].into();
    imported.species_radii = vec![1.75, 2.25].into();
    sim.upload_snapshot(&imported).unwrap();
    let mut edit = hive_core::RuntimeOverrides::default();
    edit.params.insert("simulation.maxForce".into(), 4200.0);
    sim.update_overrides(&edit).unwrap();
    let check = |sim: &mut GpuSimulation, masses: [f32; 2], radii: [f32; 2]| {
        let particles = raw_particles(sim);
        let mut expected_ke = 0.0;
        for p in &particles {
            let species = p.meta[0] as usize;
            assert_eq!(p.pos_radius[3], radii[species]);
            assert_eq!(p.vel_inv_mass[3], 1.0 / masses[species]);
            let v2: f32 = p.vel_inv_mass[..3].iter().map(|v| v * v).sum();
            expected_ke += 0.5 * masses[species] * v2;
        }
        let stats = sim.readback_stats().unwrap();
        assert!((stats.sum_ke - expected_ke).abs() <= 1e-5 * expected_ke.max(1.0));
    };
    check(&mut sim, [8.0, 10.0], [1.75, 2.25]);
    edit.params.insert("particles.A.mass".into(), 2_000_000.0);
    sim.update_overrides(&edit).unwrap();
    check(&mut sim, [2_000_000.0, 10.0], [1.75, 2.25]);
    edit.params.insert("particles.B.radius".into(), 3.0);
    sim.update_overrides(&edit).unwrap();
    check(&mut sim, [2_000_000.0, 10.0], [1.75, 3.0]);
    sim.update_overrides(&hive_core::RuntimeOverrides::default())
        .unwrap();
    check(&mut sim, [1.0, 10.0], [1.75, 1.5]);
}

#[test]
fn one_based_orig_ids_beyond_64_receive_exact_clusters_and_order_colors() {
    let yaml = r#"
simulation:
  count: 10
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff5533", radius: 0.5, mass: 1.0, distribution: 1 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");

    // N = 80 (> 64) particles with 1-based orig_ids 1..=80 plus one particle beyond MAX_DENSE_ORIG_ID_LEN.
    let n = 80usize;
    let out_of_cap_oid = 1_048_576u32 + 5;
    let mut positions = Vec::with_capacity(n + 1);
    let mut orig_ids = Vec::with_capacity(n + 1);
    for i in 0..n {
        let x = 2.0 + (i % 10) as f32 * 3.5;
        let y = 2.0 + (i / 10) as f32 * 3.5;
        positions.push([x, y, 0.0]);
        orig_ids.push((i + 1) as u32);
    }
    positions.push([38.0, 38.0, 0.0]);
    orig_ids.push(out_of_cap_oid);

    let total = positions.len();
    let snap = hive_core::ParticleSnapshot {
        positions: positions.clone(),
        velocities: vec![[0.0; 3]; total],
        forces: vec![[0.0; 3]; total],
        potential_energies: vec![0.0; total],
        unwrapped_positions: positions,
        types: vec![0; total],
        orig_ids,
        local_counts: vec![0.0; total],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [40.0, 40.0, 40.0],
        is_3d: false,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    };

    let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &snap)
        .expect("headless GPU init with 1-based orig_ids");

    let mut clusters = vec![-1i32; n + 1];
    let mut orders = vec![0.0f32; n + 1];
    for oid in 1..=n {
        clusters[oid] = (oid % 7) as i32;
        orders[oid] = if oid == n { 1.0 } else { 0.5 };
    }
    gpu.upload_clusters(&clusters);
    gpu.upload_order_params(&orders);

    let visual = VisualOptions {
        color_mode: ColorMode::OrderParam,
        colormap: Colormap::Viridis,
        color_range_min: Some(0.0),
        color_range_max: Some(1.0),
        show_bonds: false,
        ..Default::default()
    };
    let (colors, _) = gpu
        .evaluate_visual_readback(&visual)
        .expect("order color readback");
    // Readback after evaluate_visual_readback has the same particle order as particles_a
    // because orig_ids are not 0..total.
    let read_snap = gpu.readback_snapshot().expect("snapshot readback");
    let cids = read_snap
        .cluster_ids
        .as_ref()
        .expect("cluster_ids populated");
    assert_eq!(colors.len(), read_snap.len());

    let mut color_at_last = None;
    let mut color_at_mid = None;
    let mut color_at_oob = None;
    for (idx, &oid) in read_snap.orig_ids.iter().enumerate() {
        if oid == out_of_cap_oid {
            assert_eq!(cids[idx], u32::MAX, "out-of-cap orig_id must be unassigned");
            color_at_oob = Some(colors[idx]);
        } else {
            assert!((1..=n as u32).contains(&oid), "unexpected orig_id {oid}");
            assert_eq!(
                cids[idx],
                oid % 7,
                "cluster mismatch for 1-based orig_id={oid}"
            );
            if oid == n as u32 {
                color_at_last = Some(colors[idx]);
            } else if oid == 1 {
                color_at_mid = Some(colors[idx]);
            }
        }
    }

    let c_last = color_at_last.expect("orig_id == N present");
    let c_mid = color_at_mid.expect("orig_id == 1 present");
    let c_oob = color_at_oob.expect("out-of-cap orig_id present");

    let color_dist = |a: [f32; 4], b: [f32; 4]| -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    assert!(
        color_dist(c_last, c_mid) > 0.2,
        "orig_id == N (order=1.0) should differ from order=0.5 (last={c_last:?}, mid={c_mid:?})"
    );
    assert!(
        color_dist(c_mid, c_oob) > 0.2,
        "order=0.5 should differ from out-of-cap fallback order=0.0 (mid={c_mid:?}, oob={c_oob:?})"
    );
    assert!(
        color_dist(c_last, c_oob) > 0.5,
        "orig_id == N (order=1.0) should differ strongly from fallback order=0.0 (last={c_last:?}, oob={c_oob:?})"
    );
}

#[test]
fn shorter_overlay_upload_and_snapshot_upload_clear_stale_tails() {
    let yaml = r#"
simulation:
  count: 10
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff5533", radius: 0.5, mass: 1.0, distribution: 1 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");

    let n = 80usize;
    let mut positions = Vec::with_capacity(n);
    let mut orig_ids = Vec::with_capacity(n);
    for i in 0..n {
        positions.push([
            2.0 + (i % 10) as f32 * 3.5,
            2.0 + (i / 10) as f32 * 3.5,
            0.0,
        ]);
        orig_ids.push((i + 1) as u32);
    }
    let snap = hive_core::ParticleSnapshot {
        positions: positions.clone(),
        velocities: vec![[0.0; 3]; n],
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        unwrapped_positions: positions,
        types: vec![0; n],
        orig_ids,
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [40.0, 40.0, 40.0],
        is_3d: false,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    };

    let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &snap)
        .expect("headless GPU init for stale-tail test");
    let visual = VisualOptions {
        color_mode: ColorMode::OrderParam,
        colormap: Colormap::Viridis,
        color_range_min: Some(0.0),
        color_range_max: Some(1.0),
        show_bonds: false,
        ..Default::default()
    };

    // Baseline zero-order color (before any upload).
    let (baseline_colors, _) = gpu
        .evaluate_visual_readback(&visual)
        .expect("baseline color readback");
    let zero_color = baseline_colors[0];

    // Upload a long slice covering all orig_ids 1..=80.
    let long_clusters = vec![5i32; n + 1];
    let long_orders = vec![1.0f32; n + 1];
    gpu.upload_clusters(&long_clusters);
    gpu.upload_order_params(&long_orders);

    let (long_colors, _) = gpu
        .evaluate_visual_readback(&visual)
        .expect("long order color readback");
    let one_color = long_colors[0];
    let color_dist = |a: [f32; 4], b: [f32; 4]| -> f32 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };
    assert!(
        color_dist(zero_color, one_color) > 0.5,
        "Expected order=1.0 color to differ from order=0.0"
    );

    // Now upload a shorter slice (length 20): orig_ids >= 20 must NOT retain cluster 5 or order 1.0.
    let short_clusters = vec![2i32; 20];
    let short_orders = vec![1.0f32; 20];
    gpu.upload_clusters(&short_clusters);
    gpu.upload_order_params(&short_orders);

    let (short_colors, _) = gpu
        .evaluate_visual_readback(&visual)
        .expect("short order color readback");
    let after_short = gpu.readback_snapshot().expect("short snapshot readback");
    let cids = after_short.cluster_ids.expect("cluster_ids populated");

    for (idx, &oid) in after_short.orig_ids.iter().enumerate() {
        if (oid as usize) < 20 {
            assert_eq!(cids[idx], 2, "orig_id={oid} should receive short cluster 2");
            assert!(
                color_dist(short_colors[idx], one_color) < 1e-4,
                "orig_id={oid} should receive short order=1.0 color"
            );
        } else {
            assert_eq!(
                cids[idx],
                u32::MAX,
                "orig_id={oid} in stale tail must be cleared to unassigned"
            );
            assert!(
                color_dist(short_colors[idx], zero_color) < 1e-4,
                "orig_id={oid} in stale tail must be cleared to order=0.0 color"
            );
        }
    }

    // Uploading a fresh snapshot must clear order_params so prior values do not persist.
    gpu.upload_snapshot(&snap).expect("fresh snapshot upload");
    let (post_snap_colors, _) = gpu
        .evaluate_visual_readback(&visual)
        .expect("post-snapshot color readback");
    for (idx, &col) in post_snap_colors.iter().enumerate() {
        assert!(
            color_dist(col, zero_color) < 1e-4,
            "particle {idx} retained stale order color after upload_snapshot"
        );
    }
}
