#![allow(clippy::too_many_lines)]

use hive_core::{
    parse_yaml_config, CpuSimulation, GpuStatsOut, ParticleSnapshot, RuntimeOverrides,
};

fn run_in_pool(
    yaml: &str,
    seed: u64,
    steps: u32,
    num_threads: usize,
) -> (ParticleSnapshot, GpuStatsOut) {
    let cfg = parse_yaml_config(yaml).expect("valid config");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .expect("rayon pool");
    pool.install(|| {
        let mut sim = CpuSimulation::new(&cfg, seed);
        sim.step(steps);
        (sim.snapshot(), sim.stats())
    })
}

fn assert_snapshots_bit_identical(
    label: &str,
    a: &ParticleSnapshot,
    b: &ParticleSnapshot,
    sa: GpuStatsOut,
    sb: GpuStatsOut,
) {
    assert_eq!(a.step, b.step, "{label}: step mismatch");
    assert_eq!(
        a.orig_ids, b.orig_ids,
        "{label}: orig_ids ordering mismatch"
    );
    assert_eq!(a.types, b.types, "{label}: species types mismatch");
    assert_eq!(
        a.positions.len(),
        b.positions.len(),
        "{label}: count mismatch"
    );

    for i in 0..a.positions.len() {
        for ax in 0..3 {
            assert_eq!(
                a.positions[i][ax].to_bits(),
                b.positions[i][ax].to_bits(),
                "{label}: position[{i}][{ax}] mismatch ({} vs {})",
                a.positions[i][ax],
                b.positions[i][ax]
            );
            assert_eq!(
                a.velocities[i][ax].to_bits(),
                b.velocities[i][ax].to_bits(),
                "{label}: velocity[{i}][{ax}] mismatch ({} vs {})",
                a.velocities[i][ax],
                b.velocities[i][ax]
            );
            assert_eq!(
                a.forces[i][ax].to_bits(),
                b.forces[i][ax].to_bits(),
                "{label}: force[{i}][{ax}] mismatch ({} vs {})",
                a.forces[i][ax],
                b.forces[i][ax]
            );
            assert_eq!(
                a.unwrapped_positions[i][ax].to_bits(),
                b.unwrapped_positions[i][ax].to_bits(),
                "{label}: unwrapped[{i}][{ax}] mismatch",
            );
        }
        assert_eq!(
            a.potential_energies[i].to_bits(),
            b.potential_energies[i].to_bits(),
            "{label}: PE[{i}] mismatch ({} vs {})",
            a.potential_energies[i],
            b.potential_energies[i]
        );
        assert_eq!(
            a.local_counts[i].to_bits(),
            b.local_counts[i].to_bits(),
            "{label}: local_count[{i}] mismatch ({} vs {})",
            a.local_counts[i],
            b.local_counts[i]
        );
    }

    let vir_scale = sa.sum_virial.abs().max(sb.sum_virial.abs()).max(1.0);
    let vir_rel = (sa.sum_virial - sb.sum_virial).abs() / vir_scale;
    assert!(
        vir_rel < 1e-5,
        "{label}: virial mismatch ({} vs {}, rel={vir_rel})",
        sa.sum_virial,
        sb.sum_virial
    );
}

fn assert_snapshots_close_with_exact_order(
    label: &str,
    a: &ParticleSnapshot,
    b: &ParticleSnapshot,
    sa: GpuStatsOut,
    sb: GpuStatsOut,
    tol: f32,
) {
    assert_eq!(a.step, b.step, "{label}: step mismatch");
    assert_eq!(
        a.orig_ids, b.orig_ids,
        "{label}: orig_ids ordering mismatch"
    );
    assert_eq!(a.types, b.types, "{label}: species types mismatch");
    assert_eq!(
        a.positions.len(),
        b.positions.len(),
        "{label}: count mismatch"
    );

    for i in 0..a.positions.len() {
        for ax in 0..3 {
            let p_scale = a.positions[i][ax]
                .abs()
                .max(b.positions[i][ax].abs())
                .max(1.0);
            assert!(
                (a.positions[i][ax] - b.positions[i][ax]).abs() <= tol * p_scale,
                "{label}: position[{i}][{ax}] mismatch ({} vs {})",
                a.positions[i][ax],
                b.positions[i][ax]
            );
            let v_scale = a.velocities[i][ax]
                .abs()
                .max(b.velocities[i][ax].abs())
                .max(1.0);
            assert!(
                (a.velocities[i][ax] - b.velocities[i][ax]).abs() <= tol * v_scale,
                "{label}: velocity[{i}][{ax}] mismatch ({} vs {})",
                a.velocities[i][ax],
                b.velocities[i][ax]
            );
            let f_scale = a.forces[i][ax].abs().max(b.forces[i][ax].abs()).max(1.0);
            assert!(
                (a.forces[i][ax] - b.forces[i][ax]).abs() <= tol * f_scale,
                "{label}: force[{i}][{ax}] mismatch ({} vs {})",
                a.forces[i][ax],
                b.forces[i][ax]
            );
            let u_scale = a.unwrapped_positions[i][ax]
                .abs()
                .max(b.unwrapped_positions[i][ax].abs())
                .max(1.0);
            assert!(
                (a.unwrapped_positions[i][ax] - b.unwrapped_positions[i][ax]).abs()
                    <= tol * u_scale,
                "{label}: unwrapped[{i}][{ax}] mismatch"
            );
        }
        let pe_scale = a.potential_energies[i]
            .abs()
            .max(b.potential_energies[i].abs())
            .max(1.0);
        assert!(
            (a.potential_energies[i] - b.potential_energies[i]).abs() <= tol * pe_scale,
            "{label}: PE[{i}] mismatch ({} vs {})",
            a.potential_energies[i],
            b.potential_energies[i]
        );
        assert_eq!(
            a.local_counts[i].to_bits(),
            b.local_counts[i].to_bits(),
            "{label}: local_count[{i}] mismatch ({} vs {})",
            a.local_counts[i],
            b.local_counts[i]
        );
    }

    let vir_scale = sa.sum_virial.abs().max(sb.sum_virial.abs()).max(1.0);
    let vir_rel = (sa.sum_virial - sb.sum_virial).abs() / vir_scale;
    assert!(
        vir_rel < 1e-5,
        "{label}: virial mismatch ({} vs {}, rel={vir_rel})",
        sa.sum_virial,
        sb.sum_virial
    );
}

#[test]
fn multi_thread_parallel_grid_matches_single_thread_deterministically() {
    // 2D and 3D across periodic, reflect, and softWall boundaries with N = 2200 (> PARALLEL_GRID_THRESHOLD)
    for (is_3d, boundary) in [
        (false, "periodic"),
        (false, "reflect"),
        (false, "softWall"),
        (true, "periodic"),
        (true, "reflect"),
        (true, "softWall"),
    ] {
        let yaml = format!(
            r#"
simulation:
  count: 2200
  minGridSize: 10.0
  dT: 0.004
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: {boundary}
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 150, height: 150, depth: 150 }}
particles:
  A: {{ color: "ff4444", radius: 1.0, distribution: 1 }}
  B: {{ color: "4499ff", radius: 1.2, distribution: 1 }}
interactions:
  morse:
    A-A: {{ De: 2.0, a: 1.2, re: 3.0 }}
    A-B: {{ De: 4.0, a: 1.0, re: 3.2 }}
    B-B: {{ De: 1.5, a: 1.1, re: 3.4 }}
"#
        );
        let label = format!("morse_{}_{boundary}", if is_3d { "3d" } else { "2d" });
        let (snap_1t, stats_1t) = run_in_pool(&yaml, 777, 6, 1);
        let (snap_4t_a, stats_4t_a) = run_in_pool(&yaml, 777, 6, 4);
        let (snap_4t_b, stats_4t_b) = run_in_pool(&yaml, 777, 6, 4);
        assert_snapshots_close_with_exact_order(
            &format!("{label}_4t_repeat"),
            &snap_4t_a,
            &snap_4t_b,
            stats_4t_a,
            stats_4t_b,
            5e-5,
        );
        assert_snapshots_close_with_exact_order(
            &format!("{label}_1t_vs_4t"),
            &snap_1t,
            &snap_4t_a,
            stats_1t,
            stats_4t_a,
            5e-5,
        );
    }

    // Tersoff 2D with N = 2200 (> PARALLEL_GRID_THRESHOLD)
    let tersoff_yaml = r#"
simulation:
  count: 2200
  minGridSize: 8.0
  dT: 0.002
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 160, height: 160, depth: 160 }
particles:
  Si: { color: "60a5fa", radius: 1.1, distribution: 1 }
interactions:
  tersoff_simple:
    Si-Si:
      A: 500.0
      B: 80.0
      lambda1: 2.8
      lambda2: 1.4
      beta: 0.35
      n: 2.0
      cutoffR: 3.0
      cutoffD: 0.25
"#;
    let (snap_1t, stats_1t) = run_in_pool(tersoff_yaml, 888, 5, 1);
    let (snap_4t, stats_4t) = run_in_pool(tersoff_yaml, 888, 5, 4);
    assert_snapshots_bit_identical("tersoff_2d", &snap_1t, &snap_4t, stats_1t, stats_4t);

    // Stillinger-Weber 3D with N = 2100 (> PARALLEL_GRID_THRESHOLD)
    let sw_yaml = r#"
simulation:
  count: 2100
  minGridSize: 8.0
  dT: 0.002
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 80, height: 80, depth: 80 }
particles:
  Si: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      a: 1.80
      A: 7.049556
      B: 0.6022246
      p: 4.0
      q: 0.0
      lambda: 21.0
      gamma: 1.20
      cosTheta0: -0.33333334
"#;
    let (snap_1t, stats_1t) = run_in_pool(sw_yaml, 999, 4, 1);
    let (snap_4t_a, stats_4t_a) = run_in_pool(sw_yaml, 999, 4, 4);
    let (snap_4t_b, stats_4t_b) = run_in_pool(sw_yaml, 999, 4, 4);
    assert_snapshots_close_with_exact_order(
        "stillinger_weber_3d_4t_repeat",
        &snap_4t_a,
        &snap_4t_b,
        stats_4t_a,
        stats_4t_b,
        1e-5,
    );
    assert_snapshots_close_with_exact_order(
        "stillinger_weber_3d_1t_vs_4t",
        &snap_1t,
        &snap_4t_a,
        stats_1t,
        stats_4t_a,
        1e-5,
    );
}

#[test]
fn dynamic_resizing_reload_config_overrides_and_empty_edge_case() {
    let make_yaml = |count: usize, is_3d: bool, boundary: &str, min_grid: f32| {
        format!(
            r#"
simulation:
  count: {count}
  minGridSize: {min_grid}
  dT: 0.004
  conversionRate: 0
  maxVelocity: 5.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: {boundary}
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 120, height: 120, depth: 120 }}
particles:
  A: {{ color: "ff4444", radius: 1.0, distribution: 1 }}
interactions:
  morse:
    A-A: {{ De: 2.5, a: 1.0, re: 3.5 }}
"#
        )
    };

    // Start with N == 0
    let cfg0 = parse_yaml_config(&make_yaml(0, false, "periodic", 10.0)).expect("cfg0");
    let mut sim = CpuSimulation::new(&cfg0, 1);
    sim.step(5);
    assert_eq!(sim.step_count(), 5);
    assert!(sim.snapshot().positions.is_empty());

    // Reload to N == 2300 (parallel grid path)
    let cfg_2d = parse_yaml_config(&make_yaml(2300, false, "periodic", 10.0)).expect("cfg_2d");
    sim.reload_config(&cfg_2d, 2);
    sim.step(3);
    let snap = sim.snapshot();
    assert_eq!(snap.positions.len(), 2300);
    assert!(snap
        .positions
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite())));
    assert!(snap.forces.iter().all(|f| f.iter().all(|v| v.is_finite())));

    // Update overrides changing boundary & thermostat & velocity limits without reload
    let mut overrides = RuntimeOverrides::default();
    overrides.sim.boundary = Some(hive_core::BoundaryMode::SoftWall);
    overrides.sim.thermostat = Some(hive_core::ThermostatMode::Berendsen);
    overrides.sim.target_velocity = Some(2.0);
    overrides.sim.target_velocity_strength = Some(1.0);
    sim.update_overrides(&overrides).expect("valid overrides");
    sim.step(3);
    let snap = sim.snapshot();
    assert_eq!(snap.positions.len(), 2300);
    assert!(snap.forces.iter().all(|f| f.iter().all(|v| v.is_finite())));

    // Reload with finer grid (more cells) and 3D reflect
    let cfg_3d_fine = parse_yaml_config(&make_yaml(128, true, "reflect", 5.0)).expect("cfg_3d");
    sim.reload_config(&cfg_3d_fine, 3);
    sim.step(4);
    let snap = sim.snapshot();
    assert_eq!(snap.positions.len(), 128);
    assert!(snap.is_3d);
    assert!(snap
        .positions
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite())));

    // Reload back to N == 0
    sim.reload_config(&cfg0, 4);
    sim.step(3);
    assert_eq!(sim.step_count(), 3);
    assert!(sim.snapshot().positions.is_empty());

    // Reload to larger N == 2600 in 3D periodic with coarse grid
    let cfg_3d_large =
        parse_yaml_config(&make_yaml(2600, true, "periodic", 20.0)).expect("cfg_3d_large");
    sim.reload_config(&cfg_3d_large, 5);
    sim.step(3);
    let snap = sim.snapshot();
    assert_eq!(snap.positions.len(), 2600);
    assert!(snap
        .positions
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite())));
}
