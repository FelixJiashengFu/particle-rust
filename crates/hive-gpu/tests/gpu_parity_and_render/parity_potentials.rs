#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

#[test]
fn small_particle_counts_no_panic_or_nan() {
    let base_yaml = r#"
simulation:
  count: 1
  minGridSize: 10.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff5533", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    for &count in &[0u32, 1, 2, 7, 31] {
        let mut cfg = parse_yaml_config(base_yaml).unwrap();
        cfg.simulation.count = count;
        let cfg = ValidatedConfig::try_from(cfg).unwrap();
        let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
        gpu.step(25);
        let snap = gpu.readback_snapshot().expect("snapshot");
        let stats = gpu.readback_stats().expect("stats");
        assert_eq!(snap.len(), count as usize);
        assert!(
            stats.sum_ke.is_finite() && stats.sum_pe.is_finite() && stats.sum_virial.is_finite()
        );
        for i in 0..snap.len() {
            for d in 0..3 {
                assert!(snap.positions[i][d].is_finite());
                assert!(snap.velocities[i][d].is_finite());
                assert!(snap.forces[i][d].is_finite());
            }
            assert!(snap.potential_energies[i].is_finite());
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_lennard_jones_pbc_and_nve_conservation() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.8
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    compare_gpu_vs_cpu_parity(yaml, 40, 777, 5e-3, 5e-3);
    let shifted = yaml.replace("epsilon: 1.0", "epsilon: 1.0, shiftedForceCutoff: 5.0");
    compare_gpu_vs_cpu_parity(&shifted, 40, 777, 5e-3, 5e-3);

    // NVE total energy conservation over 300 steps (unclamped symplectic regime)
    let nve_yaml = r#"
simulation:
  count: 64
  minGridSize: 8.0
  dT: 0.001
  maxVelocity: 50.0
  maxForce: 100000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.6
  size: { width: 48, height: 48, depth: 48 }
particles:
  A: { color: "38bdf8", radius: 1.8, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.8, epsilon: 1.0 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(nve_yaml).unwrap()).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 777).unwrap();
    let s0 = gpu.readback_stats().expect("initial NVE stats");
    let e0 = s0.sum_ke + s0.sum_pe;
    gpu.step(300);
    let s1 = gpu.readback_stats().expect("final NVE stats");
    let e1 = s1.sum_ke + s1.sum_pe;
    let drift = (e1 - e0).abs() / e0.abs().max(1.0);
    assert!(
        drift < 0.01,
        "NVE energy drift too high: e0={e0}, e1={e1}, drift={drift}"
    );
}

#[test]
fn gpu_vs_cpu_parity_remaining_potentials_external_forces_and_boundaries() {
    let all_pair_yaml = r#"
simulation:
  count: 36
  minGridSize: 10.0
  dT: 0.0015
  maxVelocity: 25.0
  maxForce: 10000.0
  threeDimensions: true
  boundary: softWall
  wallSigma: 3.0
  wallEpsilon: 0.01
  integrator: velocityVerlet
  thermostat: noseHoover
  targetVelocity: 2.0
  initTemperature: 0.8
  size: { width: 32, height: 32, depth: 32 }
particles:
  P:
    color: "38bdf8"
    radius: 1.1
    distribution: 1
    charge: 1.2
    mass: 1.4
interactions:
  buckingham:
    P-P: { A: 80.0, B: 2.0, C: 10.0, r_min: 0.6 }
  harmonic:
    P-P: { k: 6.0, r0: 3.0, cutoff: 4.5 }
  mie:
    P-P: { sigma: 2.0, epsilon: 0.8, n: 10.0, m: 5.0 }
  gaussian:
    P-P: { A: 4.0, sigma: 1.5, r0: 0.0 }
  gravity:
    P: { fx: 0.0, fy: -0.4, fz: 0.1 }
  electric_field:
    global: { ex: 0.2, ey: -0.1, ez: 0.05 }
  magnetic_field:
    global: { bx: 0.0, by: 0.0, bz: 0.6 }
  vortex:
    global: { cx: 16.0, cy: 16.0, cz: 16.0, strength: 1.0, inward: 0.2 }
  harmonic_trap:
    global: { cx: 16.0, cy: 16.0, cz: 16.0, k: 0.15 }
"#;
    compare_gpu_vs_cpu_parity(all_pair_yaml, 25, 314, 5e-3, 5e-3);

    // Reflect boundary parity with active wall reflections (checks unwrapped_positions reset)
    let reflect_wall_yaml = r#"
simulation:
  count: 24
  minGridSize: 6.0
  dT: 0.01
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: reflect
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 8.0
  size: { width: 10, height: 10, depth: 10 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 0.2 }
"#;
    compare_gpu_vs_cpu_parity(reflect_wall_yaml, 40, 271, 5e-3, 5e-3);

    // SoftWall boundary parity with active wall contact (checks clamp epsilon & unwrapped reset)
    let soft_wall_yaml = r#"
simulation:
  count: 24
  minGridSize: 6.0
  dT: 0.01
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: softWall
  wallSigma: 1.2
  wallEpsilon: 0.5
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 8.0
  size: { width: 10, height: 10, depth: 10 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 0.2 }
"#;
    compare_gpu_vs_cpu_parity(soft_wall_yaml, 40, 272, 5e-3, 5e-3);

    // Reflect boundary + Minimize integrator parity
    let mut reflect_cfg = parse_yaml_config(all_pair_yaml).unwrap();
    reflect_cfg.simulation.boundary = BoundaryMode::Reflect;
    reflect_cfg.simulation.integrator = IntegratorMode::Minimize;
    reflect_cfg.simulation.thermostat = ThermostatMode::None;
    let reflect_cfg = ValidatedConfig::try_from(reflect_cfg).unwrap();
    let mut cpu = CpuSimulation::new(&reflect_cfg, 271);
    let mut gpu = GpuSimulation::new_headless(&reflect_cfg, 271).unwrap();
    let pe0 = gpu.readback_stats().expect("initial minimize stats").sum_pe;
    cpu.step(20);
    gpu.step(20);
    let pe1 = gpu.readback_stats().expect("final minimize stats").sum_pe;
    assert!(
        pe1 <= pe0 + 1e-2,
        "Minimize should reduce PE: {pe0} -> {pe1}"
    );
    let cs = cpu.snapshot();
    let gs = gpu.readback_snapshot().expect("minimize snapshot");
    assert_eq!(cs.len(), gs.len());
}

#[test]
fn gpu_vs_cpu_parity_close_encounter_potential_clamps() {
    let cases = [
        (
            "lennard_jones_close",
            r#"
simulation:
  count: 16
  minGridSize: 4.0
  dT: 0.0005
  maxVelocity: 10.0
  maxForce: 100000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.0
  size: { width: 0.8, height: 0.8, depth: 0.8 }
particles:
  A: { color: "38bdf8", radius: 0.01, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 6.0, epsilon: 1.0 }
"#,
        ),
        (
            "mie_close",
            r#"
simulation:
  count: 16
  minGridSize: 4.0
  dT: 0.0005
  maxVelocity: 10.0
  maxForce: 100000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.0
  size: { width: 0.8, height: 0.8, depth: 0.8 }
particles:
  A: { color: "38bdf8", radius: 0.01, distribution: 1 }
interactions:
  mie:
    A-A: { sigma: 6.0, epsilon: 1.0, n: 14.0, m: 6.0 }
"#,
        ),
        (
            "tersoff_high_coord",
            r#"
simulation:
  count: 48
  minGridSize: 4.0
  dT: 0.0005
  maxVelocity: 10.0
  maxForce: 100000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  cutoffR: 3.5
  cutoffD: 0.2
  initTemperature: 0.0
  size: { width: 4.0, height: 4.0, depth: 4.0 }
particles:
  Si: { color: "38bdf8", radius: 0.05, distribution: 1 }
interactions:
  tersoff_simple:
    Si-Si: { beta: 0.5, n: 25.0, A: 3264.7, B: 95.373, lambda1: 3.2394, lambda2: 1.3258 }
"#,
        ),
        (
            "stillinger_weber_close",
            r#"
simulation:
  count: 16
  minGridSize: 4.0
  dT: 0.0005
  maxVelocity: 10.0
  maxForce: 100000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.0
  size: { width: 0.2, height: 0.2, depth: 0.2 }
particles:
  Si: { color: "f59e0b", radius: 0.001, distribution: 1 }
interactions:
  stillinger_weber:
    Si-Si-Si:
      epsilon: 2.0
      sigma: 10.0
      a: 1.8
      A: 7.0
      B: 0.6
      p: 12.0
      q: 4.0
      lambda: 0.0
      gamma: 1.2
      cosTheta0: -0.3333333
"#,
        ),
    ];

    for (name, yaml) in cases {
        let cfg = parse_yaml_config(yaml).expect("valid close-encounter yaml");
        let cpu = CpuSimulation::new(&cfg, 901);
        let gpu = GpuSimulation::new_headless(&cfg, 901).expect("GPU headless init");

        let cpu_s0 = cpu.snapshot();
        let gpu_s0 = gpu.readback_snapshot().expect("GPU snapshot readback");
        assert_eq!(cpu_s0.len(), gpu_s0.len(), "{name}: particle count");

        let mut cpu_by_orig = vec![0usize; cpu_s0.len()];
        for (idx, &oid) in cpu_s0.orig_ids.iter().enumerate() {
            cpu_by_orig[oid as usize] = idx;
        }
        for g_idx in 0..gpu_s0.len() {
            let oid = gpu_s0.orig_ids[g_idx] as usize;
            let c_idx = cpu_by_orig[oid];
            for d in 0..3 {
                let cf = cpu_s0.forces[c_idx][d];
                let gf = gpu_s0.forces[g_idx][d];
                assert!(cf.is_finite() && gf.is_finite(), "{name}: non-finite force");
                let df = (cf - gf).abs();
                assert!(
                    df <= 1e-2 + 2e-3 * cf.abs(),
                    "{name}: force mismatch at orig_id {oid} axis {d}: cpu={cf} gpu={gf}"
                );
            }
            let cpe = cpu_s0.potential_energies[c_idx];
            let gpe = gpu_s0.potential_energies[g_idx];
            assert!(cpe.is_finite() && gpe.is_finite(), "{name}: non-finite PE");
            let dpe = (cpe - gpe).abs();
            assert!(
                dpe <= 1e-2 + 2e-3 * cpe.abs(),
                "{name}: PE mismatch at orig_id {oid}: cpu={cpe} gpu={gpe}"
            );
        }
    }
}

#[test]
fn minimize_respects_quarter_cell_displacement_cap() {
    let yaml = r#"
simulation:
  count: 1
  minGridSize: 2
  dT: 0.1
  maxVelocity: 100
  maxForce: 1000
  integrator: minimize
  boundary: periodic
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff4444", mass: 1, distribution: 1 }
interactions:
  gravity:
    A: { fx: 100, fy: 0, fz: 0 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let x0 = gpu.readback_snapshot().unwrap().unwrapped_positions[0][0];
    gpu.step(1);
    let x1 = gpu.readback_snapshot().unwrap().unwrapped_positions[0][0];
    assert!((x1 - x0 - 0.5).abs() < 1e-4);
}

#[test]
fn gpu_vs_cpu_parity_seeded_langevin_integrator_and_thermostat() {
    let cases = [
        (
            "langevin_baoab_integrator",
            r#"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: langevin
  thermostat: none
  langevinGamma: 1.5
  targetVelocity: 3.0
  initTemperature: 0.5
  size: { width: 24, height: 24, depth: 24 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1, mass: 1.2 }
interactions:
  lennardJones:
    A-A: { sigma: 1.8, epsilon: 0.8 }
"#,
        ),
        (
            "verlet_with_langevin_thermostat",
            r#"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: langevin
  langevinGamma: 1.5
  targetVelocity: 3.0
  initTemperature: 0.5
  size: { width: 24, height: 24, depth: 24 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1, mass: 1.2 }
interactions:
  lennardJones:
    A-A: { sigma: 1.8, epsilon: 0.8 }
"#,
        ),
    ];

    for (name, yaml) in cases {
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut cpu = CpuSimulation::new(&cfg, 2026);
        let mut gpu = GpuSimulation::new_headless(&cfg, 2026).unwrap();

        cpu.step(30);
        gpu.step(30);

        let cpu_snap = cpu.snapshot();
        let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
        let n = cpu_snap.len();
        let mut cpu_by_orig = vec![0usize; n];
        for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
            cpu_by_orig[oid as usize] = idx;
        }

        let mut max_pos_err = 0.0f32;
        let mut max_vel_err = 0.0f32;
        let mut max_unwrapped_err = 0.0f32;
        for g_idx in 0..n {
            let oid = gpu_snap.orig_ids[g_idx] as usize;
            let c_idx = cpu_by_orig[oid];

            let dp = cpu_snap.min_image_delta(cpu_snap.positions[c_idx], gpu_snap.positions[g_idx]);
            let perr = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
            max_pos_err = max_pos_err.max(perr);

            let dvx = cpu_snap.velocities[c_idx][0] - gpu_snap.velocities[g_idx][0];
            let dvy = cpu_snap.velocities[c_idx][1] - gpu_snap.velocities[g_idx][1];
            let dvz = cpu_snap.velocities[c_idx][2] - gpu_snap.velocities[g_idx][2];
            let verr = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
            max_vel_err = max_vel_err.max(verr);

            let dux =
                cpu_snap.unwrapped_positions[c_idx][0] - gpu_snap.unwrapped_positions[g_idx][0];
            let duy =
                cpu_snap.unwrapped_positions[c_idx][1] - gpu_snap.unwrapped_positions[g_idx][1];
            let duz =
                cpu_snap.unwrapped_positions[c_idx][2] - gpu_snap.unwrapped_positions[g_idx][2];
            let uerr = (dux * dux + duy * duy + duz * duz).sqrt();
            max_unwrapped_err = max_unwrapped_err.max(uerr);
        }

        assert!(
            max_pos_err < 5e-3,
            "{name}: max position error {max_pos_err} exceeded 5e-3"
        );
        assert!(
            max_vel_err < 5e-3,
            "{name}: max velocity error {max_vel_err} exceeded 5e-3"
        );
        assert!(
            max_unwrapped_err < 5e-3,
            "{name}: max unwrapped position error {max_unwrapped_err} exceeded 5e-3"
        );
        assert!(
            gpu.readback_stats().expect("GPU stats readback").sum_ke > 1.0,
            "{name}: expected non-trivial kinetic energy under Langevin noise"
        );
    }
}

#[test]
fn gpu_vs_cpu_parity_morse() {
    let yaml = r#"
simulation:
  count: 80
  minGridSize: 10.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 2.0
  targetVelocityStrength: 2.0
  size: { width: 50, height: 50, depth: 50 }
particles:
  A: { color: "ff4444", radius: 1.2, distribution: 1 }
  B: { color: "4499ff", radius: 1.2, distribution: 1 }
interactions:
  morse:
    A-B: { De: 8.0, a: 1.5, re: 2.8 }
    A-A: { De: 1.0, a: 1.2, re: 3.5 }
    B-B: { De: 1.0, a: 1.2, re: 3.5 }
"#;
    compare_gpu_vs_cpu_parity(yaml, 40, 123, 5e-3, 5e-3);
}

#[test]
fn gpu_vs_cpu_parity_yukawa_3d() {
    let yaml = r#"
simulation:
  count: 64
  minGridSize: 11.5
  dT: 0.002
  maxVelocity: 15.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size: { width: 28, height: 28, depth: 28 }
particles:
  Na: { color: "a855f7", radius: 1.0, distribution: 1, charge: 1.0, mass: 1.0 }
  Cl: { color: "22c55e", radius: 1.3, distribution: 1, charge: -1.0, mass: 1.5 }
interactions:
  wca:
    Na-Na: { sigma: 2.1, epsilon: 1.2 }
    Cl-Cl: { sigma: 2.7, epsilon: 1.2 }
    Na-Cl: { sigma: 2.4, epsilon: 1.2 }
  yukawa:
    Na-Cl: { strength: -12.0, kappa: 0.3, cutoff: 10.0 }
    Na-Na: { strength: 12.0, kappa: 0.3, cutoff: 10.0 }
    Cl-Cl: { strength: 12.0, kappa: 0.3, cutoff: 10.0 }
"#;
    compare_gpu_vs_cpu_parity(yaml, 30, 99, 5e-3, 5e-3);
}

#[test]
fn gpu_injected_nan_velocity_does_not_poison_thermostats() {
    for thermostat in ["berendsen", "noseHoover"] {
        let yaml = format!(
            r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: {thermostat}
  targetVelocity: 2.0
  targetVelocityStrength: 5.0
  initTemperature: 0.8
  size: {{ width: 40, height: 40, depth: 40 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 1.0 }}
"#
        );
        let cfg = parse_yaml_config(&yaml).unwrap();
        let mut gpu = GpuSimulation::new_headless(&cfg, 99).unwrap();

        // Inject a particle with a NaN velocity directly into the GPU buffer.
        gpu.spawn_particle(0, [20.0, 20.0, 0.0], [f32::NAN, 0.0, 0.0]);
        gpu.step(5);

        let snap = gpu.readback_snapshot().expect("GPU snapshot readback");
        let stats = gpu.readback_stats().expect("GPU stats readback");
        assert_eq!(snap.len(), 25);
        assert!(
            stats.sum_v2.is_finite()
                && stats.sum_ke.is_finite()
                && stats.sum_pe.is_finite()
                && stats.sum_virial.is_finite(),
            "{thermostat}: non-finite GPU stats after NaN injection: {stats:?}"
        );
        for i in 0..snap.len() {
            for d in 0..3 {
                assert!(
                    snap.positions[i][d].is_finite(),
                    "{thermostat}: non-finite pos[{i}][{d}]"
                );
                assert!(
                    snap.velocities[i][d].is_finite(),
                    "{thermostat}: non-finite vel[{i}][{d}]"
                );
                assert!(
                    snap.forces[i][d].is_finite(),
                    "{thermostat}: non-finite force[{i}][{d}]"
                );
            }
            assert!(
                snap.potential_energies[i].is_finite(),
                "{thermostat}: non-finite PE[{i}]"
            );
        }
    }
}

#[test]
fn ensure_local_count_populates_neighbors_for_pure_lennard_jones() {
    let yaml = r#"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 16, depth: 16 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    let cfg = parse_yaml_config(yaml).expect("valid LJ yaml");
    assert!(
        !cfg.requires_local_count(),
        "pure Lennard-Jones should not require local_count during physics steps"
    );

    let mut gpu = GpuSimulation::new_headless(&cfg, 7).expect("GPU headless init");
    let before = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert!(
        before.local_counts.iter().all(|&c| c == 0.0),
        "before ensure_local_count, pure LJ local_counts should remain 0.0"
    );

    gpu.ensure_local_count();
    let after = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert!(
        after
            .local_counts
            .iter()
            .all(|&c| c.is_finite() && c >= 0.0),
        "all local_counts must be finite and non-negative"
    );
    assert!(
        after.local_counts.iter().any(|&c| c > 0.0),
        "ensure_local_count should populate non-zero neighbour counts for packed LJ particles"
    );

    // Calling again while fresh should be a no-op and preserve counts.
    gpu.ensure_local_count();
    let again = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(after.local_counts, again.local_counts);

    // Spawning a particle while paused sets grid_dirty = true and local_count_fresh = false.
    let anchor = after.positions[0];
    gpu.spawn_particle(0, [anchor[0] + 0.8, anchor[1], 0.0], [0.0, 0.0, 0.0]);
    gpu.ensure_local_count();
    let spawned = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(spawned.len(), 49);
    assert!(
        spawned
            .local_counts
            .iter()
            .all(|&c| c.is_finite() && c >= 0.0),
        "spawned snapshot local_counts must be finite"
    );
    assert!(
        spawned.local_counts.last().copied().unwrap_or(0.0) > 0.0,
        "newly spawned particle near an existing particle should have non-zero neighbour count"
    );

    // Empty simulation must safely skip ensure_local_count without invalid workgroups.
    let mut empty_cfg = cfg;
    empty_cfg.simulation.count = 0;
    let mut empty_gpu = GpuSimulation::new_headless(&empty_cfg, 7).expect("empty GPU init");
    empty_gpu.ensure_local_count();
    assert_eq!(
        empty_gpu
            .readback_snapshot()
            .expect("GPU snapshot readback")
            .len(),
        0
    );
}

#[test]
fn batched_multi_chunk_step_matches_single_step_across_thermostats() {
    use std::time::Instant;

    let base_yaml = r#"
simulation:
  count: 128
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 2.0
  targetVelocityStrength: 2.0
  langevinGamma: 1.5
  initTemperature: 0.8
  size: { width: 48, height: 48, depth: 48 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;

    let passes = hive_gpu::compute::BATCH_UNIFORM_SLOTS as u32 + 12;
    assert!(passes > hive_gpu::compute::BATCH_UNIFORM_SLOTS as u32);

    let modes = [
        ("NVE", ThermostatMode::None),
        ("Berendsen", ThermostatMode::Berendsen),
        ("NoseHoover", ThermostatMode::NoseHoover),
        ("Langevin", ThermostatMode::Langevin),
    ];

    for (label, thermostat) in modes {
        let mut cfg = parse_yaml_config(base_yaml).expect("valid yaml");
        cfg.simulation.thermostat = thermostat;

        let mut batched = GpuSimulation::new_headless(&cfg, 9001).expect("GPU headless init");
        let mut single = GpuSimulation::new_headless(&cfg, 9001).expect("GPU headless init");

        // Zero-step call must preserve fresh initial stats_out
        let init_stats = batched.readback_stats().expect("GPU stats readback");
        batched.step(0);
        let after_zero_stats = batched.readback_stats().expect("GPU stats readback");
        assert_eq!(init_stats.sum_v2, after_zero_stats.sum_v2);
        assert_eq!(init_stats.sum_ke, after_zero_stats.sum_ke);
        assert_eq!(init_stats.sum_pe, after_zero_stats.sum_pe);
        assert_eq!(init_stats.sum_virial, after_zero_stats.sum_virial);

        let t0 = Instant::now();
        batched.step(passes);
        let batched_stats = batched.readback_stats().expect("GPU stats readback");
        let batched_elapsed = t0.elapsed();

        for _ in 0..passes {
            single.step(1);
        }
        let single_stats = single.readback_stats().expect("GPU stats readback");

        eprintln!(
            "[{label}] batched step({passes}) + readback_stats: {:.2} ms",
            batched_elapsed.as_secs_f64() * 1e3
        );

        let batched_snap = batched.readback_snapshot().expect("GPU snapshot readback");
        let single_snap = single.readback_snapshot().expect("GPU snapshot readback");
        assert_eq!(batched_snap.len(), single_snap.len());

        let stat_checks = [
            ("sum_v2", batched_stats.sum_v2, single_stats.sum_v2),
            ("sum_ke", batched_stats.sum_ke, single_stats.sum_ke),
            ("sum_pe", batched_stats.sum_pe, single_stats.sum_pe),
            (
                "sum_virial",
                batched_stats.sum_virial,
                single_stats.sum_virial,
            ),
        ];
        for (name, b_val, s_val) in stat_checks {
            let tol = 1e-4 * s_val.abs().max(1.0) + 1e-5;
            assert!(
                (b_val - s_val).abs() <= tol,
                "[{label}] {name} mismatch after {passes} steps: batched={b_val} single={s_val}"
            );
        }

        for i in 0..batched_snap.len() {
            assert_eq!(batched_snap.orig_ids[i], single_snap.orig_ids[i]);
            let delta =
                single_snap.min_image_delta(single_snap.positions[i], batched_snap.positions[i]);
            let pos_err = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
            assert!(
                pos_err < 1e-3,
                "[{label}] position mismatch at orig_id {}: err={pos_err}",
                batched_snap.orig_ids[i]
            );
            for d in 0..3 {
                let vel_err = (batched_snap.velocities[i][d] - single_snap.velocities[i][d]).abs();
                let vel_tol = 1e-3 * single_snap.velocities[i][d].abs().max(1.0);
                assert!(
                    vel_err < vel_tol,
                    "[{label}] velocity mismatch at orig_id {} axis {d}: batched={} single={}",
                    batched_snap.orig_ids[i],
                    batched_snap.velocities[i][d],
                    single_snap.velocities[i][d]
                );
            }
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_low_max_force_periodic_and_soft_wall() {
    let periodic_yaml = r#"
simulation:
  count: 24
  minGridSize: 5.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 10.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size: { width: 10, height: 10, depth: 10 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.5, epsilon: 2.0 }
"#;
    compare_gpu_vs_cpu_parity(periodic_yaml, 30, 411, 5e-3, 5e-3);

    let soft_wall_yaml = r#"
simulation:
  count: 24
  minGridSize: 5.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 10.0
  threeDimensions: false
  boundary: softWall
  wallSigma: 2.5
  wallEpsilon: 2.0
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 2.0
  size: { width: 10, height: 10, depth: 10 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.2, epsilon: 1.5 }
"#;
    compare_gpu_vs_cpu_parity(soft_wall_yaml, 30, 412, 5e-3, 5e-3);
}

#[test]
fn gpu_vs_cpu_parity_buckingham_small_r_min() {
    // Independent t=0 force/PE and stepped trajectory parity with r_min = 0.0005 (< 0.001).
    for c_val in ["15.0", "1.0e19"] {
        let yaml = format!(
            r#"
simulation:
  count: 4
  minGridSize: 0.5
  dT: 0.0005
  maxVelocity: 20.0
  maxForce: 1000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.0
  size: {{ width: 0.0008, height: 0.0008, depth: 0.0008 }}
particles:
  A: {{ color: "38bdf8", radius: 0.0001, mass: 1.0, distribution: 1 }}
interactions:
  buckingham:
    A-A: {{ A: 120.0, B: 2.2, C: {c_val}, r_min: 0.0005 }}
"#
        );
        compare_gpu_vs_cpu_parity(&yaml, 5, 7, 5e-3, 5e-3);

        let cfg = ValidatedConfig::try_from(parse_yaml_config(&yaml).unwrap()).unwrap();
        let cpu = CpuSimulation::new(&cfg, 7);
        let gpu = GpuSimulation::new_headless(&cfg, 7).expect("GPU headless init");
        let cpu_stats = cpu.stats();
        let gpu_stats = gpu.readback_stats().expect("GPU stats");
        assert!(
            cpu_stats.sum_pe.is_finite()
                && gpu_stats.sum_pe.is_finite()
                && cpu_stats.sum_pe != 0.0
                && gpu_stats.sum_pe != 0.0,
            "C={c_val}: expected finite non-zero PE, got cpu={} gpu={}",
            cpu_stats.sum_pe,
            gpu_stats.sum_pe
        );
    }
}
