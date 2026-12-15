use std::path::PathBuf;

use hive_core::{
    find_preset, parse_yaml_config, BoundaryMode, CpuSimulation, IntegratorMode, RuntimeOverrides,
    ThermostatMode, ValidatedConfig,
};
use hive_gpu::{
    BrushMode, BrushPreview, BrushState, Camera3D, CameraPreset, ColorMode, Colormap,
    GpuSimulation, OffscreenRenderContext, SceneRenderer, VisualOptions,
};

fn compare_gpu_vs_cpu_parity(yaml: &str, steps: u32, seed: u64, pos_tol: f32, energy_tol: f32) {
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");
    let mut cpu = CpuSimulation::new(&cfg, seed);
    let mut gpu = GpuSimulation::new_headless(&cfg, seed).expect("GPU headless init");

    // Step 0 initial force & energy parity (match by orig_id since CpuSimulation keeps spatial-cell order)
    let cpu_s0 = cpu.snapshot();
    let gpu_s0 = gpu.readback_snapshot().expect("t=0 GPU snapshot");
    assert_eq!(cpu_s0.len(), gpu_s0.len());
    let mut cpu0_by_orig = vec![0usize; cpu_s0.len()];
    for (idx, &oid) in cpu_s0.orig_ids.iter().enumerate() {
        cpu0_by_orig[oid as usize] = idx;
    }
    for g_idx in 0..gpu_s0.len() {
        let oid = gpu_s0.orig_ids[g_idx] as usize;
        let c_idx = cpu0_by_orig[oid];
        for d in 0..3 {
            let df = (cpu_s0.forces[c_idx][d] - gpu_s0.forces[g_idx][d]).abs();
            assert!(
                df < 1e-2 + 1e-3 * cpu_s0.forces[c_idx][d].abs(),
                "t=0 force mismatch at orig_id {oid} axis {d}: cpu={} gpu={}",
                cpu_s0.forces[c_idx][d],
                gpu_s0.forces[g_idx][d]
            );
        }
        let dpe = (cpu_s0.potential_energies[c_idx] - gpu_s0.potential_energies[g_idx]).abs();
        assert!(
            dpe < 1e-2 + 1e-3 * cpu_s0.potential_energies[c_idx].abs(),
            "t=0 PE mismatch at orig_id {oid}: cpu={} gpu={}",
            cpu_s0.potential_energies[c_idx],
            gpu_s0.potential_energies[g_idx]
        );
    }

    cpu.step(steps);
    gpu.step(steps);

    let cpu_snap = cpu.snapshot();
    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot");
    let cpu_stats = cpu.stats();
    let gpu_stats = gpu.readback_stats().expect("GPU stats");

    let n = cpu_snap.len();
    // Map CPU snapshot by orig_id (CpuSimulation keeps cell-sorted order)
    let mut cpu_by_orig = vec![0usize; n];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }

    let mut max_pos_err = 0.0f32;
    let mut max_unwrapped_err = 0.0f32;
    for g_idx in 0..n {
        let oid = gpu_snap.orig_ids[g_idx] as usize;
        let c_idx = cpu_by_orig[oid];
        let delta = cpu_snap.min_image_delta(cpu_snap.positions[c_idx], gpu_snap.positions[g_idx]);
        let err = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        assert!(
            err.is_finite(),
            "Non-finite position delta at orig_id {oid}"
        );
        max_pos_err = max_pos_err.max(err);

        let cu = cpu_snap.unwrapped_positions[c_idx];
        let gu = gpu_snap.unwrapped_positions[g_idx];
        let udx = cu[0] - gu[0];
        let udy = cu[1] - gu[1];
        let udz = cu[2] - gu[2];
        let uerr = (udx * udx + udy * udy + udz * udz).sqrt();
        assert!(
            uerr.is_finite(),
            "Non-finite unwrapped position delta at orig_id {oid}"
        );
        max_unwrapped_err = max_unwrapped_err.max(uerr);
    }
    assert!(
        max_pos_err < pos_tol,
        "Max position error {max_pos_err} exceeded tol {pos_tol} after {steps} steps"
    );
    assert!(
        max_unwrapped_err < pos_tol,
        "Max unwrapped position error {max_unwrapped_err} exceeded tol {pos_tol} after {steps} steps"
    );

    let virial_err = (cpu_stats.sum_virial - gpu_stats.sum_virial).abs();
    assert!(
        virial_err <= 1e-2 + energy_tol * cpu_stats.sum_virial.abs().max(1.0),
        "Virial mismatch: cpu={} gpu={}",
        cpu_stats.sum_virial,
        gpu_stats.sum_virial
    );
    let ke_err = (cpu_stats.sum_ke - gpu_stats.sum_ke).abs();
    let pe_err = (cpu_stats.sum_pe - gpu_stats.sum_pe).abs();
    assert!(
        ke_err <= energy_tol * cpu_stats.sum_ke.abs().max(1.0),
        "KE mismatch: cpu={} gpu={}",
        cpu_stats.sum_ke,
        gpu_stats.sum_ke
    );
    assert!(
        pe_err <= energy_tol * cpu_stats.sum_pe.abs().max(1.0),
        "PE mismatch: cpu={} gpu={}",
        cpu_stats.sum_pe,
        gpu_stats.sum_pe
    );
}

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
fn gpu_vs_cpu_parity_dense_stillinger_weber_over_32_neighbors() {
    let dense_sw_yaml = r#"
simulation:
  count: 48
  minGridSize: 4.5
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.2
  size: { width: 5.2, height: 5.2, depth: 5.2 }
particles:
  Si: { color: "f59e0b", radius: 0.05, distribution: 1 }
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
"#;
    // Confirm the test geometry genuinely exceeds the 32-neighbor fast-path cache
    let cfg = parse_yaml_config(dense_sw_yaml).unwrap();
    let cpu_check = CpuSimulation::new(&cfg, 4242);
    let snap = cpu_check.snapshot();
    let r_cut = 1.80 * 2.0951f32;
    let mut max_neighbors = 0usize;
    for i in 0..snap.len() {
        let mut count_i = 0usize;
        for j in 0..snap.len() {
            if i == j {
                continue;
            }
            let d = snap.min_image_delta(snap.positions[i], snap.positions[j]);
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r > 1e-5 && r < r_cut {
                count_i += 1;
            }
        }
        max_neighbors = max_neighbors.max(count_i);
    }
    assert!(
        max_neighbors > 32,
        "Expected > 32 in-cutoff SW neighbors to exercise GPU fallback, got {max_neighbors}"
    );

    compare_gpu_vs_cpu_parity(dense_sw_yaml, 8, 4242, 5e-3, 5e-3);
}

#[test]
fn unequal_mass_reaction_threshold_and_product_state() {
    let template = r#"
simulation:
  count: 0
  dT: 0.001
  conversionRate: 1
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff4444", mass: 2, distribution: 1 }
  B: { color: "44ff44", mass: 8, distribution: 1 }
  C: { color: "4444ff", mass: 4, distribution: 1 }
interactions:
  gravity:
    C: { fx: 3, fy: 0, fz: 0 }
reactions:
  - { reactants: [A, B], products: [C, C], cutoff: 4, probability: 1, energyBarrier: BARRIER }
"#;
    for (barrier, reacts) in [(2, true), (4, false)] {
        let cfg = parse_yaml_config(&template.replace("BARRIER", &barrier.to_string())).unwrap();
        let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
        gpu.spawn_particle(0, [10., 10., 0.], [1., 0., 0.]);
        gpu.spawn_particle(1, [12., 10., 0.], [-1., 0., 0.]);
        gpu.step(1);
        let snap = gpu.readback_snapshot().unwrap();
        let stats = gpu.readback_stats().unwrap();
        if reacts {
            assert_eq!(snap.types, [2, 2]);
            assert!(snap.forces.iter().all(|f| f[0] > 0.0));
            assert!((stats.sum_ke - 4.0).abs() < 1e-5);
        } else {
            assert_eq!(snap.types, [0, 1]);
            assert!((stats.sum_ke - 5.0).abs() < 1e-5);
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
fn gpu_vs_cpu_parity_reactions_and_convert_to_mutual_exclusion() {
    let yaml = r#"
simulation:
  count: 8
  minGridSize: 8.0
  dT: 0.001
  maxVelocity: 5.0
  maxForce: 100.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  conversionRate: 1
  initTemperature: 0.0
  size: { width: 8, height: 8, depth: 8 }
particles:
  A: { color: "ff5533", radius: 0.5, distribution: 1 }
  B:
    color: "38bdf8"
    radius: 0.5
    distribution: 0
    convertTo: { type: C, chance: 1.0 }
  C: { color: "22c55e", radius: 0.5, distribution: 0 }
reactions:
  - { reactants: [A, A], products: [B, B], cutoff: 12.0, probability: 1.0 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut cpu = CpuSimulation::new(&cfg, 101);
    let mut gpu = GpuSimulation::new_headless(&cfg, 101).unwrap();

    // Step 1: A + A -> B + B claims all 8 particles; convertTo (B -> C, chance=1.0) must NOT fire in the same step
    cpu.step(1);
    gpu.step(1);
    let cpu_s1 = cpu.snapshot();
    let gpu_s1 = gpu.readback_snapshot().expect("GPU snapshot readback");
    let count_type = |types: &[u32], tid: u32| types.iter().filter(|&&t| t == tid).count();
    assert_eq!(count_type(&cpu_s1.types, 0), 0, "CPU step 1: A count");
    assert_eq!(count_type(&cpu_s1.types, 1), 8, "CPU step 1: B count");
    assert_eq!(count_type(&cpu_s1.types, 2), 0, "CPU step 1: C count");
    assert_eq!(count_type(&gpu_s1.types, 0), 0, "GPU step 1: A count");
    assert_eq!(count_type(&gpu_s1.types, 1), 8, "GPU step 1: B count");
    assert_eq!(count_type(&gpu_s1.types, 2), 0, "GPU step 1: C count");

    // Step 2: Now all 8 particles are unclaimed B, so convertTo turns them all into C on both backends
    cpu.step(1);
    gpu.step(1);
    let cpu_s2 = cpu.snapshot();
    let gpu_s2 = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(count_type(&cpu_s2.types, 2), 8, "CPU step 2: C count");
    assert_eq!(count_type(&gpu_s2.types, 2), 8, "GPU step 2: C count");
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
fn gpu_vs_cpu_parity_tersoff_and_stillinger_weber() {
    let tersoff_yaml = r#"
simulation:
  count: 60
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
  initTemperature: 0.3
  size: { width: 32, height: 32, depth: 32 }
particles:
  Si: { color: "38bdf8", radius: 1.1, distribution: 1 }
interactions:
  tersoff_simple:
    Si-Si: { beta: 0.33675, n: 22.956, A: 3264.7, B: 95.373, lambda1: 3.2394, lambda2: 1.3258 }
"#;
    compare_gpu_vs_cpu_parity(tersoff_yaml, 25, 55, 5e-3, 5e-3);

    let sw_yaml = r#"
simulation:
  count: 48
  minGridSize: 4.5
  dT: 0.002
  maxVelocity: 8.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.3
  size: { width: 16, height: 16, depth: 16 }
particles:
  Si: { color: "f59e0b", radius: 0.95, distribution: 1 }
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
"#;
    compare_gpu_vs_cpu_parity(sw_yaml, 20, 88, 5e-3, 5e-3);
}

#[test]
fn periodic_wrapping_and_unwrapped_msd_continuity() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.05
  maxVelocity: 20.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let oid = gpu.spawn_particle(0, [19.0, 10.0, 0.0], [5.0, 0.0, 0.0]);
    assert_eq!(oid, 0);
    gpu.step(20); // Moves +5.0 total in X -> crosses x=20 boundary!
    let snap = gpu.readback_snapshot().expect("wrapped snapshot");
    assert_eq!(snap.len(), 1);
    assert!(
        snap.positions[0][0] >= 0.0 && snap.positions[0][0] < 20.0,
        "wrapped x={}",
        snap.positions[0][0]
    );
    assert!(
        (snap.positions[0][0] - 4.0).abs() < 1e-3,
        "expected wrapped x~4.0, got {}",
        snap.positions[0][0]
    );
    assert!(
        (snap.unwrapped_positions[0][0] - 24.0).abs() < 1e-3,
        "expected unwrapped x~24.0, got {}",
        snap.unwrapped_positions[0][0]
    );
}

#[test]
fn reflect_boundary_unwrapped_positions_match_positions_and_cpu() {
    let single_yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.05
  maxVelocity: 20.0
  threeDimensions: false
  boundary: reflect
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(single_yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let oid = gpu.spawn_particle(0, [19.1, 10.0, 0.0], [5.0, 0.0, 0.0]);
    assert_eq!(oid, 0);
    gpu.step(20); // Travels +5.0 -> overshoots and reflects off x=20 wall to x=15.9
    let snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(snap.len(), 1);
    assert!(
        (snap.positions[0][0] - 15.9).abs() < 1e-3,
        "expected reflected x~15.9, got {}",
        snap.positions[0][0]
    );
    assert!(
        snap.velocities[0][0] < 0.0,
        "expected reflected vx < 0, got {}",
        snap.velocities[0][0]
    );
    for d in 0..3 {
        assert!(
            (snap.unwrapped_positions[0][d] - snap.positions[0][d]).abs() < 1e-5,
            "Reflect unwrapped[{d}]={} != pos[{d}]={}",
            snap.unwrapped_positions[0][d],
            snap.positions[0][d]
        );
    }
    assert_eq!(snap.unwrapped_positions[0][2], 0.0);

    // Multi-particle Reflect CPU-GPU parity with wall collisions
    let parity_yaml = r#"
simulation:
  count: 16
  minGridSize: 10.0
  dT: 0.02
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: reflect
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 6.0
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 0.8, distribution: 1 }
interactions:
  gravity:
    A: { fx: 15.0, fy: -10.0, fz: 0.0 }
"#;
    let pcfg = parse_yaml_config(parity_yaml).unwrap();
    let mut cpu = CpuSimulation::new(&pcfg, 42);
    let mut gpu = GpuSimulation::new_headless(&pcfg, 42).unwrap();
    cpu.step(60);
    gpu.step(60);

    let cpu_snap = cpu.snapshot();
    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(cpu_snap.len(), gpu_snap.len());

    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }

    for g_idx in 0..gpu_snap.len() {
        let oid = gpu_snap.orig_ids[g_idx] as usize;
        let c_idx = cpu_by_orig[oid];
        for d in 0..3 {
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - gpu_snap.positions[g_idx][d]).abs()
                    < 1e-5,
                "GPU Reflect unwrapped != pos at orig_id {oid} axis {d}: unwrapped={} pos={}",
                gpu_snap.unwrapped_positions[g_idx][d],
                gpu_snap.positions[g_idx][d]
            );
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - cpu_snap.unwrapped_positions[c_idx][d])
                    .abs()
                    < 5e-3,
                "Reflect unwrapped CPU-GPU mismatch at orig_id {oid} axis {d}: cpu={} gpu={}",
                cpu_snap.unwrapped_positions[c_idx][d],
                gpu_snap.unwrapped_positions[g_idx][d]
            );
        }
        assert_eq!(gpu_snap.unwrapped_positions[g_idx][2], 0.0);
    }
}

#[test]
fn soft_wall_boundary_unwrapped_positions_match_positions_and_cpu() {
    let single_yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.05
  maxVelocity: 25.0
  threeDimensions: false
  boundary: softWall
  wallSigma: 0.5
  wallEpsilon: 0.0
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(single_yaml).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let oid = gpu.spawn_particle(0, [19.0, 10.0, 0.0], [10.0, 0.0, 0.0]);
    assert_eq!(oid, 0);
    gpu.step(20); // High velocity drives particle past x=20 -> clamped at box bound
    let snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(snap.len(), 1);
    assert!(
        snap.positions[0][0] >= 19.99 && snap.positions[0][0] < 20.0,
        "expected clamped x near 20.0, got {}",
        snap.positions[0][0]
    );
    for d in 0..3 {
        assert!(
            (snap.unwrapped_positions[0][d] - snap.positions[0][d]).abs() < 1e-5,
            "SoftWall unwrapped[{d}]={} != pos[{d}]={}",
            snap.unwrapped_positions[0][d],
            snap.positions[0][d]
        );
    }
    assert_eq!(snap.unwrapped_positions[0][2], 0.0);

    // Multi-particle SoftWall CPU-GPU parity with high velocity pushing into clamping bounds
    let parity_yaml = r#"
simulation:
  count: 16
  minGridSize: 10.0
  dT: 0.02
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: softWall
  wallSigma: 0.5
  wallEpsilon: 0.0
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 4.0
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 0.8, distribution: 1 }
interactions:
  gravity:
    A: { fx: 30.0, fy: 0.0, fz: 0.0 }
"#;
    let pcfg = parse_yaml_config(parity_yaml).unwrap();
    let mut cpu = CpuSimulation::new(&pcfg, 99);
    let mut gpu = GpuSimulation::new_headless(&pcfg, 99).unwrap();
    cpu.step(50);
    gpu.step(50);

    let cpu_snap = cpu.snapshot();
    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(cpu_snap.len(), gpu_snap.len());

    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }

    for g_idx in 0..gpu_snap.len() {
        let oid = gpu_snap.orig_ids[g_idx] as usize;
        let c_idx = cpu_by_orig[oid];
        for d in 0..3 {
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - gpu_snap.positions[g_idx][d]).abs()
                    < 1e-5,
                "GPU SoftWall unwrapped != pos at orig_id {oid} axis {d}: unwrapped={} pos={}",
                gpu_snap.unwrapped_positions[g_idx][d],
                gpu_snap.positions[g_idx][d]
            );
            assert!(
                (gpu_snap.unwrapped_positions[g_idx][d] - cpu_snap.unwrapped_positions[c_idx][d])
                    .abs()
                    < 5e-3,
                "SoftWall unwrapped CPU-GPU mismatch at orig_id {oid} axis {d}: cpu={} gpu={}",
                cpu_snap.unwrapped_positions[c_idx][d],
                gpu_snap.unwrapped_positions[g_idx][d]
            );
        }
        assert_eq!(gpu_snap.unwrapped_positions[g_idx][2], 0.0);
    }
}

#[test]
fn reactions_and_metadata_uploads_work() {
    let yaml = find_preset("09_catalytic_reaction").unwrap().yaml;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 17).unwrap();
    let initial_a = gpu
        .readback_snapshot()
        .expect("initial reaction snapshot")
        .types
        .iter()
        .filter(|&&t| t == 0)
        .count();
    gpu.step(100);
    let snap = gpu.readback_snapshot().expect("post-reaction snapshot");
    let final_b = snap.types.iter().filter(|&&t| t == 1).count();
    assert!(
        initial_a > 0 && final_b > 0,
        "Expected catalytic reactions A+C->B+C to produce species B (initial_a={initial_a}, final_b={final_b})"
    );

    // Upload cluster IDs & order parameters indexed by orig_id
    let n = snap.len();
    let clusters: Vec<i32> = (0..n).map(|i| if i % 2 == 0 { 3 } else { -1 }).collect();
    let orders: Vec<f32> = (0..n).map(|i| i as f32 / n as f32).collect();
    gpu.upload_clusters(&clusters);
    gpu.upload_order_params(&orders);
    let snap2 = gpu.readback_snapshot().expect("cluster snapshot");
    let cids = snap2.cluster_ids.expect("cluster_ids populated");
    assert_eq!(cids[0], 3);
    assert_eq!(cids[1], u32::MAX);

    // Live overrides + brush
    let mut ov = RuntimeOverrides::default();
    ov.sim.boundary = Some(BoundaryMode::SoftWall);
    ov.sim.integrator = Some(IntegratorMode::Langevin);
    ov.sim.thermostat = Some(ThermostatMode::Langevin);
    gpu.update_overrides(&ov).unwrap();
    gpu.set_brush(BrushState {
        mode: BrushMode::Attract,
        position: [70.0, 70.0, 0.0],
        direction: [0.0, 0.0, 1.0],
        radius: 25.0,
        strength: 4.0,
    });
    gpu.step(10);
}

#[test]
fn headless_render_to_png_produces_valid_non_black_image() {
    let yaml = include_str!("../../../tests/fixtures/water_hexagonal_ice.yml");
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).unwrap()).unwrap();
    let mut gpu = GpuSimulation::new_headless(&cfg, 42).unwrap();
    gpu.step(150);

    let mut renderer = SceneRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let mut cam = Camera3D::for_box(box_arr, cfg.simulation.three_dimensions);
    cam.apply_preset(CameraPreset::Iso, box_arr, true);

    let out_path: PathBuf = std::env::temp_dir().join("hive_gpu_test_water.png");
    let _ = std::fs::remove_file(&out_path);

    let visual = VisualOptions {
        color_mode: ColorMode::Type,
        colormap: Colormap::Inferno,
        show_bonds: true,
        show_box: true,
        show_grid: true,
        show_hidden_sites: true,
        show_trails: true,
        trail_length: 8,
        selected_orig_id: Some(0),
        brush_preview: Some(BrushPreview {
            active: true,
            mode: BrushMode::Attract,
            position: [24.0, 24.0, 24.0],
            radius: 10.0,
            strength: 2.0,
        }),
        ..Default::default()
    };

    renderer
        .render_to_png(&mut gpu, &cam, &visual, 640, 480, &out_path)
        .expect("render_to_png");

    let img = image::open(&out_path).expect("valid PNG").to_rgba8();
    assert_eq!(img.width(), 640);
    assert_eq!(img.height(), 480);

    // Verify rendered pixels differ meaningfully from background
    let bg = visual.background_color;
    let bg_r = (bg[0] * 255.0) as i32;
    let bg_g = (bg[1] * 255.0) as i32;
    let bg_b = (bg[2] * 255.0) as i32;
    let mut non_bg_pixels = 0usize;
    let mut bright_pixels = 0usize;
    for p in img.pixels() {
        let diff =
            (p[0] as i32 - bg_r).abs() + (p[1] as i32 - bg_g).abs() + (p[2] as i32 - bg_b).abs();
        if diff > 30 {
            non_bg_pixels += 1;
        }
        if p[0] > 120 || p[1] > 120 || p[2] > 120 {
            bright_pixels += 1;
        }
    }
    assert!(
        non_bg_pixels > 5_000 && bright_pixels > 500,
        "Rendered PNG appears blank/dark (non_bg={non_bg_pixels}, bright={bright_pixels})"
    );

    // Exercise all 7 color modes and all 6 colormaps in ortho + perspective
    let snap = gpu.readback_snapshot().expect("render snapshot");
    let order: Vec<f32> = vec![0.75; snap.len()];
    let clusters: Vec<i32> = (0..snap.len()).map(|i| (i % 5) as i32).collect();
    gpu.upload_order_params(&order);
    gpu.upload_clusters(&clusters);

    let dev = gpu.device().clone();
    let q = gpu.queue().clone();
    for (idx, &cmode) in ColorMode::ALL.iter().enumerate() {
        let cmap = Colormap::ALL[idx % Colormap::ALL.len()];
        let v = VisualOptions {
            color_mode: cmode,
            colormap: cmap,
            show_bonds: idx % 2 == 0,
            ..Default::default()
        };
        cam.orthographic = idx % 2 == 1;
        let mut enc = dev.create_command_encoder(&Default::default());
        renderer.render_to_offscreen(OffscreenRenderContext {
            device: &dev,
            queue: &q,
            encoder: &mut enc,
            sim: &mut gpu,
            camera: &cam,
            visual: &v,
            width: 320,
            height: 240,
        });
        q.submit(Some(enc.finish()));
    }
    let _ = gpu.device().poll(wgpu::PollType::wait_indefinitely());

    let _ = std::fs::remove_file(&out_path);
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
fn periodic_boundary_cell_forces_and_tersoff_local_counts() {
    // 1) Pairwise LJ across cell (0,0,0) and cell (n-1,n-1,n-1) in 3D
    let lj_yaml = r#"
simulation:
  count: 0
  minGridSize: 8.0
  dT: 0.0001
  maxVelocity: 50.0
  maxForce: 50000.0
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
    let lj_cfg = parse_yaml_config(lj_yaml).unwrap();
    let mut lj_gpu = GpuSimulation::new_headless(&lj_cfg, 1).unwrap();
    lj_gpu.spawn_particle(0, [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]);
    lj_gpu.spawn_particle(0, [39.5, 39.5, 39.5], [0.0, 0.0, 0.0]);
    lj_gpu.step(1);
    let lj_snap = lj_gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(lj_snap.len(), 2);
    for d in 0..3 {
        let f0 = lj_snap.forces[0][d];
        let f1 = lj_snap.forces[1][d];
        assert!(
            f0 > 1.0,
            "Expected repulsive force across cell 0 / cell n-1 on axis {d}, got f0={f0}"
        );
        assert!(
            (f0 + f1).abs() < 1e-3 * f0.abs().max(1.0),
            "Expected Newton's 3rd law symmetry on axis {d}: f0={f0}, f1={f1}"
        );
    }

    // 2) Small periodic grid edge case: nx = 2, ny = 1, nz = 1
    let small_grid_yaml = r#"
simulation:
  count: 0
  minGridSize: 8.0
  dT: 0.0001
  maxVelocity: 50.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 8, depth: 8 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    let sg_cfg = parse_yaml_config(small_grid_yaml).unwrap();
    let mut sg_gpu = GpuSimulation::new_headless(&sg_cfg, 2).unwrap();
    sg_gpu.spawn_particle(0, [0.5, 4.0, 4.0], [0.0, 0.0, 0.0]);
    sg_gpu.spawn_particle(0, [15.5, 4.0, 4.0], [0.0, 0.0, 0.0]);
    sg_gpu.step(1);
    let sg_snap = sg_gpu.readback_snapshot().expect("GPU snapshot readback");
    assert!(
        sg_snap.forces[0][0] > 1.0,
        "Expected repulsive x-force on small periodic grid (nx=2, ny=1, nz=1), got {}",
        sg_snap.forces[0][0]
    );
    assert!(
        (sg_snap.forces[0][0] + sg_snap.forces[1][0]).abs() < 1e-2,
        "Expected equal and opposite x-forces: f0={}, f1={}",
        sg_snap.forces[0][0],
        sg_snap.forces[1][0]
    );

    // 3) Stillinger-Weber 3-body apex/arm loops across cell 0 and cell n-1
    let sw_yaml = r#"
simulation:
  count: 0
  minGridSize: 5.0
  dT: 0.0001
  maxVelocity: 20.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  Si: { color: "f59e0b", radius: 0.95, distribution: 1 }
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
"#;
    let sw_cfg = parse_yaml_config(sw_yaml).unwrap();
    let mut sw_gpu = GpuSimulation::new_headless(&sw_cfg, 3).unwrap();
    sw_gpu.spawn_particle(0, [0.5, 0.5, 0.5], [0.0, 0.0, 0.0]);
    sw_gpu.spawn_particle(0, [18.8, 0.5, 0.5], [0.0, 0.0, 0.0]);
    sw_gpu.spawn_particle(0, [0.5, 18.8, 0.5], [0.0, 0.0, 0.0]);
    sw_gpu.step(1);
    let sw_snap = sw_gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(sw_snap.len(), 3);
    for d in 0..3 {
        let sum_f = sw_snap.forces[0][d] + sw_snap.forces[1][d] + sw_snap.forces[2][d];
        let scale = sw_snap.forces[0][d]
            .abs()
            .max(sw_snap.forces[1][d].abs())
            .max(sw_snap.forces[2][d].abs())
            .max(1.0);
        assert!(
            sum_f.abs() < 1e-3 * scale,
            "SW net force on axis {d} should cancel across periodic boundary: {:?}, sum={sum_f}",
            sw_snap.forces
        );
    }
    assert!(
        sw_snap.forces[0][0].abs() > 0.1 && sw_snap.forces[0][1].abs() > 0.1,
        "SW apex in cell 0 should feel non-zero forces from arms in cell n-1: {:?}",
        sw_snap.forces[0]
    );

    // 4) Tersoff local_count across cell 0 and cell n-1
    let tersoff_yaml = r#"
simulation:
  count: 0
  minGridSize: 6.0
  dT: 0.0001
  maxVelocity: 20.0
  maxForce: 50000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  cutoffR: 3.0
  cutoffD: 0.2
  size: { width: 30, height: 30, depth: 30 }
particles:
  Si: { color: "38bdf8", radius: 1.1, distribution: 1 }
interactions:
  tersoff_simple:
    Si-Si: { beta: 0.33675, n: 22.956, A: 3264.7, B: 95.373, lambda1: 3.2394, lambda2: 1.3258 }
"#;
    let tersoff_cfg = parse_yaml_config(tersoff_yaml).unwrap();
    let mut tersoff_gpu = GpuSimulation::new_headless(&tersoff_cfg, 4).unwrap();
    tersoff_gpu.spawn_particle(0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]);
    tersoff_gpu.spawn_particle(0, [29.5, 29.5, 0.0], [0.0, 0.0, 0.0]);
    tersoff_gpu.step(1);
    let t_snap = tersoff_gpu
        .readback_snapshot()
        .expect("GPU snapshot readback");
    assert!(
        (t_snap.local_counts[0] - 1.0).abs() < 1e-4 && (t_snap.local_counts[1] - 1.0).abs() < 1e-4,
        "Expected symmetric Tersoff local_counts ~1.0 across cell 0 and cell n-1, got {:?}",
        t_snap.local_counts
    );
    for d in 0..2 {
        assert!(
            (t_snap.forces[0][d] + t_snap.forces[1][d]).abs()
                < 1e-3 * t_snap.forces[0][d].abs().max(1.0),
            "Expected symmetric Tersoff forces on axis {d}: f0={}, f1={}",
            t_snap.forces[0][d],
            t_snap.forces[1][d]
        );
    }
}

#[test]
fn periodic_boundary_cell_reactions_and_bond_extraction() {
    // 1) Pair reaction across cell (0,0) and cell (n-1,n-1):
    // Particle 0 (A) is sorted into cell 0 (index 0) and particle 1 (C) into cell n-1 (index 1).
    // Because reactions.wgsl enforces j > id, only cell 0 wrapping to cell n-1 can trigger A+C->B+C.
    let rxn_yaml = r#"
simulation:
  count: 0
  minGridSize: 6.0
  dT: 0.0001
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  conversionRate: 1
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "ff4444", radius: 1.0, distribution: 1 }
  B: { color: "44ff44", radius: 1.0, distribution: 1 }
  C: { color: "4444ff", radius: 1.0, distribution: 1 }
reactions:
  - reactants: ["A", "C"]
    products: ["B", "C"]
    cutoff: 3.0
    probability: 1.0
    energy_barrier: 0.0
"#;
    let rxn_cfg = parse_yaml_config(rxn_yaml).unwrap();
    let mut rxn_gpu = GpuSimulation::new_headless(&rxn_cfg, 10).unwrap();
    rxn_gpu.spawn_particle(0, [0.5, 0.5, 0.0], [0.0, 0.0, 0.0]);
    rxn_gpu.spawn_particle(2, [29.5, 29.5, 0.0], [0.0, 0.0, 0.0]);
    rxn_gpu.step(1);
    let rxn_snap = rxn_gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(
        rxn_snap.types,
        vec![1, 2],
        "Expected A in cell 0 to react with C in cell n-1 to produce B"
    );

    // 2) Bond extraction + Neighbors local_count with particles in cell 0 and cell n-1
    let bond_yaml = r#"
simulation:
  count: 0
  minGridSize: 6.0
  dT: 0.0001
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  cutoffR: 3.0
  cutoffD: 0.2
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
bond_rules:
  - pair: "A-A"
    cutoff: 3.0
    style: solid
"#;
    let bond_cfg = parse_yaml_config(bond_yaml).unwrap();
    let mut bond_gpu = GpuSimulation::new_headless(&bond_cfg, 11).unwrap();
    bond_gpu.spawn_particle(0, [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]);
    bond_gpu.spawn_particle(0, [2.5, 1.0, 0.0], [0.0, 0.0, 0.0]);
    bond_gpu.spawn_particle(0, [29.5, 1.0, 0.0], [0.0, 0.0, 0.0]);

    let mut renderer = SceneRenderer::new(bond_gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let box_arr = bond_cfg.simulation.size.as_array(false);
    let cam = Camera3D::for_box(box_arr, false);
    let visual = VisualOptions {
        color_mode: ColorMode::Neighbors,
        show_bonds: true,
        ..Default::default()
    };
    let dev = bond_gpu.device().clone();
    let q = bond_gpu.queue().clone();
    let mut enc = dev.create_command_encoder(&Default::default());
    renderer.render_to_offscreen(OffscreenRenderContext {
        device: &dev,
        queue: &q,
        encoder: &mut enc,
        sim: &mut bond_gpu,
        camera: &cam,
        visual: &visual,
        width: 160,
        height: 120,
    });
    q.submit(Some(enc.finish()));
    let _ = bond_gpu.device().poll(wgpu::PollType::wait_indefinitely());

    let bond_snap = bond_gpu.readback_snapshot().expect("GPU snapshot readback");
    assert!(
        (bond_snap.local_counts[0] - 2.0).abs() < 1e-4,
        "Particle 0 in cell 0 should count both cell 0 neighbor and cell n-1 neighbor, got {}",
        bond_snap.local_counts[0]
    );
}

#[test]
fn snapshot_upload_matches_cpu_and_renders_png() {
    let yaml = include_str!("../../../tests/fixtures/water_hexagonal_ice.yml");
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut cpu = CpuSimulation::new(&cfg, 42);
    cpu.step(60);
    let cpu_snap = cpu.snapshot();
    assert_eq!(cpu_snap.step, 60);

    let mut gpu =
        GpuSimulation::new_headless_from_snapshot(&cfg, &cpu_snap).expect("snapshot GPU init");
    assert_eq!(gpu.step_count(), cpu_snap.step);
    assert_eq!(gpu.sim_time(), cpu_snap.sim_time);
    assert_eq!(gpu.particle_count() as usize, cpu_snap.len());

    let cpu_stats = cpu.stats();
    let check_upload_stats = |gpu: &GpuSimulation| {
        let stats = gpu.readback_stats().unwrap();
        for (actual, expected) in [
            (stats.sum_v2, cpu_stats.sum_v2),
            (stats.sum_ke, cpu_stats.sum_ke),
            (stats.sum_pe, cpu_stats.sum_pe),
        ] {
            assert!((actual - expected).abs() < 1e-4 * expected.abs().max(1.0));
        }
        assert_eq!(stats.sum_virial, 0.0);
    };
    check_upload_stats(&gpu);
    gpu.step(1);
    gpu.upload_snapshot(&cpu_snap).unwrap();
    check_upload_stats(&gpu);

    let gpu_snap = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(gpu_snap.step, cpu_snap.step);
    assert_eq!(gpu_snap.sim_time, cpu_snap.sim_time);
    assert_eq!(gpu_snap.len(), cpu_snap.len());

    let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
    for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
        cpu_by_orig[oid as usize] = idx;
    }
    for g_idx in 0..gpu_snap.len() {
        let oid = gpu_snap.orig_ids[g_idx];
        let c_idx = cpu_by_orig[oid as usize];
        assert_eq!(gpu_snap.positions[g_idx], cpu_snap.positions[c_idx]);
        assert_eq!(gpu_snap.velocities[g_idx], cpu_snap.velocities[c_idx]);
        assert_eq!(gpu_snap.forces[g_idx], cpu_snap.forces[c_idx]);
        assert_eq!(
            gpu_snap.potential_energies[g_idx],
            cpu_snap.potential_energies[c_idx]
        );
        assert_eq!(
            gpu_snap.unwrapped_positions[g_idx],
            cpu_snap.unwrapped_positions[c_idx]
        );
        assert_eq!(gpu_snap.types[g_idx], cpu_snap.types[c_idx]);
    }

    let mut renderer = SceneRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let mut cam = Camera3D::for_box(box_arr, cfg.simulation.three_dimensions);
    cam.apply_preset(CameraPreset::Iso, box_arr, true);

    let out_path: PathBuf = std::env::temp_dir().join("hive_gpu_test_snapshot_water.png");
    let _ = std::fs::remove_file(&out_path);

    let visual = VisualOptions {
        color_mode: ColorMode::Type,
        show_bonds: true,
        show_box: true,
        fog_strength: 0.14,
        ..Default::default()
    };
    renderer
        .render_to_png(&mut gpu, &cam, &visual, 640, 480, &out_path)
        .expect("render_to_png from snapshot");

    let img = image::open(&out_path).expect("valid PNG").to_rgba8();
    assert_eq!(img.width(), 640);
    assert_eq!(img.height(), 480);

    let bg = visual.background_color;
    let bg_r = (bg[0] * 255.0) as i32;
    let bg_g = (bg[1] * 255.0) as i32;
    let bg_b = (bg[2] * 255.0) as i32;
    let mut non_bg_pixels = 0usize;
    let mut bright_pixels = 0usize;
    for p in img.pixels() {
        let diff =
            (p[0] as i32 - bg_r).abs() + (p[1] as i32 - bg_g).abs() + (p[2] as i32 - bg_b).abs();
        if diff > 30 {
            non_bg_pixels += 1;
        }
        if p[0] > 120 || p[1] > 120 || p[2] > 120 {
            bright_pixels += 1;
        }
    }
    assert!(
        non_bg_pixels > 5_000 && bright_pixels > 500,
        "Snapshot-rendered PNG appears blank/dark (non_bg={non_bg_pixels}, bright={bright_pixels})"
    );
    let _ = std::fs::remove_file(&out_path);

    // Verify subsequent GPU stepping remains valid after snapshot load
    gpu.step(1);
    assert_eq!(gpu.step_count(), cpu_snap.step + 1);
    let stepped = gpu.readback_snapshot().expect("GPU snapshot readback");
    assert_eq!(stepped.len(), cpu_snap.len());
    assert!(stepped
        .positions
        .iter()
        .all(|p| p.iter().all(|v| v.is_finite())));

    // Verify zero-particle CPU snapshot renders cleanly
    let mut empty_cfg = cfg.clone();
    empty_cfg.simulation.count = 0;
    let empty_cpu = CpuSimulation::new(&empty_cfg, 1);
    let empty_snap = empty_cpu.snapshot();
    assert!(empty_snap.is_empty());

    let mut empty_gpu = GpuSimulation::new_headless_from_snapshot(&empty_cfg, &empty_snap)
        .expect("empty snapshot GPU init");
    let empty_path: PathBuf = std::env::temp_dir().join("hive_gpu_test_snapshot_empty.png");
    let _ = std::fs::remove_file(&empty_path);
    let mut empty_renderer =
        SceneRenderer::new(empty_gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    empty_renderer
        .render_to_png(&mut empty_gpu, &cam, &visual, 320, 240, &empty_path)
        .expect("render_to_png empty snapshot");
    let empty_img = image::open(&empty_path)
        .expect("valid empty PNG")
        .to_rgba8();
    assert_eq!(empty_img.width(), 320);
    assert_eq!(empty_img.height(), 240);
    let _ = std::fs::remove_file(&empty_path);
}

#[test]
fn snapshot_png_export_time_independent_of_cpu_steps() {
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
  initTemperature: 0.6
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let cam = Camera3D::for_box(box_arr, cfg.simulation.three_dimensions);
    let vis = VisualOptions::default();

    let mut cpu_short = CpuSimulation::new(&cfg, 7);
    cpu_short.step(10);
    let snap_short = cpu_short.snapshot();

    let mut cpu_long = CpuSimulation::new(&cfg, 7);
    cpu_long.step(400);
    let snap_long = cpu_long.snapshot();

    let out_short = std::env::temp_dir().join("hive_gpu_test_snap_short.png");
    let out_long = std::env::temp_dir().join("hive_gpu_test_snap_long.png");
    let _ = std::fs::remove_file(&out_short);
    let _ = std::fs::remove_file(&out_long);

    let t0 = std::time::Instant::now();
    let mut gpu_short =
        GpuSimulation::new_headless_from_snapshot(&cfg, &snap_short).expect("short snapshot init");
    let mut renderer_short =
        SceneRenderer::new(gpu_short.device(), wgpu::TextureFormat::Rgba8Unorm);
    renderer_short
        .render_to_png(&mut gpu_short, &cam, &vis, 256, 256, &out_short)
        .expect("short render");
    let short_dur = t0.elapsed();
    assert_eq!(gpu_short.step_count(), 10);

    let t1 = std::time::Instant::now();
    let mut gpu_long =
        GpuSimulation::new_headless_from_snapshot(&cfg, &snap_long).expect("long snapshot init");
    let mut renderer_long = SceneRenderer::new(gpu_long.device(), wgpu::TextureFormat::Rgba8Unorm);
    renderer_long
        .render_to_png(&mut gpu_long, &cam, &vis, 256, 256, &out_long)
        .expect("long render");
    let long_dur = t1.elapsed();
    assert_eq!(gpu_long.step_count(), 400);

    let _ = std::fs::remove_file(&out_short);
    let _ = std::fs::remove_file(&out_long);

    // 40x more CPU steps should not cause a proportional jump in snapshot upload + PNG export time.
    assert!(
        long_dur < short_dur * 5 + std::time::Duration::from_secs(2),
        "PNG export time grew unexpectedly with CPU steps: short={short_dur:?}, long={long_dur:?}"
    );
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
fn cpu_gpu_cell_binning_parity_non_cubic_periodic_boxes() {
    use hive_core::{AuxParticleGpu, ParticleGpu, SimUniformsGpu, SimulationConfig};
    use wgpu::util::DeviceExt;

    // Borrow headless device/queue from a minimal GpuSimulation
    let base_cfg = SimulationConfig::default();
    let gpu = GpuSimulation::new_headless(&base_cfg, 1).expect("GPU headless init");
    let device = gpu.device().clone();
    let queue = gpu.queue().clone();

    let shader_src = hive_gpu::shaders::SPATIAL_HASH;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("spatial_hash_parity_test"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("spatial_hash_parity_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("spatial_hash_parity_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let make_pipe = |entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipe_zero = make_pipe("zero_cells");
    let pipe_count = make_pipe("count_cells");
    let pipe_scatter = make_pipe("scatter_particles");

    let cases: &[([f32; 3], f32, bool)] = &[
        ([160.0, 113.0, 1.0], 12.0, false),
        ([24.0, 29.0, 33.0], 4.5, true),
        ([37.3, 19.7, 51.1], 6.4, true),
    ];

    for &(dims, min_grid, is_3d) in cases {
        let mut cfg = SimulationConfig::default();
        cfg.simulation.three_dimensions = is_3d;
        cfg.simulation.boundary = BoundaryMode::Periodic;
        cfg.simulation.size.width = dims[0];
        cfg.simulation.size.height = dims[1];
        cfg.simulation.size.depth = dims[2];
        cfg.simulation.min_grid_size = min_grid;

        let (cell_size, cells) = cfg.effective_grid();
        let total_cells = (cells[0] * cells[1] * cells[2]) as usize;

        let axis_samples = |len: f32, cw: f32, n: u32| -> Vec<f32> {
            let mut v = vec![
                -len,
                2.0 * len,
                -1e-3,
                -1e-7,
                0.0,
                1e-4,
                cw - 1e-3,
                cw + 1e-3,
                len - cw - 1e-3,
                len - cw + 1e-3,
                len - 1e-3,
                len - 1e-5,
                len,
                len + 1e-3,
            ];
            if n >= 2 {
                v.push((n - 1) as f32 * cw - 5e-4);
                v.push((n - 1) as f32 * cw + 5e-4);
            }
            v
        };
        let xs = axis_samples(dims[0], cell_size[0], cells[0]);
        let ys = axis_samples(dims[1], cell_size[1], cells[1]);
        let zs = if is_3d {
            axis_samples(dims[2], cell_size[2], cells[2])
        } else {
            vec![0.0]
        };

        let mut test_coords = Vec::new();
        for (ix, &x) in xs.iter().enumerate() {
            for (iy, &y) in ys.iter().enumerate() {
                let z = zs[(ix + iy) % zs.len()];
                test_coords.push([x, y, z]);
            }
        }
        if is_3d {
            for &z in &zs {
                test_coords.push([xs[0], ys[0], z]);
                test_coords.push([dims[0] - 1e-3, dims[1] - 1e-3, z]);
            }
        }

        cfg.simulation.count = test_coords.len() as u32;
        let uniforms: SimUniformsGpu = cfg.to_gpu_uniforms(0, 0);
        let n_particles = test_coords.len();
        let particles_src: Vec<ParticleGpu> = test_coords
            .iter()
            .enumerate()
            .map(|(i, &p)| ParticleGpu {
                pos_radius: [p[0], p[1], p[2], 1.0],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                force_pot: [0.0; 4],
                meta: [0, i as u32, u32::MAX, 0],
            })
            .collect();
        let aux_src = vec![AuxParticleGpu::default(); n_particles];

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let p_src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&particles_src),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let a_src_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&aux_src),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let cell_counts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cell_offsets_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cell_cursor_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let p_dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_particles * std::mem::size_of::<ParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let a_dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_particles * std::mem::size_of::<AuxParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: p_src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: a_src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: cell_offsets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cell_cursor_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: p_dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: a_dst_buf.as_entire_binding(),
                },
            ],
        });

        let counts_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (total_cells * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 1) zero_cells + count_cells
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&pipe_zero);
            pass.dispatch_workgroups((total_cells as u32).div_ceil(64), 1, 1);
            pass.set_pipeline(&pipe_count);
            pass.dispatch_workgroups((n_particles as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(
            &cell_counts_buf,
            0,
            &counts_read,
            0,
            (total_cells * 4) as u64,
        );
        queue.submit(Some(enc.finish()));
        let slice = counts_read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let counts: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range().unwrap()).to_vec();
        counts_read.unmap();

        let mut offsets = vec![0u32; total_cells];
        let mut running = 0u32;
        for c in 0..total_cells {
            offsets[c] = running;
            running += counts[c];
        }
        assert_eq!(running as usize, n_particles);
        queue.write_buffer(&cell_offsets_buf, 0, bytemuck::cast_slice(&offsets));

        // 2) scatter_particles
        let p_dst_read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n_particles * std::mem::size_of::<ParticleGpu>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc2 = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc2.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&pipe_scatter);
            pass.dispatch_workgroups((n_particles as u32).div_ceil(64), 1, 1);
        }
        enc2.copy_buffer_to_buffer(
            &p_dst_buf,
            0,
            &p_dst_read,
            0,
            (n_particles * std::mem::size_of::<ParticleGpu>()) as u64,
        );
        queue.submit(Some(enc2.finish()));
        let p_slice = p_dst_read.slice(..);
        let (tx2, rx2) = std::sync::mpsc::channel();
        p_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx2.send(r);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx2.recv().unwrap().unwrap();
        let scattered: Vec<ParticleGpu> =
            bytemuck::cast_slice(&p_slice.get_mapped_range().unwrap()).to_vec();
        p_dst_read.unmap();

        let mut gpu_cell_of = vec![usize::MAX; n_particles];
        for c in 0..total_cells {
            let start = offsets[c] as usize;
            let end = start + counts[c] as usize;
            for p in &scattered[start..end] {
                gpu_cell_of[p.meta[1] as usize] = c;
            }
        }

        for (i, &pos) in test_coords.iter().enumerate() {
            let cpu_cid = cfg.cell_index_for_pos(pos);
            let gpu_cid = gpu_cell_of[i];
            assert_eq!(
                cpu_cid, gpu_cid,
                "CPU/GPU cell binning mismatch for box={dims:?} is_3d={is_3d} pos={pos:?}: cpu={cpu_cid} gpu={gpu_cid}"
            );
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_non_divisible_periodic_2d_and_3d() {
    // Non-divisible 2D Morse periodic box (matches 01_morse_liquids geometry 160x160 / minGridSize=12.0)
    let morse_2d_yaml = r#"
simulation:
  count: 96
  minGridSize: 12.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.8
  size: { width: 160, height: 160, depth: 160 }
particles:
  A: { color: "38bdf8", radius: 1.35, distribution: 1 }
interactions:
  morse:
    A-A: { De: 1.5, a: 0.5, re: 3.5 }
"#;
    compare_gpu_vs_cpu_parity(morse_2d_yaml, 25, 101, 5e-3, 5e-3);

    // Non-divisible 3D Stillinger-Weber periodic box (matches 06_stillinger_weber_3d geometry 24^3 / minGridSize=4.5)
    let sw_3d_yaml = r#"
simulation:
  count: 48
  minGridSize: 4.5
  dT: 0.001
  maxVelocity: 20.0
  maxForce: 15000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size: { width: 24, height: 29, depth: 33 }
particles:
  Si: { color: "f59e0b", radius: 0.9, distribution: 1 }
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
"#;
    compare_gpu_vs_cpu_parity(sw_3d_yaml, 20, 202, 5e-3, 5e-3);
}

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
fn reflect_folds_multiple_wall_crossings_on_both_backends() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(
            r#"
simulation:
  count: 0
  dT: 0.5
  boundary: reflect
  maxVelocity: 100
  integrator: velocityVerlet
  thermostat: none
  size: { width: 10, height: 10 }
particles:
  A: { color: "ffffff", radius: 1, mass: 1, distribution: 1 }
"#,
        )
        .unwrap(),
    )
    .unwrap();

    // Initial position, velocity, reflected position, and reflected velocity.
    let cases = [
        (3.0, 4.0, 5.0, 4.0),
        (9.0, 6.0, 8.0, -6.0),
        (1.0, -6.0, 2.0, 6.0),
        (3.0, 92.0, 9.0, 92.0),
        (2.0, -62.0, 9.0, 62.0),
        (3.0, -68.0, 9.0, -68.0),
        (2.0, -84.0, 1e-5, 84.0),
        (2.0, 96.0, 10.0 - 1e-5, -96.0),
    ];
    let mut gpu = GpuSimulation::new_headless(&cfg, 1).unwrap();
    let mut particles = Vec::new();
    let mut aux = Vec::new();
    for (id, &(x, vx, _, _)) in cases.iter().enumerate() {
        gpu.spawn_particle(0, [x, 5.0, 0.0], [vx, 0.0, 0.0]);
        particles.push(ParticleGpu {
            pos_radius: [x, 5.0, 0.0, 1.0],
            vel_inv_mass: [vx, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [0, id as u32, u32::MAX, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [x, 5.0, 0.0, 0.0],
        });
    }
    let mut cpu = CpuSimulation::from_particles(&cfg, particles, aux, 1);
    cpu.step(1);
    gpu.step(1);
    for snap in [cpu.snapshot(), gpu.readback_snapshot().unwrap()] {
        assert_eq!(snap.len(), cases.len());
        for (i, &id) in snap.orig_ids.iter().enumerate() {
            let (_, _, expected_x, expected_vx) = cases[id as usize];
            assert!(
                (snap.positions[i][0] - expected_x).abs() < 1e-6,
                "position for {id}"
            );
            assert_eq!(snap.velocities[i][0], expected_vx, "velocity for {id}");
            assert_eq!(snap.unwrapped_positions[i], snap.positions[i]);
        }
    }
}

#[test]
fn gpu_vs_cpu_parity_conversion_rate_zero_disables_reactions_and_convert_to() {
    let base_yaml = r#"
simulation:
  count: 24
  minGridSize: 5.0
  dT: 0.001
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  conversionRate: 0
  size: { width: 12, height: 12 }
particles:
  A:
    color: "ff0000"
    radius: 1.0
    distribution: 1
    convertTo: { type: B, chance: 1.0 }
  B:
    color: "00ff00"
    radius: 1.0
    distribution: 1
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 8.0
    probability: 1.0
"#;

    // 1. YAML conversionRate: 0
    let cfg = ValidatedConfig::try_from(parse_yaml_config(base_yaml).unwrap()).unwrap();
    let mut cpu = CpuSimulation::new(&cfg, 77);
    let mut gpu = GpuSimulation::new_headless(&cfg, 77).unwrap();
    let init_a = cpu.snapshot().types.iter().filter(|&&t| t == 0).count();
    let init_b = cpu.snapshot().types.iter().filter(|&&t| t == 1).count();
    assert!(init_a > 0 && init_b > 0);

    cpu.step(10);
    gpu.step(10);
    for snap in [cpu.snapshot(), gpu.readback_snapshot().unwrap()] {
        assert_eq!(snap.types.iter().filter(|&&t| t == 0).count(), init_a);
        assert_eq!(snap.types.iter().filter(|&&t| t == 1).count(), init_b);
    }

    // 2. RuntimeOverrides setting simulation.conversionRate = 0 disables reactions on both backends
    let mut active_cfg = parse_yaml_config(base_yaml).unwrap();
    active_cfg.simulation.conversion_rate = 1;
    let active_cfg = ValidatedConfig::try_from(active_cfg).unwrap();
    let mut cpu2 = CpuSimulation::new(&active_cfg, 77);
    let mut gpu2 = GpuSimulation::new_headless(&active_cfg, 77).unwrap();
    let mut ov = RuntimeOverrides::default();
    ov.params.insert("simulation.conversionRate".into(), 0.0);
    cpu2.update_overrides(&ov).unwrap();
    gpu2.update_overrides(&ov).unwrap();

    cpu2.step(10);
    gpu2.step(10);
    for snap in [cpu2.snapshot(), gpu2.readback_snapshot().unwrap()] {
        assert_eq!(snap.types.iter().filter(|&&t| t == 0).count(), init_a);
        assert_eq!(snap.types.iter().filter(|&&t| t == 1).count(), init_b);
    }
}

#[test]
fn gpu_vs_cpu_parity_zero_probability_pair_reaction_never_fires() {
    use hive_core::potentials::{derive_rng_seed, rand_f32};
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let mut inv_mult = 1u32;
    for _ in 0..5 {
        inv_mult = inv_mult.wrapping_mul(2u32.wrapping_sub(747_796_405u32.wrapping_mul(inv_mult)));
    }
    assert_eq!(747_796_405u32.wrapping_mul(inv_mult), 1);
    let zero_hash_input = 0u32.wrapping_sub(2_891_336_453).wrapping_mul(inv_mult);
    assert_eq!(rand_f32(zero_hash_input), 0.0);
    let target_rng_seed = zero_hash_input ^ 1u32.wrapping_mul(1_664_525) ^ 747_796_405u32 ^ 1u32;
    let seed = u64::from(target_rng_seed ^ 0x9e37_79b9);
    assert_eq!(derive_rng_seed(seed), target_rng_seed);

    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(
            r#"
simulation:
  count: 0
  dT: 0.001
  minGridSize: 5
  size: { width: 20, height: 20 }
  conversionRate: 1
  thermostat: none
particles:
  A: { color: "ffffff", radius: 1, distribution: 1, mass: 1 }
  B: { color: "00ff00", radius: 1, distribution: 1, mass: 1 }
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 5.0
    probability: 0.0
"#,
        )
        .unwrap(),
    )
    .unwrap();

    let mut gpu = GpuSimulation::new_headless(&cfg, seed).unwrap();
    gpu.spawn_particle(0, [5.0, 5.0, 0.0], [0.0, 0.0, 0.0]);
    gpu.spawn_particle(1, [6.0, 5.0, 0.0], [0.0, 0.0, 0.0]);
    let particles = vec![
        ParticleGpu {
            pos_radius: [5.0, 5.0, 0.0, 1.0],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [0, 0, u32::MAX, 0],
        },
        ParticleGpu {
            pos_radius: [6.0, 5.0, 0.0, 1.0],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [1, 1, u32::MAX, 0],
        },
    ];
    let aux = vec![
        AuxParticleGpu {
            unwrapped_local: [5.0, 5.0, 0.0, 0.0],
        },
        AuxParticleGpu {
            unwrapped_local: [6.0, 5.0, 0.0, 0.0],
        },
    ];
    let mut cpu = CpuSimulation::from_particles(&cfg, particles, aux, seed);

    cpu.step(5);
    gpu.step(5);
    for snap in [cpu.snapshot(), gpu.readback_snapshot().unwrap()] {
        assert_eq!(snap.types.iter().filter(|&&t| t == 0).count(), 1);
        assert_eq!(snap.types.iter().filter(|&&t| t == 1).count(), 1);
    }
}

#[test]
fn gpu_vs_cpu_parity_annealing_overrides_camel_and_snake_case() {
    use hive_core::AnnealStage;

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: { width: 32, height: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.8, epsilon: 0.5 }
"#,
    )
    .unwrap();
    // Base targetVelocityStrength is 0.0, while annealing sets strength = 8.0 and cools target_v2 to 0.1.
    // Overriding target_velocity = 6.0 should keep target_v2 at 6.0 AND still pick up annealing strength = 8.0!
    cfg.annealing = vec![AnnealStage {
        name: "quench".into(),
        duration_steps: 200,
        start_target_v2: 0.1,
        end_target_v2: 0.05,
        strength: 8.0,
        enabled: true,
    }];
    let cfg = ValidatedConfig::try_from(cfg).unwrap();

    for key in ["simulation.targetVelocity", "simulation.target_velocity"] {
        let mut cpu = CpuSimulation::new(&cfg, 91);
        let mut gpu = GpuSimulation::new_headless(&cfg, 91).unwrap();
        let mut ov = RuntimeOverrides::default();
        ov.params.insert(key.into(), 6.0);
        cpu.update_overrides(&ov).unwrap();
        gpu.update_overrides(&ov).unwrap();

        cpu.step(80);
        gpu.step(80);

        let cpu_stats = cpu.stats();
        let gpu_stats = gpu.readback_stats().unwrap();
        let cpu_avg_v2 = cpu_stats.sum_v2 / 32.0;
        let gpu_avg_v2 = gpu_stats.sum_v2 / 32.0;
        assert!(
            cpu_avg_v2 > 3.0 && gpu_avg_v2 > 3.0,
            "key {key}: expected thermostat to heat toward overridden target_velocity=6.0 using annealed strength=8.0, got cpu={cpu_avg_v2} gpu={gpu_avg_v2}"
        );
        assert!(
            (cpu_avg_v2 - gpu_avg_v2).abs() < 0.05,
            "key {key}: CPU/GPU avg_v2 mismatch: cpu={cpu_avg_v2} gpu={gpu_avg_v2}"
        );
    }
}

#[test]
fn gpu_vs_cpu_parity_soft_wall_corner_clamping_2d_and_3d() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    for is_3d in [false, true] {
        let cfg = ValidatedConfig::try_from(
            parse_yaml_config(&format!(
                r#"
simulation:
  count: 0
  minGridSize: 5.0
  dT: 0.001
  maxVelocity: 50.0
  maxForce: 40.0
  threeDimensions: {is_3d}
  boundary: softWall
  wallSigma: 2.5
  wallEpsilon: 2.0
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 12, height: 12, depth: 12 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }}
"#
            ))
            .unwrap(),
        )
        .unwrap();

        let coords: Vec<[f32; 3]> = if is_3d {
            vec![
                [0.02, 0.02, 0.02],
                [11.98, 0.03, 11.97],
                [0.15, 11.85, 6.0],
                [6.0, 6.0, 6.0],
            ]
        } else {
            vec![
                [0.02, 0.02, 0.0],
                [11.98, 0.03, 0.0],
                [0.15, 11.85, 0.0],
                [6.0, 6.0, 0.0],
            ]
        };

        let mut gpu = GpuSimulation::new_headless(&cfg, 5).unwrap();
        let mut particles = Vec::new();
        let mut aux = Vec::new();
        for (id, &pos) in coords.iter().enumerate() {
            gpu.spawn_particle(0, pos, [0.0, 0.0, 0.0]);
            particles.push(ParticleGpu {
                pos_radius: [pos[0], pos[1], pos[2], 1.0],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
                force_pot: [0.0; 4],
                meta: [0, id as u32, u32::MAX, 0],
            });
            aux.push(AuxParticleGpu {
                unwrapped_local: [pos[0], pos[1], pos[2], 0.0],
            });
        }
        let mut cpu = CpuSimulation::from_particles(&cfg, particles, aux, 5);

        // Step 1 computes forces on both backends and integrates once.
        cpu.step(1);
        gpu.step(1);

        let cpu_snap = cpu.snapshot();
        let gpu_snap = gpu.readback_snapshot().unwrap();
        let mut cpu_by_orig = vec![0usize; cpu_snap.len()];
        for (idx, &oid) in cpu_snap.orig_ids.iter().enumerate() {
            cpu_by_orig[oid as usize] = idx;
        }
        for g_idx in 0..gpu_snap.len() {
            let oid = gpu_snap.orig_ids[g_idx] as usize;
            let c_idx = cpu_by_orig[oid];
            for d in 0..3 {
                let df = (cpu_snap.forces[c_idx][d] - gpu_snap.forces[g_idx][d]).abs();
                assert!(
                    df < 1e-3,
                    "is_3d={is_3d} orig_id={oid} axis={d} force mismatch: cpu={} gpu={}",
                    cpu_snap.forces[c_idx][d],
                    gpu_snap.forces[g_idx][d]
                );
                let dp = (cpu_snap.positions[c_idx][d] - gpu_snap.positions[g_idx][d]).abs();
                assert!(
                    dp < 1e-4,
                    "is_3d={is_3d} orig_id={oid} axis={d} pos mismatch: cpu={} gpu={}",
                    cpu_snap.positions[c_idx][d],
                    gpu_snap.positions[g_idx][d]
                );
            }
        }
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
fn sw_buffers_are_lazily_allocated_and_released_on_config_reload() {
    let lj_yaml = r#"
simulation:
  count: 32
  minGridSize: 4.5
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 16, depth: 16 }
particles:
  A: { color: "38bdf8", radius: 0.9, distribution: 1 }
interactions:
  lennard_jones:
    A-A: { sigma: 1.5, epsilon: 1.0 }
"#;
    let sw_yaml = r#"
simulation:
  count: 32
  minGridSize: 4.5
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 16, depth: 16 }
particles:
  Si: { color: "f59e0b", radius: 0.95, distribution: 1 }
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
"#;

    let lj_cfg = parse_yaml_config(lj_yaml).unwrap();
    let sw_cfg = parse_yaml_config(sw_yaml).unwrap();

    let mut gpu = GpuSimulation::new_headless(&lj_cfg, 7).expect("init LJ GPU sim");
    assert!(
        !gpu.has_sw_buffers(),
        "pairwise-only simulation must not allocate Stillinger-Weber neighbor buffers"
    );
    gpu.step(2);

    gpu.reload_config(&sw_cfg, 7)
        .expect("reload SW config on existing GPU sim");
    assert!(
        gpu.has_sw_buffers(),
        "reloading Stillinger-Weber config must lazily allocate SW neighbor buffers"
    );
    gpu.step(2);

    gpu.reload_config(&lj_cfg, 7)
        .expect("reload back to pairwise-only config");
    assert!(
        !gpu.has_sw_buffers(),
        "reloading non-SW config must release SW neighbor buffers"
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
fn live_radius_override_updates_impostor_sphere_and_picking() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 10.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 0.6, mass: 1.0, distribution: 1 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");
    let mut gpu = GpuSimulation::new_headless(&cfg, 11).expect("GPU headless init");
    let center = [10.0, 10.0, 10.0];
    let oid = gpu.spawn_particle(0, center, [0.0, 0.0, 0.0]);
    // Step 0 -> refresh grid & forces via a no-op-like initial step? No, spawn_particle sets grid_dirty;
    // run 1 step with zero velocity/forces so particle stays at center.
    gpu.step(1);

    let box_arr = cfg
        .simulation
        .size
        .as_array(cfg.simulation.three_dimensions);
    let mut cam = Camera3D::for_box(box_arr, true);
    cam.apply_preset(CameraPreset::FrontXZ, box_arr, true);
    let visual = VisualOptions {
        color_mode: ColorMode::Type,
        show_bonds: false,
        show_box: false,
        ..Default::default()
    };

    let mut renderer = SceneRenderer::new(gpu.device(), wgpu::TextureFormat::Rgba8Unorm);
    let small_path: PathBuf = std::env::temp_dir().join("hive_gpu_test_radius_small.png");
    let large_path: PathBuf = std::env::temp_dir().join("hive_gpu_test_radius_large.png");
    let _ = std::fs::remove_file(&small_path);
    let _ = std::fs::remove_file(&large_path);

    renderer
        .render_to_png(&mut gpu, &cam, &visual, 256, 256, &small_path)
        .expect("render small radius");
    let snap_small = gpu.readback_snapshot().expect("snap small");

    // Pick at screen center (hits small sphere) and off-center (misses small sphere, hits large sphere).
    assert_eq!(
        cam.pick_particle([0.5, 0.5], 1.0, &snap_small, &visual),
        Some(oid)
    );
    let off_center_uv = [0.56, 0.5];
    assert_eq!(
        cam.pick_particle(off_center_uv, 1.0, &snap_small, &visual),
        None,
        "off-center ray should miss r=0.6 sphere"
    );

    // Apply live radius override WITHOUT stepping.
    let mut overrides = RuntimeOverrides::default();
    overrides.params.insert("particles.A.radius".into(), 3.2);
    gpu.update_overrides(&overrides).unwrap();

    renderer
        .render_to_png(&mut gpu, &cam, &visual, 256, 256, &large_path)
        .expect("render large radius");
    let snap_large = gpu.readback_snapshot().expect("snap large");

    assert_eq!(
        cam.pick_particle(off_center_uv, 1.0, &snap_large, &visual),
        Some(oid),
        "off-center ray should hit r=3.2 sphere after live radius override"
    );

    let count_non_bg = |path: &PathBuf| -> usize {
        let img = image::open(path).expect("valid PNG").to_rgba8();
        let bg = visual.background_color;
        let bg_r = (bg[0] * 255.0) as i32;
        let bg_g = (bg[1] * 255.0) as i32;
        let bg_b = (bg[2] * 255.0) as i32;
        img.pixels()
            .filter(|p| {
                (p[0] as i32 - bg_r).abs() + (p[1] as i32 - bg_g).abs() + (p[2] as i32 - bg_b).abs()
                    > 30
            })
            .count()
    };

    let small_px = count_non_bg(&small_path);
    let large_px = count_non_bg(&large_path);
    assert!(
        small_px > 0 && large_px > small_px * 10,
        "expected impostor sphere area to grow significantly after live radius override: small={small_px} large={large_px}"
    );
    let _ = std::fs::remove_file(&small_path);
    let _ = std::fs::remove_file(&large_path);
}

#[test]
fn gpu_vs_cpu_parity_reactive_stillinger_weber_refreshes_3body_forces() {
    let reactive_sw_yaml = r#"
simulation:
  count: 36
  minGridSize: 4.5
  dT: 0.001
  conversionRate: 2
  maxVelocity: 10.0
  maxForce: 15000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.3
  size: { width: 12, height: 12, depth: 12 }
particles:
  A:
    color: "38bdf8"
    radius: 0.9
    distribution: 0.5
    convertTo: { target_type: Si, chance: 1.0 }
  Si:
    color: "f59e0b"
    radius: 0.95
    distribution: 0.5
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
"#;
    // Step across conversionRate=2 so A -> Si mutates species and triggers indirect
    // SW neighbor rebuild + 3-body eval + compute_forces_only refresh, then continues stepping.
    compare_gpu_vs_cpu_parity(reactive_sw_yaml, 6, 314, 5e-3, 5e-3);
}

#[test]
fn gpu_sw_angular_terms_match_independent_scalar_reference() {
    let yaml = r#"
simulation:
  count: 3
  minGridSize: 4.5
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.2
  size: { width: 4.2, height: 4.2, depth: 4.2 }
particles:
  Si: { color: "f59e0b", radius: 0.05, distribution: 1 }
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
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let baseline_cfg = parse_yaml_config(&yaml.replace("lambda: 21.0", "lambda: 0.0")).unwrap();
    let gpu = GpuSimulation::new_headless(&cfg, 4242).unwrap();
    let baseline = GpuSimulation::new_headless(&baseline_cfg, 4242).unwrap();
    let snap = gpu.readback_snapshot().unwrap();
    let base = baseline.readback_snapshot().unwrap();
    let mut expected_force = [glam::Vec3::ZERO; 3];
    let mut expected_pe = [0.0f32; 3];
    let mut expected_virial = 0.0;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let u = glam::Vec3::from_array(snap.min_image_delta(snap.positions[j], snap.positions[i]));
        let v = glam::Vec3::from_array(snap.min_image_delta(snap.positions[k], snap.positions[i]));
        let (energy, fi, fj, fk) = hive_core::potentials::stillinger_weber_three_body(
            u,
            v,
            hive_core::potentials::StillingerWeberThreeBodyParams {
                epsilon: 2.168,
                sigma: 2.0951,
                a_cut: 1.8,
                lambda: 21.0,
                gamma: 1.2,
                cos_theta0: -0.3333333,
            },
        );
        expected_force[i] += fi;
        expected_force[j] += fj;
        expected_force[k] += fk;
        for pe in &mut expected_pe {
            *pe += energy / 3.0;
        }
        expected_virial += u.dot(fj) + v.dot(fk);
    }
    assert!(
        expected_virial.abs() > 1e-4,
        "fixture must exercise angular forces"
    );
    for i in 0..3 {
        assert_eq!(snap.orig_ids[i], base.orig_ids[i]);
        for d in 0..3 {
            let actual = snap.forces[i][d] - base.forces[i][d];
            let expected = expected_force[i][d];
            assert!(
                (actual - expected).abs() < 0.01 + 0.001 * expected.abs(),
                "angular force {i}/{d}: {actual} vs {expected}"
            );
        }
        let actual = snap.potential_energies[i] - base.potential_energies[i];
        assert!((actual - expected_pe[i]).abs() < 0.01 + 0.001 * expected_pe[i].abs());
    }
    let actual_virial =
        gpu.readback_stats().unwrap().sum_virial - baseline.readback_stats().unwrap().sum_virial;
    assert!(
        (actual_virial - expected_virial).abs() < 0.01 + 0.001 * expected_virial.abs(),
        "angular virial: {actual_virial} vs {expected_virial}"
    );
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
fn out_of_range_type_id_produces_zero_pairwise_sw_forces_and_zero_bonds() {
    let yaml = r#"
simulation:
  count: 2
  minGridSize: 8.0
  dT: 0.001
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "ff5533", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "3388ff", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 1.0 }
    A-B: { sigma: 2.0, epsilon: 1.0 }
    B-B: { sigma: 2.0, epsilon: 1.0 }
  stillingerWeber:
    A-A: { epsilon: 2.0, sigma: 2.0, a: 1.8, bigA: 7.05, bigB: 0.602, p: 4.0, q: 0.0, lambda: 21.0, gamma: 1.2, cosTheta0: -0.3333 }
    A-B: { epsilon: 2.0, sigma: 2.0, a: 1.8, bigA: 7.05, bigB: 0.602, p: 4.0, q: 0.0, lambda: 21.0, gamma: 1.2, cosTheta0: -0.3333 }
    B-B: { epsilon: 2.0, sigma: 2.0, a: 1.8, bigA: 7.05, bigB: 0.602, p: 4.0, q: 0.0, lambda: 21.0, gamma: 1.2, cosTheta0: -0.3333 }
bond_rules:
  - { pair: "A-A", cutoff: 5.0, radius: 0.2 }
  - { pair: "A-B", cutoff: 5.0, radius: 0.2 }
  - { pair: "B-B", cutoff: 5.0, radius: 0.2 }
"#;
    let cfg = ValidatedConfig::try_from(parse_yaml_config(yaml).expect("valid yaml"))
        .expect("validated yaml");

    // 1) Two valid particles (A, B) + one out-of-range particle (type_id = 99) within LJ/SW/bond cutoff.
    let snap_mixed = hive_core::ParticleSnapshot {
        positions: vec![[10.0, 10.0, 10.0], [12.0, 10.0, 10.0], [11.0, 11.5, 10.0]],
        velocities: vec![[0.0; 3]; 3],
        forces: vec![[0.0; 3]; 3],
        potential_energies: vec![0.0; 3],
        unwrapped_positions: vec![[10.0, 10.0, 10.0], [12.0, 10.0, 10.0], [11.0, 11.5, 10.0]],
        types: vec![0, 1, 99],
        orig_ids: vec![0, 1, 2],
        local_counts: vec![0.0; 3],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [32.0, 32.0, 32.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.0, 1.0].into(),
    };

    let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &snap_mixed)
        .expect("headless GPU init from mixed snapshot");
    gpu.step(1);

    let after_mixed = gpu.readback_snapshot().expect("mixed readback");
    let oob_idx = after_mixed
        .orig_ids
        .iter()
        .position(|&oid| oid == 2)
        .expect("oob particle present");
    assert_eq!(after_mixed.types[oob_idx], 99);
    assert_eq!(after_mixed.forces[oob_idx], [0.0, 0.0, 0.0]);
    assert_eq!(after_mixed.potential_energies[oob_idx], 0.0);

    // Valid pair (0, 1) must still experience non-zero finite force.
    let valid_idx = after_mixed
        .orig_ids
        .iter()
        .position(|&oid| oid == 0)
        .expect("valid particle present");
    let valid_f_mag = after_mixed.forces[valid_idx]
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(
        valid_f_mag > 1e-4 && valid_f_mag.is_finite(),
        "Expected valid A-B pair to interact (force={:?})",
        after_mixed.forces[valid_idx]
    );

    let visual_bonds = VisualOptions {
        color_mode: ColorMode::Type,
        show_bonds: true,
        ..Default::default()
    };
    let (_, bond_count_mixed) = gpu
        .evaluate_visual_readback(&visual_bonds)
        .expect("visual readback");
    assert_eq!(
        bond_count_mixed, 1,
        "Only the valid A-B pair should form a bond; type_id=99 must form zero bonds"
    );

    // 2) Only a valid particle and a type_id = 99 particle within cutoff -> zero forces and zero bonds.
    let snap_oob_only = hive_core::ParticleSnapshot {
        positions: vec![[10.0, 10.0, 10.0], [11.5, 10.0, 10.0]],
        velocities: vec![[0.0; 3]; 2],
        forces: vec![[0.0; 3]; 2],
        potential_energies: vec![0.0; 2],
        unwrapped_positions: vec![[10.0, 10.0, 10.0], [11.5, 10.0, 10.0]],
        types: vec![0, 99],
        orig_ids: vec![0, 1],
        local_counts: vec![0.0; 2],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [32.0, 32.0, 32.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.0, 1.0].into(),
    };
    gpu.upload_snapshot(&snap_oob_only)
        .expect("upload oob-only snapshot");
    gpu.step(1);
    let after_oob = gpu.readback_snapshot().expect("oob-only readback");
    for i in 0..after_oob.len() {
        assert_eq!(after_oob.forces[i], [0.0, 0.0, 0.0]);
        assert_eq!(after_oob.potential_energies[i], 0.0);
    }
    let (_, bond_count_oob) = gpu
        .evaluate_visual_readback(&visual_bonds)
        .expect("oob visual readback");
    assert_eq!(bond_count_oob, 0, "type_id=99 must produce zero bonds");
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

#[test]
fn gpu_vs_cpu_parity_and_momentum_conservation_heterogeneous_three_species_sw() {
    use hive_core::{AuxParticleGpu, ParticleGpu, ParticleSnapshot};

    let yaml = r#"
simulation:
  count: 24
  minGridSize: 5.0
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.25
  size: { width: 16, height: 16, depth: 16 }
particles:
  A: { color: "ff5555", radius: 0.8, mass: 1.5, distribution: 1 }
  B: { color: "55ff55", radius: 0.9, mass: 2.0, distribution: 1 }
  C: { color: "5555ff", radius: 0.7, mass: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-B:
      epsilon: 1.9
      sigma: 1.85
      a: 1.8
      lambda: 18.0
      gamma: 1.15
      cosTheta0: -0.3333333
    B-A-B:
      epsilon: 1.5
      sigma: 1.95
      a: 1.75
      lambda: 15.0
      gamma: 1.25
      cosTheta0: -0.5
    A-B-C:
      epsilon: 2.3
      sigma: 2.1
      a: 1.85
      lambda: 24.0
      gamma: 1.05
      cosTheta0: 0.0
    C-A-B:
      epsilon: 1.7
      sigma: 1.9
      a: 1.7
      lambda: 16.0
      gamma: 1.2
      cosTheta0: -0.2
"#;
    let cfg = parse_yaml_config(yaml).unwrap();

    let assert_cpu_gpu_snapshot_parity =
        |label: &str,
         cpu_snap: &ParticleSnapshot,
         cpu_virial: f32,
         gpu_snap: &ParticleSnapshot,
         gpu_virial: f32,
         force_tol: f32,
         scalar_tol: f32| {
            assert_eq!(cpu_snap.len(), gpu_snap.len(), "{label}: len mismatch");
            let mut cpu_pe = 0.0f64;
            let mut gpu_pe = 0.0f64;
            for (ci, &oid) in cpu_snap.orig_ids.iter().enumerate() {
                let gi = gpu_snap
                    .orig_ids
                    .iter()
                    .position(|&id| id == oid)
                    .expect("matching orig_id on GPU");
                for axis in 0..3 {
                    let df = (cpu_snap.forces[ci][axis] - gpu_snap.forces[gi][axis]).abs();
                    assert!(
                        df <= force_tol,
                        "{label}: force mismatch orig_id={oid} axis={axis}: cpu={} gpu={} diff={df}",
                        cpu_snap.forces[ci][axis],
                        gpu_snap.forces[gi][axis],
                    );
                }
                cpu_pe += cpu_snap.potential_energies[ci] as f64;
                gpu_pe += gpu_snap.potential_energies[gi] as f64;
            }
            let pe_diff = (cpu_pe - gpu_pe).abs() as f32;
            assert!(
                pe_diff <= scalar_tol * (cpu_pe.abs() as f32).max(1.0),
                "{label}: PE mismatch cpu={cpu_pe} gpu={gpu_pe} diff={pe_diff}"
            );
            let vir_diff = (cpu_virial - gpu_virial).abs();
            assert!(
                vir_diff <= scalar_tol * cpu_virial.abs().max(1.0),
                "{label}: virial mismatch cpu={cpu_virial} gpu={gpu_virial} diff={vir_diff}"
            );
        };

    // 1) Three-particle heterogeneous triplet in both forward and reversed orderings.
    let make_p = |id: u32, tid: u32, pos: [f32; 3], mass: f32| {
        (
            ParticleGpu {
                pos_radius: [pos[0], pos[1], pos[2], 0.8],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0 / mass],
                force_pot: [0.0; 4],
                meta: [tid, id, u32::MAX, 0],
            },
            AuxParticleGpu {
                unwrapped_local: [pos[0], pos[1], pos[2], 0.0],
            },
        )
    };
    let (p0, a0) = make_p(0, 0, [8.0, 8.0, 8.0], 1.5);
    let (p1, a1) = make_p(1, 1, [10.2, 8.3, 8.1], 2.0);
    let (p2, a2) = make_p(2, 2, [7.6, 10.1, 8.4], 1.0);

    for (order_label, ps, auxs) in [
        ("3body_fwd", vec![p0, p1, p2], vec![a0, a1, a2]),
        ("3body_rev", vec![p2, p1, p0], vec![a2, a1, a0]),
    ] {
        let mut cpu = CpuSimulation::from_particles(&cfg, ps, auxs, 11);
        let init_snap = cpu.snapshot();
        let mut gpu = GpuSimulation::new_headless_from_snapshot(&cfg, &init_snap).unwrap();
        // Step 1 with zero initial velocity evaluates fresh forces on both backends.
        cpu.step(1);
        gpu.step(1);
        let cpu_snap = cpu.snapshot();
        let gpu_snap = gpu.readback_snapshot().unwrap();
        let cpu_stats = cpu.stats();
        let gpu_stats = gpu.readback_stats().unwrap();

        let sum_f: [f32; 3] = gpu_snap.forces.iter().fold([0.0; 3], |acc, f| {
            [acc[0] + f[0], acc[1] + f[1], acc[2] + f[2]]
        });
        let sum_norm = (sum_f[0] * sum_f[0] + sum_f[1] * sum_f[1] + sum_f[2] * sum_f[2]).sqrt();
        assert!(
            sum_norm < 1e-5,
            "{order_label}: GPU 3-particle forces must sum to 0, got {sum_f:?} (norm={sum_norm})"
        );
        assert_cpu_gpu_snapshot_parity(
            order_label,
            &cpu_snap,
            cpu_stats.sum_virial,
            &gpu_snap,
            gpu_stats.sum_virial,
            1e-4,
            1e-4,
        );
    }

    // 2) N-particle fast-path (<= 32 neighbors): 100 NVE steps momentum conservation + CPU/GPU parity.
    let mut cpu_n = CpuSimulation::new(&cfg, 9001);
    let mut gpu_n = GpuSimulation::new_headless(&cfg, 9001).unwrap();
    let total_momentum = |snap: &ParticleSnapshot| -> [f64; 3] {
        let mut p = [0.0f64; 3];
        for (i, v) in snap.velocities.iter().enumerate() {
            let m = snap.species_masses[snap.types[i] as usize] as f64;
            p[0] += m * v[0] as f64;
            p[1] += m * v[1] as f64;
            p[2] += m * v[2] as f64;
        }
        p
    };
    let p0_gpu = total_momentum(&gpu_n.readback_snapshot().unwrap());
    cpu_n.step(100);
    gpu_n.step(100);
    let cpu_snap_n = cpu_n.snapshot();
    let gpu_snap_n = gpu_n.readback_snapshot().unwrap();
    let p100_gpu = total_momentum(&gpu_snap_n);
    let dp_gpu = ((p100_gpu[0] - p0_gpu[0]).powi(2)
        + (p100_gpu[1] - p0_gpu[1]).powi(2)
        + (p100_gpu[2] - p0_gpu[2]).powi(2))
    .sqrt();
    assert!(
        dp_gpu < 1e-3,
        "GPU multi-species SW momentum drift over 100 NVE steps too large: dp={dp_gpu} (init={p0_gpu:?}, final={p100_gpu:?})"
    );
    assert_cpu_gpu_snapshot_parity(
        "fast_path_100_steps",
        &cpu_snap_n,
        cpu_n.stats().sum_virial,
        &gpu_snap_n,
        gpu_n.readback_stats().unwrap().sum_virial,
        5e-2,
        5e-3,
    );

    // 3) Dense fallback (> 32 neighbors) with three heterogeneous species in both forward & reversed order.
    let dense_yaml = r#"
simulation:
  count: 48
  minGridSize: 4.5
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.15
  size: { width: 5.2, height: 5.2, depth: 5.2 }
particles:
  A: { color: "ff5555", radius: 0.05, mass: 1.2, distribution: 1 }
  B: { color: "55ff55", radius: 0.05, mass: 1.8, distribution: 1 }
  C: { color: "5555ff", radius: 0.05, mass: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-C:
      epsilon: 2.1
      sigma: 2.05
      a: 1.8
      lambda: 22.0
      gamma: 1.15
      cosTheta0: -0.25
    A-B-B:
      epsilon: 1.8
      sigma: 1.95
      a: 1.8
      lambda: 17.0
      gamma: 1.2
      cosTheta0: -0.3333333
    B-A-B:
      epsilon: 1.6
      sigma: 2.0
      a: 1.8
      lambda: 14.0
      gamma: 1.25
      cosTheta0: -0.5
    C-A-B:
      epsilon: 1.9
      sigma: 2.0
      a: 1.8
      lambda: 19.0
      gamma: 1.1
      cosTheta0: 0.1
"#;
    let dense_cfg = parse_yaml_config(dense_yaml).unwrap();
    let init_dense = hive_core::try_init_particles(&dense_cfg, 7331).unwrap();
    let mut rev_particles = init_dense.particles.clone();
    let mut rev_aux = init_dense.aux.clone();
    rev_particles.reverse();
    rev_aux.reverse();

    // Confirm geometry actually exercises > 32 in-cutoff SW neighbors.
    let mut max_sw_nb = 0usize;
    let pair_tbl = dense_cfg.to_gpu_pair_table();
    let n_sp = dense_cfg.particles.len();
    for (i, &pi) in init_dense.particles.iter().enumerate() {
        let mut cnt = 0usize;
        let ti = pi.meta[0] as usize;
        for (j, &pj) in init_dense.particles.iter().enumerate() {
            if i == j {
                continue;
            }
            let tj = pj.meta[0] as usize;
            let entry = pair_tbl[ti * n_sp + tj];
            if (entry.meta[0] & hive_core::gpu_types::PAIR_STILLINGER_WEBER) == 0 {
                continue;
            }
            let r_cut = entry.sw_two[2] * entry.sw_two[1].max(1e-4);
            let mut dx = pj.pos_radius[0] - pi.pos_radius[0];
            let mut dy = pj.pos_radius[1] - pi.pos_radius[1];
            let mut dz = pj.pos_radius[2] - pi.pos_radius[2];
            dx -= (dx / 5.2).round() * 5.2;
            dy -= (dy / 5.2).round() * 5.2;
            dz -= (dz / 5.2).round() * 5.2;
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r > 1e-5 && r < r_cut {
                cnt += 1;
            }
        }
        max_sw_nb = max_sw_nb.max(cnt);
    }
    assert!(
        max_sw_nb > 32,
        "Expected > 32 heterogeneous SW neighbors to hit dense fallback, got {max_sw_nb}"
    );

    for (label, ps, auxs) in [
        ("dense_fwd", init_dense.particles, init_dense.aux),
        ("dense_rev", rev_particles, rev_aux),
    ] {
        let mut cpu_d = CpuSimulation::from_particles(&dense_cfg, ps, auxs, 7331);
        let init_snap = cpu_d.snapshot();
        let mut gpu_d = GpuSimulation::new_headless_from_snapshot(&dense_cfg, &init_snap).unwrap();
        cpu_d.step(3);
        gpu_d.step(3);
        assert_cpu_gpu_snapshot_parity(
            label,
            &cpu_d.snapshot(),
            cpu_d.stats().sum_virial,
            &gpu_d.readback_snapshot().unwrap(),
            gpu_d.readback_stats().unwrap().sum_virial,
            5e-2,
            5e-3,
        );
    }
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

fn assert_snapshots_match(
    actual: &hive_core::ParticleSnapshot,
    expected: &hive_core::ParticleSnapshot,
    label: &str,
) {
    assert_eq!(actual.step, expected.step, "{label}: step mismatch");
    assert_eq!(
        actual.sim_time, expected.sim_time,
        "{label}: sim_time mismatch"
    );
    assert_eq!(actual.len(), expected.len(), "{label}: count mismatch");
    assert_eq!(
        actual.orig_ids, expected.orig_ids,
        "{label}: orig_ids mismatch"
    );
    assert_eq!(actual.types, expected.types, "{label}: types mismatch");
    let check_vec3 = |a: &[[f32; 3]], b: &[[f32; 3]], field: &str| {
        for (i, (u, v)) in a.iter().zip(b.iter()).enumerate() {
            for d in 0..3 {
                let tol = 1e-5 + 1e-5 * v[d].abs();
                assert!(
                    (u[d] - v[d]).abs() <= tol,
                    "{label}: {field}[{i}][{d}] mismatch: actual={} expected={}",
                    u[d],
                    v[d]
                );
            }
        }
    };
    check_vec3(&actual.positions, &expected.positions, "positions");
    check_vec3(&actual.velocities, &expected.velocities, "velocities");
    check_vec3(&actual.forces, &expected.forces, "forces");
    for (i, (&u, &v)) in actual
        .potential_energies
        .iter()
        .zip(expected.potential_energies.iter())
        .enumerate()
    {
        let tol = 1e-5 + 1e-5 * v.abs();
        assert!(
            (u - v).abs() <= tol,
            "{label}: potential_energies[{i}] mismatch: actual={u} expected={v}"
        );
    }
}

fn assert_stats_match(actual: hive_gpu::GpuStatsOut, expected: hive_gpu::GpuStatsOut, label: &str) {
    for (name, a, e) in [
        ("sum_v2", actual.sum_v2, expected.sum_v2),
        ("sum_ke", actual.sum_ke, expected.sum_ke),
        ("sum_pe", actual.sum_pe, expected.sum_pe),
        ("sum_virial", actual.sum_virial, expected.sum_virial),
    ] {
        let tol = 1e-4 + 1e-5 * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "{label}: {name} mismatch: actual={a} expected={e}"
        );
    }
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
