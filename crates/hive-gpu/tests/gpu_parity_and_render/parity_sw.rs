#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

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
