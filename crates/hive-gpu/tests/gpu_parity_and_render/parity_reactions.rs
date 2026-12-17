#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_core::*;
#[allow(unused_imports)]
use hive_gpu::*;
#[allow(unused_imports)]
use std::path::PathBuf;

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
        replay_trail_seed: None,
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
