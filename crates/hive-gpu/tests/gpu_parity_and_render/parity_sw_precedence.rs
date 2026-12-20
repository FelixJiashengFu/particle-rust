use hive_core::{parse_yaml_config, AuxParticleGpu, CpuSimulation, ParticleGpu};
use hive_gpu::GpuSimulation;

#[test]
fn gpu_and_cpu_sw_forces_and_energies_are_order_independent_for_pure_and_mixed_triplets() {
    let header = r#"
simulation:
  count: 3
  minGridSize: 5.0
  dT: 0.001
  maxVelocity: 10.0
  maxForce: 50000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 16, height: 16, depth: 16 }
particles:
  Si: { color: "f59e0b", radius: 0.9, mass: 1.0, distribution: 1 }
  Ge: { color: "38bdf8", radius: 0.9, mass: 2.0, distribution: 1 }
interactions:
  stillinger_weber:
"#;
    let si_si_si = r#"    Si-Si-Si:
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
    let si_si_ge = r#"    Si-Si-Ge:
      epsilon: 1.9
      lambda: 25.0
      cosTheta0: -0.25
"#;

    let cfg_fwd = parse_yaml_config(&format!("{header}{si_si_si}{si_si_ge}")).unwrap();
    let cfg_rev = parse_yaml_config(&format!("{header}{si_si_ge}{si_si_si}")).unwrap();

    let make_p = |id: u32, tid: u32, pos: [f32; 3], mass: f32| {
        (
            ParticleGpu {
                pos_radius: [pos[0], pos[1], pos[2], 0.9],
                vel_inv_mass: [0.0, 0.0, 0.0, 1.0 / mass],
                force_pot: [0.0; 4],
                meta: [tid, id, u32::MAX, 0],
            },
            AuxParticleGpu {
                unwrapped_local: [pos[0], pos[1], pos[2], 0.0],
            },
        )
    };
    let (p0, a0) = make_p(0, 0, [8.0, 8.0, 8.0], 1.0);
    let (p1, a1) = make_p(1, 0, [10.3, 8.2, 8.1], 1.0);
    let (p2, a2) = make_p(2, 1, [7.7, 10.2, 8.3], 2.0);

    let mut cpu_fwd =
        CpuSimulation::from_particles(&cfg_fwd, vec![p0, p1, p2], vec![a0, a1, a2], 42);
    let mut cpu_rev =
        CpuSimulation::from_particles(&cfg_rev, vec![p0, p1, p2], vec![a0, a1, a2], 42);
    let init_snap = cpu_fwd.snapshot();
    let mut gpu_fwd = GpuSimulation::new_headless_from_snapshot(&cfg_fwd, &init_snap).unwrap();
    let mut gpu_rev = GpuSimulation::new_headless_from_snapshot(&cfg_rev, &init_snap).unwrap();

    cpu_fwd.step(1);
    cpu_rev.step(1);
    gpu_fwd.step(1);
    gpu_rev.step(1);

    let cpu_snap_fwd = cpu_fwd.snapshot();
    let cpu_snap_rev = cpu_rev.snapshot();
    let gpu_snap_fwd = gpu_fwd.readback_snapshot().unwrap();
    let gpu_snap_rev = gpu_rev.readback_snapshot().unwrap();

    assert_eq!(cpu_snap_fwd.forces, cpu_snap_rev.forces);
    assert_eq!(
        cpu_snap_fwd.potential_energies,
        cpu_snap_rev.potential_energies
    );
    assert_eq!(gpu_snap_fwd.forces, gpu_snap_rev.forces);
    assert_eq!(
        gpu_snap_fwd.potential_energies,
        gpu_snap_rev.potential_energies
    );

    // Verify CPU/GPU parity on forces and total potential energy.
    let mut cpu_pe = 0.0f64;
    let mut gpu_pe = 0.0f64;
    for (ci, &oid) in cpu_snap_fwd.orig_ids.iter().enumerate() {
        let gi = gpu_snap_fwd
            .orig_ids
            .iter()
            .position(|&id| id == oid)
            .expect("matching orig_id on GPU");
        for axis in 0..3 {
            let df = (cpu_snap_fwd.forces[ci][axis] - gpu_snap_fwd.forces[gi][axis]).abs();
            assert!(
                df <= 1e-4,
                "force mismatch orig_id={oid} axis={axis}: cpu={} gpu={} diff={df}",
                cpu_snap_fwd.forces[ci][axis],
                gpu_snap_fwd.forces[gi][axis]
            );
        }
        cpu_pe += f64::from(cpu_snap_fwd.potential_energies[ci]);
        gpu_pe += f64::from(gpu_snap_fwd.potential_energies[gi]);
    }
    let pe_diff = (cpu_pe - gpu_pe).abs();
    assert!(
        pe_diff <= 1e-4 * cpu_pe.abs().max(1.0),
        "PE mismatch cpu={cpu_pe} gpu={gpu_pe} diff={pe_diff}"
    );
}
