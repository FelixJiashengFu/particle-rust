use super::*;
use crate::yaml_compat::parse_yaml_config;

#[test]
fn clamp_vec3_finite_handles_large_vectors_and_non_finite_values() {
    let huge = Vec3::new(3e25, 4e25, 0.0);
    let clamped = clamp_vec3_finite(huge, 10.0);
    assert!(clamped.is_finite());
    assert!((clamped.length() - 10.0).abs() < 1e-4, "{clamped:?}");
    assert!((clamped.x - 6.0).abs() < 1e-4 && (clamped.y - 8.0).abs() < 1e-4);

    let near_max = Vec3::new(f32::MAX, f32::MAX, f32::MAX);
    let clamped_max = clamp_vec3_finite(near_max, 5.0);
    assert!(clamped_max.is_finite());
    assert!((clamped_max.length() - 5.0).abs() < 1e-4, "{clamped_max:?}");

    assert_eq!(
        clamp_vec3_finite(Vec3::new(f32::NAN, 1.0, 0.0), 10.0),
        Vec3::ZERO
    );
    assert_eq!(
        clamp_vec3_finite(Vec3::new(f32::INFINITY, 1.0, 0.0), 10.0),
        Vec3::ZERO
    );
    assert_eq!(
        clamp_vec3_finite(Vec3::new(1.0, f32::NEG_INFINITY, 0.0), 10.0),
        Vec3::ZERO
    );
}

#[test]
fn cpu_sim_zeroes_injected_nan_and_protects_thermostats() {
    for thermostat in ["berendsen", "noseHoover"] {
        let yaml = format!(
            r#"
simulation:
  count: 16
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
        let mut sim = CpuSimulation::new(&cfg, 42);
        sim.particles[0].vel_inv_mass[0] = f32::NAN;
        sim.particles[1].force_pot[1] = f32::NAN;
        sim.particles[2].vel_inv_mass[0] = 1e25;
        sim.particles[2].vel_inv_mass[1] = 1e25;

        sim.step(5);

        assert!(sim.nose_hoover_xi.is_finite());
        let stats = sim.stats();
        assert!(
            stats.sum_v2.is_finite()
                && stats.sum_ke.is_finite()
                && stats.sum_pe.is_finite()
                && stats.sum_virial.is_finite(),
            "non-finite stats under {thermostat}: {stats:?}"
        );
        let snap = sim.snapshot();
        for i in 0..snap.len() {
            for d in 0..3 {
                assert!(
                    snap.positions[i][d].is_finite(),
                    "{thermostat}: non-finite pos at {i}[{d}]"
                );
                assert!(
                    snap.velocities[i][d].is_finite(),
                    "{thermostat}: non-finite vel at {i}[{d}]"
                );
                assert!(
                    snap.forces[i][d].is_finite(),
                    "{thermostat}: non-finite force at {i}[{d}]"
                );
            }
            assert!(snap.potential_energies[i].is_finite());
        }
    }
}

#[test]
fn update_overrides_syncs_cached_mass_and_radius_and_preserves_state() {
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
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 123);
    sim.step(5);

    let before_step = sim.step_count();
    let before_time = sim.sim_time();
    let mut before_by_orig = vec![([0.0f32; 3], [0.0f32; 3]); sim.particles.len()];
    for p in &sim.particles {
        let oid = p.meta[1] as usize;
        before_by_orig[oid] = (
            [p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]],
            [p.vel_inv_mass[0], p.vel_inv_mass[1], p.vel_inv_mass[2]],
        );
    }

    // Verify force_parameters_differ triggers on mass-only and radius-only changes.
    let mut mass_only = RuntimeOverrides::default();
    mass_only.params.insert("particles.A.mass".into(), 4.0);
    assert!(cfg.force_parameters_differ(&cfg.apply_overrides(&mass_only)));
    let mut radius_only = RuntimeOverrides::default();
    radius_only.params.insert("particles.B.radius".into(), 2.75);
    assert!(cfg.force_parameters_differ(&cfg.apply_overrides(&radius_only)));

    // Apply live mass override on A and radius override on B.
    let mut overrides = RuntimeOverrides::default();
    overrides.params.insert("particles.A.mass".into(), 4.0);
    overrides.params.insert("particles.B.radius".into(), 2.75);
    sim.update_overrides(&overrides).expect("valid overrides");

    assert_eq!(sim.step_count(), before_step);
    assert_eq!(sim.sim_time(), before_time);

    let mut expected_ke = 0.0f64;
    for p in &sim.particles {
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
                let v2 = (prev_vel[0] as f64).powi(2)
                    + (prev_vel[1] as f64).powi(2)
                    + (prev_vel[2] as f64).powi(2);
                expected_ke += 0.5 * 4.0 * v2;
            }
            1 => {
                assert!((p.pos_radius[3] - 2.75).abs() < 1e-6);
                assert!((p.vel_inv_mass[3] - 0.5).abs() < 1e-6);
                let v2 = (prev_vel[0] as f64).powi(2)
                    + (prev_vel[1] as f64).powi(2)
                    + (prev_vel[2] as f64).powi(2);
                expected_ke += 0.5 * 2.0 * v2;
            }
            other => panic!("unexpected species id {other}"),
        }
    }

    let stats = sim.stats();
    assert!(
        (stats.sum_ke as f64 - expected_ke).abs() <= 1e-4 * expected_ke.max(1.0),
        "KE mismatch after live mass override: stats={} expected={}",
        stats.sum_ke,
        expected_ke
    );

    // Verify mass floor clamping at 1e-4 (inv_mass = 1e4).
    overrides.params.insert("particles.A.mass".into(), 0.0);
    sim.update_overrides(&overrides).expect("valid overrides");
    for p in &sim.particles {
        if p.meta[0] == 0 {
            assert!(p.vel_inv_mass[3].is_finite());
            assert!((p.vel_inv_mass[3] - 1e4).abs() < 1e-1);
        }
    }
}

#[test]
fn cpu_gravity_after_live_mass_override_accelerates_at_g() {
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
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    sim.step(2);

    let mut overrides = RuntimeOverrides::default();
    overrides.params.insert("particles.A.mass".into(), 5.0);
    sim.update_overrides(&overrides).expect("valid overrides");

    let vy_before = sim.particles[0].vel_inv_mass[1];
    let fy = sim.particles[0].force_pot[1];
    assert!(
        (fy - (-9.8 * 5.0)).abs() < 1e-4,
        "expected gravitational force -49.0, got {fy}"
    );

    let steps = 10u32;
    sim.step(steps);
    let vy_after = sim.particles[0].vel_inv_mass[1];
    let accel_y = (vy_after - vy_before) / (steps as f32 * cfg.simulation.dt);
    assert!(
        (accel_y - (-9.8)).abs() < 1e-3,
        "expected vertical acceleration -9.8 after mass override, got {accel_y}"
    );
}

#[test]
fn pair_cache_stays_consistent_after_update_overrides_and_reload_config() {
    let yaml = r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.5
  size: { width: 20, height: 20, depth: 20 }
particles:
  Na: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  Cl: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  wca:
    Na-Na: { sigma: 1.6, epsilon: 1.0 }
    Na-Cl: { sigma: 1.6, epsilon: 1.0 }
    Cl-Cl: { sigma: 1.6, epsilon: 1.0 }
  yukawa:
    Na-Na: { strength: 6.0, kappa: 0.3, cutoff: 4.5 }
    Na-Cl: { strength: -6.0, kappa: 0.3, cutoff: 4.5 }
    Cl-Cl: { strength: 6.0, kappa: 0.3, cutoff: 4.5 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 99);
    sim.step(5);

    // Apply live override changing Yukawa strength and cutoff.
    let mut overrides = RuntimeOverrides::default();
    overrides
        .params
        .insert("interactions.yukawa.Na-Cl.strength".into(), -15.0);
    overrides
        .params
        .insert("interactions.yukawa.Na-Cl.cutoff".into(), 7.5);
    overrides
        .params
        .insert("interactions.wca.Na-Na.sigma".into(), 2.1);
    sim.update_overrides(&overrides)
        .expect("valid cache test override");

    // Build a fresh reference simulation from the exact same particles and effective config.
    let ref_sim =
        CpuSimulation::from_particles(sim.config(), sim.particles.clone(), sim.aux.clone(), 99);

    let stats = sim.stats();
    let ref_stats = ref_sim.stats();
    let rel_close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * a.abs().max(b.abs()).max(1.0);
    assert!(
        rel_close(stats.sum_pe, ref_stats.sum_pe),
        "PE mismatch after update_overrides: got={} ref={}",
        stats.sum_pe,
        ref_stats.sum_pe
    );
    assert!(
        rel_close(stats.sum_virial, ref_stats.sum_virial),
        "Virial mismatch after update_overrides: got={} ref={}",
        stats.sum_virial,
        ref_stats.sum_virial
    );
    for (p, rp) in sim.particles.iter().zip(ref_sim.particles.iter()) {
        for k in 0..4 {
            assert!(
                rel_close(p.force_pot[k], rp.force_pot[k]),
                "force_pot[{k}] mismatch after update_overrides: got={} ref={}",
                p.force_pot[k],
                rp.force_pot[k]
            );
        }
    }

    // Reload a different config with Tersoff + different species count.
    let tersoff_yaml = r#"
simulation:
  count: 20
  minGridSize: 6.0
  dT: 0.001
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 0.4
  cutoffR: 2.8
  cutoffD: 0.3
  size: { width: 16, height: 16, depth: 16 }
particles:
  C: { color: "94a3b8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  tersoffSimple:
    C-C: { A: 1400.0, B: 350.0, lambda1: 2.5, lambda2: 1.4, beta: 0.2, n: 0.8, cutoffR: 2.8, cutoffD: 0.3 }
"#;
    let tersoff_cfg = parse_yaml_config(tersoff_yaml).unwrap();
    sim.reload_config(&tersoff_cfg, 77);
    sim.step(3);

    let mut fresh_tersoff = CpuSimulation::new(&tersoff_cfg, 77);
    fresh_tersoff.step(3);

    let s1 = sim.stats();
    let s2 = fresh_tersoff.stats();
    assert!(
        rel_close(s1.sum_pe, s2.sum_pe),
        "PE mismatch after reload_config: got={} ref={}",
        s1.sum_pe,
        s2.sum_pe
    );
    assert!(
        rel_close(s1.sum_virial, s2.sum_virial),
        "Virial mismatch after reload_config: got={} ref={}",
        s1.sum_virial,
        s2.sum_virial
    );
    for (p, rp) in sim.particles.iter().zip(fresh_tersoff.particles.iter()) {
        for k in 0..4 {
            assert!(
                rel_close(p.force_pot[k], rp.force_pot[k]),
                "force_pot[{k}] mismatch after reload_config: got={} ref={}",
                p.force_pot[k],
                rp.force_pot[k]
            );
        }
    }
}

#[test]
fn cpu_langevin_keeps_state_finite_under_overflowed_force_and_large_velocity() {
    for boundary in ["periodic", "softWall", "reflect"] {
        let yaml = format!(
            r#"
simulation:
  count: 8
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: {boundary}
  integrator: langevin
  thermostat: none
  langevinGamma: 1.0
  targetVelocity: 2.0
  initTemperature: 0.8
  size: {{ width: 40, height: 40, depth: 40 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 1.0 }}
"#
        );
        let cfg = parse_yaml_config(&yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 42);

        // Particle 0: force * inv_mass overflows f32::MAX to +inf.
        sim.particles[0].force_pot[0] = f32::MAX * 0.5;
        sim.particles[0].vel_inv_mass[3] = 10.0;
        // Particle 1: large finite velocity whose squared length overflows f32::MAX.
        sim.particles[1].vel_inv_mass[0] = 3e25;
        sim.particles[1].vel_inv_mass[1] = 4e25;
        // Particle 2: mixed-sign force overflow.
        sim.particles[2].force_pot[0] = -f32::MAX * 0.5;
        sim.particles[2].force_pot[1] = f32::MAX * 0.5;
        sim.particles[2].vel_inv_mass[3] = 10.0;

        sim.step(5);

        let stats = sim.stats();
        assert!(
            stats.sum_v2.is_finite()
                && stats.sum_ke.is_finite()
                && stats.sum_pe.is_finite()
                && stats.sum_virial.is_finite(),
            "non-finite stats under {boundary}: {stats:?}"
        );
        let snap = sim.snapshot();
        for i in 0..snap.len() {
            for d in 0..3 {
                assert!(
                    snap.positions[i][d].is_finite(),
                    "{boundary}: non-finite pos at {i}[{d}]"
                );
                assert!(
                    snap.velocities[i][d].is_finite(),
                    "{boundary}: non-finite vel at {i}[{d}]"
                );
                assert!(
                    snap.forces[i][d].is_finite(),
                    "{boundary}: non-finite force at {i}[{d}]"
                );
                assert!(
                    snap.unwrapped_positions[i][d].is_finite(),
                    "{boundary}: non-finite unwrapped pos at {i}[{d}]"
                );
            }
            assert!(snap.potential_energies[i].is_finite());
        }
    }
}

#[test]
fn cpu_langevin_clamps_large_finite_velocity_and_zeroes_infinite_acc() {
    let yaml = r#"
simulation:
  count: 2
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 10.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: langevin
  thermostat: none
  langevinGamma: 0.0
  targetVelocity: 0.0
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    // Particle 0: large finite velocity should clamp to (6.0, 8.0, 0.0), not zero or NaN.
    sim.particles[0].vel_inv_mass = [3e25, 4e25, 0.0, 1.0];
    sim.particles[0].force_pot = [0.0; 4];
    // Particle 1: overflowed force * inv_mass should zero velocity instead of producing NaN.
    sim.particles[1].vel_inv_mass = [0.0, 0.0, 0.0, 10.0];
    sim.particles[1].force_pot = [f32::MAX * 0.5, 0.0, 0.0, 0.0];

    sim.step(1);

    let snap = sim.snapshot();
    let idx_by_orig = |orig: u32| snap.orig_ids.iter().position(|&id| id == orig).unwrap();
    let v0 = snap.velocities[idx_by_orig(0)];
    assert!(
        (v0[0] - 6.0).abs() < 1e-4 && (v0[1] - 8.0).abs() < 1e-4 && v0[2] == 0.0,
        "expected clamped velocity (6, 8, 0), got {v0:?}"
    );
    let idx1 = idx_by_orig(1);
    assert_eq!(snap.velocities[idx1], [0.0, 0.0, 0.0]);
    assert!(snap.positions[idx1].iter().all(|c| c.is_finite()));
    assert!(snap.unwrapped_positions[idx1].iter().all(|c| c.is_finite()));
}
