use hive_core::*;

#[test]
fn catalytic_reaction_and_langevin_work() {
    let mut cfg = parse_yaml_config(find_preset("catalytic_reaction").unwrap().yaml).unwrap();
    cfg.simulation.count = 180;
    cfg.simulation.size.width = 40.0;
    cfg.simulation.size.height = 40.0;
    cfg.simulation.conversion_rate = 2;
    let cfg = ValidatedConfig::try_from(cfg).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 99);
    sim.step(120);
    let snap = sim.snapshot();
    // Species 1 is B (product)
    let b_count = snap.types.iter().filter(|&&t| t == 1).count();
    assert!(
        b_count > 0,
        "Expected catalytic A+C->B+C to produce B particles"
    );

    // Test Langevin thermostat convergence
    let mut lcfg = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
    lcfg.simulation.count = 160;
    lcfg.simulation.integrator = IntegratorMode::Langevin;
    lcfg.simulation.thermostat = ThermostatMode::Langevin;
    lcfg.simulation.target_velocity = 3.0;
    lcfg.simulation.langevin_gamma = 2.0;
    let lcfg = ValidatedConfig::try_from(lcfg).unwrap();
    let mut lsim = CpuSimulation::new(&lcfg, 55);
    lsim.step(400);
    let st = lsim.stats();
    let avg_v2 = st.sum_v2 / 160.0;
    assert!(
        avg_v2 > 1.5 && avg_v2 < 5.0,
        "Expected Langevin <v^2> near 3.0, got {avg_v2}"
    );
}

#[test]
fn individual_forces_minimize_nose_hoover_and_annealing() {
    // 1. Magnetic field preserves speed (Lorentz force is orthogonal to velocity)
    let mag_yaml = r#"
simulation:
  count: 16
  minGridSize: 10.0
  dT: 0.001
  maxVelocity: 100.0
  threeDimensions: true
  boundary: periodic
  thermostat: none
  initTemperature: 2.0
  size: { width: 50, height: 50, depth: 50 }
particles:
  ion:
    color: "38bdf8"
    radius: 1.0
    charge: 1.5
interactions:
  magnetic_field:
    ion: { bx: 0.0, by: 0.0, bz: 2.0 }
"#;
    let mag_cfg = ValidatedConfig::try_from(parse_yaml_config(mag_yaml).unwrap()).unwrap();
    let mut mag_sim = CpuSimulation::new(&mag_cfg, 11);
    let ke0 = mag_sim.stats().sum_ke;
    mag_sim.step(200);
    let ke1 = mag_sim.stats().sum_ke;
    assert!(
        ((ke1 - ke0) / ke0.max(1e-4)).abs() < 0.01,
        "Magnetic field changed KE: {ke0} -> {ke1}"
    );

    // 2. Gravity, ElectricField, Vortex, HarmonicTrap YAML parsing & non-zero forces
    let ext_yaml = r#"
simulation:
  count: 8
  minGridSize: 10.0
  dT: 0.002
  threeDimensions: false
  boundary: softWall
  thermostat: none
  size: { width: 40, height: 40 }
particles:
  q:
    color: "ffffff"
    radius: 1.0
    charge: 2.0
    mass: 1.5
interactions:
  gravity:
    q: { force: -1.0 }
  electric_field:
    global: { ex: 0.5, ey: 0.0 }
  vortex:
    global: { cx: 20.0, cy: 20.0, strength: 2.0, inward: 0.5 }
  harmonic_trap:
    q: { cx: 20.0, cy: 20.0, k: 1.5 }
"#;
    let ext_cfg = ValidatedConfig::try_from(parse_yaml_config(ext_yaml).unwrap()).unwrap();
    let mut ext_sim = CpuSimulation::new(&ext_cfg, 3);
    ext_sim.step(20);
    let snap = ext_sim.snapshot();
    assert!(snap
        .forces
        .iter()
        .any(|f| f[0].abs() > 0.1 || f[1].abs() > 0.1));

    // 3. Minimize strictly reduces potential energy on an LJ cluster
    let mut min_cfg = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
    min_cfg.simulation.count = 80;
    min_cfg.simulation.integrator = IntegratorMode::Minimize;
    min_cfg.simulation.size.width = 40.0;
    min_cfg.simulation.size.height = 40.0;
    let validated_min_cfg = ValidatedConfig::try_from(min_cfg.clone()).unwrap();
    let mut min_sim = CpuSimulation::new(&validated_min_cfg, 8);
    let pe0 = min_sim.stats().sum_pe;
    min_sim.step(80);
    let pe1 = min_sim.stats().sum_pe;
    assert!(pe1 < pe0, "Minimize did not lower PE: {pe0} -> {pe1}");

    // 4. Nose-Hoover + Annealing schedule check
    let ice_cfg = parse_yaml_config(include_str!(
        "../../../../tests/fixtures/water_hexagonal_ice.yml"
    ))
    .unwrap();
    let (v2_start, _, s0, _) = ice_cfg.anneal_target_at_step(0).unwrap();
    let (v2_mid, _, s1, _) = ice_cfg.anneal_target_at_step(800).unwrap();
    assert_eq!(s0, 0);
    assert_eq!(s1, 1);
    assert!(v2_start > v2_mid);

    let mut nh_cfg = min_cfg;
    nh_cfg.simulation.integrator = IntegratorMode::VelocityVerlet;
    nh_cfg.simulation.thermostat = ThermostatMode::NoseHoover;
    nh_cfg.simulation.target_velocity = 2.5;
    let nh_cfg = ValidatedConfig::try_from(nh_cfg).unwrap();
    let mut nh_sim = CpuSimulation::new(&nh_cfg, 12);
    nh_sim.step(300);
    let nh_v2 = nh_sim.stats().sum_v2 / 80.0;
    assert!(nh_v2.is_finite() && nh_v2 > 0.2);

    // 5. All catalog models step cleanly on CPU without NaN at reduced particle count.
    for p in builtin_presets() {
        let mut c = parse_yaml_config(p.yaml).unwrap();
        // Structured presets require an integer number of complete unit cells.
        if c.simulation.initial_cell.is_none() {
            c.simulation.count = c.simulation.count.min(120);
        }
        let c = ValidatedConfig::try_from(c).unwrap();
        let mut s = CpuSimulation::new(&c, 1);
        s.step(10);
        let st = s.stats();
        assert!(
            st.sum_ke.is_finite() && st.sum_pe.is_finite(),
            "NaN in {}",
            p.id
        );
    }

    // 6. Verify 16-byte aligned GPU struct sizes match WGSL contracts
    use hive_core::{
        AuxParticleGpu, GpuStatsOut, PairInteractionGpu, ParticleGpu, ReactionRuleGpu,
        SimUniformsGpu, SpeciesGpu,
    };
    assert_eq!(std::mem::size_of::<ParticleGpu>(), 64);
    assert_eq!(std::mem::size_of::<AuxParticleGpu>(), 16);
    assert_eq!(std::mem::size_of::<SpeciesGpu>(), 144);
    assert_eq!(std::mem::size_of::<PairInteractionGpu>(), 240);
    assert_eq!(std::mem::size_of::<SimUniformsGpu>(), 160);
    assert_eq!(std::mem::size_of::<GpuStatsOut>(), 16);
    assert_eq!(std::mem::size_of::<ReactionRuleGpu>(), 32);
}

#[test]
fn reaction_barrier_uses_relative_kinetic_energy_for_unequal_masses() {
    use hive_core::{AuxParticleGpu, ParticleGpu};

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 2
  dT: 0.001
  minGridSize: 5
  size: { width: 20, height: 20 }
  conversionRate: 1
  thermostat: none
particles:
  A: { color: "ffffff", radius: 1, distribution: 1, mass: 2 }
  B: { color: "ffffff", radius: 1, distribution: 1, mass: 8 }
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 4
    probability: 1
"#,
    )
    .unwrap();
    let mut particles = Vec::new();
    let mut aux = Vec::new();
    for (i, (x, vx, inv_mass)) in [(5.0, 1.0, 0.5), (7.0, -1.0, 0.125)]
        .into_iter()
        .enumerate()
    {
        particles.push(ParticleGpu {
            pos_radius: [x, 5.0, 0.0, 1.0],
            vel_inv_mass: [vx, 0.0, 0.0, inv_mass],
            force_pot: [0.0; 4],
            meta: [i as u32, i as u32, u32::MAX, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [x, 5.0, 0.0, 0.0],
        });
    }
    // Relative kinetic energy = 0.5 * 2² / (0.5 + 0.125) = 3.2.
    for (barrier, expected_products) in [(2.0, 2), (4.0, 1)] {
        cfg.reactions[0].energy_barrier = barrier;
        let mut sim = CpuSimulation::from_particles(&cfg, particles.clone(), aux.clone(), 13);
        sim.step(1);
        let product_count = sim.snapshot().types.iter().filter(|&&t| t == 1).count();
        assert_eq!(product_count, expected_products, "barrier {barrier}");
    }
}

#[test]
fn thermostat_resolver_handles_annealing_and_independent_overrides() {
    use hive_core::{AnnealStage, RuntimeOverrides};

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 4
  dT: 0.001
  minGridSize: 5
  size: { width: 20, height: 20 }
  targetVelocity: 1.0
  targetVelocityStrength: 0.5
particles:
  A: { color: "ffffff", radius: 1, distribution: 1 }
"#,
    )
    .unwrap();
    cfg.annealing = vec![AnnealStage {
        name: "cool".into(),
        duration_steps: 100,
        start_target_v2: 10.0,
        end_target_v2: 2.0,
        strength: 3.5,
        enabled: true,
    }];

    // No overrides: both target_velocity and strength follow the annealing stage at step 50.
    let empty = RuntimeOverrides::default();
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &empty);
    assert!((v2 - 6.0).abs() < 1e-5, "expected 6.0, got {v2}");
    assert!(
        (strength - 3.5).abs() < 1e-5,
        "expected 3.5, got {strength}"
    );

    // `overrides.sim.target_velocity` fixes target_velocity while strength still anneals.
    let mut ov_sim_v2 = RuntimeOverrides::default();
    ov_sim_v2.sim.target_velocity = Some(2.25);
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov_sim_v2);
    assert!((v2 - 2.25).abs() < 1e-5);
    assert!((strength - 3.5).abs() < 1e-5);

    // `overrides.sim.target_velocity_strength` fixes strength while target_velocity still anneals.
    let mut ov_sim_str = RuntimeOverrides::default();
    ov_sim_str.sim.target_velocity_strength = Some(0.75);
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov_sim_str);
    assert!((v2 - 6.0).abs() < 1e-5);
    assert!((strength - 0.75).abs() < 1e-5);

    // `overrides.params` supports camelCase, snake_case, and kebab-case independently.
    for key in [
        "simulation.targetVelocity",
        "simulation.target_velocity",
        "simulation.target-velocity",
    ] {
        let mut ov = RuntimeOverrides::default();
        ov.params.insert(key.into(), 4.5);
        let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov);
        assert!((v2 - 4.5).abs() < 1e-5, "key {key} gave v2={v2}");
        assert!(
            (strength - 3.5).abs() < 1e-5,
            "key {key} changed strength={strength}"
        );
    }

    for key in [
        "simulation.targetVelocityStrength",
        "simulation.target_velocity_strength",
    ] {
        let mut ov = RuntimeOverrides::default();
        ov.params.insert(key.into(), 1.25);
        let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov);
        assert!((v2 - 6.0).abs() < 1e-5, "key {key} changed v2={v2}");
        assert!(
            (strength - 1.25).abs() < 1e-5,
            "key {key} gave strength={strength}"
        );
    }

    // `overrides.params` takes precedence over `overrides.sim`, matching `apply_overrides`.
    let mut ov_both = RuntimeOverrides::default();
    ov_both.sim.target_velocity = Some(1.5);
    ov_both
        .params
        .insert("simulation.target_velocity".into(), 7.5);
    let (v2, strength) = cfg.resolve_thermostat_targets(50, &ov_both);
    assert!((v2 - 7.5).abs() < 1e-5);
    assert!((strength - 3.5).abs() < 1e-5);
}

#[test]
fn conversion_rate_zero_disables_reactions_and_set_param_allows_zero() {
    use hive_core::should_run_reactions;

    assert!(!should_run_reactions(0, 0));
    assert!(!should_run_reactions(1, 0));
    assert!(!should_run_reactions(100, 0));
    assert!(!should_run_reactions(0, 1));
    assert!(should_run_reactions(1, 1));
    assert!(should_run_reactions(5, 5));
    assert!(!should_run_reactions(4, 5));

    let mut cfg = parse_yaml_config(
        r#"
simulation:
  count: 16
  dT: 0.001
  minGridSize: 5
  size: { width: 12, height: 12 }
  conversionRate: 1
  thermostat: none
particles:
  A:
    color: "ff0000"
    radius: 1
    distribution: 1
    convertTo: { type: B, chance: 1.0 }
  B:
    color: "00ff00"
    radius: 1
    distribution: 1
reactions:
  - reactants: [A, B]
    products: [B, B]
    cutoff: 10.0
    probability: 1.0
"#,
    )
    .unwrap();

    assert!(cfg.set_param_by_path("simulation.conversionRate", 0.0));
    assert_eq!(cfg.simulation.conversion_rate, 0);
    assert!(!cfg.should_run_reactions_at_step(1));

    assert!(cfg.set_param_by_path("simulation.conversion_rate", -3.0));
    assert_eq!(cfg.simulation.conversion_rate, 0);

    let validated = ValidatedConfig::try_from(cfg).unwrap();
    let mut sim = CpuSimulation::new(&validated, 42);
    let types_before = sim.snapshot().types;
    sim.step(10);
    let types_after = sim.snapshot().types;
    assert_eq!(
        types_before, types_after,
        "conversionRate: 0 must disable both reactions and convertTo"
    );
}

#[test]
fn zero_probability_pair_reaction_never_fires_even_when_rng_is_zero() {
    use hive_core::potentials::{derive_rng_seed, rand_f32};
    use hive_core::{AuxParticleGpu, ParticleGpu};

    // Invert pcg_hash(input) == 0:
    // state = input * 747_796_405 + 2_891_336_453 == 0 (mod 2^32).
    let mut inv_mult = 1u32;
    for _ in 0..5 {
        inv_mult = inv_mult.wrapping_mul(2u32.wrapping_sub(747_796_405u32.wrapping_mul(inv_mult)));
    }
    assert_eq!(747_796_405u32.wrapping_mul(inv_mult), 1);
    let zero_hash_input = 0u32.wrapping_sub(2_891_336_453).wrapping_mul(inv_mult);
    assert_eq!(rand_f32(zero_hash_input), 0.0);

    // Choose seed so that on step_idx = 1 with orig_ids (0, 1) and salt = 1,
    // the pair reaction RNG input equals `zero_hash_input` and `rand_f32` returns 0.0.
    let target_rng_seed = zero_hash_input ^ 1u32.wrapping_mul(1_664_525) ^ 747_796_405u32 ^ 1u32;
    let seed = u64::from(target_rng_seed ^ 0x9e37_79b9);
    assert_eq!(derive_rng_seed(seed), target_rng_seed);

    let cfg = ValidatedConfig::try_from(
        parse_yaml_config(
            r#"
simulation:
  count: 2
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

    let mut sim = CpuSimulation::from_particles(&cfg, particles, aux, seed);
    sim.step(1);
    let types = sim.snapshot().types;
    assert_eq!(
        types.iter().filter(|&&t| t == 0).count(),
        1,
        "probability: 0.0 must never fire even when rand_f32 returns 0.0"
    );
    assert_eq!(types.iter().filter(|&&t| t == 1).count(), 1);
}
