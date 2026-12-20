use hive_core::gpu_types::{sw_triplet_index, PAIR_STILLINGER_WEBER};
use hive_core::{
    parse_yaml_config, validate_config, AuxParticleGpu, CpuSimulation, ParticleGpu,
    ValidatedConfig, ValidationLevel,
};

fn build_si_ge_yaml(rules_block: &str) -> String {
    format!(
        r#"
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
  size: {{ width: 16, height: 16, depth: 16 }}
particles:
  Si: {{ color: "f59e0b", radius: 0.9, mass: 1.0, distribution: 1 }}
  Ge: {{ color: "38bdf8", radius: 0.9, mass: 2.0, distribution: 1 }}
interactions:
  stillinger_weber:
{rules_block}
"#
    )
}

#[test]
fn sw_packing_and_cpu_forces_are_order_independent_for_pure_and_mixed_triplets() {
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
      cosTheta0: -0.3333333"#;
    let si_si_ge = r#"    Si-Si-Ge:
      epsilon: 1.9
      lambda: 25.0
      cosTheta0: -0.25"#;

    let cfg_fwd = parse_yaml_config(&build_si_ge_yaml(&format!("{si_si_si}\n{si_si_ge}"))).unwrap();
    let cfg_rev = parse_yaml_config(&build_si_ge_yaml(&format!("{si_si_ge}\n{si_si_si}"))).unwrap();

    // Both orderings must pass validation (with a warning for implicit (Si, Ge) defaults, zero errors).
    let val_fwd = ValidatedConfig::try_from(cfg_fwd.clone()).expect("fwd config must be valid");
    let val_rev = ValidatedConfig::try_from(cfg_rev.clone()).expect("rev config must be valid");
    assert!(
        val_fwd
            .diagnostics()
            .iter()
            .any(|m| m.level == ValidationLevel::Warning && m.message.contains("Si-Si-Ge")),
        "expected implicit pair default warning for (Si, Ge)"
    );
    assert!(
        val_rev
            .diagnostics()
            .iter()
            .any(|m| m.level == ValidationLevel::Warning && m.message.contains("Si-Si-Ge")),
        "expected implicit pair default warning for (Si, Ge)"
    );

    let pairs_fwd = cfg_fwd.try_to_gpu_pair_table().unwrap();
    let pairs_rev = cfg_rev.try_to_gpu_pair_table().unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&pairs_fwd),
        bytemuck::cast_slice::<_, u8>(&pairs_rev),
        "PairInteractionGpu tables must be bit-identical regardless of rule order"
    );

    let triplets_fwd = cfg_fwd.try_to_gpu_sw_triplets().unwrap();
    let triplets_rev = cfg_rev.try_to_gpu_sw_triplets().unwrap();
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&triplets_fwd),
        bytemuck::cast_slice::<_, u8>(&triplets_rev),
        "SwTripletGpu tables must be bit-identical regardless of rule order"
    );

    // (Si, Si) pair entry preserves Si-Si-Si parameters without Si-Si-Ge overwriting them.
    let n = 2usize;
    let si_si = pairs_fwd[0];
    assert_ne!(si_si.meta[0] & PAIR_STILLINGER_WEBER, 0);
    assert_eq!(si_si.sw_two, [2.168, 2.0951, 1.80, 7.049_556]);
    assert_eq!(si_si.sw_three, [0.602_224_6, 4.0, 0.0, 21.0]);
    assert_eq!(si_si.sw_angle[0], 1.20);
    assert!((si_si.sw_angle[1] - (-0.333_333_3)).abs() < 1e-6);

    // SwTripletGpu stores independent angular parameters for Si-Si-Si and Si-Si-Ge.
    assert_eq!(
        triplets_fwd[sw_triplet_index(0, 0, 0, n)].params,
        [2.168, 21.0, -0.333_333_3, 1.0]
    );
    assert_eq!(
        triplets_fwd[sw_triplet_index(0, 0, 1, n)].params,
        [1.9, 25.0, -0.25, 1.0]
    );

    // CPU forces and potential energies must be identical across both rule orderings.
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

    let sim_fwd = CpuSimulation::from_particles(&cfg_fwd, vec![p0, p1, p2], vec![a0, a1, a2], 42);
    let sim_rev = CpuSimulation::from_particles(&cfg_rev, vec![p0, p1, p2], vec![a0, a1, a2], 42);
    let snap_fwd = sim_fwd.snapshot();
    let snap_rev = sim_rev.snapshot();
    assert_eq!(snap_fwd.forces, snap_rev.forces);
    assert_eq!(snap_fwd.potential_energies, snap_rev.potential_energies);
}

#[test]
fn sw_mixed_triplet_with_only_lambda_and_cos_theta0_preserves_pair_params() {
    let rules = r#"    Si-Si-Si:
      epsilon: 2.5
      sigma: 2.25
      a: 1.75
      A: 6.5
      B: 0.72
      p: 5.0
      q: 1.0
      lambda: 18.0
      gamma: 1.35
      cosTheta0: -0.4
    Si-Si-Ge:
      lambda: 30.0
      cosTheta0: -0.1"#;
    let cfg = parse_yaml_config(&build_si_ge_yaml(rules)).unwrap();
    let pairs = cfg.try_to_gpu_pair_table().unwrap();
    let triplets = cfg.try_to_gpu_sw_triplets().unwrap();

    let si_si = pairs[0];
    assert_eq!(si_si.sw_two, [2.5, 2.25, 1.75, 6.5]);
    assert_eq!(si_si.sw_three, [0.72, 5.0, 1.0, 18.0]);
    assert_eq!(si_si.sw_angle[0], 1.35);
    assert_eq!(si_si.sw_angle[1], -0.4);

    assert_eq!(
        triplets[sw_triplet_index(0, 0, 1, 2)].params,
        [1.0, 30.0, -0.1, 1.0]
    );
}

#[test]
fn sw_validation_rejects_conflicting_shared_pair_parameters() {
    let conflict_yaml = r#"
simulation:
  count: 6
  minGridSize: 4.5
  dT: 0.001
  threeDimensions: true
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ff0000", radius: 1.0, distribution: 1 }
  B: { color: "00ff00", radius: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-B:
      epsilon: 1.9
      sigma: 1.85
      a: 1.8
      gamma: 1.15
    B-A-B:
      epsilon: 1.5
      sigma: 1.95
      cutoffFactor: 1.75
      gamma: 1.25
"#;
    let cfg = parse_yaml_config(conflict_yaml).unwrap();
    let msgs = validate_config(&cfg);
    let errors: Vec<&str> = msgs
        .iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .map(|m| m.message.as_str())
        .collect();
    assert!(
        errors.iter().any(|m| m.contains("(A, B)")
            && m.contains("`sigma`")
            && m.contains("A-B-B")
            && m.contains("B-A-B")),
        "expected sigma conflict error naming pair and both rules, got: {errors:?}"
    );
    assert!(
        errors.iter().any(|m| m.contains("(A, B)")
            && m.contains("`a`")
            && m.contains("A-B-B")
            && m.contains("B-A-B")),
        "expected cutoff alias `a` conflict error, got: {errors:?}"
    );
    assert!(
        errors.iter().any(|m| m.contains("(A, B)")
            && m.contains("`gamma`")
            && m.contains("A-B-B")
            && m.contains("B-A-B")),
        "expected gamma conflict error, got: {errors:?}"
    );

    assert!(
        ValidatedConfig::try_from(cfg).is_err(),
        "ValidatedConfig::try_from must reject conflicting SW shared-pair parameters"
    );

    // Pair-defining A-B-B vs B-A-A with conflicting epsilon and bigA must also be rejected.
    let pair_owner_conflict = r#"
simulation:
  count: 6
  minGridSize: 4.5
  dT: 0.001
  threeDimensions: true
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ff0000", radius: 1.0, distribution: 1 }
  B: { color: "00ff00", radius: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-B:
      epsilon: 1.9
      A: 7.0
      a: 1.8
    B-A-A:
      epsilon: 2.1
      bigA: 6.5
      a: 1.8
"#;
    let cfg2 = parse_yaml_config(pair_owner_conflict).unwrap();
    let err2 = ValidatedConfig::try_from(cfg2)
        .expect_err("conflicting pair-defining A-B-B and B-A-A must fail validation");
    let errs2: Vec<&str> = err2.errors().map(|m| m.message.as_str()).collect();
    assert!(
        errs2
            .iter()
            .any(|m| m.contains("(A, B)") && m.contains("`epsilon`")),
        "expected epsilon conflict between A-B-B and B-A-A, got: {errs2:?}"
    );
    assert!(
        errs2
            .iter()
            .any(|m| m.contains("(A, B)") && m.contains("`A`")),
        "expected A/bigA conflict between A-B-B and B-A-A, got: {errs2:?}"
    );
}

#[test]
fn sw_cutoff_a_does_not_collide_with_big_a_in_validation_or_packing() {
    let rules = r#"    Si-Si-Si:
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
    Si-Si-Ge:
      a: 1.80
      lambda: 25.0"#;
    let cfg = parse_yaml_config(&build_si_ge_yaml(rules)).unwrap();
    ValidatedConfig::try_from(cfg.clone())
        .expect("omitting `A` while specifying `a: 1.80` must not conflict with `A: 7.049556`");
    let pairs = cfg.try_to_gpu_pair_table().unwrap();
    // (Si, Ge) only got `a: 1.80`, so `A` must remain silicon default 7.049556 (not 1.80).
    assert_eq!(pairs[1].sw_two[2], 1.80);
    assert_eq!(pairs[1].sw_two[3], 7.049_556);
}

#[test]
fn sw_validation_warns_on_mixed_triplet_implicit_pair_defaults() {
    let yaml = r#"
simulation:
  count: 6
  minGridSize: 4.5
  dT: 0.001
  threeDimensions: true
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ff0000", radius: 1.0, distribution: 1 }
  B: { color: "00ff00", radius: 1.0, distribution: 1 }
  C: { color: "0000ff", radius: 1.0, distribution: 1 }
interactions:
  stillinger_weber:
    A-B-C:
      epsilon: 2.5
      sigma: 1.8
      a: 1.7
      lambda: 19.0
      gamma: 1.1
      cosTheta0: -0.25
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let validated = ValidatedConfig::try_from(cfg.clone())
        .expect("single mixed triplet without pair-defining rules should warn, not error");
    let warnings: Vec<&str> = validated
        .diagnostics()
        .iter()
        .filter(|m| m.level == ValidationLevel::Warning)
        .map(|m| m.message.as_str())
        .collect();
    assert!(
        warnings
            .iter()
            .any(|m| m.contains("A-B-C") && m.contains("(A, B)")),
        "expected warning for implicit pair (A, B), got: {warnings:?}"
    );
    assert!(
        warnings
            .iter()
            .any(|m| m.contains("A-B-C") && m.contains("(A, C)")),
        "expected warning for implicit pair (A, C), got: {warnings:?}"
    );

    // Packer initializes (A, B) and (A, C) with explicit fields + silicon defaults for A, B, p, q.
    let pairs = cfg.try_to_gpu_pair_table().unwrap();
    let n = 3usize;
    for (a, b) in [(0, 1), (1, 0), (0, 2), (2, 0)] {
        let idx = a * n + b;
        assert_eq!(pairs[idx].sw_two, [2.5, 1.8, 1.7, 7.049_556]);
        assert_eq!(pairs[idx].sw_three, [0.602_224_6, 4.0, 0.0, 19.0]);
        assert_eq!(pairs[idx].sw_angle[0], 1.1);
        assert_eq!(pairs[idx].sw_angle[1], -0.25);
    }
}

#[test]
fn sw_global_and_specific_triplets_are_order_independent() {
    let global = r#"    global:
      epsilon: 1.5
      sigma: 2.0
      a: 1.8
      lambda: 10.0
      gamma: 1.2
      cosTheta0: -0.3333333"#;
    let si = r#"    Si-Si-Si:
      epsilon: 2.168
      sigma: 2.0951
      lambda: 21.0"#;

    let cfg_fwd = parse_yaml_config(&build_si_ge_yaml(&format!("{global}\n{si}"))).unwrap();
    let cfg_rev = parse_yaml_config(&build_si_ge_yaml(&format!("{si}\n{global}"))).unwrap();

    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&cfg_fwd.try_to_gpu_pair_table().unwrap()),
        bytemuck::cast_slice::<_, u8>(&cfg_rev.try_to_gpu_pair_table().unwrap())
    );
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&cfg_fwd.try_to_gpu_sw_triplets().unwrap()),
        bytemuck::cast_slice::<_, u8>(&cfg_rev.try_to_gpu_sw_triplets().unwrap())
    );
}
