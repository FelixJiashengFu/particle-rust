use hive_core::*;

#[test]
fn small_particle_counts_and_grid_cap_never_panic_or_nan() {
    let base_yaml = find_preset("morse_liquids").unwrap().yaml;
    let mut cfg = parse_yaml_config(base_yaml).unwrap();

    for count in [0u32, 1, 2, 7, 31] {
        for &is_3d in &[false, true] {
            for &boundary in &[
                BoundaryMode::Periodic,
                BoundaryMode::SoftWall,
                BoundaryMode::Reflect,
            ] {
                cfg.simulation.count = count;
                cfg.simulation.three_dimensions = is_3d;
                cfg.simulation.boundary = boundary;
                let validated = ValidatedConfig::try_from(cfg.clone()).unwrap();
                let mut sim = CpuSimulation::new(&validated, 123);
                sim.step(30);
                let snap = sim.snapshot();
                assert_eq!(snap.len(), count as usize);
                for (p, v) in snap.positions.iter().zip(snap.velocities.iter()) {
                    assert!(p.iter().all(|x| x.is_finite()));
                    assert!(v.iter().all(|x| x.is_finite()));
                }
            }
        }
    }

    // Verify grid cap <= 262,144 on huge box
    let mut huge = SimulationConfig::default();
    huge.simulation.size.width = 5000.0;
    huge.simulation.size.height = 5000.0;
    huge.simulation.size.depth = 5000.0;
    huge.simulation.min_grid_size = 5.0;
    huge.simulation.three_dimensions = true;
    let (cell_size, cells) = huge.effective_grid();
    assert!(cell_size[0] > 5.0 && cell_size[1] > 5.0 && cell_size[2] > 5.0);
    assert!(cells[0] * cells[1] * cells[2] <= hive_core::MAX_GRID_CELLS);
}

#[test]
fn particle_and_species_limit_validation_and_allocation_guards() {
    use hive_core::{
        ensure_valid_config, try_init_particles, ParticleDef, SpeciesSpec, MAX_PARTICLE_COUNT,
        MAX_SPECIES_COUNT,
    };

    let make_cfg = |count: u32, species_count: usize| {
        let mut cfg = parse_yaml_config(
            "simulation:\n  count: 10\n  dT: 0.002\n  minGridSize: 5.0\n  size:\n    width: 100\n    height: 100\nparticles:\n  S0:\n    mass: 1.0\n",
        )
        .unwrap();
        cfg.simulation.count = count;
        cfg.particles = (0..species_count)
            .map(|i| SpeciesSpec {
                name: format!("S{i}"),
                def: ParticleDef::default(),
            })
            .collect();
        cfg
    };

    // Below and at MAX_PARTICLE_COUNT pass validation
    for count in [MAX_PARTICLE_COUNT - 1, MAX_PARTICLE_COUNT] {
        let cfg = make_cfg(count, 1);
        let msgs = validate_config(&cfg);
        assert!(
            !msgs.iter().any(|m| m.level == ValidationLevel::Error),
            "expected count={count} to be valid, got: {msgs:?}"
        );
        assert!(ensure_valid_config(&cfg).is_ok());
    }

    // Above MAX_PARTICLE_COUNT fails validation and try_init_particles without allocating
    for count in [MAX_PARTICLE_COUNT + 1, 2_000_000_000] {
        let cfg = make_cfg(count, 1);
        let msgs = validate_config(&cfg);
        let err = msgs
            .iter()
            .find(|m| m.level == ValidationLevel::Error)
            .expect("expected validation error for excessive particle count");
        assert!(err.message.contains(&count.to_string()));
        assert!(err.message.contains(&MAX_PARTICLE_COUNT.to_string()));
        assert!(ensure_valid_config(&cfg).is_err());

        let init_err = try_init_particles(&cfg, 42)
            .err()
            .expect("try_init_particles must reject excessive particle count");
        assert!(init_err
            .to_string()
            .contains(&MAX_PARTICLE_COUNT.to_string()));
        assert!(CpuSimulation::try_new(&cfg, 42).is_err());
    }

    // Below and at MAX_SPECIES_COUNT pass validation and pair table creation
    for species_count in [MAX_SPECIES_COUNT - 1, MAX_SPECIES_COUNT] {
        let cfg = make_cfg(10, species_count);
        let msgs = validate_config(&cfg);
        assert!(
            !msgs.iter().any(|m| m.level == ValidationLevel::Error),
            "expected species_count={species_count} to be valid, got: {msgs:?}"
        );
        assert!(ensure_valid_config(&cfg).is_ok());
        let table = cfg
            .try_to_gpu_pair_table()
            .expect("pair table within limit should succeed");
        assert_eq!(table.len(), species_count * species_count);
    }

    // Above MAX_SPECIES_COUNT fails validation, try_to_gpu_pair_table, and try_init_particles
    for species_count in [MAX_SPECIES_COUNT + 1, 5000] {
        let cfg = make_cfg(10, species_count);
        let msgs = validate_config(&cfg);
        let err = msgs
            .iter()
            .find(|m| m.level == ValidationLevel::Error)
            .expect("expected validation error for excessive species count");
        assert!(err.message.contains(&species_count.to_string()));
        assert!(err.message.contains(&MAX_SPECIES_COUNT.to_string()));
        assert!(ensure_valid_config(&cfg).is_err());

        let pair_err = cfg
            .try_to_gpu_pair_table()
            .expect_err("try_to_gpu_pair_table must reject excessive species count");
        assert!(pair_err
            .to_string()
            .contains(&MAX_SPECIES_COUNT.to_string()));
        assert!(try_init_particles(&cfg, 42).is_err());
        assert!(CpuSimulation::try_new(&cfg, 42).is_err());
    }
}

#[test]
fn validate_config_rejects_non_finite_floats_without_panicking() {
    for literal in [".inf", "-.inf", ".nan"] {
        let yaml = format!(
            r#"
simulation:
  count: 4
  dT: {literal}
  minGridSize: {literal}
  maxVelocity: {literal}
  maxForce: {literal}
  initTemperature: {literal}
  threeDimensions: true
  size:
    width: {literal}
    height: {literal}
    depth: {literal}
particles:
  A:
    color: "ffffff"
    radius: {literal}
    distribution: {literal}
    mass: {literal}
    charge: {literal}
    convertTo:
      type: A
      chance: {literal}
interactions:
  morse:
    A-A: {{ De: {literal}, a: 1.5, re: 2.5 }}
  gravity:
    global: {{ force: {literal} }}
annealing:
  - name: "bad"
    duration_steps: 10
    start_target_v2: {literal}
    end_target_v2: {literal}
    strength: {literal}
reactions:
  - reactants: ["A", "A"]
    products: ["A", "A"]
    cutoff: {literal}
    probability: {literal}
    energy_barrier: {literal}
bond_rules:
  - pair: "A-A"
    cutoff: {literal}
    radius: {literal}
"#
        );

        let cfg = parse_yaml_config(&yaml)
            .unwrap_or_else(|e| panic!("YAML with `{literal}` should parse: {e:#}"));
        let msgs = validate_config(&cfg);
        let error_msgs: Vec<&str> = msgs
            .iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .map(|m| m.message.as_str())
            .collect();

        for expected in [
            "simulation.dT",
            "simulation.minGridSize",
            "simulation.size.width",
            "simulation.size.height",
            "simulation.size.depth",
            "simulation.maxVelocity",
            "simulation.maxForce",
            "simulation.initTemperature",
            "particles.A.mass",
            "particles.A.radius",
            "particles.A.distribution",
            "particles.A.charge",
            "particles.A.convertTo.chance",
            "interactions.morse.A-A.De",
            "interactions.gravity.global.force",
            "annealing[0].start_target_v2",
            "annealing[0].end_target_v2",
            "annealing[0].strength",
            "reactions[0].cutoff",
            "reactions[0].probability",
            "reactions[0].energy_barrier",
            "bond_rules[0].cutoff",
            "bond_rules[0].radius",
        ] {
            assert!(
                error_msgs.iter().any(|m| m.contains(expected)),
                "Missing validation error for `{expected}` with `{literal}`; got: {error_msgs:?}"
            );
        }

        // effective_grid must also never panic or loop forever on non-finite configs
        let (eff_g, cells) = cfg.effective_grid();
        assert!(eff_g.iter().all(|w| w.is_finite()));
        assert_eq!(cells, [1, 1, 1]);
    }
}

#[test]
fn init_particles_defensively_handles_non_finite_configs_without_panicking() {
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let mut cfg = parse_yaml_config(find_preset("morse_liquids").unwrap().yaml).unwrap();
        cfg.simulation.count = 8;
        cfg.simulation.three_dimensions = true;
        cfg.simulation.size.width = bad;
        cfg.simulation.size.height = bad;
        cfg.simulation.size.depth = bad;
        cfg.simulation.init_temperature = Some(bad);
        for sp in &mut cfg.particles {
            sp.def.mass = bad;
            sp.def.radius = bad;
            sp.def.distribution = bad;
        }
        let init = hive_core::init_particles(&cfg, 42);
        assert_eq!(init.particles.len(), 8);
        for p in &init.particles {
            assert!(p.pos_radius.iter().all(|v| v.is_finite()));
            assert!(p.vel_inv_mass.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn gpu_uniforms_and_species_pack_global_forces_without_dead_uniform_fields() {
    use hive_core::{
        IndividualForceRule, ParticleDef, SimUniformsGpu, SimulationConfig, SpeciesSpec,
    };
    use std::collections::BTreeMap;

    assert_eq!(std::mem::size_of::<SimUniformsGpu>(), 160);

    let cfg = SimulationConfig {
        particles: vec![
            SpeciesSpec {
                name: "A".into(),
                def: ParticleDef::default(),
            },
            SpeciesSpec {
                name: "B".into(),
                def: ParticleDef::default(),
            },
        ],
        individual: vec![
            IndividualForceRule {
                target: None,
                kind: ForceKind::Gravity,
                params: BTreeMap::from([("gy".into(), -0.5)]),
            },
            IndividualForceRule {
                target: None,
                kind: ForceKind::Vortex,
                params: BTreeMap::from([("strength".into(), 2.5), ("inward".into(), 0.75)]),
            },
        ],
        ..Default::default()
    };

    let uniforms = cfg.to_gpu_uniforms(42, 7);
    assert_eq!(uniforms.modes[2], 42);
    assert_eq!(
        uniforms.modes[3],
        hive_core::potentials::step_rng_key(7, 42)
    );
    assert_eq!(uniforms.counts[1], 2);

    // Global individual forces are packed per-species in SpeciesGpu.
    let species = cfg.to_gpu_species();
    assert_eq!(species.len(), 2);
    for sp in &species {
        assert!((sp.gravity_vec[1] - (-0.5)).abs() < 1e-6);
        assert!((sp.gravity_vec[3] - 0.75).abs() < 1e-6);
        assert!((sp.vortex_params[3] - 2.5).abs() < 1e-6);
    }
}

#[test]
fn passes_per_frame_validation_and_clamping() {
    use hive_core::{RuntimeOverrides, MAX_PASSES_PER_FRAME};

    let make_yaml = |passes: u32| {
        format!(
            r#"
simulation:
  count: 10
  passesPerFrame: {passes}
particles:
  A:
    mass: 1.0
"#
        )
    };

    // Out-of-range values produce ValidationLevel::Error.
    for bad in [0u32, MAX_PASSES_PER_FRAME + 1, u32::MAX] {
        let cfg = parse_yaml_config(&make_yaml(bad)).unwrap();
        let msgs = validate_config(&cfg);
        assert!(
            msgs.iter()
                .any(|m| m.level == ValidationLevel::Error && m.message.contains("passesPerFrame")),
            "expected passesPerFrame validation error for {bad}, got {msgs:?}"
        );
    }

    // Boundary values 1 and MAX_PASSES_PER_FRAME are valid.
    for good in [1u32, MAX_PASSES_PER_FRAME] {
        let cfg = parse_yaml_config(&make_yaml(good)).unwrap();
        let errs: Vec<_> = validate_config(&cfg)
            .into_iter()
            .filter(|m| m.level == ValidationLevel::Error)
            .collect();
        assert!(
            errs.is_empty(),
            "expected no errors for passesPerFrame={good}, got {errs:?}"
        );
    }

    // apply_overrides clamps both override values and out-of-range base values.
    let base_huge = parse_yaml_config(&make_yaml(u32::MAX)).unwrap();
    let eff_default = base_huge.apply_overrides(&RuntimeOverrides::default());
    assert_eq!(
        eff_default.simulation.passes_per_frame,
        MAX_PASSES_PER_FRAME
    );

    let mut ov = RuntimeOverrides::default();
    ov.sim.passes_per_frame = Some(0);
    assert_eq!(
        base_huge.apply_overrides(&ov).simulation.passes_per_frame,
        1
    );

    ov.sim.passes_per_frame = Some(u32::MAX);
    assert_eq!(
        base_huge.apply_overrides(&ov).simulation.passes_per_frame,
        MAX_PASSES_PER_FRAME
    );

    // set_param_by_path clamps finite, infinite, and NaN float values safely.
    let mut cfg = parse_yaml_config(&make_yaml(25)).unwrap();
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", 0.0));
    assert_eq!(cfg.simulation.passes_per_frame, 1);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", -12.0));
    assert_eq!(cfg.simulation.passes_per_frame, 1);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", 4_294_967_295.0));
    assert_eq!(cfg.simulation.passes_per_frame, MAX_PASSES_PER_FRAME);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", f32::INFINITY));
    assert_eq!(cfg.simulation.passes_per_frame, MAX_PASSES_PER_FRAME);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", f32::NEG_INFINITY));
    assert_eq!(cfg.simulation.passes_per_frame, 1);

    assert!(cfg.set_param_by_path("simulation.passesPerFrame", 42.0));
    assert_eq!(cfg.simulation.passes_per_frame, 42);
    assert!(cfg.set_param_by_path("simulation.passesPerFrame", f32::NAN));
    assert_eq!(cfg.simulation.passes_per_frame, 42);
}

#[test]
fn extreme_3d_boxes_auto_scale_without_overflow_or_panic() {
    let overflow_yaml = r#"
simulation:
  count: 1
  threeDimensions: true
  minGridSize: 1.0
  size:
    width: 4194304.0
    height: 4194304.0
    depth: 1048576.0
particles:
  A:
    mass: 1.0
"#;
    let cfg = parse_yaml_config(overflow_yaml).unwrap();
    let msgs = validate_config(&cfg);
    assert!(
        msgs.iter().all(|m| m.level != ValidationLevel::Error),
        "unexpected validation errors: {msgs:?}"
    );
    assert!(
        msgs.iter()
            .any(|m| m.level == ValidationLevel::Info && m.message.contains("auto-scaled")),
        "expected auto-scale info message, got: {msgs:?}"
    );

    let (cell_size, cells) = cfg.effective_grid();
    let exact_cells = cells[0] as u128 * cells[1] as u128 * cells[2] as u128;
    assert!(
        cell_size.iter().all(|w| w.is_finite() && *w > 1.0),
        "expected finite scaled cell_size > 1.0, got {cell_size:?}"
    );
    assert!(
        exact_cells >= 1 && exact_cells <= hive_core::MAX_GRID_CELLS as u128,
        "cells {cells:?} (product {exact_cells}) exceeded MAX_GRID_CELLS"
    );

    let validated_cfg = ValidatedConfig::try_from(cfg.clone()).unwrap();
    let mut sim = CpuSimulation::new(&validated_cfg, 1);
    sim.step(1);

    // Also verify 1e20 and f32::MAX (isotropic and anisotropic) 3D boxes.
    for dims in [
        [1e20f32, 1e20, 1e20],
        [f32::MAX, f32::MAX, f32::MAX],
        [f32::MAX, 1.0, 1.0],
        [f32::MAX, f32::MAX, 1.0],
    ] {
        let mut extreme = cfg.clone();
        extreme.simulation.size.width = dims[0];
        extreme.simulation.size.height = dims[1];
        extreme.simulation.size.depth = dims[2];
        extreme.simulation.min_grid_size = 1.0;

        let msgs = validate_config(&extreme);
        assert!(
            msgs.iter()
                .any(|m| m.level == ValidationLevel::Info && m.message.contains("auto-scaled")),
            "expected auto-scale info message for dims {dims:?}, got: {msgs:?}"
        );

        let (ecell_size, ecells) = extreme.effective_grid();
        let prod = ecells[0] as u128 * ecells[1] as u128 * ecells[2] as u128;
        assert!(
            ecell_size.iter().all(|w| w.is_finite() && *w > 0.0),
            "expected finite positive cell_size for dims {dims:?}, got {ecell_size:?}"
        );
        assert!(
            prod >= 1 && prod <= hive_core::MAX_GRID_CELLS as u128,
            "cells {ecells:?} (product {prod}) exceeded MAX_GRID_CELLS for dims {dims:?}"
        );

        let validated_extreme = ValidatedConfig::try_from(extreme).unwrap();
        let mut esim = CpuSimulation::new(&validated_extreme, 1);
        esim.step(1);
    }
}
