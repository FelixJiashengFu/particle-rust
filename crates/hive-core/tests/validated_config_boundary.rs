#![allow(clippy::too_many_lines)]

use hive_core::{
    builtin_presets, init_particles, parse_yaml_config, validate_config, CpuSimulation,
    RuntimeOverrides, SimulationConfig, ValidatedConfig, ValidationLevel, MAX_GRID_CELLS,
};

#[test]
fn all_builtin_presets_pass_validated_config_try_from() {
    let presets = builtin_presets();
    assert!(!presets.is_empty());
    for preset in presets {
        let raw = parse_yaml_config(preset.yaml)
            .unwrap_or_else(|e| panic!("Preset `{}` failed to parse: {e:#}", preset.id));
        let validated = ValidatedConfig::try_from(raw)
            .unwrap_or_else(|e| panic!("Preset `{}` failed validation: {e}", preset.id));
        assert!(
            !validated
                .diagnostics()
                .iter()
                .any(|m| m.level == ValidationLevel::Error),
            "Preset `{}` had error diagnostics",
            preset.id
        );
    }
}

#[test]
fn non_finite_yaml_values_are_rejected_without_panicking() {
    let cases = [
        (
            "nan_dt",
            r#"
simulation:
  count: 8
  dT: .nan
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
"#,
        ),
        (
            "inf_box_width",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  threeDimensions: true
  size: { width: .inf, height: 20, depth: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
"#,
        ),
        (
            "neg_inf_mass",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: -.inf }
"#,
        ),
        (
            "nan_species_distribution_and_radius",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: .nan, distribution: .inf, mass: 1.0, charge: -.inf }
"#,
        ),
        (
            "nan_force_param",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
interactions:
  morse:
    A-A: { De: .nan, a: 1.5, re: 2.5 }
"#,
        ),
        (
            "inf_reaction_param",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
reactions:
  - reactants: ["A", "A"]
    products: ["A", "A"]
    cutoff: .inf
    probability: 0.5
    energyBarrier: 0.0
"#,
        ),
        (
            "nan_bond_rule",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
bond_rules:
  - pair: "A-A"
    cutoff: .nan
"#,
        ),
        (
            "inf_annealing_stage",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
annealing:
  - name: "bad"
    duration_steps: 100
    start_target_v2: .inf
    end_target_v2: 1.0
    strength: 3.0
"#,
        ),
        (
            "nan_sim_settings",
            r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  maxVelocity: .inf
  initTemperature: .nan
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
"#,
        ),
    ];

    for (label, yaml) in cases {
        let cfg = parse_yaml_config(yaml)
            .unwrap_or_else(|e| panic!("Case `{label}` failed to parse: {e:#}"));
        let msgs = validate_config(&cfg);
        assert!(
            msgs.iter().any(|m| m.level == ValidationLevel::Error),
            "Case `{label}` should produce at least one validation error"
        );
        // effective_grid must never panic or loop forever even on unvalidated non-finite configs
        let (g, cells) = cfg.effective_grid();
        assert!(
            g.iter().all(|w| w.is_finite() && *w > 0.0),
            "Case `{label}`: g={g:?}"
        );
        let total = cells[0] as u128 * cells[1] as u128 * cells[2] as u128;
        assert!(
            total <= MAX_GRID_CELLS as u128,
            "Case `{label}` exceeded MAX_GRID_CELLS: {cells:?}"
        );
        assert!(
            ValidatedConfig::try_from(cfg).is_err(),
            "Case `{label}` should be rejected by ValidatedConfig::try_from"
        );
    }
}

#[test]
fn extreme_3d_box_sizes_never_panic_validate_grid_or_init() {
    for &dim in &[1e15_f32, 1e30_f32, 1e38_f32] {
        let yaml = format!(
            r#"
simulation:
  count: 16
  dT: 0.002
  minGridSize: 1.0
  threeDimensions: true
  size: {{ width: {dim:e}, height: {dim:e}, depth: {dim:e} }}
particles:
  A: {{ color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }}
"#
        );
        let raw = parse_yaml_config(&yaml).expect("parse extreme box yaml");
        let msgs = validate_config(&raw);
        assert!(
            !msgs.iter().any(|m| m.level == ValidationLevel::Error),
            "Extreme finite box {dim} should not error: {msgs:?}"
        );

        let (g, cells) = raw.effective_grid();
        assert!(
            g.iter().all(|w| w.is_finite() && *w > 0.0),
            "dim={dim}: g={g:?}"
        );
        let total = cells[0] as u128 * cells[1] as u128 * cells[2] as u128;
        assert!(
            total <= MAX_GRID_CELLS as u128,
            "dim={dim}: cells={cells:?} exceeded MAX_GRID_CELLS"
        );

        let validated = ValidatedConfig::try_from(raw).expect("validated extreme box");
        let init = init_particles(&validated, 42);
        assert_eq!(init.particles.len(), 16);
        for p in &init.particles {
            assert!(
                p.pos_radius.iter().all(|v| v.is_finite()),
                "dim={dim}: non-finite particle position {:?}",
                p.pos_radius
            );
        }
    }
}

#[test]
fn unknown_species_reactions_are_rejected_and_uniform_count_matches_packed_len() {
    let yaml = r#"
simulation:
  count: 16
  dT: 0.002
  minGridSize: 5.0
  size: { width: 30, height: 30 }
particles:
  A: { color: "ff0000", radius: 1.0, distribution: 1.0, mass: 1.0 }
  B: { color: "00ff00", radius: 1.0, distribution: 1.0, mass: 1.0 }
reactions:
  - reactants: ["A", "B"]
    products: ["B", "B"]
    cutoff: 2.5
    probability: 0.2
  - reactants: ["A", "GhostSpecies"]
    products: ["B", "B"]
    cutoff: 2.5
    probability: 0.5
"#;
    let raw = parse_yaml_config(yaml).expect("parse reaction yaml");
    let packed = raw.to_gpu_reactions();
    assert_eq!(packed.len(), 1);
    let uniforms = raw.to_gpu_uniforms(0, 0);
    assert_eq!(
        uniforms.flags[3] as usize,
        packed.len(),
        "flags[3] must match packed to_gpu_reactions().len(), not raw reactions.len()"
    );
    assert!(
        ValidatedConfig::try_from(raw).is_err(),
        "Reaction with unknown species must be rejected"
    );
}

#[test]
fn warnings_and_info_do_not_block_validated_config() {
    let yaml = r#"
simulation:
  count: 8
  dT: 0.05
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
"#;
    let raw = parse_yaml_config(yaml).expect("parse warning yaml");
    let validated = ValidatedConfig::try_from(raw).expect("warnings should be non-blocking");
    assert!(validated
        .diagnostics()
        .iter()
        .any(|m| m.level == ValidationLevel::Warning));
}

#[test]
fn cpu_simulation_rejects_invalid_runtime_overrides() {
    let yaml = r#"
simulation:
  count: 8
  dT: 0.002
  minGridSize: 5.0
  size: { width: 20, height: 20 }
particles:
  A: { color: "ffffff", radius: 1.0, distribution: 1.0, mass: 1.0 }
"#;
    let validated =
        ValidatedConfig::try_from(parse_yaml_config(yaml).expect("parse")).expect("valid");
    let mut sim = CpuSimulation::new(&validated, 1);

    let mut bad_ov = RuntimeOverrides::default();
    bad_ov.sim.dt = Some(f32::NAN);
    assert!(matches!(
        sim.update_overrides(&bad_ov),
        Err(hive_core::OverrideUpdateError::InvalidConfig(_))
    ));
    assert!((sim.config().simulation.dt - 0.002).abs() < 1e-6);

    let mut zero_dt = RuntimeOverrides::default();
    zero_dt.sim.dt = Some(-1.0);
    assert!(matches!(
        sim.update_overrides(&zero_dt),
        Err(hive_core::OverrideUpdateError::InvalidConfig(_))
    ));
    assert!((sim.config().simulation.dt - 0.002).abs() < 1e-6);

    let mut good_ov = RuntimeOverrides::default();
    good_ov.sim.dt = Some(0.004);
    sim.update_overrides(&good_ov).expect("valid override");
    assert!((sim.config().simulation.dt - 0.004).abs() < 1e-6);

    // Ensure SimulationConfig::default() (no species) fails ValidatedConfig::try_from
    assert!(ValidatedConfig::try_from(SimulationConfig::default()).is_err());
}
