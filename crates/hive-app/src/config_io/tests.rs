use super::*;

#[test]
fn load_default_and_named_presets() {
    let def = load_config_source(None, None, "01_morse_liquids").expect("default preset");
    assert_eq!(def.preset_id.as_deref(), Some("01_morse_liquids"));
    assert_eq!(def.config.simulation.count, 2048);

    let oled = load_config_source(None, Some("oled_host_guest"), "01_morse_liquids")
        .expect("OLED host–guest preset");
    assert_eq!(oled.preset_id.as_deref(), Some("18_oled_host_guest"));
    assert!(oled.config.simulation.three_dimensions);
}

#[test]
fn every_embedded_preset_loads_by_id_without_external_yaml() {
    for preset in builtin_presets() {
        let loaded = load_config_source(None, Some(preset.id), "01_morse_liquids").unwrap();
        assert_eq!(loaded.preset_id.as_deref(), Some(preset.id));
        assert_eq!(loaded.yaml_text, preset.yaml);
        assert!(loaded.file_path.is_none());
        assert_eq!(
            loaded.config.name,
            parse_yaml_config(preset.yaml).unwrap().name
        );
    }
}

#[test]
fn unknown_preset_returns_helpful_error() {
    let err = load_config_source(None, Some("nonexistent_preset_xyz"), "01_morse_liquids")
        .err()
        .expect("should error");
    assert!(err.to_string().contains("Available presets"));
}

#[test]
fn benchmark_scaling_preserves_density() {
    let base = load_config_source(None, Some("10_benchmark_100k"), "10_benchmark_100k")
        .expect("bench preset")
        .config;
    let scaled = scale_benchmark_config(&base, 1000);
    assert_eq!(scaled.simulation.count, 1000);
    assert!((scaled.simulation.size.width - 100.0).abs() < 1e-3);
    assert!((scaled.simulation.size.height - 100.0).abs() < 1e-3);
}

#[test]
fn validate_all_presets_and_temp_invalid_file() {
    // Test cmd_validate against a temporary valid and invalid YAML file
    let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_1.path().join("hive_app_validate_test.yml");
    std::fs::write(&tmp, builtin_presets()[0].yaml).expect("write temp yaml");
    cmd_validate(std::slice::from_ref(&tmp)).expect("valid yaml should pass");

    std::fs::write(
        &tmp,
        "simulation:\n  count: 10\n  dT: -1.0\nparticles: {}\n",
    )
    .expect("write invalid yaml");
    assert!(cmd_validate(std::slice::from_ref(&tmp)).is_err());
}

#[test]
fn load_config_source_and_validate_enforce_particle_and_species_limits() {
    use hive_core::{MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};

    let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir_2.path().to_path_buf();
    std::fs::create_dir_all(&dir).expect("create temp dir");

    // Particle count at limit -> accepted
    let at_particles = dir.join("at_particles.yml");
    std::fs::write(
        &at_particles,
        format!("simulation:\n  count: {MAX_PARTICLE_COUNT}\nparticles:\n  A:\n    mass: 1.0\n"),
    )
    .unwrap();
    assert!(load_config_source(Some(&at_particles), None, "01_morse_liquids").is_ok());
    assert!(cmd_validate(std::slice::from_ref(&at_particles)).is_ok());

    // Particle count above limit -> rejected
    let over_particles = dir.join("over_particles.yml");
    std::fs::write(
        &over_particles,
        format!(
            "simulation:\n  count: {}\nparticles:\n  A:\n    mass: 1.0\n",
            MAX_PARTICLE_COUNT + 1
        ),
    )
    .unwrap();
    let err = load_config_source(Some(&over_particles), None, "01_morse_liquids")
        .err()
        .expect("oversized particle count must fail");
    assert!(format!("{err:#}").contains(&MAX_PARTICLE_COUNT.to_string()));
    assert!(cmd_validate(std::slice::from_ref(&over_particles)).is_err());

    // Species count at limit -> accepted
    let mut at_species_yaml = String::from("simulation:\n  count: 10\nparticles:\n");
    for i in 0..MAX_SPECIES_COUNT {
        at_species_yaml.push_str(&format!("  S{i}:\n    mass: 1.0\n"));
    }
    let at_species = dir.join("at_species.yml");
    std::fs::write(&at_species, &at_species_yaml).unwrap();
    assert!(load_config_source(Some(&at_species), None, "01_morse_liquids").is_ok());
    assert!(cmd_validate(std::slice::from_ref(&at_species)).is_ok());

    // Species count above limit -> rejected
    let mut over_species_yaml = at_species_yaml;
    over_species_yaml.push_str("  Overflow:\n    mass: 1.0\n");
    let over_species = dir.join("over_species.yml");
    std::fs::write(&over_species, &over_species_yaml).unwrap();
    let err = load_config_source(Some(&over_species), None, "01_morse_liquids")
        .err()
        .expect("oversized species count must fail");
    assert!(format!("{err:#}").contains(&MAX_SPECIES_COUNT.to_string()));
    assert!(cmd_validate(std::slice::from_ref(&over_species)).is_err());
}

#[test]
fn load_config_source_rejects_non_finite_yaml_values() {
    let cases = [
        (
            "inf",
            "simulation:\n  count: 1\n  size:\n    width: .inf\n    height: 100.0\nparticles:\n  A:\n    mass: 1.0\n",
            "simulation.size.width",
        ),
        (
            "neg_inf",
            "simulation:\n  count: 1\n  dT: -.inf\n  size:\n    width: 100.0\n    height: 100.0\nparticles:\n  A:\n    mass: 1.0\n",
            "simulation.dT",
        ),
        (
            "nan",
            "simulation:\n  count: 1\n  dT: .nan\n  size:\n    width: .nan\n    height: 100.0\nparticles:\n  A:\n    mass: .nan\n",
            "particles.A.mass",
        ),
    ];

    for (tag, yaml, expected_field) in cases {
        let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
        let tmp = _tmp_dir_3
            .path()
            .join(format!("hive_app_nonfinite_{tag}.yml"));
        std::fs::write(&tmp, yaml).expect("write nonfinite yaml");

        let err = load_config_source(Some(&tmp), None, "01_morse_liquids")
            .err()
            .unwrap_or_else(|| panic!("expected load_config_source error for `{tag}`"));
        let msg = err.to_string();
        assert!(
            msg.contains(expected_field),
            "expected error for `{tag}` to mention `{expected_field}`, got: {msg}"
        );
        assert!(
            cmd_validate(std::slice::from_ref(&tmp)).is_err(),
            "expected cmd_validate to fail cleanly for `{tag}`"
        );
    }
}

#[test]
fn bounded_yaml_reader_rejects_oversized_file() {
    let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_4.path().join("hive_app_oversized_test.yml");
    let oversized = vec![b' '; MAX_YAML_BYTES + 1];
    std::fs::write(&tmp, &oversized).expect("write oversized temp yaml");

    let read_err = read_yaml_file_bounded(&tmp).expect_err("oversized file should be rejected");
    assert!(read_err
        .to_string()
        .contains("exceeds maximum allowed size"));

    let load_err = load_config_source(Some(&tmp), None, "01_morse_liquids")
        .err()
        .expect("load_config_source should reject oversized file");
    assert!(load_err
        .to_string()
        .contains("exceeds maximum allowed size"));

    assert!(cmd_validate(std::slice::from_ref(&tmp)).is_err());
}

#[test]
fn set_rejects_values_that_would_differ_from_the_recorded_overrides() {
    let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
    for spec in ["simulation.count=64.4", "particles.Si.mass=0"] {
        let err = parse_and_validate_set_overrides(&[spec.to_string()], &cfg).unwrap_err();
        assert!(err.to_string().contains(spec), "{err}");
        assert!(
            err.to_string().contains("cannot be applied exactly"),
            "{err}"
        );
    }
}

#[test]
fn validate_set_overrides_accepts_valid_and_rejects_unknown() {
    let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
    let overrides = parse_and_validate_set_overrides(
        &[
            "interactions.stillinger_weber.Si-Si-Si.lambda=30".to_string(),
            "simulation.targetVelocity=2.5".to_string(),
            "simulation.count=64".to_string(),
        ],
        &cfg,
    )
    .expect("valid overrides");
    let applied = cfg.apply_overrides(&overrides);
    assert_eq!(applied.simulation.count, 64);
    assert!((applied.simulation.target_velocity - 2.5).abs() < 1e-5);
    assert!(
        (applied
            .get_param_by_path("interactions.stillinger_weber.Si-Si-Si.lambda")
            .unwrap()
            - 30.0)
            .abs()
            < 1e-5
    );

    let err =
        parse_and_validate_set_overrides(&["interactions.unknown.path=1.0".to_string()], &cfg)
            .unwrap_err();
    assert!(err
        .to_string()
        .contains("Unknown or unsupported parameter path"));
}

#[test]
fn scale_benchmark_config_clears_initial_cell_for_all_crystal_presets_on_count_change() {
    const CRYSTAL_PRESETS: [&str; 10] = [
        "21_graphene",
        "22_mos2",
        "23_cspbbr3",
        "24_cantor_alloy",
        "25_cof_pores",
        "26_kagome",
        "27_hbn_sheet",
        "28_diamond",
        "29_fluorite",
        "30_nial_b2",
    ];

    for preset_id in CRYSTAL_PRESETS {
        let base = load_config_source(None, Some(preset_id), "01_morse_liquids")
            .unwrap_or_else(|e| panic!("failed to load preset `{preset_id}`: {e:#}"))
            .config;
        assert!(
            base.simulation.initial_cell.is_some(),
            "expected `{preset_id}` to define initialCell"
        );

        // Native count preserves initial_cell intact.
        let native = scale_benchmark_config(&base, base.simulation.count);
        assert!(
            native.simulation.initial_cell.is_some(),
            "native count should preserve initialCell for `{preset_id}`"
        );
        hive_core::ensure_valid_config(&native)
            .unwrap_or_else(|e| panic!("native `{preset_id}` should be valid: {e:#}"));

        // Mismatched counts clear initial_cell and initial_lattice and pass validation.
        for count in [100u32, 1000, 10_000] {
            let scaled = scale_benchmark_config(&base, count);
            assert_eq!(scaled.simulation.count, count);
            if count != base.simulation.count {
                assert!(
                    scaled.simulation.initial_cell.is_none(),
                    "`{preset_id}` at count={count} should clear initial_cell"
                );
                assert!(
                    !scaled.simulation.initial_lattice,
                    "`{preset_id}` at count={count} should clear initial_lattice"
                );
            }
            hive_core::ensure_valid_config(&scaled).unwrap_or_else(|e| {
                panic!("scaled `{preset_id}` at count={count} failed validation: {e:#}")
            });
        }

        // Verify fallback initialization via shuffled_types succeeds cleanly (including multi-species presets like 30_nial_b2).
        let scaled_100 = scale_benchmark_config(&base, 100);
        let init = hive_core::try_init_particles(&scaled_100, 42).unwrap_or_else(|e| {
            panic!("scaled `{preset_id}` at count=100 failed try_init_particles: {e:#}")
        });
        assert_eq!(init.particles.len(), 100);
    }
}

#[test]
fn scale_benchmark_config_clears_or_preserves_initial_lattice_based_on_count() {
    let lattice_2d_yaml = r#"
name: "2D Lattice Test"
simulation:
  count: 64
  threeDimensions: false
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#;
    let lattice_3d_yaml = r#"
name: "3D Lattice Test"
simulation:
  count: 64
  threeDimensions: true
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0, depth: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#;

    for (label, yaml) in [("2D", lattice_2d_yaml), ("3D", lattice_3d_yaml)] {
        let base = parse_yaml_config(yaml).expect("parse lattice yaml");
        hive_core::ensure_valid_config(&base).expect("base lattice config should be valid");
        assert!(base.simulation.initial_lattice);

        // Native count preserves initial_lattice.
        let native = scale_benchmark_config(&base, base.simulation.count);
        assert!(
            native.simulation.initial_lattice,
            "{label} native count should preserve initial_lattice"
        );
        hive_core::ensure_valid_config(&native).expect("native lattice config should be valid");

        // Mismatched counts clear initial_lattice and pass validation.
        for count in [100u32, 1000, 10_000] {
            let scaled = scale_benchmark_config(&base, count);
            assert_eq!(scaled.simulation.count, count);
            assert!(
                !scaled.simulation.initial_lattice,
                "{label} scaled count={count} should clear initial_lattice"
            );
            assert!(scaled.simulation.initial_cell.is_none());
            hive_core::ensure_valid_config(&scaled).unwrap_or_else(|e| {
                panic!("{label} scaled count={count} failed validation: {e:#}")
            });
        }
    }
}
