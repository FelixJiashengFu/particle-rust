use hive_core::barostat::Barostat;
use hive_core::{
    builtin_presets, canonicalize_param_path, parse_yaml_config, serialize_yaml_config,
    validate_config, BarostatMode, SimulationConfig, ValidationLevel,
};

const LJ: &str =
    "  lennardJones:\n    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }\n";

fn parse(simulation: &str, interactions: &str) -> SimulationConfig {
    parse_yaml_config(&format!(
        "simulation:\n  count: 64\n  dT: 0.004\n  threeDimensions: true\n  boundary: Periodic\n  integrator: Langevin\n  minGridSize: 2.5\n  targetVelocity: 3.0\n  size: {{ width: 8, height: 8, depth: 8 }}\n{simulation}particles:\n  A: {{ mass: 1.0, distribution: 1.0 }}\ninteractions:\n{interactions}"
    ))
    .expect("parse")
}

fn messages(cfg: &SimulationConfig, level: ValidationLevel) -> Vec<String> {
    validate_config(cfg)
        .into_iter()
        .filter(|m| m.level == level)
        .map(|m| m.message)
        .collect()
}

fn valid() -> SimulationConfig {
    parse("  barostat: CellRescale\n  targetPressure: 1.5\n", LJ)
}

#[test]
fn every_spelling_of_the_mode_and_parameters_is_read() {
    for name in [
        "CellRescale",
        "cell_rescale",
        "npt",
        "c-rescale",
        "cellRescale",
    ] {
        let cfg = parse(
            &format!(
                "  barostat: {name}\n  targetPressure: 0.7\n  barostatTau: 2.0\n  compressibility: 0.4\n  barostatEvery: 5\n"
            ),
            LJ,
        );
        let barostat = Barostat::from_config(&cfg).expect("barostat is on");
        assert_eq!(barostat.pressure, f64::from(0.7f32));
        assert!((barostat.rate - 0.2).abs() < 1e-7);
        assert_eq!((barostat.every, barostat.dimensions), (5, 3.0));
        assert!((barostat.interval - 0.02).abs() < 1e-8);
    }
    assert_eq!(Barostat::from_config(&parse("", LJ)), None);
}

#[test]
fn parameters_are_reachable_by_path() {
    let mut cfg = valid();
    for (path, value) in [
        ("simulation.targetPressure", 2.25),
        ("simulation.barostatTau", 3.0),
        ("simulation.compressibility", 0.05),
        ("simulation.barostatEvery", 20.0),
    ] {
        assert_eq!(canonicalize_param_path(path, &cfg).as_deref(), Some(path));
        assert!(cfg.set_param_by_path(path, value));
        assert_eq!(cfg.get_param_by_path(path), Some(value), "{path}");
    }
    assert_eq!(
        canonicalize_param_path("simulation.target_pressure", &cfg).as_deref(),
        Some("simulation.targetPressure")
    );
    // An unusable stride is kept invalid, so it is reported instead of being replaced.
    for bad in [0.0, -3.0, f32::NAN] {
        cfg.set_param_by_path("simulation.barostatEvery", bad);
        assert!(!messages(&cfg, ValidationLevel::Error).is_empty(), "{bad}");
    }
}

#[test]
fn saved_files_mention_the_barostat_only_when_it_is_used() {
    for preset in builtin_presets() {
        let cfg = parse_yaml_config(preset.yaml).expect("preset");
        if cfg.simulation.barostat.is_none() {
            let yaml = serialize_yaml_config(&cfg).expect("serialize");
            for key in ["barostat", "pressure", "compressibility"] {
                assert!(!yaml.contains(key), "{} now writes {key}", preset.id);
            }
        }
    }

    // Sliders stay, whether the barostat is on or off.
    for mode in ["CellRescale", "None"] {
        let tagged = parse(
            &format!(
                "  barostat: {mode}\n  targetPressure: !param;min=0.0;max=5.0 0.0\n  barostatTau: !param;min=0.1;max=5.0 1.0\n"
            ),
            LJ,
        );
        assert_eq!(tagged.live_params.len(), 2);
        let yaml = serialize_yaml_config(&tagged).expect("serialize");
        let reread = parse_yaml_config(&yaml).expect("reread");
        assert_eq!(reread.simulation, tagged.simulation);
        // The label repeats the key as written, and saved files use the snake_case spelling.
        let ranges = |cfg: &SimulationConfig| -> Vec<_> {
            let mut ranges: Vec<_> = cfg
                .live_params
                .iter()
                .map(|p| {
                    (
                        p.path.clone(),
                        p.min.to_bits(),
                        p.max.to_bits(),
                        p.default.to_bits(),
                    )
                })
                .collect();
            ranges.sort();
            ranges
        };
        assert_eq!(ranges(&reread), ranges(&tagged), "{yaml}");
    }
}

#[test]
fn a_sound_configuration_passes_without_remarks() {
    let cfg = valid();
    assert_eq!(cfg.simulation.barostat, BarostatMode::CellRescale);
    assert_eq!(messages(&cfg, ValidationLevel::Error), Vec::<String>::new());
    assert_eq!(
        messages(&cfg, ValidationLevel::Warning),
        Vec::<String>::new()
    );
}

#[test]
fn settings_that_break_constant_pressure_are_errors() {
    type Edit = fn(&mut SimulationConfig);
    let cases: [(&str, Edit); 14] = [
        ("boundary", |c| {
            c.simulation.boundary = hive_core::BoundaryMode::Reflect;
        }),
        ("active thermostat", |c| {
            c.simulation.integrator = hive_core::IntegratorMode::VelocityVerlet;
            c.simulation.thermostat = hive_core::ThermostatMode::None;
        }),
        ("active thermostat", |c| {
            // The default thermostat has zero strength and therefore does nothing.
            c.simulation.integrator = hive_core::IntegratorMode::VelocityVerlet;
        }),
        ("active thermostat", |c| c.simulation.langevin_gamma = 0.0),
        ("active thermostat", |c| {
            c.simulation.integrator = hive_core::IntegratorMode::Minimize;
        }),
        ("temperature above zero", |c| {
            c.simulation.target_velocity = 0.0;
        }),
        ("barostatTau", |c| c.simulation.barostat_tau = 0.0),
        ("compressibility", |c| c.simulation.compressibility = -1.0),
        ("barostatEvery", |c| c.simulation.barostat_every = 0),
        ("targetPressure", |c| {
            c.simulation.target_pressure = f32::NAN;
        }),
        ("minGridSize", |c| c.simulation.min_grid_size = 2.4),
        ("twice the longest interaction range", |c| {
            c.simulation.size.height = 5.0;
        }),
        ("finite cutoff", |c| {
            c.pairwise[0].params.remove("shiftedForceCutoff");
        }),
        ("full gradient", |c| {
            c.pairwise[0].kind = hive_core::ForceKind::TersoffSimple;
        }),
    ];
    for (expected, edit) in cases {
        let mut cfg = valid();
        edit(&mut cfg);
        let errors = messages(&cfg, ValidationLevel::Error);
        assert!(
            errors.iter().any(|m| m.contains(expected)),
            "expected an error about `{expected}`, got {errors:?}"
        );
        // The same settings are nobody's business at fixed volume.
        cfg.simulation.barostat = BarostatMode::None;
        let unrelated = messages(&cfg, ValidationLevel::Error);
        assert!(
            !unrelated
                .iter()
                .any(|m| m.contains("`simulation.barostat`")),
            "{unrelated:?}"
        );
    }
}

#[test]
fn external_forces_depend_on_whether_they_know_the_box() {
    for (force, allowed) in [
        ("  gravity:\n    global: { x: 0, y: -1, z: 0 }\n", false),
        (
            "  electric_field:\n    global: { x: 1, y: 0, z: 0 }\n",
            false,
        ),
        ("  harmonic_trap:\n    global: { k: 1.0 }\n", false),
        ("  vortex:\n    global: { strength: 1.0 }\n", false),
        (
            "  magnetic_field:\n    global: { x: 0, y: 0, z: 1 }\n",
            true,
        ),
    ] {
        let cfg = parse("  barostat: CellRescale\n", &format!("{LJ}{force}"));
        assert_eq!(cfg.individual.len(), 1, "{force}");
        let errors = messages(&cfg, ValidationLevel::Error);
        assert_eq!(errors.is_empty(), allowed, "{force}: {errors:?}");
    }
}

#[test]
fn questionable_settings_are_warnings() {
    let mut berendsen = valid();
    berendsen.simulation.integrator = hive_core::IntegratorMode::VelocityVerlet;
    berendsen.simulation.target_velocity_strength = 1.0;
    let mut tension = valid();
    tension.simulation.target_pressure = -0.5;
    // Also the value of a missing or misspelled key.
    let mut vacuum = valid();
    vacuum.simulation.target_pressure = 0.0;
    let spring = parse(
        "  barostat: CellRescale\n",
        "  harmonic:\n    A-A: { k: 5.0, r0: 1.0, cutoff: 1.5 }\n",
    );
    for (cfg, expected) in [
        (&berendsen, "canonical ensemble"),
        (&tension, "`targetPressure` is -0.5"),
        (&vacuum, "`targetPressure` is 0"),
        (&spring, "jump in energy"),
    ] {
        assert_eq!(messages(cfg, ValidationLevel::Error), Vec::<String>::new());
        let warnings = messages(cfg, ValidationLevel::Warning);
        assert!(
            warnings.iter().any(|m| m.contains(expected)),
            "expected `{expected}`, got {warnings:?}"
        );
    }

    // Annealing stages replace the fixed target, so they decide whether the target is positive.
    let mut cooled = valid();
    cooled.annealing.push(hive_core::AnnealStage {
        name: "quench".into(),
        duration_steps: 100,
        start_target_v2: 3.0,
        end_target_v2: 0.0,
        strength: 1.0,
        enabled: true,
    });
    let errors = messages(&cooled, ValidationLevel::Error);
    assert!(
        errors.iter().any(|m| m.contains("above zero")),
        "{errors:?}"
    );
}
