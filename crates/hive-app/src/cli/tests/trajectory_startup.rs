use super::super::*;

#[test]
fn parse_gui_trajectory_and_config_flags() {
    // Default startup with positional trajectory file
    let cli = Cli::try_parse_from(["particle-dance", "run.xyz"]).expect("parse positional xyz");
    assert!(cli.command.is_none());
    assert_eq!(cli.gui.file, Some(PathBuf::from("run.xyz")));
    assert!(cli.gui.config.is_none());
    assert!(cli.gui.preset.is_none());

    // Default startup with trajectory + --config
    let cli = Cli::try_parse_from(["particle-dance", "run.extxyz.gz", "--config", "sim.yml"])
        .expect("parse xyz + --config");
    assert!(cli.command.is_none());
    assert_eq!(cli.gui.file, Some(PathBuf::from("run.extxyz.gz")));
    assert_eq!(cli.gui.config, Some(PathBuf::from("sim.yml")));

    // `gui` subcommand with trajectory + --preset
    let cli = Cli::try_parse_from([
        "particle-dance",
        "gui",
        "run.xyz",
        "--preset",
        "01_morse_liquids",
    ])
    .expect("parse gui xyz + --preset");
    match cli.command {
        Some(Command::Gui(g)) => {
            assert_eq!(g.file, Some(PathBuf::from("run.xyz")));
            assert_eq!(g.preset.as_deref(), Some("01_morse_liquids"));
            assert!(g.config.is_none());
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // `--config` and `--preset` conflict
    assert!(Cli::try_parse_from([
        "particle-dance",
        "gui",
        "run.xyz",
        "--config",
        "sim.yml",
        "--preset",
        "01_morse_liquids",
    ])
    .is_err());
}

#[test]
fn resolve_gui_startup_routes_trajectories_and_configs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let traj_path = dir.path().join("demo.xyz");
    let yaml_path = dir.path().join("sim.yml");
    let preset = &hive_core::builtin_presets()[0];
    std::fs::write(&yaml_path, preset.yaml).expect("write yaml");

    // 1. Positional trajectory without --config or --preset -> startup_trajectory set, loaded None
    let cli = Cli::try_parse_from(["particle-dance", traj_path.to_str().unwrap()]).unwrap();
    let startup = crate::resolve_gui_startup(&cli.gui).expect("resolve traj only");
    assert!(startup.loaded.is_none());
    assert_eq!(
        startup.startup_trajectory.as_deref(),
        Some(traj_path.as_path())
    );

    // 2. Positional trajectory with --config -> both loaded and startup_trajectory set
    let cli = Cli::try_parse_from([
        "particle-dance",
        "gui",
        traj_path.to_str().unwrap(),
        "--config",
        yaml_path.to_str().unwrap(),
    ])
    .unwrap();
    let Some(Command::Gui(gui)) = cli.command else {
        panic!("expected gui");
    };
    let startup = crate::resolve_gui_startup(&gui).expect("resolve traj + config");
    assert_eq!(
        startup.loaded.as_ref().and_then(|l| l.file_path.as_deref()),
        Some(yaml_path.as_path())
    );
    assert_eq!(
        startup.startup_trajectory.as_deref(),
        Some(traj_path.as_path())
    );

    // 3. Positional trajectory with --preset -> both loaded and startup_trajectory set
    let cli = Cli::try_parse_from([
        "particle-dance",
        traj_path.to_str().unwrap(),
        "--preset",
        "01_morse_liquids",
    ])
    .unwrap();
    let startup = crate::resolve_gui_startup(&cli.gui).expect("resolve traj + preset");
    assert_eq!(
        startup.loaded.as_ref().and_then(|l| l.preset_id.as_deref()),
        Some("01_morse_liquids")
    );
    assert_eq!(
        startup.startup_trajectory.as_deref(),
        Some(traj_path.as_path())
    );

    // 4. Positional YAML + --config is rejected
    let cli = Cli::try_parse_from([
        "particle-dance",
        yaml_path.to_str().unwrap(),
        "--config",
        yaml_path.to_str().unwrap(),
    ])
    .unwrap();
    assert!(crate::resolve_gui_startup(&cli.gui).is_err());
}
