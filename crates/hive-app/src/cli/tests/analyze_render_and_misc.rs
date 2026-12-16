#[allow(unused_imports)]
use super::super::*;
use crate::choices::ColorModeChoice;

#[test]
fn parse_analyze_subcommand_and_frame_selector() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "analyze",
        "run.xyz.gz",
        "--out-dir",
        "./analysis",
        "--equilibration-discard",
        "0.3",
        "--msd-fit-skip",
        "0.2",
        "--include-curves",
    ])
    .expect("parse analyze defaults");
    match cli.command {
        Some(Command::Analyze(a)) => {
            assert_eq!(a.trajectory, PathBuf::from("run.xyz.gz"));
            assert!(a.config.is_none());
            assert!(a.preset.is_none());
            assert_eq!(a.frame, FrameSelector::Last);
            assert_eq!(a.out_dir, Some(PathBuf::from("./analysis")));
            assert_eq!(a.analysis.equilibration_discard, 0.3);
            assert_eq!(a.analysis.msd_fit_skip, 0.2);
            assert!(a.include_curves);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_frame = Cli::try_parse_from([
        "particle-hive-rs",
        "analyze",
        "run.xyz",
        "--preset",
        "18_oled_host_guest",
        "--frame",
        "12",
        "--out-json",
        "summary.json",
        "--out-rdf",
        "rdf.csv",
        "--materials-species-a",
        "Host",
        "--materials-species-b",
        "Guest",
    ])
    .expect("parse analyze with frame and preset");
    match cli_frame.command {
        Some(Command::Analyze(a)) => {
            assert_eq!(a.trajectory, PathBuf::from("run.xyz"));
            assert_eq!(a.preset.as_deref(), Some("18_oled_host_guest"));
            assert_eq!(a.frame, FrameSelector::Index(12));
            assert_eq!(a.out_json, Some(PathBuf::from("summary.json")));
            assert_eq!(a.out_rdf, Some(PathBuf::from("rdf.csv")));
            assert_eq!(a.materials.materials_species_a.as_deref(), Some("Host"));
            assert_eq!(a.materials.materials_species_b.as_deref(), Some("Guest"));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // --config and --preset conflict on analyze
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "analyze",
        "run.xyz",
        "--config",
        "cfg.yml",
        "--preset",
        "01_morse_liquids",
    ])
    .is_err());

    // Invalid --frame value is rejected
    assert!(
        Cli::try_parse_from(["particle-hive-rs", "analyze", "run.xyz", "--frame", "abc"]).is_err()
    );

    // FrameSelector::resolve checks bounds and prints frame count
    assert_eq!(FrameSelector::Last.resolve(5).unwrap(), 4);
    assert_eq!(FrameSelector::Index(2).resolve(5).unwrap(), 2);
    let err = FrameSelector::Index(5).resolve(5).unwrap_err().to_string();
    assert!(err.contains("5"), "expected frame count in error: {err}");
}

#[test]
fn parse_render_from_xyz_and_conflicts() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "render",
        "--from-xyz",
        "run.xyz.gz",
        "--frame",
        "25",
        "--color-mode",
        "cluster",
        "--theme",
        "nebula",
        "--bonds",
        "--out",
        "frame25.png",
    ])
    .expect("parse render --from-xyz");
    match cli.command {
        Some(Command::Render(r)) => {
            assert_eq!(r.from_xyz, Some(PathBuf::from("run.xyz.gz")));
            assert_eq!(r.frame, Some(FrameSelector::Index(25)));
            assert_eq!(r.color_mode, ColorModeChoice::Cluster);
            assert_eq!(r.theme.as_deref(), Some("nebula"));
            assert!(r.bonds);
            assert_eq!(r.out, PathBuf::from("frame25.png"));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_cfg = Cli::try_parse_from([
        "particle-hive-rs",
        "render",
        "--from-xyz",
        "run.xyz",
        "--config",
        "custom.yml",
        "--out",
        "out.png",
    ])
    .expect("parse render --from-xyz --config");
    match cli_cfg.command {
        Some(Command::Render(r)) => {
            assert_eq!(r.config_file, Some(PathBuf::from("custom.yml")));
            assert!(r.frame.is_none());
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // Conflicting flag combinations must fail at parse time
    for bad_args in [
        vec![
            "particle-hive-rs",
            "render",
            "--from-xyz",
            "run.xyz",
            "--steps",
            "100",
            "--out",
            "out.png",
        ],
        vec![
            "particle-hive-rs",
            "render",
            "--from-xyz",
            "run.xyz",
            "--set",
            "simulation.count=32",
            "--out",
            "out.png",
        ],
        vec![
            "particle-hive-rs",
            "render",
            "--from-xyz",
            "run.xyz",
            "--seed",
            "99",
            "--out",
            "out.png",
        ],
        vec![
            "particle-hive-rs",
            "render",
            "--preset",
            "01_morse_liquids",
            "--frame",
            "0",
            "--out",
            "out.png",
        ],
        vec![
            "particle-hive-rs",
            "render",
            "--from-xyz",
            "run.xyz",
            "--config",
            "a.yml",
            "--preset",
            "01_morse_liquids",
            "--out",
            "out.png",
        ],
    ] {
        assert!(
            Cli::try_parse_from(&bad_args).is_err(),
            "expected conflicting render flags to fail: {bad_args:?}"
        );
    }
}

#[test]
fn parse_run_xyz_include_analytics_flag() {
    let cli_default =
        Cli::try_parse_from(["particle-hive-rs", "run", "--preset", "01_morse_liquids"])
            .expect("parse run default");
    match cli_default.command {
        Some(Command::Run(r)) => assert!(!r.xyz_include_analytics),
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_opt = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "01_morse_liquids",
        "--out-xyz",
        "traj.xyz",
        "--xyz-every",
        "10",
        "--xyz-include-analytics",
    ])
    .expect("parse run --xyz-include-analytics");
    match cli_opt.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.xyz_every, Some(10));
            assert!(r.xyz_include_analytics);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_trajectory_bundle_flags() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "trajectory",
        "bundle",
        "run.xyz.gz",
        "--start-step",
        "10",
        "--stop-step",
        "200",
        "--config",
        "run.yml",
        "--equilibration-discard",
        "0.4",
        "--msd-fit-skip",
        "0.2",
        "--materials-species-a",
        "Host",
        "--materials-species-b",
        "Guest",
        "--materials-cutoff",
        "2.5",
        "--include-curves",
        "--out-dir",
        "./reanalyzed",
        "--out-json",
        "summary.json",
        "--out-csv",
        "thermo.csv",
        "--out-msd",
        "msd.csv",
        "--out-materials",
        "mat.csv",
    ])
    .expect("parse trajectory bundle");
    match cli.command {
        Some(Command::Trajectory(crate::trajectory::Analysis::Bundle(b))) => {
            assert_eq!(b.trajectory, PathBuf::from("run.xyz.gz"));
            assert_eq!(b.start_step, Some(10));
            assert_eq!(b.stop_step, Some(200));
            assert_eq!(b.config, Some(PathBuf::from("run.yml")));
            assert_eq!(b.analysis.equilibration_discard, 0.4);
            assert_eq!(b.analysis.msd_fit_skip, 0.2);
            assert_eq!(b.materials.materials_species_a.as_deref(), Some("Host"));
            assert_eq!(b.materials.materials_species_b.as_deref(), Some("Guest"));
            assert_eq!(b.materials.materials_cutoff, Some(2.5));
            assert!(b.include_curves);
            assert_eq!(b.out_dir, Some(PathBuf::from("./reanalyzed")));
            assert_eq!(b.out_json, Some(PathBuf::from("summary.json")));
            assert_eq!(b.out_csv, Some(PathBuf::from("thermo.csv")));
            assert_eq!(b.out_msd, Some(PathBuf::from("msd.csv")));
            assert_eq!(b.out_materials, Some(PathBuf::from("mat.csv")));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn cli_parses_analyze_with_step_window_and_analytics_overrides() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "analyze",
        "run.xyz.gz",
        "--preset",
        "01_morse_liquids",
        "--frame",
        "2",
        "--start-step",
        "10",
        "--stop-step",
        "100",
        "--rdf-r-max",
        "9.5",
        "--rdf-bins",
        "64",
        "--sq-q-points",
        "80",
        "--density-axis",
        "y",
        "--density-bins",
        "24",
        "--velocity-bins",
        "32",
        "--dbscan-radius",
        "3.5",
        "--dbscan-min-points",
        "4",
        "--dbscan-species",
        "0,1",
        "--max-heavy-particles",
        "2500",
        "--out-dir",
        "./out",
    ])
    .expect("parse analyze with analytics overrides");

    match cli.command {
        Some(Command::Analyze(a)) => {
            assert_eq!(a.trajectory, PathBuf::from("run.xyz.gz"));
            assert_eq!(a.preset.as_deref(), Some("01_morse_liquids"));
            assert_eq!(a.config, None);
            assert_eq!(a.frame, FrameSelector::Index(2));
            assert_eq!(a.start_step, Some(10));
            assert_eq!(a.stop_step, Some(100));
            assert_eq!(a.analytics.rdf_r_max, Some(9.5));
            assert_eq!(a.analytics.rdf_bins, Some(64));
            assert_eq!(a.analytics.sq_q_points, Some(80));
            assert_eq!(a.analytics.density_axis.as_deref(), Some("y"));
            assert_eq!(a.analytics.density_bins, Some(24));
            assert_eq!(a.analytics.velocity_bins, Some(32));
            assert_eq!(a.analytics.dbscan_radius, Some(3.5));
            assert_eq!(a.analytics.dbscan_min_points, Some(4));
            assert_eq!(
                a.analytics.dbscan_species,
                Some(vec!["0".to_string(), "1".to_string()])
            );
            assert_eq!(a.analytics.max_heavy_particles, Some(2500));
            assert_eq!(a.out_dir, Some(PathBuf::from("./out")));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn config_source_args_conflicts_with_preset_across_subcommands() {
    for args in [
        vec!["particle-hive-rs", "run", "a.yml", "--preset", "01"],
        vec![
            "particle-hive-rs",
            "sweep",
            "a.yml",
            "--preset",
            "01",
            "--out-dir",
            "out",
        ],
        vec![
            "particle-hive-rs",
            "render",
            "a.yml",
            "--preset",
            "01",
            "--out",
            "a.png",
        ],
        vec![
            "particle-hive-rs",
            "lab",
            "a.yml",
            "--preset",
            "21",
            "--out",
            "out",
        ],
        vec![
            "particle-hive-rs",
            "crystal",
            "a.yml",
            "--preset",
            "21",
            "--out",
            "out.yml",
        ],
    ] {
        assert!(
            Cli::try_parse_from(&args).is_err(),
            "expected conflict between CONFIG_YML and --preset for {args:?}"
        );
    }
}

#[test]
fn strip_macos_psn_args_removes_launch_services_flag() {
    let args = strip_macos_psn_args([
        "particle-hive-rs",
        "-psn_0_123456",
        "--preset",
        "01_morse_liquids",
    ]);
    let cli = Cli::try_parse_from(args).expect("parse after stripping -psn_*");
    assert!(cli.command.is_none());
    assert_eq!(cli.gui.preset.as_deref(), Some("01_morse_liquids"));
}

#[test]
fn gui_screenshot_requires_exit_after_frames() {
    assert!(Cli::try_parse_from(["particle-hive-rs", "gui", "--screenshot", "out.png"]).is_err());
    assert!(Cli::try_parse_from(["particle-hive-rs", "--screenshot", "out.png"]).is_err());
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "gui",
        "--exit-after-frames",
        "4",
        "--screenshot",
        "out.png",
    ])
    .is_ok());
}

#[test]
fn bench_bounds_counts_and_steps_and_analyze_rejects_sampling_strides() {
    assert!(Cli::try_parse_from(["particle-hive-rs", "bench", "--steps", "0"]).is_err());
    assert!(Cli::try_parse_from(["particle-hive-rs", "bench", "--counts", "0"]).is_err());
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "analyze",
        "traj.xyz",
        "--thermo-every",
        "5"
    ])
    .is_err());
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "trajectory",
        "bundle",
        "traj.xyz",
        "--order-every",
        "10"
    ])
    .is_err());
}
