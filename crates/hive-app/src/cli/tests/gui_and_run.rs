#[allow(unused_imports)]
use super::super::*;
use crate::choices::{BackdropChoice, ColorModeChoice, ColormapChoice, UiDemo};
use crate::export_helpers::{EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};
use crate::ui::i18n::UiLang;

#[test]
fn render_and_run_dimensions_are_bounded() {
    for (cmd, extra) in [
        ("render", vec!["--out", "out.png"]),
        ("run", vec!["--render-png", "out.png"]),
    ] {
        for (w, ok) in [("0", false), ("1", true), ("16384", true), ("16385", false)] {
            let mut args = vec!["particle-hive-rs", cmd, "--width", w];
            args.extend(extra.iter().copied());
            assert_eq!(Cli::try_parse_from(&args).is_ok(), ok, "{cmd} --width {w}");
        }
        let mut args = vec!["particle-hive-rs", cmd, "--height", "20000"];
        args.extend(extra.iter().copied());
        assert!(Cli::try_parse_from(&args).is_err(), "{cmd} --height 20000");
    }
}

#[test]
fn parse_default_gui_no_args() {
    let cli = Cli::try_parse_from(["particle-hive-rs"]).expect("parse empty");
    assert!(cli.command.is_none());
    assert!(cli.gui.file.is_none());
    assert!(cli.gui.preset.is_none());
    assert!(!cli.gui.umbrella);
}

#[test]
fn umbrella_gui_allows_qa_flags_and_rejects_ambiguous_startup() {
    let root = Cli::try_parse_from(["particle-dance", "--umbrella"]).unwrap();
    assert!(root.gui.umbrella);
    let qa = "app gui --umbrella --lang zh --fresh --exit-after-frames 10 --screenshot lab.png";
    let cli = Cli::try_parse_from(qa.split_ascii_whitespace()).unwrap();
    let Some(Command::Gui(gui)) = cli.command else {
        panic!("expected a Studio launch");
    };
    assert!(gui.umbrella && gui.fresh);
    assert_eq!(gui.lang, UiLang::Zh);
    for other in [
        "--deepmd",
        "--energy",
        "--energy-csv input.csv",
        "--lab",
        "--zao",
        "--zao-smiles O",
        "--zao-port 8765",
        "--zao-bundle data",
        "--bundle data",
        "config.yml",
        "--ui-demo help",
        "--config preset.yml",
        "--preset water",
    ] {
        let args = format!("app gui --umbrella {other}");
        assert!(
            Cli::try_parse_from(args.split_ascii_whitespace()).is_err(),
            "{args}"
        );
    }
}

#[test]
fn parse_gui_subcommand_flags() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "gui",
        "--preset",
        "oled_host_guest",
        "--exit-after-frames",
        "20",
        "--screenshot",
        "docs/assets/studio_gui.png",
    ])
    .expect("parse gui");
    match cli.command {
        Some(Command::Gui(g)) => {
            assert_eq!(g.preset.as_deref(), Some("oled_host_guest"));
            assert_eq!(g.exit_after_frames, Some(20));
            assert_eq!(
                g.screenshot,
                Some(PathBuf::from("docs/assets/studio_gui.png"))
            );
            assert_eq!(g.lang, UiLang::En);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_gui_lang_override() {
    let default = Cli::try_parse_from(["particle-dance"]).unwrap();
    assert_eq!(default.gui.lang, UiLang::En);
    for (arg, lang) in [
        ("en", UiLang::En),
        ("zh", UiLang::Zh),
        ("uk", UiLang::Uk),
        ("fr", UiLang::Fr),
        ("de", UiLang::De),
    ] {
        let cli = Cli::try_parse_from(["particle-hive-rs", "gui", "--lang", arg]).unwrap();
        let Some(Command::Gui(gui)) = cli.command else {
            panic!("expected the gui subcommand");
        };
        assert_eq!(gui.lang, lang);
        let cli = Cli::try_parse_from(["particle-hive-rs", "--lang", arg]).unwrap();
        assert_eq!(cli.gui.lang, lang);
    }
}

#[test]
fn parse_run_subcommand_all_flags() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "presets/01_morse_liquids.yml",
        "--steps",
        "250",
        "--backend",
        "cpu",
        "--seed",
        "99",
        "--out-xyz",
        "out.xyz",
        "--out-csv",
        "thermo.csv",
        "--out-json",
        "summary.json",
        "--render-png",
        "frame.png",
        "--width",
        "1600",
        "--height",
        "900",
        "--xyz-every",
        "50",
        "--out-clusters",
        "clusters.csv",
        "--out-dir",
        "bundle_out",
        "--equilibration-discard",
        "0.25",
        "--msd-fit-skip",
        "0.4",
        "--include-curves",
    ])
    .expect("parse run");
    match cli.command {
        Some(Command::Run(r)) => {
            assert_eq!(
                r.source.config,
                Some(PathBuf::from("presets/01_morse_liquids.yml"))
            );
            assert_eq!(r.steps, 250);
            assert_eq!(r.backend, BackendChoice::Cpu);
            assert_eq!(r.seed, 99);
            assert_eq!(r.width, 1600);
            assert_eq!(r.height, 900);
            assert_eq!(r.xyz_every, Some(50));
            assert_eq!(r.analysis.thermo_every, None);
            assert_eq!(r.analysis.equilibration_discard, 0.25);
            assert_eq!(r.analysis.msd_fit_skip, 0.4);
            assert_eq!(r.out_dir, Some(PathBuf::from("bundle_out")));
            assert!(r.include_curves);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_run_thermo_every_flag() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "18_oled_host_guest",
        "--steps",
        "1000",
        "--xyz-every",
        "500",
        "--thermo-every",
        "5",
    ])
    .expect("parse run with thermo-every");
    match cli.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.source.preset.as_deref(), Some("18_oled_host_guest"));
            assert_eq!(r.steps, 1000);
            assert_eq!(r.xyz_every, Some(500));
            assert_eq!(r.analysis.thermo_every, Some(5));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_run_window_fractions_valid_and_invalid() {
    let cli_default =
        Cli::try_parse_from(["particle-hive-rs", "run", "--preset", "01_morse_liquids"])
            .expect("parse default window fractions");
    match cli_default.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.analysis.equilibration_discard, EXPORT_DISCARD);
            assert_eq!(r.analysis.msd_fit_skip, EXPORT_MSD_FIT_SKIP);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "01_morse_liquids",
        "--equilibration-discard",
        "0.0",
        "--msd-fit-skip",
        "0.9",
    ])
    .expect("parse boundary window fractions");
    match cli.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.analysis.equilibration_discard, 0.0);
            assert_eq!(r.analysis.msd_fit_skip, 0.9);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli2 = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "01_morse_liquids",
        "--equilibration-discard",
        "0.35",
        "--msd-fit-skip",
        "0.45",
    ])
    .expect("parse custom window fractions");
    match cli2.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.analysis.equilibration_discard, 0.35);
            assert_eq!(r.analysis.msd_fit_skip, 0.45);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    for bad in ["-0.1", "0.91", "1.0", "NaN", "inf", "-inf", "abc"] {
        assert!(
            Cli::try_parse_from([
                "particle-hive-rs",
                "run",
                "--preset",
                "01_morse_liquids",
                &format!("--equilibration-discard={bad}"),
            ])
            .is_err(),
            "expected --equilibration-discard={bad} to fail"
        );
        assert!(
            Cli::try_parse_from([
                "particle-hive-rs",
                "run",
                "--preset",
                "01_morse_liquids",
                &format!("--msd-fit-skip={bad}"),
            ])
            .is_err(),
            "expected --msd-fit-skip={bad} to fail"
        );
    }
}

#[test]
fn parse_bench_defaults_and_custom() {
    let cli = Cli::try_parse_from(["particle-hive-rs", "bench"]).expect("parse bench");
    match cli.command {
        Some(Command::Bench(b)) => {
            assert_eq!(b.counts, vec![1000, 10000, 50000, 100000]);
            assert_eq!(b.steps, 300);
            assert_eq!(b.backend, BackendChoice::Gpu);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli2 = Cli::try_parse_from([
        "particle-hive-rs",
        "bench",
        "--counts",
        "500,2000",
        "--steps",
        "100",
        "--backend",
        "cpu",
    ])
    .expect("parse custom bench");
    match cli2.command {
        Some(Command::Bench(b)) => {
            assert_eq!(b.counts, vec![500, 2000]);
            assert_eq!(b.steps, 100);
            assert_eq!(b.backend, BackendChoice::Cpu);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_render_with_preset_or_file() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "render",
        "--preset",
        "19_oled_bilayer_interface",
        "--steps",
        "1500",
        "--out",
        "docs/assets/oled_interface.png",
        "--color-mode",
        "order",
        "--colormap",
        "viridis",
        "--bonds",
    ])
    .expect("parse render preset");
    match cli.command {
        Some(Command::Render(r)) => {
            assert!(r.source.config.is_none());
            assert_eq!(
                r.source.preset.as_deref(),
                Some("19_oled_bilayer_interface")
            );
            assert_eq!(r.steps, 1500);
            assert_eq!(r.width, 1440);
            assert_eq!(r.height, 900);
            assert_eq!(r.color_mode, ColorModeChoice::Order);
            assert_eq!(r.colormap, ColormapChoice::Viridis);
            assert!(r.bonds);
            assert_eq!(r.backdrop, BackdropChoice::Solid);
        }
        other => panic!("unexpected command: {other:?}"),
    }
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "render",
        "--preset",
        "07",
        "--out",
        "x.png",
        "--backdrop",
        "gradient",
    ])
    .expect("parse render backdrop");
    match cli.command {
        Some(Command::Render(r)) => assert_eq!(r.backdrop, BackdropChoice::Gradient),
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_gui_fresh_and_hidden_demo() {
    let cli = Cli::try_parse_from(["particle-hive-rs", "gui", "--fresh", "--ui-demo", "palette"])
        .expect("parse gui flags");
    match cli.command {
        Some(Command::Gui(g)) => {
            assert!(g.fresh);
            assert_eq!(g.ui_demo, Some(UiDemo::Palette));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_validate_and_presets() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "validate",
        "presets/01_morse_liquids.yml",
        "presets/18_oled_host_guest.yml",
    ])
    .expect("parse validate");
    match cli.command {
        Some(Command::Validate(v)) => {
            assert_eq!(v.configs.len(), 2);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli2 = Cli::try_parse_from(["particle-hive-rs", "presets"]).expect("parse presets");
    assert!(matches!(cli2.command, Some(Command::Presets)));
}

#[test]
fn parse_run_and_render_set_overrides() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "06_stillinger_weber_3d",
        "--set",
        "interactions.stillinger_weber.Si-Si-Si.lambda=30",
        "--set",
        "simulation.targetVelocity=2.0",
    ])
    .expect("parse run --set");
    match cli.command {
        Some(Command::Run(r)) => {
            assert_eq!(
                r.set,
                vec![
                    "interactions.stillinger_weber.Si-Si-Si.lambda=30",
                    "simulation.targetVelocity=2.0"
                ]
            );
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_r = Cli::try_parse_from([
        "particle-hive-rs",
        "render",
        "--preset",
        "01_morse_liquids",
        "--out",
        "frame.png",
        "--set",
        "simulation.cutoffR=3.5",
    ])
    .expect("parse render --set");
    match cli_r.command {
        Some(Command::Render(r)) => {
            assert_eq!(r.set, vec!["simulation.cutoffR=3.5"]);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn restart_options_depend_on_a_checkpoint_file() {
    let parse = |options: &[&str]| {
        let args = ["particle-hive-rs", "run", "in.yml"].iter().chain(options);
        Cli::try_parse_from(args).map(|cli| match cli.command {
            Some(Command::Run(args)) => args.restart,
            _ => panic!("expected Run command"),
        })
    };
    let resumed = parse(&[
        "--checkpoint",
        "a.ckpt",
        "--checkpoint-every",
        "50",
        "--resume",
    ]);
    let resumed = resumed.expect("valid options");
    assert_eq!(resumed.checkpoint, Some("a.ckpt".into()));
    assert_eq!((resumed.checkpoint_every, resumed.resume), (Some(50), true));
    assert!(!parse(&[]).expect("no options").overwrite);
    for wrong in [
        &["--resume"][..],
        &["--checkpoint-every", "50"],
        &["--checkpoint", "a.ckpt", "--checkpoint-every", "0"],
        &["--checkpoint", "a.ckpt", "--resume", "--overwrite"],
    ] {
        assert!(parse(wrong).is_err(), "{wrong:?}");
    }
}
