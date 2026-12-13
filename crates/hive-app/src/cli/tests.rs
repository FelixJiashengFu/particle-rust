use std::path::PathBuf;

use clap::Parser;

use crate::choices::{BackdropChoice, ColorModeChoice, ColormapChoice, UiDemo};
use crate::export_helpers::{EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};
use crate::ui::i18n::UiLang;

use super::{BackendChoice, Cli, Command};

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
            assert!(g.lang.is_none());
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_gui_lang_override() {
    for (arg, lang) in [("zh", UiLang::Zh), ("en", UiLang::En), ("uk", UiLang::Uk)] {
        let cli = Cli::try_parse_from(["particle-hive-rs", "gui", "--lang", arg]).unwrap();
        let Some(Command::Gui(gui)) = cli.command else {
            panic!("expected the gui subcommand");
        };
        assert_eq!(gui.lang.unwrap().to_ui_lang(), lang);
        let cli = Cli::try_parse_from(["particle-hive-rs", "--lang", arg]).unwrap();
        assert_eq!(cli.gui.lang.unwrap().to_ui_lang(), lang);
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
fn parse_run_materials_flags() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "18_oled_host_guest",
        "--out-materials",
        "materials.csv",
        "--materials-species-a",
        "0",
        "--materials-species-b",
        "1",
        "--materials-cutoff",
        "2.25",
        "--materials-axis",
        "2",
        "--materials-bins",
        "32",
    ])
    .expect("parse run materials flags");
    match cli.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.out_materials, Some(PathBuf::from("materials.csv")));
            assert_eq!(r.materials.materials_species_a.as_deref(), Some("0"));
            assert_eq!(r.materials.materials_species_b.as_deref(), Some("1"));
            assert_eq!(r.materials.materials_cutoff, Some(2.25));
            assert_eq!(r.materials.materials_axis.as_deref(), Some("2"));
            assert_eq!(r.materials.materials_slabs, Some(32));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_sweep_and_compare_subcommands() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "06_stillinger_weber_3d",
        "--linspace",
        "interactions.stillinger_weber.Si-Si-Si.lambda=10:30:5",
        "--param",
        "simulation.targetVelocity=0.5,1.0",
        "--set",
        "simulation.count=64",
        "--seeds",
        "1,2,3",
        "--steps",
        "200",
        "--out-dir",
        "results/sw_sweep",
    ])
    .expect("parse sweep");
    match cli.command {
        Some(Command::Sweep(s)) => {
            assert_eq!(s.source.preset.as_deref(), Some("06_stillinger_weber_3d"));
            assert_eq!(
                s.linspace,
                vec!["interactions.stillinger_weber.Si-Si-Si.lambda=10:30:5"]
            );
            assert_eq!(s.params, vec!["simulation.targetVelocity=0.5,1.0"]);
            assert_eq!(s.set, vec!["simulation.count=64"]);
            assert_eq!(s.seeds, Some(vec![1, 2, 3]));
            assert_eq!(s.steps, 200);
            assert_eq!(s.out_dir, PathBuf::from("results/sw_sweep"));
            assert_eq!(s.analysis.thermo_every, None);
            assert_eq!(s.analysis.equilibration_discard, EXPORT_DISCARD);
            assert_eq!(s.analysis.msd_fit_skip, EXPORT_MSD_FIT_SKIP);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_sweep_win = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "18_oled_host_guest",
        "--out-dir",
        "results/oled_sweep",
        "--thermo-every",
        "10",
        "--stats-discard",
        "0.25",
        "--msd-fit-skip",
        "0.4",
    ])
    .expect("parse sweep with analysis window flags");
    match cli_sweep_win.command {
        Some(Command::Sweep(s)) => {
            assert_eq!(s.analysis.thermo_every, Some(10));
            assert_eq!(s.analysis.equilibration_discard, 0.25);
            assert_eq!(s.analysis.msd_fit_skip, 0.4);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    for bad in ["-0.1", "0.91", "1.0", "NaN", "inf", "-inf", "abc"] {
        assert!(
            Cli::try_parse_from([
                "particle-hive-rs",
                "sweep",
                "--preset",
                "18_oled_host_guest",
                "--out-dir",
                "results/oled_sweep",
                &format!("--equilibration-discard={bad}"),
            ])
            .is_err(),
            "expected sweep --equilibration-discard={bad} to fail"
        );
        assert!(
            Cli::try_parse_from([
                "particle-hive-rs",
                "sweep",
                "--preset",
                "18_oled_host_guest",
                "--out-dir",
                "results/oled_sweep",
                &format!("--msd-fit-skip={bad}"),
            ])
            .is_err(),
            "expected sweep --msd-fit-skip={bad} to fail"
        );
    }

    let cli_cmp = Cli::try_parse_from([
        "particle-hive-rs",
        "compare",
        "base1.json",
        "base2.json",
        "--against",
        "cand1.json",
        "cand2.json",
        "--out-json",
        "diff.json",
        "--out-csv",
        "diff.csv",
    ])
    .expect("parse compare");
    match cli_cmp.command {
        Some(Command::Compare(c)) => {
            assert_eq!(
                c.baseline,
                vec![PathBuf::from("base1.json"), PathBuf::from("base2.json")]
            );
            assert_eq!(
                c.against,
                vec![PathBuf::from("cand1.json"), PathBuf::from("cand2.json")]
            );
            assert_eq!(c.out_json, Some(PathBuf::from("diff.json")));
            assert_eq!(c.out_csv, Some(PathBuf::from("diff.csv")));
            assert_eq!(c.baseline_condition, None);
            assert_eq!(c.against_condition, None);
            assert!(!c.pool_conditions);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_cmp_cond = Cli::try_parse_from([
        "particle-hive-rs",
        "compare",
        "results/sweep",
        "--against",
        "results/sweep",
        "--baseline-condition",
        "0",
        "--against-condition",
        "2",
        "--pool-conditions",
    ])
    .expect("parse compare with condition flags");
    match cli_cmp_cond.command {
        Some(Command::Compare(c)) => {
            assert_eq!(c.baseline, vec![PathBuf::from("results/sweep")]);
            assert_eq!(c.against, vec![PathBuf::from("results/sweep")]);
            assert_eq!(c.baseline_condition, Some(0));
            assert_eq!(c.against_condition, Some(2));
            assert!(c.pool_conditions);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_run_and_sweep_materials_flags() {
    let cli_run = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "18_oled_host_guest",
        "--materials-species-a",
        "Host",
        "--materials-species-b",
        "Guest",
        "--materials-cutoff",
        "2.25",
        "--materials-axis",
        "z",
        "--materials-slabs",
        "32",
        "--out-materials",
        "mat.csv",
    ])
    .expect("parse run with materials flags");
    match cli_run.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.materials.materials_species_a.as_deref(), Some("Host"));
            assert_eq!(r.materials.materials_species_b.as_deref(), Some("Guest"));
            assert_eq!(r.materials.materials_cutoff, Some(2.25));
            assert_eq!(r.materials.materials_axis.as_deref(), Some("z"));
            assert_eq!(r.materials.materials_slabs, Some(32));
            assert_eq!(r.out_materials, Some(PathBuf::from("mat.csv")));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_sweep = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "18_oled_host_guest",
        "--materials-species-a",
        "0",
        "--materials-species-b",
        "1",
        "--materials-cutoff",
        "1.8",
        "--materials-axis",
        "y",
        "--materials-bins",
        "16",
        "--out-materials",
        "--out-dir",
        "results/oled_sweep",
    ])
    .expect("parse sweep with materials flags");
    match cli_sweep.command {
        Some(Command::Sweep(s)) => {
            assert_eq!(s.materials.materials_species_a.as_deref(), Some("0"));
            assert_eq!(s.materials.materials_species_b.as_deref(), Some("1"));
            assert_eq!(s.materials.materials_cutoff, Some(1.8));
            assert_eq!(s.materials.materials_axis.as_deref(), Some("y"));
            assert_eq!(s.materials.materials_slabs, Some(16));
            assert!(s.out_materials);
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
