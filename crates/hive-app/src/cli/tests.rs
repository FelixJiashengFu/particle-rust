use super::*;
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
            assert!(!c.strict);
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
        "--strict",
    ])
    .expect("parse compare with condition flags");
    match cli_cmp_cond.command {
        Some(Command::Compare(c)) => {
            assert_eq!(c.baseline, vec![PathBuf::from("results/sweep")]);
            assert_eq!(c.against, vec![PathBuf::from("results/sweep")]);
            assert_eq!(c.baseline_condition, Some(0));
            assert_eq!(c.against_condition, Some(2));
            assert!(c.pool_conditions);
            assert!(c.strict);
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
            assert!(!s.include_curves);
            assert!(!s.out_bundles);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_run_and_sweep_order_every_flag() {
    let cli_run = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "01_morse_liquids",
        "--thermo-every",
        "5",
        "--order-every",
        "10",
    ])
    .expect("parse run with --order-every");
    match cli_run.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.analysis.thermo_every, Some(5));
            assert_eq!(r.analysis.order_every, Some(10));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_sweep = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "01_morse_liquids",
        "--order-every",
        "20",
        "--out-dir",
        "results/sweep",
    ])
    .expect("parse sweep with --order-every");
    match cli_sweep.command {
        Some(Command::Sweep(s)) => {
            assert_eq!(s.analysis.order_every, Some(20));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_sweep_curve_and_bundle_flags() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "01_morse_liquids",
        "--out-dir",
        "results/sweep_curves",
        "--include-curves",
        "--out-bundles",
    ])
    .expect("parse sweep curve and bundle flags");
    match cli.command {
        Some(Command::Sweep(s)) => {
            assert!(s.include_curves);
            assert!(s.out_bundles);
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_compare_filter_sort_top_md_and_all_conditions() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "compare",
        "results/sweep",
        "--all-conditions",
        "--baseline-condition",
        "1",
        "--filter",
        "order_parameters",
        "--filter",
        "*rdf_shells*",
        "--sort-by",
        "abs-z",
        "--top",
        "15",
        "--out-md",
        "report.md",
        "--out-json",
        "report.json",
        "--out-csv",
        "report.csv",
    ])
    .expect("parse compare --all-conditions");
    match cli.command {
        Some(Command::Compare(c)) => {
            assert_eq!(c.baseline, vec![PathBuf::from("results/sweep")]);
            assert!(c.against.is_empty());
            assert!(c.all_conditions);
            assert_eq!(c.baseline_condition, Some(1));
            assert_eq!(
                c.filter,
                vec!["order_parameters".to_string(), "*rdf_shells*".to_string()]
            );
            assert_eq!(c.sort_by, CompareSortBy::AbsZ);
            assert_eq!(c.top, Some(15));
            assert_eq!(c.out_md, Some(PathBuf::from("report.md")));
            assert_eq!(c.out_json, Some(PathBuf::from("report.json")));
            assert_eq!(c.out_csv, Some(PathBuf::from("report.csv")));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // Verify all sort modes parse
    for (raw, expected) in [
        ("name", CompareSortBy::Name),
        ("abs-z", CompareSortBy::AbsZ),
        ("abs-delta", CompareSortBy::AbsDelta),
        ("abs-rel-delta", CompareSortBy::AbsRelDelta),
    ] {
        let cli_sort = Cli::try_parse_from([
            "particle-hive-rs",
            "compare",
            "a.json",
            "--against",
            "b.json",
            "--sort-by",
            raw,
        ])
        .expect("parse compare --sort-by");
        match cli_sort.command {
            Some(Command::Compare(c)) => assert_eq!(c.sort_by, expected),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    // Reject missing --against when --all-conditions is not set
    assert!(Cli::try_parse_from(["particle-hive-rs", "compare", "results/sweep"]).is_err());

    // Reject --against alongside --all-conditions
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "compare",
        "results/sweep",
        "--all-conditions",
        "--against",
        "other"
    ])
    .is_err());

    // Reject --top 0
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "compare",
        "a.json",
        "--against",
        "b.json",
        "--top",
        "0"
    ])
    .is_err());
}

#[test]
fn parse_run_and_sweep_analytics_flags() {
    let cli_run = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "07_ionic_nacl_crystal",
        "--rdf-r-max",
        "12.5",
        "--rdf-bins",
        "64",
        "--sq-q-points",
        "96",
        "--density-axis",
        "z",
        "--density-bins",
        "24",
        "--velocity-bins",
        "48",
        "--dbscan-radius",
        "3.25",
        "--dbscan-min-points",
        "4",
        "--dbscan-species",
        "Na,Cl",
        "--max-heavy-particles",
        "5000",
    ])
    .expect("parse run with analytics flags");
    match cli_run.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.analytics.rdf_r_max, Some(12.5));
            assert_eq!(r.analytics.rdf_bins, Some(64));
            assert_eq!(r.analytics.sq_q_points, Some(96));
            assert_eq!(r.analytics.density_axis.as_deref(), Some("z"));
            assert_eq!(r.analytics.density_bins, Some(24));
            assert_eq!(r.analytics.velocity_bins, Some(48));
            assert_eq!(r.analytics.dbscan_radius, Some(3.25));
            assert_eq!(r.analytics.dbscan_min_points, Some(4));
            assert_eq!(
                r.analytics.dbscan_species,
                Some(vec!["Na".to_string(), "Cl".to_string()])
            );
            assert_eq!(r.analytics.max_heavy_particles, Some(5000));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_sweep = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "07_ionic_nacl_crystal",
        "--rdf-r-max",
        "10.0",
        "--rdf-bins",
        "32",
        "--sq-q-points",
        "64",
        "--density-axis",
        "1",
        "--density-bins",
        "16",
        "--velocity-bins",
        "20",
        "--dbscan-radius",
        "2.8",
        "--dbscan-min-points",
        "5",
        "--dbscan-species",
        "0",
        "--dbscan-species",
        "1",
        "--max-heavy-particles",
        "10000",
        "--out-dir",
        "results/nacl_sweep",
    ])
    .expect("parse sweep with analytics flags");
    match cli_sweep.command {
        Some(Command::Sweep(s)) => {
            assert_eq!(s.analytics.rdf_r_max, Some(10.0));
            assert_eq!(s.analytics.rdf_bins, Some(32));
            assert_eq!(s.analytics.sq_q_points, Some(64));
            assert_eq!(s.analytics.density_axis.as_deref(), Some("1"));
            assert_eq!(s.analytics.density_bins, Some(16));
            assert_eq!(s.analytics.velocity_bins, Some(20));
            assert_eq!(s.analytics.dbscan_radius, Some(2.8));
            assert_eq!(s.analytics.dbscan_min_points, Some(5));
            assert_eq!(
                s.analytics.dbscan_species,
                Some(vec!["0".to_string(), "1".to_string()])
            );
            assert_eq!(s.analytics.max_heavy_particles, Some(10000));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

#[test]
fn parse_run_and_sweep_structural_flags() {
    let cli_run = Cli::try_parse_from([
        "particle-hive-rs",
        "run",
        "--preset",
        "19_oled_bilayer_interface",
        "--density-axis",
        "y",
        "--density-bins",
        "24",
        "--dbscan-radius",
        "2.5",
        "--dbscan-min-points",
        "4",
        "--dbscan-species",
        "HTL,ETL",
    ])
    .expect("parse run with structural flags");
    match cli_run.command {
        Some(Command::Run(r)) => {
            assert_eq!(r.analytics.density_axis.as_deref(), Some("y"));
            assert_eq!(r.analytics.density_bins, Some(24));
            assert_eq!(r.analytics.dbscan_radius, Some(2.5));
            assert_eq!(r.analytics.dbscan_min_points, Some(4));
            assert_eq!(
                r.analytics.dbscan_species,
                Some(vec!["HTL".to_string(), "ETL".to_string()])
            );
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_sweep = Cli::try_parse_from([
        "particle-hive-rs",
        "sweep",
        "--preset",
        "19_oled_bilayer_interface",
        "--density-axis",
        "2",
        "--density-bins",
        "16",
        "--dbscan-radius",
        "1.75",
        "--dbscan-min-points",
        "2",
        "--dbscan-species",
        "1",
        "--out-dir",
        "results/oled_structural_sweep",
    ])
    .expect("parse sweep with structural flags");
    match cli_sweep.command {
        Some(Command::Sweep(s)) => {
            assert_eq!(s.analytics.density_axis.as_deref(), Some("2"));
            assert_eq!(s.analytics.density_bins, Some(16));
            assert_eq!(s.analytics.dbscan_radius, Some(1.75));
            assert_eq!(s.analytics.dbscan_min_points, Some(2));
            assert_eq!(s.analytics.dbscan_species, Some(vec!["1".to_string()]));
        }
        other => panic!("unexpected command: {other:?}"),
    }
}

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
            assert_eq!(a.offline.trajectory, PathBuf::from("run.xyz.gz"));
            assert!(a.offline.config.is_none());
            assert!(a.offline.preset.is_none());
            assert_eq!(a.offline.frame, FrameSelector::Last);
            assert_eq!(a.offline.out_dir, Some(PathBuf::from("./analysis")));
            assert_eq!(a.offline.analysis.equilibration_discard, 0.3);
            assert_eq!(a.offline.analysis.msd_fit_skip, 0.2);
            assert!(a.offline.include_curves);
        }
        other => panic!("unexpected command: {other:?}"),
    }

    let cli_frame = Cli::try_parse_from([
        "particle-hive-rs",
        "analyze",
        "run.xyz",
        "--preset",
        "18_oled_host_guest",
        "--start-step",
        "10",
        "--stop-step",
        "200",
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
        "--rdf-r-max",
        "14.5",
        "--rdf-bins",
        "64",
        "--sq-q-points",
        "96",
        "--density-axis",
        "z",
        "--density-bins",
        "24",
        "--velocity-bins",
        "20",
        "--dbscan-radius",
        "3.5",
        "--dbscan-min-points",
        "4",
        "--dbscan-species",
        "Host,Guest",
        "--max-heavy-particles",
        "5000",
    ])
    .expect("parse analyze with frame, preset, step window, and analytics flags");
    match cli_frame.command {
        Some(Command::Analyze(a)) => {
            assert_eq!(a.offline.trajectory, PathBuf::from("run.xyz"));
            assert_eq!(a.offline.preset.as_deref(), Some("18_oled_host_guest"));
            assert_eq!(a.offline.start_step, Some(10));
            assert_eq!(a.offline.stop_step, Some(200));
            assert_eq!(a.offline.frame, FrameSelector::Index(12));
            assert_eq!(a.offline.out_json, Some(PathBuf::from("summary.json")));
            assert_eq!(a.offline.out_rdf, Some(PathBuf::from("rdf.csv")));
            assert_eq!(
                a.offline.materials.materials_species_a.as_deref(),
                Some("Host")
            );
            assert_eq!(
                a.offline.materials.materials_species_b.as_deref(),
                Some("Guest")
            );
            assert_eq!(a.offline.analytics.rdf_r_max, Some(14.5));
            assert_eq!(a.offline.analytics.rdf_bins, Some(64));
            assert_eq!(a.offline.analytics.sq_q_points, Some(96));
            assert_eq!(a.offline.analytics.density_axis.as_deref(), Some("z"));
            assert_eq!(a.offline.analytics.density_bins, Some(24));
            assert_eq!(a.offline.analytics.velocity_bins, Some(20));
            assert_eq!(a.offline.analytics.dbscan_radius, Some(3.5));
            assert_eq!(a.offline.analytics.dbscan_min_points, Some(4));
            assert_eq!(
                a.offline.analytics.dbscan_species,
                Some(vec!["Host".to_string(), "Guest".to_string()])
            );
            assert_eq!(a.offline.analytics.max_heavy_particles, Some(5000));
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
        "--frame",
        "3",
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
        "--rdf-r-max",
        "12.0",
        "--rdf-bins",
        "48",
        "--sq-q-points",
        "64",
        "--density-axis",
        "y",
        "--density-bins",
        "16",
        "--velocity-bins",
        "18",
        "--dbscan-radius",
        "2.8",
        "--dbscan-min-points",
        "5",
        "--dbscan-species",
        "Host",
        "--max-heavy-particles",
        "2500",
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
            assert_eq!(b.offline.trajectory, PathBuf::from("run.xyz.gz"));
            assert_eq!(b.offline.start_step, Some(10));
            assert_eq!(b.offline.stop_step, Some(200));
            assert_eq!(b.offline.frame, FrameSelector::Index(3));
            assert_eq!(b.offline.config, Some(PathBuf::from("run.yml")));
            assert_eq!(b.offline.analysis.equilibration_discard, 0.4);
            assert_eq!(b.offline.analysis.msd_fit_skip, 0.2);
            assert_eq!(
                b.offline.materials.materials_species_a.as_deref(),
                Some("Host")
            );
            assert_eq!(
                b.offline.materials.materials_species_b.as_deref(),
                Some("Guest")
            );
            assert_eq!(b.offline.materials.materials_cutoff, Some(2.5));
            assert_eq!(b.offline.analytics.rdf_r_max, Some(12.0));
            assert_eq!(b.offline.analytics.rdf_bins, Some(48));
            assert_eq!(b.offline.analytics.sq_q_points, Some(64));
            assert_eq!(b.offline.analytics.density_axis.as_deref(), Some("y"));
            assert_eq!(b.offline.analytics.density_bins, Some(16));
            assert_eq!(b.offline.analytics.velocity_bins, Some(18));
            assert_eq!(b.offline.analytics.dbscan_radius, Some(2.8));
            assert_eq!(b.offline.analytics.dbscan_min_points, Some(5));
            assert_eq!(
                b.offline.analytics.dbscan_species,
                Some(vec!["Host".to_string()])
            );
            assert_eq!(b.offline.analytics.max_heavy_particles, Some(2500));
            assert!(b.offline.include_curves);
            assert_eq!(b.offline.out_dir, Some(PathBuf::from("./reanalyzed")));
            assert_eq!(b.offline.out_json, Some(PathBuf::from("summary.json")));
            assert_eq!(b.offline.out_csv, Some(PathBuf::from("thermo.csv")));
            assert_eq!(b.offline.out_msd, Some(PathBuf::from("msd.csv")));
            assert_eq!(b.offline.out_materials, Some(PathBuf::from("mat.csv")));
        }
        other => panic!("unexpected command: {other:?}"),
    }

    // --preset works on trajectory bundle and conflicts with --config
    let cli_preset = Cli::try_parse_from([
        "particle-hive-rs",
        "trajectory",
        "bundle",
        "run.xyz",
        "--preset",
        "01_morse_liquids",
    ])
    .expect("parse trajectory bundle --preset");
    match cli_preset.command {
        Some(Command::Trajectory(crate::trajectory::Analysis::Bundle(b))) => {
            assert_eq!(b.offline.preset.as_deref(), Some("01_morse_liquids"));
            assert_eq!(b.offline.frame, FrameSelector::Last);
        }
        other => panic!("unexpected command: {other:?}"),
    }
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "trajectory",
        "bundle",
        "run.xyz",
        "--config",
        "run.yml",
        "--preset",
        "01_morse_liquids",
    ])
    .is_err());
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
