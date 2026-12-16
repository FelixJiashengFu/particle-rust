#[allow(unused_imports)]
use super::super::*;
use crate::export_helpers::{EXPORT_DISCARD, EXPORT_MSD_FIT_SKIP};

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
