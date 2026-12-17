use super::*;
use crate::cli::{Cli, Command};
use clap::Parser;
use hive_core::{find_preset, parse_yaml_config};

#[test]
fn parse_crystal_and_lab_shared_config_source_flags() {
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "crystal",
        "--tiles",
        "2,1,1",
        "--strain=-2,1,0",
        "--out",
        "sheet.yml",
    ])
    .expect("parse crystal with default preset");
    let Some(Command::Crystal(c)) = cli.command else {
        panic!("expected crystal command");
    };
    assert!(c.source.is_empty());
    assert_eq!(c.tiles, vec![2, 1, 1]);
    assert_eq!(c.strain, vec![-2.0, 1.0, 0.0]);
    assert_eq!(c.out, PathBuf::from("sheet.yml"));

    // CONFIG_YML and --preset conflict via shared ConfigSourceArgs.
    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "crystal",
        "custom.yml",
        "--preset",
        "21",
        "--out",
        "sheet.yml",
    ])
    .is_err());

    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "lab",
        "--preset",
        "21",
        "--values",
        "4,65",
        "--seeds",
        "17,42",
        "--steps",
        "8",
        "--discard",
        "2",
        "--samples",
        "2",
        "--order",
        "4",
        "--out",
        "study_out",
    ])
    .expect("parse lab command");
    let Some(Command::Lab(l)) = cli.command else {
        panic!("expected lab command");
    };
    assert_eq!(l.source.preset.as_deref(), Some("21"));
    assert_eq!(l.values, vec![4.0, 65.0]);
    assert_eq!(l.seeds, vec![17, 42]);
    assert_eq!(l.steps, 8);
    assert_eq!(l.discard, Some(2));
    assert_eq!(l.samples, 2);
    assert_eq!(l.order, 4);

    assert!(Cli::try_parse_from([
        "particle-hive-rs",
        "lab",
        "custom.yml",
        "--preset",
        "21",
        "--out",
        "study_out",
    ])
    .is_err());
}

#[test]
fn crystal_handler_writes_tiled_yaml_and_refuses_clobber() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("graphene_2x1.yml");
    let base_count = parse_yaml_config(find_preset("21").unwrap().yaml)
        .unwrap()
        .simulation
        .count;

    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "crystal",
        "--tiles",
        "2,1,1",
        "--out",
        out.to_str().unwrap(),
    ])
    .expect("parse crystal");
    let Some(Command::Crystal(args)) = cli.command else {
        panic!("expected crystal");
    };
    crystal(args.clone()).expect("crystal handler should succeed");

    let yaml = std::fs::read_to_string(&out).expect("read written yaml");
    let cfg = parse_yaml_config(&yaml).expect("written yaml must parse");
    assert_eq!(cfg.simulation.count, base_count * 2);

    // Running again to the same path must fail without clobbering.
    let err = crystal(args).expect_err("must refuse to clobber existing file");
    assert!(err.to_string().contains("Cannot create"));

    // Nested parent directories should be created automatically.
    let nested_out = dir.path().join("nested/dir/graphene_2x1.yml");
    let nested_cli = Cli::try_parse_from([
        "particle-hive-rs",
        "crystal",
        "--tiles",
        "1,1,1",
        "--out",
        nested_out.to_str().unwrap(),
    ])
    .expect("parse nested crystal");
    let Some(Command::Crystal(nested_args)) = nested_cli.command else {
        panic!("expected crystal");
    };
    crystal(nested_args).expect("crystal should create missing parent directories");
    assert!(nested_out.is_file());
}

#[test]
fn lab_handler_runs_default_preset_exports_study_and_refuses_clobber() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out = dir.path().join("graphene_study");

    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "lab",
        "--values",
        "4,65",
        "--seeds",
        "17,42",
        "--steps",
        "6",
        "--discard",
        "2",
        "--samples",
        "2",
        "--order",
        "4",
        "--out",
        out.to_str().unwrap(),
    ])
    .expect("parse lab");
    let Some(Command::Lab(args)) = cli.command else {
        panic!("expected lab");
    };
    lab((*args).clone()).expect("lab handler should succeed");

    for expected in [
        "summary.csv",
        "samples.csv",
        "sites.csv",
        "modes.csv",
        "condition-00.yml",
        "condition-01.yml",
        "index.html",
        "study.json",
    ] {
        assert!(out.join(expected).is_file(), "missing {expected}");
    }

    // Running again to an existing folder must fail cleanly.
    let err = lab(*args).expect_err("must refuse existing output folder");
    assert!(err.to_string().contains("Choose a new output folder"));
}

#[test]
fn lab_cli_supports_strain_and_defect_sweeps_and_custom_export_target() {
    let dir = tempfile::tempdir().expect("tempdir");
    let strain_out = dir.path().join("strain_sweep");
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "lab",
        "--preset",
        "21",
        "--sweep",
        "strain-x",
        "--values=-2,0,2",
        "--seeds",
        "17,42",
        "--steps",
        "6",
        "--discard",
        "2",
        "--samples",
        "2",
        "--order",
        "4",
        "--export-seed",
        "42",
        "--export-step",
        "4",
        "--out",
        strain_out.to_str().unwrap(),
    ])
    .expect("parse strain sweep");
    let Some(Command::Lab(args)) = cli.command else {
        panic!("expected lab");
    };
    lab(*args).expect("strain sweep CLI should succeed");

    let sites = std::fs::read_to_string(strain_out.join("sites.csv")).unwrap();
    assert!(sites.lines().nth(1).unwrap().starts_with("0,42,4,"));
    let modes = std::fs::read_to_string(strain_out.join("modes.csv")).unwrap();
    assert!(modes.lines().nth(1).unwrap().starts_with("0,42,4,"));

    let defect_out = dir.path().join("defect_sweep");
    let cli = Cli::try_parse_from([
        "particle-hive-rs",
        "lab",
        "--preset",
        "21",
        "--sweep",
        "defect-count",
        "--values",
        "0,1,2",
        "--from",
        "C",
        "--seeds",
        "17,42",
        "--steps",
        "4",
        "--discard",
        "2",
        "--samples",
        "2",
        "--order",
        "4",
        "--out",
        defect_out.to_str().unwrap(),
    ])
    .expect("parse defect sweep");
    let Some(Command::Lab(args)) = cli.command else {
        panic!("expected lab");
    };
    lab(*args).expect("defect sweep CLI should succeed");
    let c0 =
        parse_yaml_config(&std::fs::read_to_string(defect_out.join("condition-00.yml")).unwrap())
            .unwrap();
    let c2 =
        parse_yaml_config(&std::fs::read_to_string(defect_out.join("condition-02.yml")).unwrap())
            .unwrap();
    assert_eq!(c0.simulation.count - c2.simulation.count, 2);
}
