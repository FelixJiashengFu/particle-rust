use crate::cli::ConfigSourceArgs;
use anyhow::{ensure, Context, Result};
use hive_core::{crystal::CrystalEdit, serialize_yaml_config};
use std::io::Write;
use std::path::PathBuf;

const DEFAULT_LAB_PRESET: &str = "21";

#[derive(Debug, Clone, clap::Args)]
pub struct Crystal {
    #[command(flatten)]
    source: ConfigSourceArgs,
    /// Supercell multipliers along x,y,z, e.g. 2,2,1.
    #[arg(long, value_delimiter = ',', default_value = "1,1,1")]
    tiles: Vec<u32>,
    /// Engineering strain (%) along x,y,z, e.g. --strain=3,-1,0.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "0,0,0",
        allow_negative_numbers = true
    )]
    strain: Vec<f32>,
    /// Number of sites to remove or replace.
    #[arg(long, default_value_t = 0)]
    edits: u32,
    /// Select sites of this species.
    #[arg(long)]
    from: Option<String>,
    /// Substitute this existing species. Omit to create vacancies.
    #[arg(long)]
    to: Option<String>,
    /// Placement seed. Does not set the velocity seed of a subsequent run.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// New editable YAML file. Refuses to replace an existing file.
    #[arg(long)]
    out: PathBuf,
}

pub fn crystal(args: Crystal) -> Result<()> {
    let input = args.source.load(DEFAULT_LAB_PRESET)?;
    ensure!(
        args.tiles.len() == 3 && args.strain.len() == 3,
        "Expected three comma-separated values along x,y,z"
    );
    let edit = CrystalEdit {
        tiles: args.tiles.try_into().unwrap(),
        strain_percent: args.strain.try_into().unwrap(),
        edits: args.edits,
        from: args.from,
        to: args.to,
        seed: args.seed,
    };
    let cfg = edit.apply(&input.config)?;
    let text = serialize_yaml_config(&cfg)?;
    let parent = args
        .out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("Cannot create parent directory {}", parent.display()))?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(text.as_bytes())?;
    file.persist_noclobber(&args.out)
        .with_context(|| format!("Cannot create {}", args.out.display()))?;
    println!(
        "Saved {} sites to {}",
        cfg.simulation.count,
        args.out.display()
    );
    Ok(())
}

/// Run a bounded CPU ensemble. Each value receives exactly the same ordered seeds.
#[derive(Debug, Clone, clap::Args)]
pub struct Lab {
    #[command(flatten)]
    source: ConfigSourceArgs,
    /// Exposed !param path. Inferred if the model has just one slider.
    #[arg(long, requires = "values")]
    param: Option<String>,
    /// Distinct comma-separated parameter values. Omit for a single condition.
    #[arg(long, value_delimiter = ',')]
    values: Vec<f32>,
    /// Condition index used as the paired baseline (default 0).
    #[arg(long, default_value_t = 0)]
    baseline: usize,
    #[arg(long, value_delimiter = ',', default_value = "17,42,73")]
    seeds: Vec<u64>,
    #[arg(long, default_value_t = 600)]
    steps: u32,
    /// Ignore steps up to and including this step. Default: half.
    #[arg(long)]
    discard: Option<u32>,
    /// Frames per seed after the discarded interval.
    #[arg(long, default_value_t = 6)]
    samples: u32,
    /// Central species name. Use '*' for all.
    #[arg(long)]
    center: Option<String>,
    /// Neighbor species name. Use '*' for all.
    #[arg(long)]
    neighbor: Option<String>,
    #[arg(long)]
    cutoff: Option<f32>,
    /// Expected coordination. Zero disables mismatch counts.
    #[arg(long)]
    target: Option<u32>,
    /// Reference angle in degrees for neighbor-pair RMS deviation.
    #[arg(long)]
    angle: Option<f64>,
    #[arg(long,default_value="xy",value_parser=["xy","xz","yz"])]
    plane: String,
    /// Largest absolute reciprocal index per axis.
    #[arg(long, default_value_t = 32)]
    order: i32,
    /// Restrict the reciprocal section to this species.
    #[arg(long)]
    scatter_species: Option<String>,
    /// A new folder for the complete study.
    #[arg(long)]
    out: PathBuf,
}

pub fn lab(args: Lab) -> Result<()> {
    use super::provenance::ProvenanceInput;
    use super::study::{run_with_provenance, Plan};
    let loaded = args.source.load(DEFAULT_LAB_PRESET)?;
    let cfg = loaded.config;
    let mut p = Plan::new(&cfg);
    if !args.values.is_empty() {
        p.parameter = Some(match args.param {
            Some(path) => path,
            None if cfg.live_params.len() == 1 => cfg.live_params[0].path.clone(),
            _ => anyhow::bail!(
                "Choose --param from {:?}",
                cfg.live_params.iter().map(|v| &v.path).collect::<Vec<_>>()
            ),
        });
    }
    p.values = args.values;
    p.baseline = args.baseline;
    p.seeds = args.seeds;
    p.steps = args.steps;
    p.discard = args.discard.unwrap_or(args.steps / 2);
    p.samples = args.samples;
    let species = |name: &str| -> Result<Option<usize>> {
        if name == "*" {
            Ok(None)
        } else {
            Ok(Some(
                cfg.species_index(name)
                    .with_context(|| format!("Unknown species: {name}"))?,
            ))
        }
    };
    if let Some(v) = args.center {
        p.probe.center = species(&v)?;
    }
    if let Some(v) = args.neighbor {
        p.probe.neighbor = species(&v)?;
    }
    if let Some(v) = args.cutoff {
        p.probe.cutoff = v;
    }
    if let Some(v) = args.target {
        p.probe.target = (v != 0).then_some(v);
    }
    if let Some(v) = args.angle {
        p.probe.angle_deg = Some(v);
    }
    p.axes = match args.plane.as_str() {
        "xz" => [0, 2],
        "yz" => [1, 2],
        _ => [0, 1],
    };
    p.order = args.order;
    if let Some(v) = args.scatter_species {
        p.scatter_species = species(&v)?;
    }
    crate::study_bundle::validate_output_dir(&args.out, false).with_context(|| {
        format!(
            "Choose a new output folder (cannot use `{}`)",
            args.out.display()
        )
    })?;
    let provenance = ProvenanceInput {
        origin: "cli".to_owned(),
        cli_args: Some(std::env::args().collect()),
        source_preset: loaded.preset_id,
        source_config_path: loaded.file_path.map(|path| path.display().to_string()),
        input_yaml: Some(loaded.yaml_text),
    };
    let study = run_with_provenance(&cfg, p, provenance, |_, _| true)?;
    super::export::write_study(&study, &args.out)?;
    println!(
        "{} conditions × {} seeds × {} frames at {}",
        study.conditions.len(),
        study.plan.seeds.len(),
        study.plan.samples,
        args.out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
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
        lab(args.clone()).expect("lab handler should succeed");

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
        let err = lab(args).expect_err("must refuse existing output folder");
        assert!(err.to_string().contains("Choose a new output folder"));
    }
}
