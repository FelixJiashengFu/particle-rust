use crate::config_io::{load_config_source, LoadedConfig};
use anyhow::{ensure, Context, Result};
use hive_core::{crystal::CrystalEdit, serialize_yaml_config};
use std::io::Write;
use std::path::PathBuf;

#[derive(Debug, Clone, clap::Args)]
pub struct Source {
    /// Read a YAML configuration instead of a preset.
    #[arg(value_name = "CONFIG_YML", conflicts_with = "preset")]
    file: Option<PathBuf>,
    /// Built-in model, default 21 (graphene).
    #[arg(long)]
    preset: Option<String>,
}

impl Source {
    fn load(&self) -> Result<LoadedConfig> {
        load_config_source(self.file.as_deref(), self.preset.as_deref(), "21")
    }
}

#[derive(Debug, Clone, clap::Args)]
pub struct Crystal {
    #[command(flatten)]
    source: Source,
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
    let input = args.source.load()?;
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
    source: Source,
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
    let loaded = args.source.load()?;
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
    ensure!(!args.out.exists(), "Choose a new output folder");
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
