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
    #[arg(long, requires = "values", conflicts_with = "sweep")]
    param: Option<String>,
    /// Crystal-edit sweep axis: strain-x, strain-y, strain-z, strain-iso, or defect-count.
    #[arg(long, requires = "values", conflicts_with = "param")]
    sweep: Option<String>,
    /// Distinct comma-separated parameter or crystal-edit values. Omit for a single condition.
    #[arg(long, value_delimiter = ',', allow_negative_numbers = true)]
    values: Vec<f32>,
    /// Base supercell multipliers along x,y,z (e.g. 2,2,1) for crystal-edit sweeps.
    #[arg(long, value_delimiter = ',')]
    tiles: Option<Vec<u32>>,
    /// Base engineering strain (%) along x,y,z (e.g. --strain=1,0,0).
    #[arg(long, value_delimiter = ',', allow_negative_numbers = true)]
    strain: Option<Vec<f32>>,
    /// Source species for defect-count sweeps or base edits.
    #[arg(long)]
    from: Option<String>,
    /// Substitute species for defect-count sweeps. Omit to create vacancies.
    #[arg(long)]
    to: Option<String>,
    /// Placement seed for crystal defects (independent of velocity seeds).
    #[arg(long, default_value_t = 42)]
    edit_seed: u64,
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
    #[arg(long, default_value_t = 8)]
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
    /// Optional replica seed to export in sites.csv and modes.csv (defaults to first seed).
    #[arg(long)]
    export_seed: Option<u64>,
    /// Optional sampled step to export in sites.csv and modes.csv (defaults to final step).
    #[arg(long)]
    export_step: Option<u64>,
    /// A new folder for the complete study.
    #[arg(long)]
    out: PathBuf,
}

fn build_plan(args: &Lab, cfg: &hive_core::SimulationConfig) -> Result<super::study::Plan> {
    use super::study::{Plan, SweepAxis};
    let mut p = Plan::new(cfg);
    let has_base_edit =
        args.tiles.is_some() || args.strain.is_some() || args.from.is_some() || args.to.is_some();
    if has_base_edit || args.sweep.is_some() {
        let mut edit = CrystalEdit {
            seed: args.edit_seed,
            from: args.from.clone(),
            to: args.to.clone(),
            ..Default::default()
        };
        if let Some(tiles) = &args.tiles {
            ensure!(
                tiles.len() == 3,
                "Expected three comma-separated values for --tiles"
            );
            edit.tiles = [tiles[0], tiles[1], tiles[2]];
        }
        if let Some(strain) = &args.strain {
            ensure!(
                strain.len() == 3,
                "Expected three comma-separated values for --strain"
            );
            edit.strain_percent = [strain[0], strain[1], strain[2]];
        }
        p.base_edit = Some(edit);
    }
    if !args.values.is_empty() {
        let axis = if let Some(sweep_name) = &args.sweep {
            SweepAxis::from_cli(sweep_name)?
        } else {
            let path = match &args.param {
                Some(path) => path.clone(),
                None if cfg.live_params.len() == 1 => cfg.live_params[0].path.clone(),
                _ => anyhow::bail!(
                    "Choose --param from {:?} or specify --sweep",
                    cfg.live_params.iter().map(|v| &v.path).collect::<Vec<_>>()
                ),
            };
            SweepAxis::LiveParam(path)
        };
        p.set_sweep_axis(Some(axis));
    }
    p.values = args.values.clone();
    p.baseline = args.baseline;
    p.seeds = args.seeds.clone();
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
    if let Some(v) = &args.center {
        p.probe.center = species(v)?;
    }
    if let Some(v) = &args.neighbor {
        p.probe.neighbor = species(v)?;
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
    if let Some(v) = &args.scatter_species {
        p.scatter_species = species(v)?;
    }
    Ok(p)
}

pub fn lab(args: Lab) -> Result<()> {
    use super::export::ExportTarget;
    use super::provenance::ProvenanceInput;
    use super::study::run_with_provenance;
    let loaded = args.source.load(DEFAULT_LAB_PRESET)?;
    let cfg = loaded.config;
    let p = build_plan(&args, &cfg)?;
    if let Some(seed) = args.export_seed {
        ensure!(
            p.seeds.contains(&seed),
            "Requested --export-seed {seed} is not in --seeds {:?}",
            p.seeds
        );
    }
    if let Some(step) = args.export_step {
        let sampled = (1..=p.samples)
            .any(|s| u64::from(p.discard + (p.steps - p.discard) * s / p.samples) == step);
        ensure!(
            sampled,
            "Requested --export-step {step} is not one of the sampled steps"
        );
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
    let target = ExportTarget {
        seed: args.export_seed,
        step: args.export_step,
    };
    super::export::write_study_with_target(&study, &args.out, target)?;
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
mod tests;
