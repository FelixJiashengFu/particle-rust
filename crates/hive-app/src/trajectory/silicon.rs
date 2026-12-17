//! CLI adapter for `trajectory silicon-order`.
use std::io::Write;

use anyhow::{ensure, Result};
use hive_analytics::replicates::validate_replicates;
use hive_analytics::silicon::{silicon_order as compute_silicon, silicon_scalars, SiliconResult};
use hive_analytics::trajectory::{Fields, Trajectory};
use serde_json::json;

use super::enrich::{enrich_sweep_dir, SweepEnrichSpec};
use super::{
    write_csv_provenance, write_json_summary, write_output, JsonSummaryMeta, OutputFormat,
    ReplicateOutput, Window,
};

pub(super) fn write_silicon_csv(
    result: &SiliconResult,
    per_site: bool,
    out: &mut (impl Write + ?Sized),
) -> Result<()> {
    if per_site {
        writeln!(
            out,
            "step,time,id,coordination,tetrahedral_q,fourth_distance,previous_step,gained,lost"
        )?;
        for row in &result.sites {
            let prev = row
                .previous_step
                .map_or_else(String::new, |s| s.to_string());
            let changes = match (row.gained, row.lost) {
                (Some(a), Some(b)) => format!("{a},{b}"),
                _ => ",".to_owned(),
            };
            writeln!(
                out,
                "{},{},{},{},{},{},{prev},{changes}",
                row.step,
                row.time,
                row.id,
                row.coordination,
                row.tetrahedral_q,
                row.fourth_distance,
            )?;
        }
    } else {
        writeln!(
            out,
            "step,time,particles,mean_tetrahedral_q,mean_coordination,under_four_fraction,four_neighbors_fraction,over_four_fraction,previous_step,mean_gained,mean_lost"
        )?;
        for row in &result.frames {
            let prev = row
                .previous_step
                .map_or_else(String::new, |s| s.to_string());
            let changes = match (row.mean_gained, row.mean_lost) {
                (Some(a), Some(b)) => format!("{a},{b}"),
                _ => ",".to_owned(),
            };
            writeln!(
                out,
                "{},{},{},{},{},{},{},{},{prev},{changes}",
                row.step,
                row.time,
                row.particles,
                row.mean_tetrahedral_q,
                row.mean_coordination,
                row.under_four_fraction,
                row.four_neighbors_fraction,
                row.over_four_fraction,
            )?;
        }
    }
    Ok(())
}

pub(super) fn run(
    window: Window,
    target_species: String,
    cutoff: f64,
    per_site: bool,
) -> Result<()> {
    if let Some(ref sweep_dir) = window.sweep_dir {
        ensure!(
            window.out.is_none(),
            "--out cannot be combined with --sweep-dir"
        );
        let start_step = window.start_step;
        let stop_step = window.stop_step;
        let spec = SweepEnrichSpec {
            analysis_key: "silicon_order",
            params: json!({
                "start_step": start_step,
                "stop_step": stop_step,
                "species": target_species,
                "cutoff": cutoff,
                "per_site": per_site,
            }),
        };
        return enrich_sweep_dir(sweep_dir, spec, |xyz_path| {
            let data = Trajectory::read(xyz_path, Fields::Positions, start_step, stop_step)?;
            let result = compute_silicon(&data, &target_species, cutoff, false)?;
            Ok(silicon_scalars(&result.frames))
        });
    }
    match window.format {
        OutputFormat::Csv => {
            let data = window.read_single(Fields::Positions)?;
            let result = compute_silicon(&data, &target_species, cutoff, per_site)?;
            let params = format!("species={target_species} cutoff={cutoff} per_site={per_site}");
            write_output(window.out.as_deref(), |out| {
                write_csv_provenance(out, "silicon-order", &window, &params)?;
                write_silicon_csv(&result, per_site, out)
            })?;
        }
        OutputFormat::Json => {
            let loaded = window.read_all(Fields::Positions)?;
            let validated = validate_replicates(&loaded, false, None)?;
            let mut replicates = Vec::with_capacity(loaded.len());
            for (path, data) in &loaded {
                let result = compute_silicon(
                    data,
                    &target_species,
                    cutoff,
                    per_site && !window.omit_curves,
                )?;
                let scalars = silicon_scalars(&result.frames);
                let curve = (!window.omit_curves).then(|| {
                    if per_site {
                        result
                            .sites
                            .iter()
                            .map(|r| serde_json::to_value(r).expect("serializable row"))
                            .collect()
                    } else {
                        result
                            .frames
                            .iter()
                            .map(|r| serde_json::to_value(r).expect("serializable row"))
                            .collect()
                    }
                });
                replicates.push(ReplicateOutput {
                    path: path.display().to_string(),
                    frames: data.frames.len(),
                    scalars,
                    curve,
                });
            }
            write_output(window.out.as_deref(), |out| {
                write_json_summary(
                    out,
                    JsonSummaryMeta {
                        analysis: "silicon-order",
                        window: &window,
                        validated,
                        params: json!({
                            "species": target_species,
                            "cutoff": cutoff,
                            "per_site": per_site,
                        }),
                        plateau_window: None,
                        scalar_keys: &[
                            "mean_tetrahedral_q",
                            "mean_coordination",
                            "four_neighbors_fraction",
                            "neighbor_exchange_rate",
                        ],
                    },
                    replicates,
                )
            })?;
        }
        OutputFormat::Html => {
            anyhow::bail!("--format html is only supported by `trajectory mixing`")
        }
    }
    Ok(())
}
