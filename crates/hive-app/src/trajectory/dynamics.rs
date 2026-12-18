//! CLI adapter for `trajectory tracer-dynamics`.
use std::io::Write;

use anyhow::{ensure, Result};
use hive_analytics::dynamics::{
    dynamics_scalars, tracer_dynamics as compute_dynamics, TracerDynamicsRow as DynamicsRow,
};
use hive_analytics::replicates::{plateau_window_info, validate_replicates};
use hive_analytics::trajectory::{Fields, Trajectory};
use serde_json::json;

use super::enrich::{enrich_sweep_dir, SweepEnrichSpec};
use super::{
    fmt_opt_f64, write_csv_provenance, write_json_summary, write_output, JsonSummaryMeta,
    OutputFormat, ReplicateOutput, Window,
};

fn write_dynamics_csv(rows: &[DynamicsRow], out: &mut (impl Write + ?Sized)) -> Result<()> {
    writeln!(
        out,
        "lag_frames,lag_time,origins,particles,dimensions,msd,fourth_moment,alpha2,vacf,normalized_vacf,diffusion_vacf_running,diffusion_msd_lag"
    )?;
    for row in rows {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            row.lag_frames,
            row.lag_time,
            row.origins,
            row.particles,
            row.dimensions,
            row.msd,
            row.fourth_moment,
            fmt_opt_f64(row.alpha2),
            row.vacf,
            fmt_opt_f64(row.normalized_vacf),
            row.diffusion_vacf_running,
            fmt_opt_f64(row.diffusion_msd_lag),
        )?;
    }
    Ok(())
}

pub(super) fn run(window: Window, target_species: String, max_lag: Option<usize>) -> Result<()> {
    if let Some(ref sweep_dir) = window.sweep_dir {
        ensure!(
            window.out.is_none(),
            "--out cannot be combined with --sweep-dir"
        );
        let start_step = window.start_step;
        let stop_step = window.stop_step;
        let spec = SweepEnrichSpec {
            analysis_key: "tracer_dynamics",
            params: json!({
                "start_step": start_step,
                "stop_step": stop_step,
                "species": target_species,
                "max_lag": max_lag,
            }),
        };
        return enrich_sweep_dir(sweep_dir, spec, |xyz_path| {
            let data = Trajectory::read(
                xyz_path,
                Fields::UnwrappedAndVelocity,
                start_step,
                stop_step,
            )?;
            let rows = compute_dynamics(&data, &target_species, max_lag)?;
            Ok(dynamics_scalars(&rows))
        });
    }
    match window.format {
        OutputFormat::Csv => {
            let data = window.read_single(Fields::UnwrappedAndVelocity)?;
            let rows = compute_dynamics(&data, &target_species, max_lag)?;
            let params = format!(
                "species={target_species} max_lag={}",
                max_lag.map_or_else(|| "auto".into(), |v| v.to_string())
            );
            write_output(window.out.as_deref(), |out| {
                write_csv_provenance(out, "tracer-dynamics", &window, &params)?;
                write_dynamics_csv(&rows, out)
            })?;
        }
        OutputFormat::Json => {
            let loaded = window.read_all(Fields::UnwrappedAndVelocity)?;
            let validated = validate_replicates(&loaded, true, max_lag)?;
            let (resolved_max_lag, dt) = validated.lag_grid.expect("lag grid validated");
            let pw = plateau_window_info(resolved_max_lag, dt);
            let mut replicates = Vec::with_capacity(loaded.len());
            for (path, data) in &loaded {
                let rows = compute_dynamics(data, &target_species, max_lag)?;
                let scalars = dynamics_scalars(&rows);
                let curve = (!window.omit_curves).then(|| {
                    rows.iter()
                        .map(|r| serde_json::to_value(r).expect("serializable row"))
                        .collect()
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
                        analysis: "tracer-dynamics",
                        window: &window,
                        validated,
                        params: json!({
                            "species": target_species,
                            "max_lag": resolved_max_lag,
                            "dt": dt,
                        }),
                        plateau_window: pw,
                        scalar_keys: &[
                            "plateau_diffusion_msd",
                            "vacf_running_diffusion",
                            "peak_alpha2",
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
