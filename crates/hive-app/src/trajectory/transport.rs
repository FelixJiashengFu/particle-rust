//! CLI adapter for `trajectory charge-transport`.
use std::io::Write;

use anyhow::{ensure, Result};
use hive_analytics::replicates::{plateau_window_info, validate_replicates};
use hive_analytics::trajectory::{Fields, Trajectory};
use hive_analytics::transport::{
    charge_transport as compute_transport, transport_scalars, ChargeTransportRow as TransportRow,
};
use serde_json::json;

use super::enrich::{enrich_sweep_dir, SweepEnrichSpec};
use super::{
    fmt_opt_f64, write_csv_provenance, write_json_summary, write_output, JsonSummaryMeta,
    OutputFormat, ReplicateOutput, Window,
};

fn write_transport_csv(rows: &[TransportRow], out: &mut (impl Write + ?Sized)) -> Result<()> {
    writeln!(
        out,
        "lag_frames,lag_time,origins,dimensions,cell_measure,kbt,charged_particles,collective_msd,self_msd,distinct_msd,collective_over_self,sigma_collective_lag,sigma_self_lag"
    )?;
    for row in rows {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{},{}",
            row.lag_frames,
            row.lag_time,
            row.origins,
            row.dimensions,
            row.cell_measure,
            row.kbt,
            row.charged_particles,
            row.collective_msd,
            row.self_msd,
            row.distinct_msd,
            fmt_opt_f64(row.collective_over_self),
            row.sigma_collective_lag,
            row.sigma_self_lag,
        )?;
    }
    Ok(())
}

pub(super) fn run(
    window: Window,
    charge: Vec<String>,
    kbt: f64,
    max_lag: Option<usize>,
) -> Result<()> {
    if let Some(ref sweep_dir) = window.sweep_dir {
        ensure!(
            window.out.is_none(),
            "--out cannot be combined with --sweep-dir"
        );
        let start_step = window.start_step;
        let stop_step = window.stop_step;
        let spec = SweepEnrichSpec {
            analysis_key: "charge_transport",
            params: json!({
                "start_step": start_step,
                "stop_step": stop_step,
                "charge": charge,
                "kbt": kbt,
                "max_lag": max_lag,
            }),
        };
        return enrich_sweep_dir(sweep_dir, spec, |xyz_path| {
            let data = Trajectory::read(xyz_path, Fields::Unwrapped, start_step, stop_step)?;
            let rows = compute_transport(&data, &charge, kbt, max_lag)?;
            Ok(transport_scalars(&rows))
        });
    }
    match window.format {
        OutputFormat::Csv => {
            let data = window.read_single(Fields::Unwrapped)?;
            let rows = compute_transport(&data, &charge, kbt, max_lag)?;
            let params = format!(
                "charge=[{}] kbt={kbt} max_lag={}",
                charge.join(","),
                max_lag.map_or_else(|| "auto".into(), |v| v.to_string())
            );
            write_output(window.out.as_deref(), |out| {
                write_csv_provenance(out, "charge-transport", &window, &params)?;
                write_transport_csv(&rows, out)
            })?;
        }
        OutputFormat::Json => {
            let loaded = window.read_all(Fields::Unwrapped)?;
            let validated = validate_replicates(&loaded, true, max_lag)?;
            let (resolved_max_lag, dt) = validated.lag_grid.expect("lag grid validated");
            let pw = plateau_window_info(resolved_max_lag, dt);
            let mut replicates = Vec::with_capacity(loaded.len());
            for (path, data) in &loaded {
                let rows = compute_transport(data, &charge, kbt, max_lag)?;
                let scalars = transport_scalars(&rows);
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
                        analysis: "charge-transport",
                        window: &window,
                        validated,
                        params: json!({
                            "charge": charge,
                            "kbt": kbt,
                            "max_lag": resolved_max_lag,
                            "dt": dt,
                            "haven_ratio_definition": "plateau_sigma_self / plateau_sigma_collective",
                        }),
                        plateau_window: pw,
                        scalar_keys: &[
                            "plateau_sigma_collective",
                            "plateau_sigma_self",
                            "haven_ratio",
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
