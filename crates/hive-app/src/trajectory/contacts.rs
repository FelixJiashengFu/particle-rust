//! CLI adapter for `trajectory contact-survival`.
use std::io::Write;

use anyhow::Result;
use hive_analytics::contacts::{
    contact_scalars, contact_survival as compute_contacts, ContactSurvivalRow as ContactRow,
};
use hive_analytics::replicates::validate_replicates;
use hive_analytics::trajectory::Fields;
use serde_json::json;

use super::{
    fmt_opt_f64, open_writer, write_csv_provenance, write_json_summary, JsonSummaryMeta,
    OutputFormat, ReplicateOutput, Window,
};

pub(super) fn write_contacts_csv(rows: &[ContactRow], out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "lag_frames,lag_time,origins,pair_origins,continuous_pairs,endpoint_pairs,survival,endpoint_probability"
    )?;
    for row in rows {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{}",
            row.lag_frames,
            row.lag_time,
            row.origins,
            row.pair_origins,
            row.continuous_pairs,
            row.endpoint_pairs,
            fmt_opt_f64(row.survival),
            fmt_opt_f64(row.endpoint_probability),
        )?;
    }
    Ok(())
}

pub(super) fn run(
    window: Window,
    tracer: String,
    site: String,
    cutoff: f64,
    max_lag: Option<usize>,
) -> Result<()> {
    let mut out = open_writer(window.out.as_ref())?;
    match window.format {
        OutputFormat::Csv => {
            let data = window.read_single(Fields::Positions)?;
            let params = format!(
                "tracer={tracer} site={site} cutoff={cutoff} max_lag={}",
                max_lag.map_or_else(|| "auto".into(), |v| v.to_string())
            );
            write_csv_provenance(&mut out, "contact-survival", &window, &params)?;
            let rows = compute_contacts(&data, &tracer, &site, cutoff, max_lag)?;
            write_contacts_csv(&rows, &mut out)?;
        }
        OutputFormat::Json => {
            let loaded = window.read_all(Fields::Positions)?;
            let validated = validate_replicates(&loaded, true, max_lag)?;
            let (resolved_max_lag, dt) = validated.lag_grid.expect("lag grid validated");
            let mut replicates = Vec::with_capacity(loaded.len());
            for (path, data) in &loaded {
                let rows = compute_contacts(data, &tracer, &site, cutoff, max_lag)?;
                let scalars = contact_scalars(&rows, dt);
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
            write_json_summary(
                &mut out,
                JsonSummaryMeta {
                    analysis: "contact-survival",
                    window: &window,
                    validated,
                    params: json!({
                        "tracer": tracer,
                        "site": site,
                        "cutoff": cutoff,
                        "max_lag": resolved_max_lag,
                        "dt": dt,
                    }),
                    plateau_window: None,
                    scalar_keys: &["continuous_residence_time", "endpoint_retention"],
                },
                replicates,
            )?;
        }
        OutputFormat::Html => {
            anyhow::bail!("--format html is only supported by `trajectory mixing`")
        }
    }
    out.flush()?;
    Ok(())
}
