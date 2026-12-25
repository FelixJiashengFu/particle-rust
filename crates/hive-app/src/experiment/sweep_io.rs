use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use hive_analytics::sweep::SweepManifest;
use hive_analytics::{format_csv_field, summarize_caveats, CaveatsSummary, EnsembleStats};

use super::ensure_parent_dir;

pub(super) fn format_optional_fixed(value: Option<f64>, decimals: usize) -> String {
    value.map(|v| format!("{v:.decimals$}")).unwrap_or_default()
}

/// One row of `sweep_table.csv`. Conditions can be missing, so the index is not the position.
struct TableRow<'a> {
    condition_index: usize,
    params: BTreeMap<&'a str, String>,
    n_seeds: usize,
    stats: &'a BTreeMap<String, EnsembleStats>,
    caveats: Option<&'a CaveatsSummary>,
}

/// Writes `sweep_table.csv` directly from a `SweepManifest`.
pub(crate) fn write_sweep_table_csv_from_manifest(
    path: &Path,
    manifest: &SweepManifest,
) -> Result<()> {
    let axis_paths: Vec<&str> = manifest.axes.iter().map(|a| a.path.as_str()).collect();
    let mut rows: Vec<TableRow<'_>> = manifest
        .conditions
        .iter()
        .map(|c| TableRow {
            condition_index: c.condition_index,
            params: c
                .params
                .iter()
                .map(|(k, v)| {
                    let value = v
                        .as_f64()
                        .map_or_else(|| v.to_string(), |f| (f as f32).to_string());
                    (k.as_str(), value)
                })
                .collect(),
            n_seeds: c.n_seeds,
            stats: &c.observables,
            caveats: c.caveats.as_ref(),
        })
        .collect();
    rows.sort_by_key(|row| row.condition_index);
    write_rows(path, &axis_paths, &rows)
}

fn write_rows(path: &Path, axis_paths: &[&str], rows: &[TableRow<'_>]) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let obs_keys: BTreeSet<&String> = rows.iter().flat_map(|row| row.stats.keys()).collect();
    let write_names = |w: &mut BufWriter<File>, suffixes: [&str; 3]| -> Result<()> {
        for key in &obs_keys {
            for suffix in suffixes {
                write!(w, ",{}", format_csv_field(&format!("{key}_{suffix}")))?;
            }
        }
        Ok(())
    };

    write!(w, "condition_index")?;
    for axis in axis_paths {
        write!(w, ",{}", format_csv_field(axis))?;
    }
    write!(w, ",n_seeds")?;
    write_names(&mut w, ["mean", "std", "sem"])?;
    write!(w, ",canonical_fluctuations,any_drift_significant")?;
    write!(
        w,
        ",unstable_runs,temperature_off_target_runs,drift_untested_runs,unconverged_observables"
    )?;
    write_names(&mut w, ["n", "ci95_low", "ci95_high"])?;
    writeln!(w)?;

    let unknown = summarize_caveats([]);
    for row in rows {
        write!(w, "{}", row.condition_index)?;
        for axis in axis_paths {
            write!(w, ",{}", row.params.get(axis).map_or("NaN", String::as_str))?;
        }
        write!(w, ",{}", row.n_seeds)?;
        for key in &obs_keys {
            if let Some(st) = row.stats.get(*key) {
                write!(
                    w,
                    ",{:.8},{},{}",
                    st.mean,
                    format_optional_fixed(st.std, 8),
                    format_optional_fixed(st.sem, 8)
                )?;
            } else {
                write!(w, ",,,")?;
            }
        }
        let cav = row.caveats.unwrap_or(&unknown);
        write!(
            w,
            ",{},{},{},{},{},{}",
            cav.canonical_fluctuations,
            cav.any_drift_significant,
            cav.unstable_runs,
            cav.temperature_off_target_runs,
            cav.drift_untested_runs,
            format_csv_field(&cav.unconverged_observables.join("; "))
        )?;
        for key in &obs_keys {
            if let Some(st) = row.stats.get(*key) {
                write!(
                    w,
                    ",{},{},{}",
                    st.n,
                    format_optional_fixed(st.ci95.map(|limits| limits[0]), 8),
                    format_optional_fixed(st.ci95.map(|limits| limits[1]), 8)
                )?;
            } else {
                write!(w, ",,,")?;
            }
        }
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}
