use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use hive_analytics::sweep::SweepManifest;
use hive_analytics::{
    format_csv_field, summarize_caveats, CaveatsSummary, EnsembleStats, ExportCaveats,
};

use super::ensure_parent_dir;
use super::grid::SweepAxis;

pub(super) fn format_optional_fixed(value: Option<f64>, decimals: usize) -> String {
    value.map(|v| format!("{v:.decimals$}")).unwrap_or_default()
}

pub(super) fn write_sweep_table_csv(
    path: &Path,
    axes: &[SweepAxis],
    condition_params: &[BTreeMap<String, f32>],
    condition_stats: &[BTreeMap<String, EnsembleStats>],
    condition_caveats: &[CaveatsSummary],
    seed_counts: &[usize],
) -> Result<()> {
    let axis_paths: Vec<&str> = axes.iter().map(|a| a.path.as_str()).collect();
    let param_rows: Vec<BTreeMap<String, String>> = condition_params
        .iter()
        .map(|m| {
            m.iter()
                .map(|(k, &v)| (k.clone(), format!("{v}")))
                .collect()
        })
        .collect();
    write_sweep_table_csv_rows(
        path,
        &axis_paths,
        &param_rows,
        condition_stats,
        condition_caveats,
        seed_counts,
    )
}

/// Regenerates `sweep_table.csv` directly from a `SweepManifest` (used after trajectory enrichment).
pub(crate) fn write_sweep_table_csv_from_manifest(
    path: &Path,
    manifest: &SweepManifest,
) -> Result<()> {
    let mut conditions = manifest.conditions.clone();
    conditions.sort_by_key(|c| c.condition_index);

    let axis_paths: Vec<&str> = manifest.axes.iter().map(|a| a.path.as_str()).collect();
    let param_rows: Vec<BTreeMap<String, String>> = conditions
        .iter()
        .map(|c| {
            c.params
                .iter()
                .map(|(k, v)| {
                    let s = v
                        .as_f64()
                        .map(|f| format!("{}", f as f32))
                        .unwrap_or_else(|| v.to_string());
                    (k.clone(), s)
                })
                .collect()
        })
        .collect();
    let stats: Vec<BTreeMap<String, EnsembleStats>> =
        conditions.iter().map(|c| c.observables.clone()).collect();
    let caveats: Vec<CaveatsSummary> = conditions
        .iter()
        .map(|c| {
            c.caveats
                .clone()
                .unwrap_or_else(|| summarize_caveats(std::iter::empty::<Option<&ExportCaveats>>()))
        })
        .collect();
    let seed_counts: Vec<usize> = conditions.iter().map(|c| c.n_seeds).collect();

    write_sweep_table_csv_rows(
        path,
        &axis_paths,
        &param_rows,
        &stats,
        &caveats,
        &seed_counts,
    )
}

fn write_sweep_table_csv_rows(
    path: &Path,
    axis_paths: &[&str],
    condition_params: &[BTreeMap<String, String>],
    condition_stats: &[BTreeMap<String, EnsembleStats>],
    condition_caveats: &[CaveatsSummary],
    seed_counts: &[usize],
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let mut obs_keys = BTreeSet::new();
    for map in condition_stats {
        for k in map.keys() {
            obs_keys.insert(k.clone());
        }
    }
    let obs_keys: Vec<String> = obs_keys.into_iter().collect();

    write!(w, "condition_index")?;
    for axis in axis_paths {
        write!(w, ",{}", format_csv_field(axis))?;
    }
    write!(w, ",n_seeds")?;
    for key in &obs_keys {
        write!(
            w,
            ",{},{},{}",
            format_csv_field(&format!("{key}_mean")),
            format_csv_field(&format!("{key}_std")),
            format_csv_field(&format!("{key}_sem"))
        )?;
    }
    writeln!(w, ",canonical_fluctuations,any_drift_significant")?;

    for (idx, params) in condition_params.iter().enumerate() {
        write!(w, "{idx}")?;
        for &axis in axis_paths {
            let v = params.get(axis).map(String::as_str).unwrap_or("NaN");
            write!(w, ",{v}")?;
        }
        write!(w, ",{}", seed_counts[idx])?;
        let stats_map = &condition_stats[idx];
        for key in &obs_keys {
            if let Some(st) = stats_map.get(key) {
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
        let cav = &condition_caveats[idx];
        writeln!(
            w,
            ",{},{}",
            cav.canonical_fluctuations, cav.any_drift_significant
        )?;
    }
    w.flush()?;
    Ok(())
}
