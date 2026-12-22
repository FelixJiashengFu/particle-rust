use super::{Regions, Selection, Study};
use crate::study_bundle::{sha256_file, sha256_hex};
use anyhow::{ensure, Context, Result};
use hive_analytics::landscape::{Cell, Surface};
use serde::Serialize;
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    version: &'static str,
    sha256: &'a str,
    metadata_sha256: Option<String>,
    metadata: &'a Value,
    selection: &'a Selection,
    surface: &'a Surface,
    regions: &'a Option<Regions>,
    warnings: Vec<&'static str>,
}

fn warnings(study: &Study) -> Vec<&'static str> {
    let mut out = Vec::new();
    let s = &study.surface;
    if s.components > 1 {
        out.push("disconnected_support");
    }
    if s.low_ess_mass > 0.05 {
        out.push("sparse_mass");
    }
    if s.split_tv.is_none_or(|t| t > 0.2) {
        out.push("split_disagreement");
    }
    if s.max_weight_fraction > 0.1 {
        out.push("dominant_weight");
    }
    if let Some(r) = &study.regions {
        if r.comparison.delta_f_kbt.is_none() {
            out.push("empty_region");
        }
        if r.comparison
            .interval
            .is_some_and(|ci| ci.lower_kbt.is_none())
        {
            out.push("insufficient_blocks");
        }
    }
    out
}

pub(super) fn json(study: &Study) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&Report {
        schema: "particle-landscape/1",
        version: env!("CARGO_PKG_VERSION"),
        sha256: &study.data.sha256,
        metadata_sha256: study.data.sidecar.as_deref().map(sha256_hex),
        metadata: &study.data.metadata,
        selection: &study.selection,
        surface: &study.surface,
        regions: &study.regions,
        warnings: warnings(study),
    })?)
}

fn tables(dir: &Path, study: &Study) -> Result<()> {
    let s = &study.surface;
    let mut writer = csv::Writer::from_path(dir.join("cells.csv"))?;
    writer.write_record([
        "ix",
        "iy",
        "x_center",
        "y_center",
        "count",
        "probability",
        "free_energy_kbt",
        "kish_ess",
        "region",
    ])?;
    for (k, cell) in s.cells.iter().enumerate() {
        let (i, j) = (k % s.x.bins, k / s.x.bins);
        let region = study.regions.as_ref().map_or("", |r| {
            if r.a.contains(i, j) {
                "A"
            } else if r.b.contains(i, j) {
                "B"
            } else {
                ""
            }
        });
        writer.serialize((
            i,
            j,
            s.x.center(i),
            s.y.center(j),
            cell.count,
            cell.probability,
            cell.free_energy_kbt,
            cell.kish_ess,
            region,
        ))?;
    }
    writer.flush()?;
    let mut writer = csv::Writer::from_path(dir.join("marginals.csv"))?;
    writer.write_record([
        "axis",
        "index",
        "center",
        "count",
        "probability",
        "free_energy_kbt",
        "kish_ess",
    ])?;
    for (key, axis, values) in [("x", s.x, &s.marginal_x), ("y", s.y, &s.marginal_y)] {
        for (
            i,
            Cell {
                count,
                probability,
                free_energy_kbt,
                kish_ess,
            },
        ) in values.iter().enumerate()
        {
            writer.serialize((
                key,
                i,
                axis.center(i),
                count,
                probability,
                free_energy_kbt,
                kish_ess,
            ))?;
        }
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn write(study: &Study, out: &Path, check: Option<&Value>) -> Result<()> {
    ensure!(
        out.symlink_metadata().is_err(),
        "Choose a new output folder"
    );
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    let stage = temp.path().join("results");
    fs::create_dir(&stage)?;
    let payload = json(study)?;
    let html = include_str!("report.html").replace(
        "__LANDSCAPE_DATA__",
        &std::str::from_utf8(&payload)?.replace('<', "\\u003c"),
    );
    fs::write(stage.join("index.html"), html)?;
    fs::write(stage.join("landscape.json"), &payload)?;
    fs::write(stage.join("paired.csv"), &study.data.raw)?;
    if let Some(meta) = &study.data.sidecar {
        fs::write(stage.join("paired.csv.json"), meta)?;
    }
    if let Some(doc) = check {
        ensure!(
            doc["profile_sha256"] == sha256_hex(&payload),
            "Benchmark no longer matches this grid"
        );
        fs::write(
            stage.join("benchmark.json"),
            serde_json::to_vec_pretty(doc)?,
        )?;
    }
    tables(&stage, study)?;
    let mut paths = fs::read_dir(&stage)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.sort();
    let mut sums = String::new();
    for p in paths {
        let name = p.file_name().context("Missing filename")?.to_string_lossy();
        sums.push_str(&format!("{}  {name}\n", sha256_file(&p)?));
    }
    fs::write(stage.join("SHA256SUMS.txt"), sums)?;
    ensure!(
        out.symlink_metadata().is_err(),
        "Output directory already exists"
    );
    fs::rename(stage, out)?;
    Ok(())
}

pub(super) fn save_new(study: &Study, parent: &Path, check: Option<&Value>) -> Result<PathBuf> {
    for i in 1..=10000 {
        let path = parent.join(format!("landscape-{i:03}"));
        if path.symlink_metadata().is_err() {
            write(study, &path, check)?;
            return Ok(path.join("index.html"));
        }
    }
    anyhow::bail!("Please choose another output directory")
}
