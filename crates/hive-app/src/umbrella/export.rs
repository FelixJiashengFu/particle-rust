use super::{bootstrap::Bootstrap, Args, Input};
use crate::study_bundle::{sha256_file, sha256_hex};
use anyhow::{ensure, Result};
use hive_analytics::umbrella::Profile;
use serde::Serialize;
use std::{fs, io::Read, path::Path};

const HTML: &str = include_str!("report.html");

#[derive(Serialize)]
struct Report<'a> {
    schema: &'static str,
    version: &'static str,
    sha256: &'a str,
    source: Option<Source>,
    unit: &'a str,
    min: f64,
    max: f64,
    tolerance: f64,
    max_iterations: usize,
    sampling: &'a [super::Grid],
    #[serde(flatten)]
    profile: &'a Profile,
    bootstrap: Option<&'a Bootstrap>,
    warnings: &'a [&'static str],
}

// Bind the generated sidecar to the exact input. Avoid copying paths, free text
// or unrelated manifest contents into shareable reports.
#[derive(Serialize)]
struct Source {
    generator: String,
    model: Option<String>,
    metadata_sha256: String,
    temperature_k: f64,
}

fn source(args: &Args, input: &Input) -> Result<Option<Source>> {
    let mut path = args.input.as_os_str().to_owned();
    path.push(".json");
    let path = Path::new(&path);
    if !path.try_exists()? {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(1_048_577)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1_048_576, "sidecar exceeds 1 MiB");
    let meta: serde_json::Value = serde_json::from_slice(&bytes)?;
    ensure!(
        meta["csv_sha256"].as_str() == Some(&input.sha256),
        "sidecar digest mismatch"
    );
    ensure!(
        meta["cv_unit"].as_str() == Some(&args.unit),
        "sidecar CV unit mismatch"
    );
    if let Some(unit) = meta.get("kappa_unit") {
        ensure!(
            unit.as_str() == Some("kBT / cv_unit^2"),
            "sidecar stiffness must use kBT / cv_unit^2"
        );
    }
    let temperature_k = meta["temperature_k"].as_f64().unwrap_or_default();
    ensure!(
        temperature_k > 0.0 && temperature_k.is_finite(),
        "invalid sidecar temperature"
    );
    let generator = meta["source"].as_str().unwrap_or("external");
    ensure!(generator.len() <= 128, "invalid source name");
    Ok(Some(Source {
        generator: generator.into(),
        model: meta["model"]
            .as_str()
            .filter(|s| s.len() <= 128)
            .map(str::to_owned),
        metadata_sha256: sha256_hex(&bytes),
        temperature_k,
    }))
}

fn warnings(profile: &Profile, bootstrap: Option<&Bootstrap>) -> Vec<&'static str> {
    let mut notes = Vec::new();
    if super::bootstrap::fragile_peak(profile) {
        notes.push("weak_peak_support");
    }
    if profile
        .adjacent_overlap
        .iter()
        .any(|pair| pair.coefficient < 0.1)
    {
        notes.push("low_adjacent_overlap");
    }
    let mut occupied = profile.bins.iter().skip_while(|b| b.count == 0);
    if occupied.any(|b| b.count == 0) && occupied.any(|b| b.count > 0) {
        notes.push("internal_sampling_gap");
    }
    if profile
        .bins
        .iter()
        .any(|b| b.count > 0 && b.probability == 0.0)
    {
        notes.push("probability_underflow");
    }
    if let Some(bs) = bootstrap {
        if bs.solved_with_reference != bs.requested as usize {
            notes.push("incomplete_bootstrap");
        }
        if bs
            .intervals
            .iter()
            .zip(&profile.bins)
            .any(|(ci, b)| b.count > 0 && ci.lower_kbt.is_none())
        {
            notes.push("missing_intervals");
        }
    }
    notes
}

fn write_tables(stage: &Path, profile: &Profile, bootstrap: Option<&Bootstrap>) -> Result<()> {
    let mut out = csv::Writer::from_path(stage.join("profile.csv"))?;
    out.write_record([
        "center",
        "count",
        "contributing_windows",
        "probability",
        "free_energy_kbt",
        "bootstrap_valid",
        "lower_kbt",
        "upper_kbt",
    ])?;
    for (i, b) in profile.bins.iter().enumerate() {
        let ci = bootstrap.map(|bs| &bs.intervals[i]);
        out.serialize((
            b.center,
            b.count,
            b.contributing_windows,
            b.probability,
            b.free_energy_kbt,
            ci.map(|v| v.valid),
            ci.and_then(|v| v.lower_kbt),
            ci.and_then(|v| v.upper_kbt),
        ))?;
    }
    out.flush()?;
    let mut out = csv::Writer::from_path(stage.join("overlap.csv"))?;
    for pair in &profile.adjacent_overlap {
        out.serialize(pair)?;
    }
    out.flush()?;
    Ok(())
}

pub(super) fn write(
    args: &Args,
    input: &Input,
    profile: &Profile,
    bootstrap: Option<&Bootstrap>,
) -> Result<Vec<&'static str>> {
    let warnings = warnings(profile, bootstrap);
    let report = Report {
        schema: "particle-umbrella/1",
        version: env!("CARGO_PKG_VERSION"),
        sha256: &input.sha256,
        source: source(args, input)?,
        unit: &args.unit,
        min: args.min,
        max: args.max,
        tolerance: args.tolerance,
        max_iterations: args.max_iterations,
        sampling: &input.grids,
        profile,
        bootstrap,
        warnings: &warnings,
    };
    let out = &args.out;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let stage = tmp.path().join("analysis");
    fs::create_dir(&stage)?;
    write_tables(&stage, profile, bootstrap)?;
    let payload = serde_json::to_string(&report)?;
    fs::write(
        stage.join("index.html"),
        HTML.replace("__WHAM_DATA__", &payload.replace('<', "\\u003c")),
    )?;
    fs::write(stage.join("profile.json"), payload)?;
    let mut hashes = String::new();
    for name in ["profile.json", "index.html", "profile.csv", "overlap.csv"] {
        hashes.push_str(&format!("{}  {name}\n", sha256_file(&stage.join(name))?));
    }
    fs::write(stage.join("SHA256SUMS.txt"), hashes)?;
    ensure!(out.symlink_metadata().is_err(), "output already exists");
    fs::rename(stage, out)?;
    Ok(warnings)
}
