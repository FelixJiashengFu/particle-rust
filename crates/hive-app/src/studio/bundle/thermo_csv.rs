//! Bounded parser for saved thermodynamic time-series CSV files produced by
//! `hive_analytics::write_thermo_csv_with_header`.

use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::{ThermoHistory, ThermoPoint};

/// Maximum allowed size of a saved thermo CSV file (32 MiB).
pub const MAX_THERMO_CSV_BYTES: u64 = 32 * 1024 * 1024;
/// Upper bound on retained thermo rows when hydrating from CSV.
const MAX_THERMO_CSV_ROWS: usize = 200_000;

struct ColumnLayout {
    step: usize,
    time: usize,
    kinetic_energy: usize,
    potential_energy: usize,
    total_energy: usize,
    temperature: usize,
    msqv: usize,
    pressure: usize,
    species_msqv: Vec<usize>,
    species_counts: Vec<usize>,
    /// Present for runs at constant pressure.
    volume: Option<usize>,
}

fn parse_header(line: &str) -> Result<ColumnLayout> {
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    let find = |name: &str| -> Result<usize> {
        cols.iter()
            .position(|&c| c == name)
            .with_context(|| format!("thermo CSV missing required column `{name}`"))
    };
    let step = find("step")?;
    let time = find("time")?;
    let kinetic_energy = find("kinetic_energy")?;
    let potential_energy = find("potential_energy")?;
    let total_energy = find("total_energy")?;
    let temperature = find("temperature")?;
    let msqv = find("msqv")?;
    let pressure = find("pressure")?;

    let mut species_msqv = Vec::new();
    let mut species_counts = Vec::new();
    for (idx, col) in cols.iter().enumerate() {
        if col.ends_with("_msqv") && *col != "msqv" {
            species_msqv.push(idx);
        } else if col.ends_with("_count") {
            species_counts.push(idx);
        }
    }
    Ok(ColumnLayout {
        step,
        time,
        kinetic_energy,
        potential_energy,
        total_energy,
        temperature,
        msqv,
        pressure,
        species_msqv,
        species_counts,
        volume: cols.iter().position(|&c| c == "volume"),
    })
}

fn parse_f64_field(fields: &[&str], idx: usize, name: &str, row: usize) -> Result<f64> {
    let raw = fields
        .get(idx)
        .copied()
        .with_context(|| format!("thermo CSV row {row} missing column `{name}`"))?
        .trim();
    let val: f64 = raw
        .parse()
        .with_context(|| format!("thermo CSV row {row} invalid `{name}` value `{raw}`"))?;
    ensure!(
        val.is_finite(),
        "thermo CSV row {row} has non-finite `{name}`"
    );
    Ok(val)
}

fn parse_f32_field(fields: &[&str], idx: usize, name: &str, row: usize) -> Result<f32> {
    let v = parse_f64_field(fields, idx, name, row)? as f32;
    ensure!(
        v.is_finite(),
        "thermo CSV row {row} overflows f32 for `{name}`"
    );
    Ok(v)
}

/// Reads and parses a saved thermo CSV into a [`ThermoHistory`] with full virial pressure.
pub(crate) fn parse_thermo_csv_bounded(path: &Path, min_capacity: usize) -> Result<ThermoHistory> {
    let meta = fs::symlink_metadata(path).with_context(|| format!("inspect {}", path.display()))?;
    ensure!(
        !meta.file_type().is_symlink() && meta.is_file(),
        "thermo CSV `{}` must be a regular file",
        path.display()
    );
    ensure!(
        meta.len() <= MAX_THERMO_CSV_BYTES,
        "thermo CSV `{}` exceeds size limit ({MAX_THERMO_CSV_BYTES} bytes)",
        path.display()
    );
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = Vec::new();
    let limit = MAX_THERMO_CSV_BYTES.saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("read {}", path.display()))?;
    ensure!(
        buf.len() as u64 <= MAX_THERMO_CSV_BYTES,
        "thermo CSV `{}` exceeds size limit ({MAX_THERMO_CSV_BYTES} bytes)",
        path.display()
    );
    let text = String::from_utf8(buf)
        .with_context(|| format!("thermo CSV `{}` is not valid UTF-8", path.display()))?;
    parse_thermo_csv_str(&text, min_capacity)
}

pub(crate) fn parse_thermo_csv_str(text: &str, min_capacity: usize) -> Result<ThermoHistory> {
    let mut lines = text.lines().enumerate().filter_map(|(i, raw)| {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            None
        } else {
            Some((i + 1, trimmed))
        }
    });
    let Some((_, header)) = lines.next() else {
        bail!("thermo CSV contains no header row");
    };
    let layout = parse_header(header)?;
    let mut points = Vec::new();
    for (line_no, row) in lines {
        ensure!(
            points.len() < MAX_THERMO_CSV_ROWS,
            "thermo CSV exceeds maximum row limit ({MAX_THERMO_CSV_ROWS})"
        );
        let fields: Vec<&str> = row.split(',').collect();
        let step_raw = fields
            .get(layout.step)
            .copied()
            .with_context(|| format!("thermo CSV row {line_no} missing `step`"))?
            .trim();
        let step: u64 = step_raw
            .parse()
            .with_context(|| format!("thermo CSV row {line_no} invalid `step` `{step_raw}`"))?;
        let time = parse_f64_field(&fields, layout.time, "time", line_no)?;
        let kinetic_energy =
            parse_f32_field(&fields, layout.kinetic_energy, "kinetic_energy", line_no)?;
        let potential_energy = parse_f32_field(
            &fields,
            layout.potential_energy,
            "potential_energy",
            line_no,
        )?;
        let total_energy = parse_f32_field(&fields, layout.total_energy, "total_energy", line_no)?;
        let temperature = parse_f32_field(&fields, layout.temperature, "temperature", line_no)?;
        let msqv = parse_f32_field(&fields, layout.msqv, "msqv", line_no)?;
        let pressure = parse_f32_field(&fields, layout.pressure, "pressure", line_no)?;

        let mut per_species_msqv = Vec::with_capacity(layout.species_msqv.len());
        for &idx in &layout.species_msqv {
            if idx < fields.len() {
                per_species_msqv.push(parse_f32_field(&fields, idx, "species_msqv", line_no)?);
            }
        }
        let mut per_species_counts = Vec::with_capacity(layout.species_counts.len());
        for &idx in &layout.species_counts {
            if let Some(raw) = fields.get(idx).map(|s| s.trim()) {
                let count: usize = raw.parse().with_context(|| {
                    format!("thermo CSV row {line_no} invalid species count `{raw}`")
                })?;
                per_species_counts.push(count);
            }
        }
        points.push(ThermoPoint {
            step,
            time,
            kinetic_energy,
            potential_energy,
            total_energy,
            temperature,
            msqv,
            pressure,
            per_species_msqv,
            per_species_counts,
            volume: layout
                .volume
                .filter(|&idx| fields.get(idx).is_some_and(|v| !v.trim().is_empty()))
                .map(|idx| parse_f64_field(&fields, idx, "volume", line_no))
                .transpose()?,
        });
    }
    ensure!(!points.is_empty(), "thermo CSV contains no data rows");
    let capacity = min_capacity.max(points.len()).max(1);
    let mut history = ThermoHistory::new(capacity);
    for pt in points {
        history.push_monotonic(pt);
    }
    ensure!(
        !history.is_empty(),
        "thermo CSV produced no valid monotonic rows"
    );
    Ok(history)
}
