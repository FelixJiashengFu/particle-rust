//! Offline loader for exported ZAO bundle directories as well as standalone
//! V2000 `.sdf` and `.xyz` molecular files. Enforces the same bounds and
//! validation rules as `Molecule::parse` and `Study::new`.

use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

use super::{Conformer, Ensemble, Query, Study};

const MAX_JSON_BYTES: u64 = 1024 * 1024;
const MAX_SDF_BYTES: u64 = 4 * 1024 * 1024;
const MAX_CSV_BYTES: u64 = 2 * 1024 * 1024;
pub(super) const MAX_LOCAL_CONFORMERS: usize = 64;

#[derive(Deserialize)]
struct BundleSummary {
    smiles: String,
    canonical: String,
    requested: u8,
    method: String,
    energy_unit: String,
    #[serde(default)]
    seed: u32,
    #[serde(default)]
    unspecified_stereo: u32,
}

/// Loads either an exported ZAO bundle directory or a standalone `.sdf`/`.xyz` file.
pub(crate) fn load_path(path: &Path) -> Result<Study> {
    if path.is_dir() {
        return load_bundle_dir(path);
    }
    ensure!(path.is_file(), "Path does not exist: {}", path.display());
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "sdf" | "mol" => load_sdf_file(path),
        "xyz" => super::xyz::load_xyz_file(path),
        _ => bail!(
            "Unsupported ZAO file '{}'. Expected a ZAO bundle directory, .sdf, or .xyz",
            path.display()
        ),
    }
}

pub(super) fn read_bounded(path: &Path, max_bytes: u64) -> Result<String> {
    let meta = fs::metadata(path).with_context(|| format!("Cannot read {}", path.display()))?;
    ensure!(
        meta.is_file() && meta.len() <= max_bytes,
        "File '{}' exceeds size limit ({max_bytes} bytes)",
        path.display()
    );
    fs::read_to_string(path).with_context(|| format!("Failed to read UTF-8 {}", path.display()))
}

fn load_bundle_dir(dir: &Path) -> Result<Study> {
    let meta_text = read_bounded(&dir.join("molecule.json"), MAX_JSON_BYTES)?;
    let summary: BundleSummary =
        serde_json::from_str(&meta_text).context("Invalid molecule.json")?;
    let sdf_text = read_bounded(&dir.join("ensemble.sdf"), MAX_SDF_BYTES)?;
    let energies_text = read_bounded(&dir.join("energies.csv"), MAX_CSV_BYTES)?;

    let blocks = split_sdf_molblocks(&sdf_text)?;
    let energy_rows = parse_energies_csv(&energies_text)?;
    ensure!(
        !blocks.is_empty() && blocks.len() == energy_rows.len(),
        "Mismatched conformer counts between ensemble.sdf ({}) and energies.csv ({})",
        blocks.len(),
        energy_rows.len()
    );

    let conformers = blocks
        .into_iter()
        .zip(energy_rows)
        .map(
            |((molblock, _), (energy, relative_energy, converged))| Conformer {
                molblock,
                energy,
                relative_energy,
                converged,
            },
        )
        .collect();

    let embedding_path = dir.join("embedding.csv");
    let embedding = if embedding_path.is_file() {
        let emb_text = read_bounded(&embedding_path, MAX_CSV_BYTES)?;
        Some(parse_bundle_embedding_csv(&emb_text)?)
    } else {
        None
    };

    let query = Query {
        smiles: summary.smiles,
        count: summary.requested.max(1),
        encode: embedding.is_some(),
        port: 8765,
    };
    let ensemble = Ensemble {
        canonical: summary.canonical,
        method: summary.method,
        energy_unit: summary.energy_unit,
        seed: summary.seed,
        unspecified_stereo: summary.unspecified_stereo,
        conformers,
    };
    let mut study = Study::new(query, ensemble)?;
    study.embedding = embedding;
    Ok(study)
}

fn load_sdf_file(path: &Path) -> Result<Study> {
    let text = read_bounded(path, MAX_SDF_BYTES)?;
    let records = split_sdf_molblocks(&text)?;
    ensure!(
        (1..=MAX_LOCAL_CONFORMERS).contains(&records.len()),
        "Expected 1–{MAX_LOCAL_CONFORMERS} SDF conformer records"
    );

    let mut conformers: Vec<Conformer> = records
        .into_iter()
        .map(|(molblock, tags)| Conformer {
            molblock,
            energy: tags.energy.unwrap_or(0.0),
            relative_energy: 0.0,
            converged: tags.converged.unwrap_or(true),
        })
        .collect();

    conformers.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let min_e = conformers[0].energy;
    for conf in &mut conformers {
        conf.relative_energy = (conf.energy - min_e).max(0.0);
    }

    let label = sanitized_file_label(path, "imported.sdf");
    let count = conformers.len() as u8;
    let query = Query {
        smiles: label.clone(),
        count,
        encode: false,
        port: 8765,
    };
    let ensemble = Ensemble {
        canonical: label,
        method: "SDF".into(),
        energy_unit: "kcal/mol".into(),
        seed: 0,
        unspecified_stereo: 0,
        conformers,
    };
    Study::new(query, ensemble)
}

#[derive(Default)]
struct SdfTags {
    energy: Option<f64>,
    converged: Option<bool>,
}

fn split_sdf_molblocks(text: &str) -> Result<Vec<(String, SdfTags)>> {
    ensure!(
        text.is_ascii() && !text.contains('\0'),
        "SDF file must be plain ASCII"
    );
    let mut out = Vec::new();
    for (idx, raw) in text.split("$$$$").enumerate() {
        let rec = if idx == 0 {
            raw
        } else {
            raw.strip_prefix("\r\n")
                .or_else(|| raw.strip_prefix('\n'))
                .unwrap_or(raw)
        };
        if rec.trim().is_empty() {
            continue;
        }
        ensure!(
            out.len() < MAX_LOCAL_CONFORMERS,
            "SDF exceeds {MAX_LOCAL_CONFORMERS} conformer records"
        );
        let mut mol_lines = Vec::new();
        let mut lines = rec.lines();
        let mut found_end = false;
        for line in lines.by_ref() {
            mol_lines.push(line);
            if line.trim_end() == "M  END" {
                found_end = true;
                break;
            }
        }
        ensure!(found_end, "Missing M  END in SDF record");

        let mut tags = SdfTags::default();
        let mut current_tag: Option<String> = None;
        for line in lines {
            let trimmed = line.trim();
            if let Some(start) = trimmed.find('<') {
                if let Some(end) = trimmed[start + 1..].find('>') {
                    current_tag = Some(trimmed[start + 1..start + 1 + end].to_owned());
                    continue;
                }
            }
            if trimmed.is_empty() {
                current_tag = None;
                continue;
            }
            if let Some(tag) = &current_tag {
                match tag.as_str() {
                    "Energy_kcal_mol" => {
                        if let Ok(v) = trimmed.parse::<f64>() {
                            if v.is_finite() {
                                tags.energy = Some(v);
                            }
                        }
                    }
                    "Converged" => {
                        if let Ok(b) = trimmed.parse::<bool>() {
                            tags.converged = Some(b);
                        }
                    }
                    _ => {}
                }
            }
        }
        out.push((mol_lines.join("\n"), tags));
    }
    ensure!(!out.is_empty(), "No V2000 records found in SDF");
    Ok(out)
}

fn parse_energies_csv(csv: &str) -> Result<Vec<(f64, f64, bool)>> {
    let mut lines = csv.lines();
    let header = lines.next().context("Missing energies.csv header")?;
    ensure!(
        header.trim() == "conformer,energy_kcal_mol,relative_kcal_mol,converged",
        "Unexpected energies.csv header"
    );
    let mut rows = Vec::new();
    for (idx, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.split(',');
        let id: usize = parts.next().context("Missing conformer id")?.parse()?;
        ensure!(id == idx + 1, "Out-of-order conformer id in energies.csv");
        let energy: f64 = parts.next().context("Missing energy")?.parse()?;
        let rel: f64 = parts.next().context("Missing relative energy")?.parse()?;
        let converged: bool = parts.next().context("Missing converged flag")?.parse()?;
        ensure!(parts.next().is_none(), "Extra columns in energies.csv");
        rows.push((energy, rel, converged));
    }
    ensure!(!rows.is_empty(), "Empty energies.csv");
    Ok(rows)
}

fn parse_bundle_embedding_csv(csv: &str) -> Result<Vec<f32>> {
    let mut lines = csv.lines();
    let header = lines.next().context("Missing embedding.csv header")?;
    ensure!(
        header.trim() == "dimension,value",
        "Unexpected embedding.csv header"
    );
    let mut values = Vec::with_capacity(2048);
    for (i, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        ensure!(values.len() < 2048, "Extra rows in embedding.csv");
        let mut parts = line.split(',');
        let dim = parts.next().context("Missing dimension label")?;
        ensure!(
            dim == format!("zao{i}"),
            "Unexpected embedding dimension '{dim}' at index {i}"
        );
        let v: f32 = parts.next().context("Missing embedding value")?.parse()?;
        ensure!(
            v.is_finite() && parts.next().is_none(),
            "Invalid embedding value at index {i}"
        );
        values.push(v);
    }
    ensure!(
        values.len() == 2048,
        "Expected 2048 embedding dimensions, found {}",
        values.len()
    );
    Ok(values)
}

pub(super) fn sanitized_file_label(path: &Path, fallback: &str) -> String {
    let raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(fallback);
    let clean: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_graphic() && !matches!(c, ',' | '"' | '.') {
                c
            } else {
                '_'
            }
        })
        .take(128)
        .collect();
    if clean.is_empty() {
        fallback.replace('.', "_")
    } else {
        clean
    }
}
