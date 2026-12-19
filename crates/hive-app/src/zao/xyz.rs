//! Standalone `.xyz` and Extended XYZ loader with comment-line energy parsing,
//! NIST unit conversion to `kcal/mol`, trajectory-order detection, and
//! independent per-frame covalent bond inference.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use glam::Vec3;

use super::loader::{read_bounded, sanitized_file_label, MAX_LOCAL_CONFORMERS};
use super::molecule::Molecule;
use super::{Conformer, Ensemble, Query, Study};

const MAX_XYZ_BYTES: u64 = 2 * 1024 * 1024;

/// Exact thermochemical calorie definition: 1 kcal = 4.184 kJ.
const KJ_MOL_TO_KCAL_MOL: f64 = 1.0 / 4.184;
/// CODATA 2018 / NIST: 1 eV = 96.48533212331002 kJ/mol / 4.184 kJ/kcal.
pub(super) const EV_TO_KCAL_MOL: f64 = 96.485_332_123_310_02 / 4.184;
/// CODATA 2018 / NIST: 1 Eh = 2625.4996394799 kJ/mol / 4.184 kJ/kcal.
pub(super) const HARTREE_TO_KCAL_MOL: f64 = 2_625.499_639_479_9 / 4.184;

struct ParsedFrame {
    molblock: String,
    energy: Option<f64>,
}

/// Loads a single- or multi-frame `.xyz` / Extended XYZ file into a `Study`.
pub(super) fn load_xyz_file(path: &Path) -> Result<Study> {
    let text = read_bounded(path, MAX_XYZ_BYTES)?;
    let (frames, is_trajectory) = parse_xyz_frames(&text)?;
    let has_energies = frames.iter().all(|f| f.energy.is_some());
    let conformers = build_conformers(frames, has_energies, is_trajectory);

    let count = conformers.len() as u8;
    let label = sanitized_file_label(path, "imported.xyz");
    let query = Query {
        smiles: label.clone(),
        count,
        encode: false,
        port: 8765,
    };
    let ensemble = Ensemble {
        canonical: label,
        method: "XYZ".into(),
        energy_unit: "kcal/mol".into(),
        seed: 0,
        unspecified_stereo: 0,
        conformers,
    };
    Study::new_xyz(query, ensemble, has_energies)
}

fn parse_xyz_frames(text: &str) -> Result<(Vec<ParsedFrame>, bool)> {
    ensure!(
        text.is_ascii() && !text.contains('\0'),
        "XYZ file must be plain ASCII"
    );
    let mut lines = text.lines();
    let mut frames = Vec::new();
    let mut is_trajectory = false;

    while let Some(first) = lines.next() {
        let trimmed = first.trim();
        if trimmed.is_empty() {
            continue;
        }
        ensure!(
            frames.len() < MAX_LOCAL_CONFORMERS,
            "XYZ file exceeds {MAX_LOCAL_CONFORMERS} frames"
        );
        let n: usize = trimmed.parse().context("Invalid XYZ atom count")?;
        ensure!((1..=120).contains(&n), "Invalid XYZ atom count (1–120)");
        let comment = lines.next().context("Missing XYZ comment line")?;
        if is_trajectory_comment(comment) {
            is_trajectory = true;
        }
        let energy = parse_xyz_comment_energy_kcal(comment);

        let mut elements = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        for _ in 0..n {
            let row = lines.next().context("Short XYZ atom table")?;
            let mut parts = row.split_whitespace();
            let symbol = parts.next().context("Missing XYZ element symbol")?;
            let x: f32 = parts.next().context("Missing XYZ x")?.parse()?;
            let y: f32 = parts.next().context("Missing XYZ y")?.parse()?;
            let z: f32 = parts.next().context("Missing XYZ z")?.parse()?;
            let pos = Vec3::new(x, y, z);
            ensure!(
                pos.is_finite()
                    && pos.abs().max_element() < 10_000.0
                    && (1..=2).contains(&symbol.len())
                    && symbol.as_bytes()[0].is_ascii_uppercase()
                    && symbol.bytes().skip(1).all(|c| c.is_ascii_lowercase()),
                "Invalid 3D XYZ atom"
            );
            elements.push(symbol.to_owned());
            positions.push(pos);
        }

        let bonds = infer_covalent_bonds(&elements, &positions);
        let mol = Molecule {
            elements,
            positions,
            bonds,
        };
        frames.push(ParsedFrame {
            molblock: molecule_to_v2000(&mol),
            energy,
        });
    }
    ensure!(!frames.is_empty(), "Empty XYZ file");
    Ok((frames, is_trajectory))
}

fn build_conformers(
    frames: Vec<ParsedFrame>,
    has_energies: bool,
    is_trajectory: bool,
) -> Vec<Conformer> {
    if !has_energies {
        return frames
            .into_iter()
            .map(|f| Conformer {
                molblock: f.molblock,
                energy: 0.0,
                relative_energy: 0.0,
                converged: true,
            })
            .collect();
    }
    let mut list: Vec<Conformer> = frames
        .into_iter()
        .map(|f| Conformer {
            molblock: f.molblock,
            energy: f.energy.unwrap_or(0.0),
            relative_energy: 0.0,
            converged: true,
        })
        .collect();
    if !is_trajectory {
        list.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    }
    let min_e = list.iter().map(|c| c.energy).fold(f64::INFINITY, f64::min);
    for conf in &mut list {
        conf.relative_energy = (conf.energy - min_e).max(0.0);
    }
    list
}

/// Parses an energy from an XYZ comment line and converts it to `kcal/mol`.
///
/// Supported formats:
/// - `<value> kcal/mol` (e.g. ZAO export)
/// - `<value> kJ/mol`
/// - `E <value> Eh` or `<value> Eh` (e.g. `tools/qm_relax.py`)
/// - `<value> eV`
/// - Extended XYZ `energy=<value>` in `eV` (e.g. `tools/qm_aimd.py`)
///
/// Malformed or non-finite values fall back cleanly to `None`.
pub(super) fn parse_xyz_comment_energy_kcal(comment: &str) -> Option<f64> {
    let tokens: Vec<&str> = comment.split_whitespace().collect();

    // Pass 1: explicit unit suffix (`<value> <unit>` or `key=<value> <unit>`).
    for pair in tokens.windows(2) {
        let unit = pair[1].trim_end_matches([',', ';', '|', ')']);
        let factor = if unit.eq_ignore_ascii_case("kcal/mol") {
            Some(1.0)
        } else if unit.eq_ignore_ascii_case("kj/mol") {
            Some(KJ_MOL_TO_KCAL_MOL)
        } else if unit == "Eh" || unit == "Ha" || unit.eq_ignore_ascii_case("hartree") {
            Some(HARTREE_TO_KCAL_MOL)
        } else if unit.eq_ignore_ascii_case("ev") {
            Some(EV_TO_KCAL_MOL)
        } else {
            None
        };
        if let Some(scale) = factor {
            let raw = pair[0];
            let candidate = parse_finite_f64(raw).or_else(|| {
                raw.split_once('=')
                    .and_then(|(_, rhs)| parse_finite_f64(rhs))
            });
            if let Some(val) = candidate {
                let converted = val * scale;
                if converted.is_finite() {
                    return Some(converted);
                }
            }
        }
    }

    // Pass 2: Extended XYZ `energy=<value>` (conventionally in eV).
    for token in &tokens {
        if let Some((key, raw_val)) = token.split_once('=') {
            if key.eq_ignore_ascii_case("energy") {
                if let Some(val) = parse_finite_f64(raw_val) {
                    let converted = val * EV_TO_KCAL_MOL;
                    if converted.is_finite() {
                        return Some(converted);
                    }
                }
            }
        }
    }

    None
}

fn parse_finite_f64(raw: &str) -> Option<f64> {
    let cleaned = raw
        .trim_matches(['"', '\''])
        .trim_end_matches([',', ';', '|', ')']);
    let v: f64 = cleaned.parse().ok()?;
    v.is_finite().then_some(v)
}

/// Returns true if an XYZ comment line carries trajectory step/time metadata
/// (such as `Step=` or `time_fs=` from `tools/qm_aimd.py`).
fn is_trajectory_comment(comment: &str) -> bool {
    comment.split_whitespace().any(|tok| {
        tok.split_once('=').is_some_and(|(key, val)| {
            !val.is_empty()
                && (key.eq_ignore_ascii_case("step")
                    || key.eq_ignore_ascii_case("time_fs")
                    || key.eq_ignore_ascii_case("time")
                    || key.eq_ignore_ascii_case("frame"))
        })
    })
}

fn covalent_radius(symbol: &str) -> f32 {
    match symbol {
        "H" => 0.31,
        "B" => 0.84,
        "C" => 0.76,
        "N" => 0.71,
        "O" => 0.66,
        "F" => 0.57,
        "Si" => 1.11,
        "P" => 1.07,
        "S" => 1.05,
        "Cl" => 1.02,
        "Br" => 1.20,
        "I" => 1.39,
        _ => 0.80,
    }
}

fn infer_covalent_bonds(elements: &[String], positions: &[Vec3]) -> Vec<(usize, usize, u8)> {
    let mut bonds = Vec::new();
    for i in 0..elements.len() {
        let ri = covalent_radius(&elements[i]);
        for j in (i + 1)..elements.len() {
            let max_d = ri + covalent_radius(&elements[j]) + 0.45;
            let d = (positions[i] - positions[j]).length();
            if d > 0.4 && d <= max_d && bonds.len() < 480 {
                bonds.push((i, j, 1));
            }
        }
    }
    bonds
}

fn molecule_to_v2000(mol: &Molecule) -> String {
    let mut out = format!(
        "Particle/Dance\n  ZAO-XYZ\n\n{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        mol.elements.len(),
        mol.bonds.len()
    );
    for (el, pos) in mol.elements.iter().zip(&mol.positions) {
        out.push_str(&format!(
            "{:>10.4}{:>10.4}{:>10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
            pos.x, pos.y, pos.z, el
        ));
    }
    for &(a, b, order) in &mol.bonds {
        out.push_str(&format!(
            "{:>3}{:>3}{:>3}  0  0  0  0\n",
            a + 1,
            b + 1,
            order
        ));
    }
    out.push_str("M  END");
    out
}
