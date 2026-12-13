use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use hive_core::{
    BoundaryMode, ParticleSnapshot, SimulationConfig, MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT,
};
use serde::Serialize;

/// Largest trajectory payload (in uncompressed bytes) `read_extended_xyz` will read.
pub const MAX_TRAJECTORY_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum number of frames `read_extended_xyz_frames_from_reader` will load from a trajectory.
pub const MAX_TRAJECTORY_FRAMES: usize = 50_000;

/// Maximum cumulative particle count across all frames in a single loaded trajectory.
pub const MAX_TRAJECTORY_TOTAL_PARTICLES: usize = 4_000_000;

/// Maximum total number of columns allowed in an Extended XYZ `Properties` specification.
pub const MAX_EXTXYZ_COLUMNS: usize = 4096;

/// A single Extended XYZ trajectory frame with optional per-particle order metrics parsed from
/// embedded `psi4`/`psi6`/`q4`/`q6` columns.
#[derive(Debug, Clone)]
pub struct ExtendedXyzFrame {
    pub snapshot: ParticleSnapshot,
    pub order: Option<OrderMetrics>,
    /// All scalar metadata and dimension-appropriate local vectors came from this frame.
    pub order_complete: bool,
}

use crate::bonds::BondAnalysis;
use crate::clustering::ClusterResult;
use crate::msd::MsdPoint;
use crate::order::OrderMetrics;
use crate::rdf::RdfResult;
use crate::stats::{DensityProfile, StructureFactor};
use crate::thermo::ThermoHistory;
use crate::velocity::VelocityHistogram;

const OPTIONAL_SUMMARY_NULL_KEYS: &[&str] = &[
    "wall_seconds",
    "seed",
    "rel_delta",
    "z_score",
    "welch_df",
    "p_value",
    "fdr_q_value",
    "preset",
    "config",
    "clusters",
    "thermo",
    "cv_per_particle",
    "drift_err",
    "diffusion",
    "alpha",
    "rdf_shells",
    "first_min_r",
    "coordination",
    "structure_factor_peak",
    "omitted_reason",
    "non_canonical_reason",
    "config_path",
    "preset_id",
    "dbscan_species_filter",
    "drift_significant",
    "rows",
    "materials",
    "coordination_a",
    "coordination_b",
    "aggregate_count",
    "largest_aggregate",
    "overlap",
    "bonds",
    "mean_length",
    "min_length",
    "max_length",
    "std_length",
];

// Optional observables in AnalyticsExportPipeline. Match their full paths: for instance,
// a missing peak is valid, but a non-finite coordinate inside a detected peak is not.
const OPTIONAL_OBSERVABLE_PATHS: &[&str] = &[
    "rdf",
    "rdf.shells",
    "structure_factor",
    "structure_factor.peak",
    "msd.latest",
    "order_parameters",
    "order_history.latest",
    "order_history.stats",
    "density_profile",
    "bonds",
    "bonds.mean_length",
    "bonds.min_length",
    "bonds.max_length",
    "bonds.std_length",
    "curves.rdf",
    "curves.structure_factor",
    "curves.structure_factor.peak",
    "curves.density_profile",
    "curves.materials",
];

/// Comparison rows can have unavailable uncertainty or significance estimates.
fn is_optional_comparison_stat(path: &str) -> bool {
    let obs_path = if let Some(rest) = path.strip_prefix("comparisons[") {
        let Some((cond_idx, after)) = rest.split_once("].") else {
            return false;
        };
        if cond_idx.parse::<usize>().is_err() {
            return false;
        }
        after
    } else {
        path
    };
    obs_path
        .strip_prefix("observables[")
        .and_then(|s| s.split_once("]."))
        .is_some_and(|(index, field)| {
            index.parse::<usize>().is_ok()
                && matches!(
                    field,
                    "baseline.std"
                        | "baseline.sem"
                        | "candidate.std"
                        | "candidate.sem"
                        | "combined_sem"
                        | "welch_df"
                        | "p_value"
                        | "fdr_q_value"
                )
        })
}

/// Sweep summary observables use null for `std` and `sem` when `n < 2` (single-seed sweeps).
fn is_optional_sweep_dispersion(path: &str) -> bool {
    path.strip_prefix("conditions[")
        .and_then(|s| s.split_once("].observables."))
        .is_some_and(|(index, rest)| {
            index.parse::<usize>().is_ok() && (rest.ends_with(".std") || rest.ends_with(".sem"))
        })
}

fn ensure_finite_f32(val: f32, context: &str) -> Result<()> {
    if !val.is_finite() {
        bail!("non-finite value ({val}) in {context}");
    }
    Ok(())
}

fn ensure_finite_f64(val: f64, context: &str) -> Result<()> {
    if !val.is_finite() {
        bail!("non-finite value ({val}) in {context}");
    }
    Ok(())
}

fn validate_json_value(val: &serde_json::Value, path: &str, key: Option<&str>) -> Result<()> {
    match val {
        serde_json::Value::Null => {
            if let Some(k) = key {
                // Runtime overrides are sparse by design: unset fields serialise as null.
                if OPTIONAL_SUMMARY_NULL_KEYS.contains(&k)
                    || OPTIONAL_OBSERVABLE_PATHS.contains(&path)
                    || is_optional_comparison_stat(path)
                    || is_optional_sweep_dispersion(path)
                    || path.contains(".overrides.")
                {
                    return Ok(());
                }
            }
            bail!(
                "cannot export summary JSON: unexpected null value at '{path}' (possible non-finite float)"
            );
        }
        serde_json::Value::Number(num) => {
            if num.as_f64().is_none_or(|v| !v.is_finite()) {
                bail!("cannot export summary JSON: non-finite number at '{path}'");
            }
            Ok(())
        }
        serde_json::Value::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                validate_json_value(item, &format!("{path}[{idx}]"), None)?;
            }
            Ok(())
        }
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let child_path = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                validate_json_value(v, &child_path, Some(k.as_str()))?;
            }
            Ok(())
        }
        serde_json::Value::Bool(_) | serde_json::Value::String(_) => Ok(()),
    }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create parent directory {}", parent.display())
            })?;
        }
    }
    Ok(())
}

fn is_formula_trigger(c: char) -> bool {
    matches!(c, '=' | '+' | '-' | '@' | '\t' | '\r')
}

fn needs_formula_neutralization(raw: &str) -> bool {
    raw.chars().next().is_some_and(is_formula_trigger)
        || raw
            .trim_start()
            .chars()
            .next()
            .is_some_and(is_formula_trigger)
}

/// Formats an untrusted CSV text cell or header with spreadsheet formula neutralization
/// and RFC 4180 quoting.
///
/// Any value whose first character or first non-whitespace character is a spreadsheet formula
/// trigger (`=`, `+`, `-`, `@`, `\t`, or `\r`) is prefixed with a single quote (`'`) so
/// spreadsheet software treats it as plain text. If the resulting field contains `,`, `"`,
/// `\n`, or `\r`, it is wrapped in double quotes with internal `"` characters doubled.
pub fn format_csv_field(raw: &str) -> String {
    let neutralized;
    let field = if needs_formula_neutralization(raw) {
        neutralized = format!("'{raw}");
        neutralized.as_str()
    } else {
        raw
    };

    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

/// Sanitizes a CSV column header by stripping quotes, replacing spaces/commas with `_`,
/// and prefixing `col_` if the resulting header would start with a spreadsheet formula trigger.
fn sanitize_csv_header(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.trim().chars() {
        if c == '"' || c == '\'' {
            continue;
        } else if c.is_whitespace() || c == ',' {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else if trimmed.starts_with(['=', '+', '-', '@']) {
        format!("col_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

/// Sanitizes an Extended XYZ token or property name to remove spaces, commas, quotes, and delimiters.
fn sanitize_xyz_token(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for c in raw.trim().chars() {
        if c == '"' || c == '\'' {
            continue;
        } else if c.is_whitespace() || c == ',' || c == ':' || c == '=' {
            if !out.ends_with('_') {
                out.push('_');
            }
        } else {
            out.push(c);
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Writes an OVITO-compatible Extended XYZ frame (creating or appending when `append` is true).
///
/// Preserves the leading 5 columns (`species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1`) and appends
/// optional per-particle columns (`potential_energy`, `unwrapped_pos`, `local_count`, `cluster_id`,
/// and `psi4`/`psi6` in 2D or `q4`/`q6` in 3D) when present.
pub fn write_extended_xyz(
    path: &Path,
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
    append: bool,
) -> Result<()> {
    let n = snapshot.len();
    ensure_finite_f64(snapshot.sim_time, "Extended XYZ snapshot.sim_time")?;
    ensure_finite_f32(snapshot.box_size[0], "Extended XYZ snapshot.box_size[0]")?;
    ensure_finite_f32(snapshot.box_size[1], "Extended XYZ snapshot.box_size[1]")?;
    if snapshot.is_3d {
        ensure_finite_f32(snapshot.box_size[2], "Extended XYZ snapshot.box_size[2]")?;
    }

    let lx = if snapshot.box_size[0] > 0.0 {
        snapshot.box_size[0]
    } else {
        config.simulation.size.width.max(1e-3)
    };
    let ly = if snapshot.box_size[1] > 0.0 {
        snapshot.box_size[1]
    } else {
        config.simulation.size.height.max(1e-3)
    };
    let lz = if snapshot.is_3d {
        if snapshot.box_size[2] > 0.0 {
            snapshot.box_size[2]
        } else {
            config.simulation.size.depth.max(1e-3)
        }
    } else {
        1.0
    };
    ensure_finite_f32(lx, "Extended XYZ lattice lx")?;
    ensure_finite_f32(ly, "Extended XYZ lattice ly")?;
    ensure_finite_f32(lz, "Extended XYZ lattice lz")?;

    let mut indices: Vec<usize> = (0..n).collect();
    indices.sort_by_key(|&i| snapshot.orig_ids.get(i).copied().unwrap_or(i as u32));

    for &i in &indices {
        let pos = snapshot.positions[i];
        let vel = snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]);
        let frc = snapshot.forces.get(i).copied().unwrap_or([0.0; 3]);
        let oid = snapshot.orig_ids.get(i).copied().unwrap_or(i as u32);
        let pz = if snapshot.is_3d { pos[2] } else { 0.0 };
        let vz = if snapshot.is_3d { vel[2] } else { 0.0 };
        let fz = if snapshot.is_3d { frc[2] } else { 0.0 };
        for (name, v) in [
            ("pos.x", pos[0]),
            ("pos.y", pos[1]),
            ("pos.z", pz),
            ("vel.x", vel[0]),
            ("vel.y", vel[1]),
            ("vel.z", vz),
            ("force.x", frc[0]),
            ("force.y", frc[1]),
            ("force.z", fz),
        ] {
            if !v.is_finite() {
                bail!(
                    "cannot export Extended XYZ: non-finite {name} ({v}) for particle orig_id={oid}"
                );
            }
        }
    }

    ensure_parent_dir(path)?;
    let file = if append {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("failed to open {} for append", path.display()))?
    } else {
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?
    };
    // One gzip member per frame supports append-only streaming. Both our
    // MultiGzDecoder and Python gzip read concatenated members in order.
    let mut gzip = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
        .then(|| flate2::write::GzEncoder::new(&file, flate2::Compression::fast()));
    let mut plain = &file;
    let sink: &mut dyn Write = match &mut gzip {
        Some(encoder) => encoder,
        None => &mut plain,
    };
    let mut w = BufWriter::new(sink);

    writeln!(w, "{n}")?;

    let pbc = match (snapshot.boundary, snapshot.is_3d) {
        (BoundaryMode::Periodic, true) => "T T T",
        (BoundaryMode::Periodic, false) => "T T F",
        (_, _) => "F F F",
    };

    let has_pe = n > 0 && snapshot.potential_energies.len() == n;
    let has_unwrapped = n > 0 && snapshot.unwrapped_positions.len() == n;
    let has_local_count = n > 0 && snapshot.local_counts.len() == n;
    let has_clusters = clusters.is_some()
        || (n > 0 && snapshot.cluster_ids.as_ref().is_some_and(|c| c.len() == n));
    let has_psi4 =
        !snapshot.is_3d && n > 0 && order.is_some_and(|o| o.per_particle_psi4.len() == n);
    let has_psi6 =
        !snapshot.is_3d && n > 0 && order.is_some_and(|o| o.per_particle_psi6.len() == n);
    let has_q4 = snapshot.is_3d && n > 0 && order.is_some_and(|o| o.per_particle_q4.len() == n);
    let has_q6 = snapshot.is_3d && n > 0 && order.is_some_and(|o| o.per_particle_q6.len() == n);

    let mut props = String::from("species:S:1:pos:R:3:velo:R:3:force:R:3:id:I:1");
    if has_pe {
        props.push_str(":potential_energy:R:1");
    }
    if has_unwrapped {
        props.push_str(":unwrapped_pos:R:3");
    }
    if has_local_count {
        props.push_str(":local_count:R:1");
    }
    if has_clusters {
        props.push_str(":cluster_id:I:1");
    }
    if has_psi4 {
        props.push_str(":psi4:R:1");
    }
    if has_psi6 {
        props.push_str(":psi6:R:1");
    }
    if has_q4 {
        props.push_str(":q4:R:1");
    }
    if has_q6 {
        props.push_str(":q6:R:1");
    }

    let num_species = snapshot
        .species_names
        .len()
        .max(snapshot.species_masses.len())
        .max(snapshot.species_radii.len())
        .max(config.particles.len());
    let mut species_masses_tokens = Vec::with_capacity(num_species);
    let mut species_radii_tokens = Vec::with_capacity(num_species);
    for type_id in 0..num_species {
        let raw_name = snapshot
            .species_names
            .get(type_id)
            .or_else(|| config.particles.get(type_id).map(|s| &s.name))
            .map(String::as_str)
            .unwrap_or("X");
        let fallback = format!("S{type_id}");
        let sp_name = sanitize_xyz_token(raw_name, &fallback);
        if let Some(m) = snapshot
            .species_masses
            .get(type_id)
            .copied()
            .or_else(|| config.particles.get(type_id).map(|s| s.def.mass))
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            species_masses_tokens.push(format!("{sp_name}:{m:.6}"));
        }
        if let Some(r) = snapshot
            .species_radii
            .get(type_id)
            .copied()
            .or_else(|| config.particles.get(type_id).map(|s| s.def.radius))
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            species_radii_tokens.push(format!("{sp_name}:{r:.6}"));
        }
    }

    write!(
        w,
        "Lattice=\"{lx:.6} 0.0 0.0 0.0 {ly:.6} 0.0 0.0 0.0 {lz:.6}\" pbc=\"{pbc}\" Properties={props} Step={} Time={:.8}",
        snapshot.step, snapshot.sim_time
    )?;
    if !species_masses_tokens.is_empty() {
        write!(w, " SpeciesMasses=\"{}\"", species_masses_tokens.join(" "))?;
    }
    if !species_radii_tokens.is_empty() {
        write!(w, " SpeciesRadii=\"{}\"", species_radii_tokens.join(" "))?;
    }
    if let Some(ord) = order {
        for (key, value) in [
            ("Psi4Global", ord.psi4_global),
            ("Psi6Global", ord.psi6_global),
            ("Q4Global", ord.q4_global),
            ("Q6Global", ord.q6_global),
            ("Psi4LocalMean", ord.psi4_local_mean),
            ("Psi6LocalMean", ord.psi6_local_mean),
            ("Q4LocalMean", ord.q4_local_mean),
            ("Q6LocalMean", ord.q6_local_mean),
            ("OrderCutoff", ord.cutoff_used),
            ("OrderQualifiedFraction", ord.qualified_fraction),
            ("OrderMeanNeighbors", ord.mean_neighbors),
        ] {
            ensure_finite_f32(value, key)?;
            write!(w, " {key}={value}")?;
        }
    }
    writeln!(w)?;

    for &i in &indices {
        let type_id = snapshot.types.get(i).copied().unwrap_or(0) as usize;
        let raw_name = snapshot
            .species_names
            .get(type_id)
            .or_else(|| config.particles.get(type_id).map(|s| &s.name))
            .map(String::as_str)
            .unwrap_or("X");
        let fallback = format!("S{type_id}");
        let sp_name = sanitize_xyz_token(raw_name, &fallback);

        let pos = snapshot.positions[i];
        let vel = snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]);
        let frc = snapshot.forces.get(i).copied().unwrap_or([0.0; 3]);
        let oid = snapshot.orig_ids.get(i).copied().unwrap_or(i as u32);
        let pz = if snapshot.is_3d { pos[2] } else { 0.0 };
        let vz = if snapshot.is_3d { vel[2] } else { 0.0 };
        let fz = if snapshot.is_3d { frc[2] } else { 0.0 };

        write!(
            w,
            "{sp_name} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {oid}",
            pos[0], pos[1], pz, vel[0], vel[1], vz, frc[0], frc[1], fz
        )?;

        if has_pe {
            write!(w, " {:.6}", snapshot.potential_energies[i])?;
        }
        if has_unwrapped {
            let up = snapshot.unwrapped_positions[i];
            let uz = if snapshot.is_3d { up[2] } else { 0.0 };
            write!(w, " {:.6} {:.6} {:.6}", up[0], up[1], uz)?;
        }
        if has_local_count {
            write!(w, " {:.6}", snapshot.local_counts[i])?;
        }
        if has_clusters {
            let cid = if let Some(cl) = clusters {
                cl.assignments_by_orig_id
                    .get(oid as usize)
                    .copied()
                    .unwrap_or(-1)
            } else if let Some(cids) = &snapshot.cluster_ids {
                let raw = cids[i];
                if raw == u32::MAX {
                    -1
                } else {
                    raw as i32
                }
            } else {
                -1
            };
            write!(w, " {cid}")?;
        }
        if let Some(ord) = order {
            if has_psi4 {
                write!(w, " {:.6}", ord.per_particle_psi4[i])?;
            }
            if has_psi6 {
                write!(w, " {:.6}", ord.per_particle_psi6[i])?;
            }
            if has_q4 {
                write!(w, " {:.6}", ord.per_particle_q4[i])?;
            }
            if has_q6 {
                write!(w, " {:.6}", ord.per_particle_q6[i])?;
            }
        }
        writeln!(w)?;
    }

    w.flush()?;
    drop(w);
    if let Some(encoder) = gzip {
        encoder.finish()?;
    }
    Ok(())
}

/// Writes a sequence of snapshots as a multi-frame OVITO-compatible Extended XYZ trajectory.
pub fn write_extended_xyz_trajectory(
    path: &Path,
    snapshots: &[impl std::borrow::Borrow<ParticleSnapshot>],
    config: &SimulationConfig,
) -> Result<()> {
    if snapshots.is_empty() {
        bail!("cannot export an empty trajectory");
    }
    for (i, snapshot) in snapshots.iter().enumerate() {
        write_extended_xyz(path, snapshot.borrow(), config, None, None, i > 0)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PropKind {
    Species,
    Pos,
    Velo,
    Force,
    Id,
    PotentialEnergy,
    UnwrappedPos,
    LocalCount,
    ClusterId,
    Mass,
    Radius,
    Psi4,
    Psi6,
    Q4,
    Q6,
    Other,
}

#[derive(Debug, Clone, Copy)]
struct PropSpec {
    kind: PropKind,
    cols: usize,
}

/// Tokenizes an Extended XYZ comment/header line into `(key, value)` pairs, handling quoted values.
pub(crate) fn parse_extxyz_header_kv(line: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let key_start = i;
        while i < len && bytes[i] != b'=' && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = line[key_start..i].to_string();
        if i >= len || bytes[i] != b'=' {
            continue;
        }
        i += 1; // skip '='
        if i >= len {
            out.push((key, String::new()));
            break;
        }
        let val = if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            i += 1;
            let val_start = i;
            while i < len && bytes[i] != quote {
                i += 1;
            }
            let v = line[val_start..i].to_string();
            if i < len && bytes[i] == quote {
                i += 1;
            }
            v
        } else {
            let val_start = i;
            while i < len && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            line[val_start..i].to_string()
        };
        out.push((key, val));
    }
    out
}

fn parse_properties_spec(raw: &str) -> Result<Vec<PropSpec>> {
    // Bound the temporary list too. Each property needs a name, type and width.
    let parts: Vec<&str> = raw.split(':').take(3 * MAX_EXTXYZ_COLUMNS + 1).collect();
    if parts.len() > 3 * MAX_EXTXYZ_COLUMNS {
        bail!("Extended XYZ Properties descriptor exceeds the maximum allowed number of properties ({MAX_EXTXYZ_COLUMNS})");
    }
    let (chunks, remainder) = parts.as_chunks::<3>();
    if parts.is_empty() || !remainder.is_empty() {
        bail!("invalid Extended XYZ Properties descriptor `{raw}`");
    }
    let mut specs = Vec::with_capacity(chunks.len());
    let mut total_cols: usize = 0;
    for chunk in chunks {
        let name = chunk[0].to_ascii_lowercase();
        let cols: usize = chunk[2]
            .parse()
            .with_context(|| format!("invalid column count `{}` in Properties", chunk[2]))?;
        if cols == 0 {
            bail!("zero column count for property `{}`", chunk[0]);
        }
        if cols > MAX_EXTXYZ_COLUMNS {
            bail!(
                "column count {cols} for property `{}` exceeds the maximum allowed ({MAX_EXTXYZ_COLUMNS})",
                chunk[0]
            );
        }
        let kind = match name.as_str() {
            "species" | "element" | "type" => PropKind::Species,
            "pos" | "position" | "positions" => PropKind::Pos,
            "velo" | "vel" | "velocity" | "velocities" => PropKind::Velo,
            "force" | "forces" => PropKind::Force,
            "id" | "orig_id" => PropKind::Id,
            "pe" | "potential_energy" | "energy" => PropKind::PotentialEnergy,
            "unwrapped_pos" | "unwrapped_position" | "unwrapped_positions" => {
                PropKind::UnwrappedPos
            }
            "local_count" => PropKind::LocalCount,
            "cluster_id" => PropKind::ClusterId,
            "mass" => PropKind::Mass,
            "radius" => PropKind::Radius,
            "psi4" => PropKind::Psi4,
            "psi6" => PropKind::Psi6,
            "q4" => PropKind::Q4,
            "q6" => PropKind::Q6,
            _ => PropKind::Other,
        };
        match kind {
            PropKind::Pos | PropKind::Velo | PropKind::Force | PropKind::UnwrappedPos => {
                if cols != 3 {
                    bail!("expected 3 columns for `{}` property, got {cols}", chunk[0]);
                }
            }
            PropKind::Species
            | PropKind::Id
            | PropKind::PotentialEnergy
            | PropKind::LocalCount
            | PropKind::ClusterId
            | PropKind::Mass
            | PropKind::Radius
            | PropKind::Psi4
            | PropKind::Psi6
            | PropKind::Q4
            | PropKind::Q6 => {
                if cols != 1 {
                    bail!("expected 1 column for `{}` property, got {cols}", chunk[0]);
                }
            }
            PropKind::Other => {}
        }
        total_cols = total_cols.checked_add(cols).ok_or_else(|| {
            anyhow::anyhow!(
                "total Extended XYZ Properties column count overflowed (maximum allowed is {MAX_EXTXYZ_COLUMNS})"
            )
        })?;
        if total_cols > MAX_EXTXYZ_COLUMNS {
            bail!(
                "total Extended XYZ Properties column count {total_cols} exceeds the maximum allowed ({MAX_EXTXYZ_COLUMNS})"
            );
        }
        specs.push(PropSpec { kind, cols });
    }
    Ok(specs)
}

fn estimate_species_metadata_bytes(species_names: &[String]) -> usize {
    let count = species_names.len().max(1);
    let name_bytes: usize = if species_names.is_empty() {
        1 // default fallback species "A"
    } else {
        species_names.iter().map(|s| s.len()).sum()
    };
    count
        .saturating_mul(std::mem::size_of::<String>() + std::mem::size_of::<f32>() * 2)
        .saturating_add(name_bytes)
}

fn estimate_frame_payload_bytes(
    n_particles: usize,
    has_cluster_id: bool,
    has_psi4: bool,
    has_psi6: bool,
    has_q4: bool,
    has_q6: bool,
) -> Result<usize> {
    let per_particle_base = std::mem::size_of::<[f32; 3]>() * 4 // positions, velocities, forces, unwrapped
        + std::mem::size_of::<f32>() * 2 // potential_energies, local_counts
        + std::mem::size_of::<u32>() * 2; // types, orig_ids
    let cluster_per_particle = if has_cluster_id {
        std::mem::size_of::<u32>()
    } else {
        0
    };
    let order_cols =
        usize::from(has_psi4) + usize::from(has_psi6) + usize::from(has_q4) + usize::from(has_q6);
    let order_per_particle = order_cols * std::mem::size_of::<f32>();
    let per_particle = per_particle_base + cluster_per_particle + order_per_particle;
    let particle_bytes = n_particles
        .checked_mul(per_particle)
        .ok_or_else(|| anyhow::anyhow!("estimated frame particle byte size overflows"))?;
    std::mem::size_of::<ExtendedXyzFrame>()
        .checked_add(particle_bytes)
        .ok_or_else(|| anyhow::anyhow!("estimated frame byte size overflows"))
}

/// Estimates the in-memory footprint (in bytes) of a parsed [`ExtendedXyzFrame`],
/// including the struct, particle arrays, optional [`OrderMetrics`], and per-frame species metadata.
pub fn estimate_extended_xyz_frame_bytes(frame: &ExtendedXyzFrame) -> usize {
    let snap = &frame.snapshot;
    let n = snap.positions.len();
    let per_particle = std::mem::size_of::<[f32; 3]>() * 4
        + std::mem::size_of::<f32>() * 2
        + std::mem::size_of::<u32>() * 2;
    let cluster_bytes = snap
        .cluster_ids
        .as_ref()
        .map_or(0, |c| c.len().saturating_mul(std::mem::size_of::<u32>()));
    let order_bytes = frame.order.as_ref().map_or(0, |ord| {
        (ord.per_particle_psi4.len()
            + ord.per_particle_psi6.len()
            + ord.per_particle_q4.len()
            + ord.per_particle_q6.len())
        .saturating_mul(std::mem::size_of::<f32>())
    });
    let species_bytes = estimate_species_metadata_bytes(&snap.species_names);
    std::mem::size_of::<ExtendedXyzFrame>()
        .saturating_add(n.saturating_mul(per_particle))
        .saturating_add(cluster_bytes)
        .saturating_add(order_bytes)
        .saturating_add(species_bytes)
}

fn parse_f32_finite(tok: &str, field: &str, line_no: usize) -> Result<f32> {
    let v: f32 = tok
        .parse()
        .with_context(|| format!("line {line_no}: invalid float for {field}: `{tok}`"))?;
    if !v.is_finite() {
        bail!("line {line_no}: non-finite float for {field}: `{tok}`");
    }
    Ok(v)
}

fn parse_pbc_token(tok: &str) -> Option<bool> {
    match tok.to_ascii_lowercase().as_str() {
        "t" | "true" | "1" => Some(true),
        "f" | "false" | "0" => Some(false),
        _ => None,
    }
}

fn parse_species_metadata(
    raw: &str,
    field: &str,
    line_no: usize,
    by_name: &mut HashMap<String, f32>,
    positional: &mut Vec<f32>,
) -> Result<()> {
    let mut parsed_positional = Vec::new();
    for tok in raw.split_whitespace() {
        if let Some((name, val_str)) = tok.rsplit_once(':') {
            if !name.is_empty() {
                if let Ok(v) = val_str.parse::<f32>() {
                    if v.is_finite() && v > 0.0 {
                        if !by_name.contains_key(name) && by_name.len() >= MAX_SPECIES_COUNT {
                            bail!(
                                "line {line_no}: {field} species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                            );
                        }
                        by_name.insert(name.to_string(), v);
                    }
                }
            }
        } else if let Ok(v) = tok.parse::<f32>() {
            if v.is_finite() && v > 0.0 {
                if parsed_positional.len() >= MAX_SPECIES_COUNT {
                    bail!(
                        "line {line_no}: {field} positional species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                    );
                }
                parsed_positional.push(v);
            }
        }
    }
    if positional.is_empty() && !parsed_positional.is_empty() {
        *positional = parsed_positional;
    }
    Ok(())
}

/// Reads a multi-frame Extended XYZ trajectory from a `BufRead` stream into
/// `Vec<ExtendedXyzFrame>`, preserving embedded per-particle order columns when present,
/// with a default parsed memory budget of [`MAX_TRAJECTORY_BYTES`].
pub fn read_extended_xyz_frames_from_reader<R: BufRead>(
    reader: R,
) -> Result<Vec<ExtendedXyzFrame>> {
    let default_budget = usize::try_from(MAX_TRAJECTORY_BYTES).unwrap_or(usize::MAX);
    read_extended_xyz_frames_from_reader_with_budget(reader, default_budget)
}

/// Reads a multi-frame Extended XYZ trajectory from a `BufRead` stream into
/// `Vec<ExtendedXyzFrame>`, aborting before allocating if the estimated parsed memory
/// would exceed `max_bytes` or the frame count would exceed [`MAX_TRAJECTORY_FRAMES`].
pub fn read_extended_xyz_frames_from_reader_with_budget<R: BufRead>(
    reader: R,
    max_bytes: usize,
) -> Result<Vec<ExtendedXyzFrame>> {
    read_extended_xyz_frames_from_reader_with_limits(
        reader,
        MAX_TRAJECTORY_FRAMES,
        MAX_TRAJECTORY_TOTAL_PARTICLES,
        max_bytes,
    )
}

fn read_extended_xyz_frames_from_reader_with_limits<R: BufRead>(
    mut reader: R,
    max_frames: usize,
    max_total_particles: usize,
    max_bytes: usize,
) -> Result<Vec<ExtendedXyzFrame>> {
    let mut frames = Vec::new();
    let mut total_particles = 0usize;
    let mut parsed_frame_bytes = 0usize;
    let mut species_map: HashMap<String, u32> = HashMap::new();
    let mut species_names: Vec<String> = Vec::new();
    let mut species_masses_by_name: HashMap<String, f32> = HashMap::new();
    let mut species_radii_by_name: HashMap<String, f32> = HashMap::new();
    let mut positional_masses: Vec<f32> = Vec::new();
    let mut positional_radii: Vec<f32> = Vec::new();
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    loop {
        // 1. Read particle count line, skipping blank lines between frames.
        let count_line = loop {
            line_buf.clear();
            let nread = reader.read_line(&mut line_buf)?;
            if nread == 0 {
                break None;
            }
            line_no += 1;
            let trimmed = line_buf.trim();
            if !trimmed.is_empty() {
                break Some(trimmed.to_string());
            }
        };

        let Some(count_str) = count_line else {
            break;
        };

        if frames.len() >= max_frames {
            bail!(
                "line {line_no}: trajectory frame count exceeds the maximum allowed ({max_frames})"
            );
        }

        let n_particles: usize = count_str.parse().with_context(|| {
            format!("line {line_no}: expected particle count integer, got `{count_str}`")
        })?;
        // The count is untrusted: bound it before it sizes any allocation.
        if n_particles > MAX_PARTICLE_COUNT as usize {
            bail!(
                "line {line_no}: particle count {n_particles} exceeds the maximum allowed ({MAX_PARTICLE_COUNT})"
            );
        }
        let next_total_particles = total_particles.checked_add(n_particles).ok_or_else(|| {
            anyhow::anyhow!(
                "line {line_no}: cumulative particle count overflows maximum allowed ({max_total_particles})"
            )
        })?;
        if next_total_particles > max_total_particles {
            bail!(
                "line {line_no}: cumulative particle count {next_total_particles} exceeds the maximum allowed ({max_total_particles})"
            );
        }
        total_particles = next_total_particles;

        // 2. Read comment / header line.
        line_buf.clear();
        let header_bytes = reader.read_line(&mut line_buf)?;
        if header_bytes == 0 {
            bail!(
                "frame {}: unexpected EOF while reading header line after particle count {n_particles}",
                frames.len() + 1
            );
        }
        line_no += 1;
        let header_line = line_buf.trim().to_string();
        let kvs = parse_extxyz_header_kv(&header_line);

        let mut lattice: Option<[f32; 3]> = None;
        let mut pbc_flags: Option<[bool; 3]> = None;
        let mut step_val: Option<u64> = None;
        let mut time_val: Option<f64> = None;
        let mut props: Option<Vec<PropSpec>> = None;

        for (k, v) in &kvs {
            match k.to_ascii_lowercase().as_str() {
                "lattice" => {
                    let nums: Vec<f32> = v
                        .split_whitespace()
                        .map(|t| t.parse::<f32>())
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .with_context(|| format!("line {line_no}: invalid Lattice values `{v}`"))?;
                    if nums.len() != 9 || nums.iter().any(|x| !x.is_finite()) {
                        bail!(
                            "line {line_no}: Lattice must contain 9 finite numbers, got {}",
                            nums.len()
                        );
                    }
                    let lx = (nums[0] * nums[0] + nums[1] * nums[1] + nums[2] * nums[2]).sqrt();
                    let ly = (nums[3] * nums[3] + nums[4] * nums[4] + nums[5] * nums[5]).sqrt();
                    let lz = (nums[6] * nums[6] + nums[7] * nums[7] + nums[8] * nums[8]).sqrt();
                    lattice = Some([lx, ly, lz]);
                }
                "pbc" => {
                    let toks: Vec<&str> = v.split_whitespace().collect();
                    if toks.len() == 3 {
                        if let (Some(a), Some(b), Some(c)) = (
                            parse_pbc_token(toks[0]),
                            parse_pbc_token(toks[1]),
                            parse_pbc_token(toks[2]),
                        ) {
                            pbc_flags = Some([a, b, c]);
                        }
                    }
                }
                "step" => {
                    if let Ok(s) = v.parse::<u64>() {
                        step_val = Some(s);
                    }
                }
                "time" => {
                    if let Ok(t) = v.parse::<f64>() {
                        if t.is_finite() {
                            time_val = Some(t);
                        }
                    }
                }
                "properties" => {
                    props = Some(parse_properties_spec(v)?);
                }
                "speciesmasses" => {
                    parse_species_metadata(
                        v,
                        "SpeciesMasses",
                        line_no,
                        &mut species_masses_by_name,
                        &mut positional_masses,
                    )?;
                }
                "speciesradii" => {
                    parse_species_metadata(
                        v,
                        "SpeciesRadii",
                        line_no,
                        &mut species_radii_by_name,
                        &mut positional_radii,
                    )?;
                }
                _ => {}
            }
        }

        let prop_specs = props.unwrap_or_else(|| {
            vec![
                PropSpec {
                    kind: PropKind::Species,
                    cols: 1,
                },
                PropSpec {
                    kind: PropKind::Pos,
                    cols: 3,
                },
            ]
        });
        let required_cols = prop_specs
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.cols))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "line {line_no}: total Extended XYZ Properties column count overflowed"
                )
            })?;
        if required_cols > MAX_EXTXYZ_COLUMNS {
            bail!(
                "line {line_no}: total Extended XYZ Properties column count {required_cols} exceeds the maximum allowed ({MAX_EXTXYZ_COLUMNS})"
            );
        }

        let has_unwrapped_col = prop_specs.iter().any(|s| s.kind == PropKind::UnwrappedPos);
        let has_local_count_col = prop_specs.iter().any(|s| s.kind == PropKind::LocalCount);
        let has_cluster_id_col = prop_specs.iter().any(|s| s.kind == PropKind::ClusterId);
        let has_psi4_col = prop_specs.iter().any(|s| s.kind == PropKind::Psi4);
        let has_psi6_col = prop_specs.iter().any(|s| s.kind == PropKind::Psi6);
        let has_q4_col = prop_specs.iter().any(|s| s.kind == PropKind::Q4);
        let has_q6_col = prop_specs.iter().any(|s| s.kind == PropKind::Q6);

        let frame_payload_bytes = estimate_frame_payload_bytes(
            n_particles,
            has_cluster_id_col,
            has_psi4_col,
            has_psi6_col,
            has_q4_col,
            has_q6_col,
        )?;
        let projected_frame_count = frames.len() + 1;
        let projected_species_bytes =
            projected_frame_count.saturating_mul(estimate_species_metadata_bytes(&species_names));
        let projected_total_bytes = parsed_frame_bytes
            .saturating_add(frame_payload_bytes)
            .saturating_add(projected_species_bytes);
        if projected_total_bytes > max_bytes {
            bail!(
                "frame {projected_frame_count}: estimated parsed trajectory memory ({projected_total_bytes} bytes) exceeds budget of {max_bytes} bytes"
            );
        }

        let mut positions = Vec::with_capacity(n_particles);
        let mut velocities = Vec::with_capacity(n_particles);
        let mut forces = Vec::with_capacity(n_particles);
        let mut potential_energies = Vec::with_capacity(n_particles);
        let mut unwrapped_positions = if has_unwrapped_col {
            Vec::with_capacity(n_particles)
        } else {
            Vec::new()
        };
        let mut local_counts = if has_local_count_col {
            Vec::with_capacity(n_particles)
        } else {
            Vec::new()
        };
        let mut cluster_ids = if has_cluster_id_col {
            Some(Vec::with_capacity(n_particles))
        } else {
            None
        };
        let mut psi4_vals = if has_psi4_col {
            Vec::with_capacity(n_particles)
        } else {
            Vec::new()
        };
        let mut psi6_vals = if has_psi6_col {
            Vec::with_capacity(n_particles)
        } else {
            Vec::new()
        };
        let mut q4_vals = if has_q4_col {
            Vec::with_capacity(n_particles)
        } else {
            Vec::new()
        };
        let mut q6_vals = if has_q6_col {
            Vec::with_capacity(n_particles)
        } else {
            Vec::new()
        };
        let mut types = Vec::with_capacity(n_particles);
        let mut orig_ids = Vec::with_capacity(n_particles);
        let mut has_nonzero_z = false;

        for idx in 0..n_particles {
            line_buf.clear();
            let nread = reader.read_line(&mut line_buf)?;
            if nread == 0 {
                bail!(
                    "frame {}: truncated trajectory (expected {n_particles} particles, got {idx})",
                    frames.len() + 1
                );
            }
            line_no += 1;
            let mut tok_iter = line_buf.split_whitespace();
            let mut col = 0usize;
            let mut next_tok = || -> Result<&str> {
                if let Some(tok) = tok_iter.next() {
                    col += 1;
                    Ok(tok)
                } else {
                    bail!("line {line_no}: expected at least {required_cols} columns, got {col}");
                }
            };

            let mut sp_id = 0u32;
            let mut sp_name_for_row: Option<&str> = None;
            let mut pos = [0.0f32; 3];
            let mut vel = [0.0f32; 3];
            let mut frc = [0.0f32; 3];
            let mut pe = 0.0f32;
            let mut oid = idx as u32;
            let mut unwrapped = [0.0f32; 3];
            let mut local_count = 0.0f32;
            let mut cluster_id = u32::MAX;
            let mut row_mass: Option<f32> = None;
            let mut row_radius: Option<f32> = None;
            let mut psi4 = 0.0f32;
            let mut psi6 = 0.0f32;
            let mut q4 = 0.0f32;
            let mut q6 = 0.0f32;

            for spec in &prop_specs {
                match spec.kind {
                    PropKind::Species => {
                        let sp_name = next_tok()?;
                        sp_name_for_row = Some(sp_name);
                        sp_id = if let Some(&existing) = species_map.get(sp_name) {
                            existing
                        } else {
                            if species_names.len() >= MAX_SPECIES_COUNT {
                                bail!(
                                    "line {line_no}: distinct species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                                );
                            }
                            let new_id = species_names.len() as u32;
                            species_names.push(sp_name.to_string());
                            species_map.insert(sp_name.to_string(), new_id);
                            let updated_species_bytes = projected_frame_count
                                .saturating_mul(estimate_species_metadata_bytes(&species_names));
                            let updated_total = parsed_frame_bytes
                                .saturating_add(frame_payload_bytes)
                                .saturating_add(updated_species_bytes);
                            if updated_total > max_bytes {
                                bail!(
                                    "frame {projected_frame_count}: estimated parsed trajectory memory ({updated_total} bytes) exceeds budget of {max_bytes} bytes"
                                );
                            }
                            new_id
                        };
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Pos => {
                        pos[0] = parse_f32_finite(next_tok()?, "pos.x", line_no)?;
                        pos[1] = parse_f32_finite(next_tok()?, "pos.y", line_no)?;
                        pos[2] = parse_f32_finite(next_tok()?, "pos.z", line_no)?;
                        if pos[2].abs() > 1e-6 {
                            has_nonzero_z = true;
                        }
                    }
                    PropKind::Velo => {
                        vel[0] = parse_f32_finite(next_tok()?, "velo.x", line_no)?;
                        vel[1] = parse_f32_finite(next_tok()?, "velo.y", line_no)?;
                        vel[2] = parse_f32_finite(next_tok()?, "velo.z", line_no)?;
                        if vel[2].abs() > 1e-6 {
                            has_nonzero_z = true;
                        }
                    }
                    PropKind::Force => {
                        frc[0] = parse_f32_finite(next_tok()?, "force.x", line_no)?;
                        frc[1] = parse_f32_finite(next_tok()?, "force.y", line_no)?;
                        frc[2] = parse_f32_finite(next_tok()?, "force.z", line_no)?;
                    }
                    PropKind::Id => {
                        let tok = next_tok()?;
                        oid = tok.parse::<u32>().with_context(|| {
                            format!("line {line_no}: invalid particle id `{tok}`")
                        })?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::PotentialEnergy => {
                        pe = parse_f32_finite(next_tok()?, "pe", line_no)?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::UnwrappedPos => {
                        unwrapped[0] = parse_f32_finite(next_tok()?, "unwrapped_pos.x", line_no)?;
                        unwrapped[1] = parse_f32_finite(next_tok()?, "unwrapped_pos.y", line_no)?;
                        unwrapped[2] = parse_f32_finite(next_tok()?, "unwrapped_pos.z", line_no)?;
                    }
                    PropKind::LocalCount => {
                        local_count = parse_f32_finite(next_tok()?, "local_count", line_no)?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::ClusterId => {
                        let tok = next_tok()?;
                        let raw_cid = tok.parse::<i32>().with_context(|| {
                            format!("line {line_no}: invalid cluster_id `{tok}`")
                        })?;
                        cluster_id = if raw_cid < 0 {
                            u32::MAX
                        } else {
                            raw_cid as u32
                        };
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Mass => {
                        let m = parse_f32_finite(next_tok()?, "mass", line_no)?;
                        if m > 0.0 {
                            row_mass = Some(m);
                        }
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Radius => {
                        let r = parse_f32_finite(next_tok()?, "radius", line_no)?;
                        if r > 0.0 {
                            row_radius = Some(r);
                        }
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Psi4 => {
                        psi4 = parse_f32_finite(next_tok()?, "psi4", line_no)?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Psi6 => {
                        psi6 = parse_f32_finite(next_tok()?, "psi6", line_no)?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Q4 => {
                        q4 = parse_f32_finite(next_tok()?, "q4", line_no)?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Q6 => {
                        q6 = parse_f32_finite(next_tok()?, "q6", line_no)?;
                        for _ in 1..spec.cols {
                            next_tok()?;
                        }
                    }
                    PropKind::Other => {
                        for _ in 0..spec.cols {
                            next_tok()?;
                        }
                    }
                }
            }

            if let Some(m) = row_mass {
                let key = sp_name_for_row.unwrap_or("A");
                if !species_masses_by_name.contains_key(key) {
                    if species_masses_by_name.len() >= MAX_SPECIES_COUNT {
                        bail!(
                            "line {line_no}: species mass metadata exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                        );
                    }
                    species_masses_by_name.insert(key.to_string(), m);
                }
            }
            if let Some(r) = row_radius {
                let key = sp_name_for_row.unwrap_or("A");
                if !species_radii_by_name.contains_key(key) {
                    if species_radii_by_name.len() >= MAX_SPECIES_COUNT {
                        bail!(
                            "line {line_no}: species radius metadata exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                        );
                    }
                    species_radii_by_name.insert(key.to_string(), r);
                }
            }

            positions.push(pos);
            velocities.push(vel);
            forces.push(frc);
            potential_energies.push(pe);
            if has_unwrapped_col {
                unwrapped_positions.push(unwrapped);
            }
            if has_local_count_col {
                local_counts.push(local_count);
            }
            if let Some(cids) = &mut cluster_ids {
                cids.push(cluster_id);
            }
            if has_psi4_col {
                psi4_vals.push(psi4);
            }
            if has_psi6_col {
                psi6_vals.push(psi6);
            }
            if has_q4_col {
                q4_vals.push(q4);
            }
            if has_q6_col {
                q6_vals.push(q6);
            }
            types.push(sp_id);
            orig_ids.push(oid);
        }

        let boundary = match pbc_flags {
            Some([true, _, _]) | Some([_, true, _]) => BoundaryMode::Periodic,
            _ => BoundaryMode::SoftWall,
        };

        let is_3d = match pbc_flags {
            Some([true, true, true]) => true,
            Some([true, true, false]) => false,
            _ => has_nonzero_z || lattice.is_some_and(|l| l[2] > 1.0 + 1e-4),
        };

        let box_size = if let Some(l) = lattice {
            [
                l[0].max(1e-3),
                l[1].max(1e-3),
                if is_3d { l[2].max(1e-3) } else { 0.0 },
            ]
        } else if !positions.is_empty() {
            let mut max_p = [10.0f32; 3];
            for p in &positions {
                max_p[0] = max_p[0].max(p[0].abs() + 2.0);
                max_p[1] = max_p[1].max(p[1].abs() + 2.0);
                max_p[2] = max_p[2].max(p[2].abs() + 2.0);
            }
            [max_p[0], max_p[1], if is_3d { max_p[2] } else { 0.0 }]
        } else {
            [100.0, 100.0, if is_3d { 100.0 } else { 0.0 }]
        };

        if !has_unwrapped_col {
            unwrapped_positions = positions.clone();
        }
        if !has_local_count_col {
            local_counts = vec![0.0; n_particles];
        }
        let step = step_val.unwrap_or(frames.len() as u64);
        let sim_time = time_val.unwrap_or(0.0);

        let order = if has_psi4_col || has_psi6_col || has_q4_col || has_q6_col {
            Some(OrderMetrics {
                per_particle_psi4: psi4_vals,
                per_particle_psi6: psi6_vals,
                per_particle_q4: q4_vals,
                per_particle_q6: q6_vals,
                ..OrderMetrics::default()
            })
        } else {
            None
        };

        let mut frame = ExtendedXyzFrame {
            snapshot: ParticleSnapshot {
                positions,
                velocities,
                forces,
                potential_energies,
                unwrapped_positions,
                types,
                orig_ids,
                local_counts,
                cluster_ids,
                step,
                sim_time,
                box_size,
                is_3d,
                boundary,
                species_names: Arc::from([]),
                species_masses: Arc::from([]),
                species_radii: Arc::from([]),
            },
            order,
            order_complete: false,
        };
        if let Some(ref mut ord) = frame.order {
            // Local magnitudes cannot reconstruct global phases. Read complete
            // metadata when present, otherwise recompute bounded legacy geometry.
            let mut scalars = [None; 11];
            for (key, value) in &kvs {
                if let Some(i) = [
                    "Psi4Global",
                    "Psi6Global",
                    "Q4Global",
                    "Q6Global",
                    "Psi4LocalMean",
                    "Psi6LocalMean",
                    "Q4LocalMean",
                    "Q6LocalMean",
                    "OrderCutoff",
                    "OrderQualifiedFraction",
                    "OrderMeanNeighbors",
                ]
                .iter()
                .position(|name| key.eq_ignore_ascii_case(name))
                {
                    scalars[i] = Some(parse_f32_finite(value, key, line_no)?);
                }
            }
            let all_scalars = scalars.iter().all(Option::is_some);
            frame.order_complete = all_scalars
                && if frame.snapshot.is_3d {
                    has_q4_col && has_q6_col
                } else {
                    has_psi4_col && has_psi6_col
                };
            let fallback = if all_scalars {
                OrderMetrics::default()
            } else if frame.snapshot.len() <= crate::pipeline::DEFAULT_MAX_HEAVY_PARTICLES {
                crate::order::compute_order_metrics(&frame.snapshot, None)
            } else {
                // Unknown values are excluded from replay histories and trusted caches.
                OrderMetrics {
                    psi4_global: f32::NAN,
                    psi6_global: f32::NAN,
                    q4_global: f32::NAN,
                    q6_global: f32::NAN,
                    psi4_local_mean: f32::NAN,
                    psi6_local_mean: f32::NAN,
                    q4_local_mean: f32::NAN,
                    q6_local_mean: f32::NAN,
                    cutoff_used: f32::NAN,
                    qualified_fraction: f32::NAN,
                    mean_neighbors: f32::NAN,
                    ..Default::default()
                }
            };
            ord.psi4_global = scalars[0].unwrap_or(fallback.psi4_global);
            ord.psi6_global = scalars[1].unwrap_or(fallback.psi6_global);
            ord.q4_global = scalars[2].unwrap_or(fallback.q4_global);
            ord.q6_global = scalars[3].unwrap_or(fallback.q6_global);
            ord.psi4_local_mean = scalars[4].unwrap_or(fallback.psi4_local_mean);
            ord.psi6_local_mean = scalars[5].unwrap_or(fallback.psi6_local_mean);
            ord.q4_local_mean = scalars[6].unwrap_or(fallback.q4_local_mean);
            ord.q6_local_mean = scalars[7].unwrap_or(fallback.q6_local_mean);
            ord.cutoff_used = scalars[8].unwrap_or(fallback.cutoff_used);
            ord.qualified_fraction = scalars[9].unwrap_or(fallback.qualified_fraction);
            ord.mean_neighbors = scalars[10].unwrap_or(fallback.mean_neighbors);
        }
        parsed_frame_bytes = parsed_frame_bytes.saturating_add(frame_payload_bytes);
        frames.push(frame);
    }

    if frames.is_empty() {
        bail!("Extended XYZ file contains no frames");
    }

    if species_names.is_empty() {
        species_names.push("A".to_string());
    }
    let final_species_bytes = frames
        .len()
        .saturating_mul(estimate_species_metadata_bytes(&species_names));
    let final_total_bytes = parsed_frame_bytes.saturating_add(final_species_bytes);
    if final_total_bytes > max_bytes {
        bail!(
            "estimated parsed trajectory memory ({final_total_bytes} bytes) exceeds budget of {max_bytes} bytes"
        );
    }
    let masses: Vec<f32> = species_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            species_masses_by_name
                .get(name)
                .copied()
                .or_else(|| positional_masses.get(i).copied())
                .unwrap_or(1.0)
        })
        .collect();
    let radii: Vec<f32> = species_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            species_radii_by_name
                .get(name)
                .copied()
                .or_else(|| positional_radii.get(i).copied())
                .unwrap_or(1.5)
        })
        .collect();
    let species_names: Arc<[String]> = Arc::from(species_names);
    let masses: Arc<[f32]> = Arc::from(masses);
    let radii: Arc<[f32]> = Arc::from(radii);
    for frame in &mut frames {
        frame.snapshot.species_names = Arc::clone(&species_names);
        frame.snapshot.species_masses = Arc::clone(&masses);
        frame.snapshot.species_radii = Arc::clone(&radii);
    }

    Ok(frames)
}

/// Reads a multi-frame Extended XYZ trajectory from a `BufRead` stream into `Vec<ParticleSnapshot>`.
pub fn read_extended_xyz_from_reader<R: BufRead>(reader: R) -> Result<Vec<ParticleSnapshot>> {
    read_extended_xyz_frames_from_reader(reader)
        .map(|frames| frames.into_iter().map(|f| f.snapshot).collect())
}

struct CappedReader<R> {
    inner: R,
    bytes_read: u64,
    max_bytes: u64,
}

impl<R> CappedReader<R> {
    fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            max_bytes,
        }
    }
}

impl<R: Read> Read for CappedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let remaining = self.max_bytes.saturating_sub(self.bytes_read);
        let to_read = (buf.len() as u64).min(remaining.saturating_add(1)) as usize;
        let n = self.inner.read(&mut buf[..to_read])?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        if self.bytes_read > self.max_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "trajectory stream exceeds maximum allowed size of {} bytes",
                    self.max_bytes
                ),
            ));
        }
        Ok(n)
    }
}

/// Reads a multi-frame OVITO-compatible Extended XYZ trajectory (plain or `.gz`) from `path`,
/// aborting if the uncompressed stream exceeds [`MAX_TRAJECTORY_BYTES`], the frame count exceeds
/// [`MAX_TRAJECTORY_FRAMES`], or the estimated parsed memory exceeds `max_bytes`.
pub fn read_extended_xyz_frames_with_budget(
    path: &Path,
    max_bytes: usize,
) -> Result<Vec<ExtendedXyzFrame>> {
    let (reader, compressed) = trajectory_reader(path, MAX_TRAJECTORY_BYTES)?;
    let kind = if compressed {
        "gzipped Extended XYZ"
    } else {
        "Extended XYZ"
    };
    read_extended_xyz_frames_from_reader_with_budget(reader, max_bytes)
        .with_context(|| format!("failed to parse {kind} file {}", path.display()))
}

pub(crate) fn trajectory_reader(path: &Path, max_bytes: u64) -> Result<(Box<dyn BufRead>, bool)> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut buffered = BufReader::new(file);
    let head = buffered
        .fill_buf()
        .with_context(|| format!("failed to read {}", path.display()))?;
    let has_gzip_magic = head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b;
    let has_gz_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));

    if has_gzip_magic || has_gz_ext {
        let decoder = MultiGzDecoder::new(buffered);
        let capped = CappedReader::new(decoder, max_bytes);
        Ok((Box::new(BufReader::new(capped)), true))
    } else {
        let capped = CappedReader::new(buffered, max_bytes);
        Ok((Box::new(BufReader::new(capped)), false))
    }
}

/// Reads a multi-frame OVITO-compatible Extended XYZ trajectory (plain or `.gz`) from `path`,
/// returning both `ParticleSnapshot`s and any parsed per-frame `OrderMetrics`.
pub fn read_extended_xyz_frames(path: &Path) -> Result<Vec<ExtendedXyzFrame>> {
    let default_budget = usize::try_from(MAX_TRAJECTORY_BYTES).unwrap_or(usize::MAX);
    read_extended_xyz_frames_with_budget(path, default_budget)
}

/// Reads a multi-frame OVITO-compatible Extended XYZ trajectory (plain or `.gz`) from `path`.
pub fn read_extended_xyz(path: &Path) -> Result<Vec<ParticleSnapshot>> {
    read_extended_xyz_frames(path).map(|frames| frames.into_iter().map(|f| f.snapshot).collect())
}

fn write_csv_file(
    path: &Path,
    comment_header: Option<&str>,
    write_body: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    if let Some(header) = comment_header {
        for line in header.lines() {
            if line.starts_with('#') {
                writeln!(w, "{line}")?;
            } else {
                writeln!(w, "# {line}")?;
            }
        }
    }
    write_body(&mut w)?;
    w.flush()?;
    Ok(())
}

/// Writes thermodynamic history CSV with an optional `#` comment header (provenance).
///
/// Per-species `<v^2>` columns use sanitized configured species names (`<name>_msqv`),
/// falling back to `species_{s}_msqv` when a name is missing or empty.
pub fn write_thermo_csv_with_header(
    path: &Path,
    history: &ThermoHistory,
    species_names: &[String],
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, pt) in history.points().iter().enumerate() {
        if !pt.time.is_finite() {
            bail!(
                "cannot export thermo CSV: non-finite time ({}) at sample {idx} (step {})",
                pt.time,
                pt.step
            );
        }
        for (name, v) in [
            ("kinetic_energy", pt.kinetic_energy),
            ("potential_energy", pt.potential_energy),
            ("total_energy", pt.total_energy),
            ("temperature", pt.temperature),
            ("msqv", pt.msqv),
            ("pressure", pt.pressure),
        ] {
            if !v.is_finite() {
                bail!(
                    "cannot export thermo CSV: non-finite {name} ({v}) at sample {idx} (step {})",
                    pt.step
                );
            }
        }
        for (s, &v) in pt.per_species_msqv.iter().enumerate() {
            if !v.is_finite() {
                bail!(
                    "cannot export thermo CSV: non-finite species_{s}_msqv ({v}) at sample {idx} (step {})",
                    pt.step
                );
            }
        }
    }

    write_csv_file(path, comment_header, |w| {
        let max_sp = history
            .points()
            .iter()
            .map(|p| p.per_species_msqv.len().max(p.per_species_counts.len()))
            .max()
            .unwrap_or(0);

        let sanitized_names: Vec<String> = (0..max_sp)
            .map(|s| {
                let fallback = format!("species_{s}");
                species_names
                    .get(s)
                    .map(|raw| sanitize_csv_header(raw, &fallback))
                    .unwrap_or(fallback)
            })
            .collect();

        write!(
            w,
            "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure"
        )?;
        for name in &sanitized_names {
            write!(w, ",{name}_msqv")?;
        }
        for name in &sanitized_names {
            write!(w, ",{name}_count")?;
        }
        writeln!(w)?;

        for pt in history.points() {
            write!(
                w,
                "{},{:.8},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                pt.step,
                pt.time,
                pt.kinetic_energy,
                pt.potential_energy,
                pt.total_energy,
                pt.temperature,
                pt.msqv,
                pt.pressure
            )?;
            for s in 0..max_sp {
                let v = pt.per_species_msqv.get(s).copied().unwrap_or(0.0);
                write!(w, ",{v:.6}")?;
            }
            for s in 0..max_sp {
                let c = pt.per_species_counts.get(s).copied().unwrap_or(0);
                write!(w, ",{c}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes thermodynamic time-series history to a CSV file.
///
/// Per-species `<v^2>` columns use sanitized configured species names (`<name>_msqv`),
/// falling back to `species_{s}_msqv` when a name is missing or empty.
pub fn write_thermo_csv(
    path: &Path,
    history: &ThermoHistory,
    species_names: &[String],
) -> Result<()> {
    write_thermo_csv_with_header(path, history, species_names, None)
}

/// Writes the speed histogram CSV with an optional `#` comment header.
pub fn write_velocity_histogram_csv_with_header(
    path: &Path,
    hist: &VelocityHistogram,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "speed_bin,density,maxwell_boltzmann")?;
        let rows = hist
            .bin_centers
            .len()
            .min(hist.densities.len())
            .min(hist.maxwell_boltzmann.len());
        for i in 0..rows {
            writeln!(
                w,
                "{:.6},{:.6},{:.6}",
                hist.bin_centers[i], hist.densities[i], hist.maxwell_boltzmann[i]
            )?;
        }
        Ok(())
    })
}

/// Writes speed distribution histogram and Maxwell-Boltzmann reference curve to CSV.
pub fn write_velocity_csv(path: &Path, hist: &VelocityHistogram) -> Result<()> {
    write_velocity_histogram_csv_with_header(path, hist, None)
}

/// Writes the RDF CSV with an optional `#` comment header.
pub fn write_rdf_csv_with_header(
    path: &Path,
    rdf: &RdfResult,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        write!(w, "r,total_gr")?;
        for (idx, (pair_name, _)) in rdf.pair_gr.iter().enumerate() {
            let fallback = format!("pair_{idx}");
            let header = sanitize_csv_header(pair_name, &fallback);
            write!(w, ",{header}")?;
        }
        writeln!(w)?;

        let rows = rdf.r_bins.len().min(rdf.total_gr.len());
        for i in 0..rows {
            write!(w, "{:.6},{:.6}", rdf.r_bins[i], rdf.total_gr[i])?;
            for (_, vals) in &rdf.pair_gr {
                let v = vals.get(i).copied().unwrap_or(0.0);
                write!(w, ",{v:.6}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes total and per-species-pair radial distribution functions `g(r)` to CSV.
pub fn write_rdf_csv(path: &Path, rdf: &RdfResult) -> Result<()> {
    write_rdf_csv_with_header(path, rdf, None)
}

/// Writes the MSD CSV with an optional `#` comment header.
///
/// Leading columns are `time,msd,diffusion_coeff`, followed by `<species>_msd` and
/// `<species>_diffusion_coeff` for each tracked species.
pub fn write_msd_csv_with_header(
    path: &Path,
    history: &[MsdPoint],
    species_names: &[String],
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, pt) in history.iter().enumerate() {
        ensure_finite_f64(pt.time, &format!("msd[{idx}].time"))?;
        ensure_finite_f32(pt.msd, &format!("msd[{idx}].msd"))?;
        ensure_finite_f32(pt.diffusion_coeff, &format!("msd[{idx}].diffusion_coeff"))?;
        for (s, &v) in pt.per_species_msd.iter().enumerate() {
            ensure_finite_f32(v, &format!("msd[{idx}].per_species_msd[{s}]"))?;
        }
        for (s, &v) in pt.per_species_diffusion.iter().enumerate() {
            ensure_finite_f32(v, &format!("msd[{idx}].per_species_diffusion[{s}]"))?;
        }
    }

    write_csv_file(path, comment_header, |w| {
        let max_sp = history
            .iter()
            .map(|p| p.per_species_msd.len().max(p.per_species_diffusion.len()))
            .max()
            .unwrap_or(0);

        write!(w, "time,msd,diffusion_coeff")?;
        for s in 0..max_sp {
            let fallback = format!("species_{s}");
            let name = species_names
                .get(s)
                .map(|raw| sanitize_csv_header(raw, &fallback))
                .unwrap_or(fallback);
            write!(w, ",{name}_msd,{name}_diffusion_coeff")?;
        }
        writeln!(w)?;

        for pt in history {
            write!(w, "{:.8},{:.6},{:.6}", pt.time, pt.msd, pt.diffusion_coeff)?;
            for s in 0..max_sp {
                let sp_msd = pt.per_species_msd.get(s).copied().unwrap_or(0.0);
                let sp_diff = pt.per_species_diffusion.get(s).copied().unwrap_or(0.0);
                write!(w, ",{sp_msd:.6},{sp_diff:.6}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes mean-squared displacement and Einstein self-diffusion history to CSV.
pub fn write_msd_csv(path: &Path, history: &[MsdPoint], species_names: &[String]) -> Result<()> {
    write_msd_csv_with_header(path, history, species_names, None)
}

/// Writes MIC-detected bonds CSV with an optional `#` comment header.
pub fn write_bonds_csv_with_header(
    path: &Path,
    analysis: &BondAnalysis,
    comment_header: Option<&str>,
) -> Result<()> {
    for (idx, bond) in analysis.bonds.iter().enumerate() {
        ensure_finite_f32(bond.length, &format!("bonds[{idx}].length"))?;
    }
    write_csv_file(path, comment_header, |w| {
        writeln!(
            w,
            "atom_a,atom_b,orig_id_a,orig_id_b,species_a,species_b,pair,length,style,wraps_periodic"
        )?;
        for bond in &analysis.bonds {
            let style = format!("{:?}", bond.kind).to_ascii_lowercase();
            writeln!(
                w,
                "{},{},{},{},{},{},{},{:.6},{},{}",
                bond.a,
                bond.b,
                bond.orig_id_a,
                bond.orig_id_b,
                format_csv_field(&bond.species_a),
                format_csv_field(&bond.species_b),
                format_csv_field(&bond.pair),
                bond.length,
                style,
                bond.wraps_periodic
            )?;
        }
        Ok(())
    })
}

/// Writes MIC-detected bonds to CSV.
pub fn write_bonds_csv(path: &Path, analysis: &BondAnalysis) -> Result<()> {
    write_bonds_csv_with_header(path, analysis, None)
}

/// Writes the global order-parameter history CSV with an optional `#` comment header.
pub fn write_order_history_csv_with_header(
    path: &Path,
    history: &[[f64; 2]],
    is_3d: bool,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        let col = if is_3d { "q6" } else { "psi6" };
        writeln!(w, "time,{col}")?;
        for &[t, val] in history {
            writeln!(w, "{t:.8},{val:.6}")?;
        }
        Ok(())
    })
}

/// Writes global order parameter time-series (`psi6` in 2D, `q6` in 3D) to CSV.
pub fn write_order_history_csv(path: &Path, history: &[[f64; 2]], is_3d: bool) -> Result<()> {
    write_order_history_csv_with_header(path, history, is_3d, None)
}

/// Writes the structure-factor CSV with an optional `#` comment header.
pub fn write_structure_factor_csv_with_header(
    path: &Path,
    sq: &StructureFactor,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "q,s_q")?;
        let rows = sq.q.len().min(sq.s.len());
        for i in 0..rows {
            writeln!(w, "{:.6},{:.6}", sq.q[i], sq.s[i])?;
        }
        Ok(())
    })
}

/// Writes static structure factor `S(q)` to CSV.
pub fn write_structure_factor_csv(path: &Path, sq: &StructureFactor) -> Result<()> {
    write_structure_factor_csv_with_header(path, sq, None)
}

/// Writes one or more pair-resolved materials morphology slab tables to CSV with an optional `#`
/// comment header. Snapshot metadata and contact observables are repeated per slab so that a
/// filtered row still identifies the measurement. Undefined values are empty.
pub fn write_materials_pairs_csv_with_header(
    path: &Path,
    morphologies: &[crate::MaterialMorphology],
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |out| {
        writeln!(out, "step,time_reduced,dimensions,boundary,species_a_id,species_a,species_b_id,species_b,strict_cutoff_reduced_length,count_a,count_b,unique_pairs,coordination_a_to_b,coordination_b_to_a,aggregate_count,largest_aggregate,slab_overlap,axis,slabs,slab_index,lower_reduced_length,upper_reduced_length,slab_count_a,slab_count_b")?;
        for m in morphologies {
            let a = format_csv_field(&m.species_a_name);
            let b = format_csv_field(&m.species_b_name);
            let coordination_a = m.coordination_a.map(|v| v.to_string()).unwrap_or_default();
            let coordination_b = m.coordination_b.map(|v| v.to_string()).unwrap_or_default();
            let components = m.aggregate_count.map(|v| v.to_string()).unwrap_or_default();
            let largest = m
                .largest_aggregate
                .map(|v| v.to_string())
                .unwrap_or_default();
            let overlap = m.overlap.map(|v| v.to_string()).unwrap_or_default();
            let axis = ["x", "y", "z"][m.options.axis];
            let width = m.axis_length / m.options.bins as f64;
            for (i, (na, nb)) in m.bins_a.iter().zip(&m.bins_b).enumerate() {
                let low = m.axis_min + i as f64 * width;
                let high = m.axis_min + (i + 1) as f64 * width;
                writeln!(out, "{},{},{},{:?},{},{a},{},{b},{},{},{},{},{coordination_a},{coordination_b},{components},{largest},{overlap},{axis},{},{i},{low},{high},{na},{nb}",
                    m.step, m.sim_time, m.dimensions, m.boundary, m.options.species_a, m.options.species_b,
                    m.options.cutoff, m.count_a, m.count_b, m.pair_count, m.options.bins)?;
            }
        }
        Ok(())
    })
}

/// Writes pair-resolved materials morphology slab table CSV with an optional `#` comment header.
/// Snapshot metadata and contact observables are repeated per slab so that a filtered row still
/// identifies the measurement. Undefined values are empty.
pub fn write_materials_csv_with_header(
    path: &Path,
    m: &crate::MaterialMorphology,
    comment_header: Option<&str>,
) -> Result<()> {
    write_materials_pairs_csv_with_header(path, std::slice::from_ref(m), comment_header)
}

/// Writes one row per slab. Snapshot metadata and contact observables are repeated
/// so that a filtered row still identifies the measurement. Undefined values are empty.
pub fn write_materials_csv(path: &Path, m: &crate::MaterialMorphology) -> Result<()> {
    write_materials_csv_with_header(path, m, None)
}

/// Writes the density-profile CSV with an optional `#` comment header.
pub fn write_density_profile_csv_with_header(
    path: &Path,
    profile: &DensityProfile,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        write!(w, "position,total_density")?;
        for (idx, (sp_name, _)) in profile.per_species.iter().enumerate() {
            let fallback = format!("species_{idx}");
            let header = sanitize_csv_header(sp_name, &fallback);
            write!(w, ",{header}")?;
        }
        writeln!(w)?;

        let rows = profile.centers.len().min(profile.total.len());
        for i in 0..rows {
            write!(w, "{:.6},{:.6}", profile.centers[i], profile.total[i])?;
            for (_, vals) in &profile.per_species {
                let v = vals.get(i).copied().unwrap_or(0.0);
                write!(w, ",{v:.6}")?;
            }
            writeln!(w)?;
        }
        Ok(())
    })
}

/// Writes slab density profile `rho(x)` (total and per-species) to CSV.
pub fn write_density_profile_csv(path: &Path, profile: &DensityProfile) -> Result<()> {
    write_density_profile_csv_with_header(path, profile, None)
}

/// Writes the per-particle cluster CSV with an optional `#` comment header.
pub fn write_clusters_csv_with_header(
    path: &Path,
    result: &ClusterResult,
    comment_header: Option<&str>,
) -> Result<()> {
    write_csv_file(path, comment_header, |w| {
        writeln!(w, "orig_id,cluster_id,cluster_size")?;
        for (orig_id, &cluster_id) in result.assignments_by_orig_id.iter().enumerate() {
            let size = if cluster_id >= 0 {
                result.sizes.get(cluster_id as usize).copied().unwrap_or(0)
            } else {
                0
            };
            writeln!(w, "{orig_id},{cluster_id},{size}")?;
        }
        Ok(())
    })
}

/// Writes per-particle DBSCAN cluster assignments (`orig_id,cluster_id,cluster_size`) to CSV.
pub fn write_clusters_csv(path: &Path, result: &ClusterResult) -> Result<()> {
    write_clusters_csv_with_header(path, result, None)
}

/// Writes a pre-validated serializable JSON payload cleanly formatted to `path`.
pub(crate) fn write_json_pretty<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut w, value)?;
    writeln!(w)?;
    w.flush()?;
    Ok(())
}

/// Writes an arbitrary JSON summary report cleanly formatted to `path`.
pub fn write_summary_json(path: &Path, summary: &serde_json::Value) -> Result<()> {
    validate_json_value(summary, "", None)?;
    write_json_pretty(path, summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_snapshot(
        step: u64,
        sim_time: f64,
        is_3d: bool,
        boundary: BoundaryMode,
    ) -> ParticleSnapshot {
        ParticleSnapshot {
            positions: vec![
                [1.25, 2.5, if is_3d { 3.75 } else { 0.0 }],
                [4.0, 5.5, if is_3d { 6.25 } else { 0.0 }],
            ],
            velocities: vec![
                [0.1, -0.2, if is_3d { 0.3 } else { 0.0 }],
                [-0.4, 0.5, if is_3d { -0.6 } else { 0.0 }],
            ],
            forces: vec![
                [1.0, -1.0, if is_3d { 0.5 } else { 0.0 }],
                [-1.0, 1.0, if is_3d { -0.5 } else { 0.0 }],
            ],
            potential_energies: vec![-0.5, -0.5],
            unwrapped_positions: vec![
                [1.25, 2.5, if is_3d { 3.75 } else { 0.0 }],
                [4.0, 5.5, if is_3d { 6.25 } else { 0.0 }],
            ],
            types: vec![0, 1],
            orig_ids: vec![10, 20],
            local_counts: vec![0.0, 0.0],
            cluster_ids: None,
            step,
            sim_time,
            box_size: [20.0, 25.0, if is_3d { 30.0 } else { 0.0 }],
            is_3d,
            boundary,
            species_names: vec!["Ar".to_string(), "Ne".to_string()].into(),
            species_masses: vec![1.0, 1.0].into(),
            species_radii: vec![1.5, 1.5].into(),
        }
    }

    #[test]
    fn round_trip_gzipped_members() {
        let cfg = SimulationConfig::default();
        let frames = [
            sample_snapshot(0, 0.0, false, BoundaryMode::Periodic),
            sample_snapshot(50, 0.125, false, BoundaryMode::Periodic),
        ];
        let path =
            std::env::temp_dir().join(format!("hive_multiframe_{}.xyz.gz", std::process::id()));
        write_extended_xyz_trajectory(&path, &frames, &cfg).unwrap();
        assert!(fs::read(&path).unwrap().starts_with(&[0x1f, 0x8b]));
        let data = read_extended_xyz(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[1].step, 50);
    }

    #[test]
    fn round_trip_multiframe_3d_periodic_trajectory() {
        let cfg = SimulationConfig::default();
        let f0 = sample_snapshot(0, 0.0, true, BoundaryMode::Periodic);
        let f1 = sample_snapshot(50, 0.125, true, BoundaryMode::Periodic);
        let tmp = std::env::temp_dir().join("hive_analytics_extxyz_rt_3d.xyz");
        write_extended_xyz_trajectory(&tmp, &[f0.clone(), f1.clone()], &cfg)
            .expect("write trajectory");

        let parsed = read_extended_xyz(&tmp).expect("read trajectory");
        let _ = fs::remove_file(&tmp);

        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].step, 0);
        assert!((parsed[0].sim_time - 0.0).abs() < 1e-6);
        assert_eq!(parsed[1].step, 50);
        assert!((parsed[1].sim_time - 0.125).abs() < 1e-6);
        assert!(parsed[0].is_3d);
        assert_eq!(parsed[0].boundary, BoundaryMode::Periodic);
        assert_eq!(parsed[0].box_size, [20.0, 25.0, 30.0]);
        assert_eq!(parsed[0].species_names.as_ref(), &["Ar", "Ne"]);
        assert_eq!(parsed[0].types, vec![0, 1]);
        assert_eq!(parsed[0].orig_ids, vec![10, 20]);
        for i in 0..2 {
            for k in 0..3 {
                assert!((parsed[0].positions[i][k] - f0.positions[i][k]).abs() < 1e-5);
                assert!((parsed[0].velocities[i][k] - f0.velocities[i][k]).abs() < 1e-5);
                assert!((parsed[0].forces[i][k] - f0.forces[i][k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn round_trip_2d_softwall_trajectory() {
        let cfg = SimulationConfig::default();
        let f0 = sample_snapshot(10, 0.02, false, BoundaryMode::SoftWall);
        let tmp = std::env::temp_dir().join("hive_analytics_extxyz_rt_2d.xyz");
        write_extended_xyz(&tmp, &f0, &cfg, None, None, false).expect("write 2d frame");

        let parsed = read_extended_xyz(&tmp).expect("read 2d frame");
        let _ = fs::remove_file(&tmp);

        assert_eq!(parsed.len(), 1);
        assert!(!parsed[0].is_3d);
        assert_eq!(parsed[0].boundary, BoundaryMode::SoftWall);
        assert_eq!(parsed[0].box_size, [20.0, 25.0, 0.0]);
    }

    #[test]
    fn missing_velocity_and_force_columns_default_to_zero() {
        let data = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:pos:R:3 Step=5 Time=0.5
O 1.0 2.0 3.0
H 4.0 5.0 6.0
";
        let frames = read_extended_xyz_from_reader(Cursor::new(data)).expect("parse minimal xyz");
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert_eq!(f.len(), 2);
        assert_eq!(f.step, 5);
        assert_eq!(f.velocities, vec![[0.0; 3], [0.0; 3]]);
        assert_eq!(f.forces, vec![[0.0; 3], [0.0; 3]]);
        assert_eq!(f.orig_ids, vec![0, 1]);
        assert_eq!(f.species_names.as_ref(), &["O", "H"]);
    }

    #[test]
    fn rejects_truncated_or_malformed_xyz() {
        let truncated = "\
3
Lattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3
A 1.0 2.0 3.0
A 4.0 5.0 6.0
";
        assert!(read_extended_xyz_from_reader(Cursor::new(truncated)).is_err());

        let bad_count = "not_a_number\nProperties=species:S:1:pos:R:3\n";
        assert!(read_extended_xyz_from_reader(Cursor::new(bad_count)).is_err());

        let empty = "   \n  \n";
        assert!(read_extended_xyz_from_reader(Cursor::new(empty)).is_err());

        // A hostile particle count must be rejected before it sizes any allocation.
        let huge_count = "99999999999999\nProperties=species:S:1:pos:R:3\n";
        let err = read_extended_xyz_from_reader(Cursor::new(huge_count)).unwrap_err();
        assert!(err.to_string().contains("exceeds the maximum"), "{err:#}");

        let bad_float = "\
1
Properties=species:S:1:pos:R:3
A 1.0 NaN 3.0
";
        assert!(read_extended_xyz_from_reader(Cursor::new(bad_float)).is_err());
    }

    #[test]
    fn round_trip_oled_host_guest_preserves_unwrapped_counts_clusters_and_temperature() {
        let yaml = include_str!("../../../presets/18_oled_host_guest.yml");
        let cfg = hive_core::parse_yaml_config(yaml).expect("parse 18_oled_host_guest.yml");
        assert_eq!(cfg.particles.len(), 2);
        assert_eq!(cfg.particles[0].name, "Host");
        assert!((cfg.particles[0].def.mass - 1.0).abs() < 1e-6);
        assert_eq!(cfg.particles[1].name, "Guest");
        assert!((cfg.particles[1].def.mass - 1.2).abs() < 1e-6);

        let make_frame = |step: u64, sim_time: f64, shift: f32| ParticleSnapshot {
            positions: vec![
                [0.5, 1.0, 2.0],
                [9.5, 8.5, 7.5],
                [3.0, 4.0, 5.0],
                [6.0, 7.0, 8.0],
            ],
            velocities: vec![
                [0.8, -0.4, 0.2],
                [-1.1, 0.9, -0.6],
                [0.3, 0.7, -0.5],
                [-0.6, -0.3, 1.2],
            ],
            forces: vec![[0.1, 0.0, -0.1]; 4],
            potential_energies: vec![-1.2, -0.8, -1.5, -0.9],
            // Deliberately cross periodic boundaries (box = 10x10x10).
            unwrapped_positions: vec![
                [10.5 + shift, -9.0, 22.0],
                [-10.5, 18.5 + shift, -2.5],
                [3.0, 14.0 + shift, 5.0],
                [16.0, 7.0, 18.0 + shift],
            ],
            // Put Guest (type 1) first to verify name-based metadata mapping is order-independent.
            types: vec![1, 0, 1, 0],
            orig_ids: vec![0, 1, 2, 3],
            local_counts: vec![5.0, 8.0, 4.0, 7.0],
            cluster_ids: Some(vec![0, 1, 0, u32::MAX]),
            step,
            sim_time,
            box_size: [10.0, 10.0, 10.0],
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["Host".to_string(), "Guest".to_string()].into(),
            species_masses: vec![1.0, 1.2].into(),
            species_radii: vec![0.53, 0.60].into(),
        };

        let frames = vec![make_frame(0, 0.0, 0.0), make_frame(50, 0.2, 1.5)];
        let tmp = std::env::temp_dir().join(format!(
            "hive_analytics_oled_rt_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        write_extended_xyz_trajectory(&tmp, &frames, &cfg).expect("write oled trajectory");
        let parsed = read_extended_xyz(&tmp).expect("read oled trajectory");
        let _ = fs::remove_file(&tmp);

        assert_eq!(parsed.len(), 2);
        let fallback_cfg = SimulationConfig::default();
        for (orig, rt) in frames.iter().zip(&parsed) {
            for i in 0..orig.len() {
                for k in 0..3 {
                    assert!(
                        (rt.unwrapped_positions[i][k] - orig.unwrapped_positions[i][k]).abs()
                            < 1e-4,
                        "unwrapped_pos mismatch at particle {i} axis {k}"
                    );
                }
                assert!(
                    (rt.local_counts[i] - orig.local_counts[i]).abs() < 1e-4,
                    "local_count mismatch at particle {i}"
                );
            }
            assert_eq!(rt.cluster_ids, orig.cluster_ids);

            // Verify species masses & radii are mapped by species name accurately.
            let guest_idx = rt
                .species_names
                .iter()
                .position(|n| n == "Guest")
                .expect("Guest species");
            let host_idx = rt
                .species_names
                .iter()
                .position(|n| n == "Host")
                .expect("Host species");
            assert!((rt.species_masses[guest_idx] - 1.2).abs() < 1e-5);
            assert!((rt.species_masses[host_idx] - 1.0).abs() < 1e-5);
            assert!((rt.species_radii[guest_idx] - 0.60).abs() < 1e-5);
            assert!((rt.species_radii[host_idx] - 0.53).abs() < 1e-5);

            // Per-frame temperature must match without needing the original YAML config.
            let orig_t = crate::thermo::compute_thermo(orig, &cfg, 0.0).temperature;
            let rt_t = crate::thermo::compute_thermo(rt, &fallback_cfg, 0.0).temperature;
            assert!(
                (rt_t - orig_t).abs() < 1e-4,
                "temperature mismatch: orig={orig_t}, rt={rt_t}"
            );
        }
    }

    #[test]
    fn global_order_roundtrips_independently_of_local_magnitudes_and_row_order() {
        let mut snap = sample_snapshot(0, 0.0, true, BoundaryMode::Periodic);
        let cfg = SimulationConfig::default();
        snap.orig_ids = vec![20, 10];
        let ord = OrderMetrics {
            cutoff_used: 1.7,
            qualified_fraction: 0.8,
            mean_neighbors: 5.5,
            q4_local_mean: 0.75,
            q6_local_mean: 0.95,
            q4_global: 0.12,
            q6_global: 0.23,
            per_particle_q4: vec![0.7, 0.8],
            per_particle_q6: vec![0.9, 1.0],
            ..Default::default()
        };
        let path =
            std::env::temp_dir().join(format!("hive_global_order_{}.xyz", std::process::id()));
        write_extended_xyz(&path, &snap, &cfg, Some(&ord), None, false).unwrap();
        let parsed = read_extended_xyz_frames(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let got = parsed[0].order.as_ref().unwrap();
        assert_eq!(parsed[0].snapshot.orig_ids, vec![10, 20]);
        assert_eq!(got.per_particle_q6, vec![1.0, 0.9]);
        assert!(parsed[0].order_complete);
        assert_eq!(got.cutoff_used, ord.cutoff_used);
        assert_eq!(got.qualified_fraction, ord.qualified_fraction);
        assert_eq!(got.mean_neighbors, ord.mean_neighbors);
        assert_eq!(got.q6_local_mean, ord.q6_local_mean);
        assert_eq!(got.q4_global, ord.q4_global);
        assert_eq!(got.q6_global, ord.q6_global);
    }

    #[test]
    fn parses_order_mass_and_radius_columns() {
        let data = "\
2
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:mass:R:1:radius:R:1:psi4:R:1:psi6:R:1 Step=10 Time=0.25
A 1.0 2.0 0.0 2.5 0.75 0.40 0.80
B 4.0 5.0 0.0 3.5 1.25 0.60 0.90
";
        let frames =
            read_extended_xyz_frames_from_reader(Cursor::new(data)).expect("parse order/mass xyz");
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert_eq!(f.snapshot.species_names.as_ref(), &["A", "B"]);
        assert!((f.snapshot.species_masses[0] - 2.5).abs() < 1e-5);
        assert!((f.snapshot.species_masses[1] - 3.5).abs() < 1e-5);
        assert!((f.snapshot.species_radii[0] - 0.75).abs() < 1e-5);
        assert!((f.snapshot.species_radii[1] - 1.25).abs() < 1e-5);
        let ord = f.order.as_ref().expect("parsed order metrics");
        assert_eq!(ord.per_particle_psi4, vec![0.40, 0.60]);
        assert_eq!(ord.per_particle_psi6, vec![0.80, 0.90]);
        assert!(!f.order_complete);
        assert_eq!(ord.psi4_global, 0.0);

        assert_eq!(ord.psi6_global, 0.0);
    }

    #[test]
    fn reads_all_gallery_gzipped_trajectories_and_rejects_oversized_gzip() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let frames_dir = manifest_dir.join("../../docs/phase-gallery/frames");
        for name in [
            "argon-film.xyz.gz",
            "colloid-demixing.xyz.gz",
            "ionic-film.xyz.gz",
            "silicon-cycle.xyz.gz",
        ] {
            let path = frames_dir.join(name);
            let frames = read_extended_xyz(&path)
                .unwrap_or_else(|e| panic!("failed to load gallery trajectory {name}: {e:#}"));
            assert!(!frames.is_empty(), "{name} should have at least one frame");
            assert!(
                !frames[0].is_empty(),
                "{name} frame 0 should have particles"
            );
        }

        // Write a gzipped payload whose decompressed size exceeds MAX_TRAJECTORY_BYTES.
        let bomb_path = std::env::temp_dir().join(format!(
            "hive_analytics_gz_bomb_{}_{}.xyz.gz",
            std::process::id(),
            line!()
        ));
        {
            let file = File::create(&bomb_path).expect("create gz bomb");
            let mut enc = flate2::write::GzEncoder::new(file, flate2::Compression::fast());
            let chunk = vec![b' '; 1024 * 1024];
            let mib_count = (MAX_TRAJECTORY_BYTES / (1024 * 1024)) + 2;
            for _ in 0..mib_count {
                enc.write_all(&chunk).expect("write bomb chunk");
            }
            enc.finish().expect("finish gz bomb");
        }
        let err = read_extended_xyz(&bomb_path).expect_err("oversized gzip must be rejected");
        let _ = fs::remove_file(&bomb_path);
        assert!(
            format!("{err:#}").contains("exceeds maximum allowed size"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn enforces_max_species_count_boundary_and_shares_metadata_via_arc() {
        // Exactly MAX_SPECIES_COUNT (256) distinct species across 2 frames must succeed and share Arc.
        let mut ok_data = String::new();
        for frame_idx in 0..2 {
            ok_data.push_str(&format!("{MAX_SPECIES_COUNT}\n"));
            ok_data.push_str(&format!(
                "Properties=species:S:1:pos:R:3 Step={frame_idx} Time={frame_idx}.0\n"
            ));
            for s in 0..MAX_SPECIES_COUNT {
                ok_data.push_str(&format!("S{s} 0.0 0.0 0.0\n"));
            }
        }
        let frames = read_extended_xyz_frames_from_reader(Cursor::new(&ok_data))
            .expect("256 distinct species must succeed");
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].snapshot.species_names.len(), MAX_SPECIES_COUNT);
        assert!(Arc::ptr_eq(
            &frames[0].snapshot.species_names,
            &frames[1].snapshot.species_names
        ));
        assert!(Arc::ptr_eq(
            &frames[0].snapshot.species_masses,
            &frames[1].snapshot.species_masses
        ));
        assert!(Arc::ptr_eq(
            &frames[0].snapshot.species_radii,
            &frames[1].snapshot.species_radii
        ));

        // 257th distinct species must fail cleanly with line context.
        let mut too_many = String::new();
        let count = MAX_SPECIES_COUNT + 1;
        too_many.push_str(&format!("{count}\nProperties=species:S:1:pos:R:3\n"));
        for s in 0..count {
            too_many.push_str(&format!("S{s} 0.0 0.0 0.0\n"));
        }
        let err = read_extended_xyz_frames_from_reader(Cursor::new(&too_many))
            .expect_err("257 distinct species must fail");
        let msg = format!("{err:#}");
        assert!(
            msg.contains(&format!("line {}", 2 + count)),
            "expected line context in error: {msg}"
        );
        assert!(
            msg.contains("exceeds the maximum allowed"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn enforces_max_species_count_on_header_metadata() {
        // 256 named entries repeated across two frames must succeed.
        let named_ok: String = (0..MAX_SPECIES_COUNT)
            .map(|i| format!("S{i}:1.5"))
            .collect::<Vec<_>>()
            .join(" ");
        let frame_ok = format!(
            "1\nProperties=species:S:1:pos:R:3 SpeciesMasses=\"{named_ok}\" SpeciesRadii=\"{named_ok}\"\nS0 0.0 0.0 0.0\n"
        );
        let two_frames = format!("{frame_ok}{frame_ok}");
        let frames = read_extended_xyz_frames_from_reader(Cursor::new(&two_frames))
            .expect("256 named metadata entries must succeed");
        assert_eq!(frames.len(), 2);

        // 257th named entry in SpeciesMasses must fail cleanly with line context.
        let named_over = format!("{named_ok} S{MAX_SPECIES_COUNT}:1.5");
        let bad_named = format!(
            "1\nProperties=species:S:1:pos:R:3 SpeciesMasses=\"{named_over}\"\nS0 0.0 0.0 0.0\n"
        );
        let err = read_extended_xyz_frames_from_reader(Cursor::new(&bad_named))
            .expect_err("257 named SpeciesMasses entries must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("line 2"), "expected line 2 context: {msg}");
        assert!(msg.contains("SpeciesMasses"), "expected field name: {msg}");

        // 256 positional entries succeed, 257th fails.
        let pos_ok = vec!["1.25"; MAX_SPECIES_COUNT].join(" ");
        let ok_positional = format!(
            "1\nProperties=species:S:1:pos:R:3 SpeciesRadii=\"{pos_ok}\"\nS0 0.0 0.0 0.0\n"
        );
        read_extended_xyz_frames_from_reader(Cursor::new(&ok_positional))
            .expect("256 positional metadata entries must succeed");

        let pos_over = vec!["1.25"; MAX_SPECIES_COUNT + 1].join(" ");
        let bad_positional = format!(
            "1\nProperties=species:S:1:pos:R:3 SpeciesRadii=\"{pos_over}\"\nS0 0.0 0.0 0.0\n"
        );
        let err = read_extended_xyz_frames_from_reader(Cursor::new(&bad_positional))
            .expect_err("257 positional SpeciesRadii entries must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("line 2"), "expected line 2 context: {msg}");
        assert!(msg.contains("SpeciesRadii"), "expected field name: {msg}");
    }

    #[test]
    fn enforces_frame_and_cumulative_particle_limits() {
        // Exact frame limit with trailing blank lines succeeds; one more frame fails.
        let ok_frames = "0\nProperties=species:S:1:pos:R:3\n".repeat(3) + "\n\n";
        let parsed = read_extended_xyz_frames_from_reader_with_limits(
            Cursor::new(&ok_frames),
            3,
            10,
            usize::MAX,
        )
        .expect("exact frame limit must succeed");
        assert_eq!(parsed.len(), 3);

        let too_many_frames = "0\nProperties=species:S:1:pos:R:3\n".repeat(4);
        let err = read_extended_xyz_frames_from_reader_with_limits(
            Cursor::new(&too_many_frames),
            3,
            10,
            usize::MAX,
        )
        .expect_err("exceeding max_frames must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("line 7"), "expected line 7 context: {msg}");
        assert!(
            msg.contains("trajectory frame count exceeds the maximum allowed"),
            "unexpected error: {msg}"
        );

        // Exceeding MAX_TRAJECTORY_FRAMES via the public reader fails cleanly.
        let over_public_frames = "0\n\n".repeat(MAX_TRAJECTORY_FRAMES + 1);
        let err = read_extended_xyz_frames_from_reader(Cursor::new(&over_public_frames))
            .expect_err("exceeding MAX_TRAJECTORY_FRAMES must fail");
        assert!(
            format!("{err:#}").contains("trajectory frame count exceeds the maximum allowed"),
            "unexpected error: {err:#}"
        );

        // Cumulative particle budget: 2 + 2 = 4 succeeds; adding another frame with 1 particle fails
        // before reading or allocating particle vectors.
        let frame_two = "2\nProperties=species:S:1:pos:R:3\nA 0 0 0\nA 1 0 0\n";
        let ok_particles = format!("{frame_two}{frame_two}");
        let parsed = read_extended_xyz_frames_from_reader_with_limits(
            Cursor::new(&ok_particles),
            10,
            4,
            usize::MAX,
        )
        .expect("exact cumulative particle budget must succeed");
        assert_eq!(parsed.len(), 2);

        let over_particles = format!("{frame_two}{frame_two}1\n");
        let err = read_extended_xyz_frames_from_reader_with_limits(
            Cursor::new(&over_particles),
            10,
            4,
            usize::MAX,
        )
        .expect_err("exceeding cumulative particle budget must fail");
        let msg = format!("{err:#}");
        assert!(msg.contains("line 9"), "expected line 9 context: {msg}");
        assert!(
            msg.contains("cumulative particle count 5 exceeds the maximum allowed (4)"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn rejects_quadratic_distinct_species_payload_without_oom() {
        let mut payload = String::new();
        for i in 0..20_000 {
            payload.push_str(&format!(
                "1\nProperties=species:S:1:pos:R:3\nS{i} 0.0 0.0 0.0\n"
            ));
        }
        let err = read_extended_xyz_from_reader(Cursor::new(&payload))
            .expect_err("20000 distinct species payload must return Err");
        assert!(
            format!("{err:#}").contains("distinct species count exceeds the maximum allowed"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn parses_large_multiframe_extended_xyz_fixture_with_mass_and_radius() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let n_frames = 20usize;
        let n_particles = 1000usize;
        let mut buf = String::with_capacity(n_frames * n_particles * 96);
        for f in 0..n_frames {
            writeln!(buf, "{n_particles}").unwrap();
            writeln!(
                buf,
                "Lattice=\"40 0 0 0 40 0 0 0 40\" pbc=\"T T T\" Properties=species:S:1:pos:R:3:velo:R:3:mass:R:1:radius:R:1 Step={} Time={:.3}",
                f * 10,
                f as f64 * 0.1
            )
            .unwrap();
            for i in 0..n_particles {
                let sp = if i % 2 == 0 { "A" } else { "B" };
                let mass = if i % 2 == 0 { 1.5 } else { 2.5 };
                let radius = if i % 2 == 0 { 0.8 } else { 1.2 };
                writeln!(
                    buf,
                    "{sp} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3} {mass} {radius}",
                    (i % 40) as f32 + 0.1 * f as f32,
                    ((i / 40) % 40) as f32,
                    (i / 1600) as f32 + 0.5,
                    0.5,
                    -0.25,
                    0.125,
                )
                .unwrap();
            }
        }

        let start = Instant::now();
        let frames = read_extended_xyz_frames_from_reader(Cursor::new(buf.as_bytes()))
            .expect("parse multi-frame fixture");
        let elapsed = start.elapsed();

        assert_eq!(frames.len(), n_frames);
        assert_eq!(frames[0].snapshot.len(), n_particles);
        assert_eq!(frames[0].snapshot.species_names.as_ref(), &["A", "B"]);
        assert!((frames[0].snapshot.species_masses[0] - 1.5).abs() < 1e-5);
        assert!((frames[0].snapshot.species_masses[1] - 2.5).abs() < 1e-5);
        assert!((frames[0].snapshot.species_radii[0] - 0.8).abs() < 1e-5);
        assert!((frames[0].snapshot.species_radii[1] - 1.2).abs() < 1e-5);
        assert!(
            elapsed.as_secs() < 10,
            "multi-frame parse took unexpectedly long: {elapsed:?}"
        );
    }

    #[test]
    fn rejects_overflowing_and_oversized_extxyz_property_columns() {
        // Explicit 64-bit u64::MAX literal (also reproduces usize::MAX overflow on 64-bit targets).
        let literal_overflow = "1\nProperties=x:R:18446744073709551615:pos:R:3\n0 0\n";
        let err = read_extended_xyz_frames_from_reader(Cursor::new(literal_overflow))
            .expect_err("overflowing Properties column count must return Err, not panic");
        assert!(
            !err.to_string().is_empty(),
            "expected non-empty error message"
        );

        // Platform-independent usize::MAX overflow.
        let usize_max_overflow = format!("1\nProperties=x:R:{}:pos:R:3\n0 0\n", usize::MAX);
        let err = read_extended_xyz_frames_from_reader(Cursor::new(usize_max_overflow))
            .expect_err("usize::MAX Properties column count must return Err");
        assert!(
            err.to_string().contains("exceeds the maximum allowed"),
            "unexpected error: {err:#}"
        );

        // Multi-property cumulative sum overflow where each property is below usize::MAX.
        let half_plus = (usize::MAX / 2) + 2;
        let multi_overflow =
            format!("1\nProperties=a:R:{half_plus}:b:R:{half_plus}:pos:R:3\n0 0 0\n");
        let err = read_extended_xyz_frames_from_reader(Cursor::new(multi_overflow))
            .expect_err("multi-property sum overflow must return Err");
        assert!(
            err.to_string().contains("exceeds the maximum allowed"),
            "unexpected error: {err:#}"
        );

        // Cumulative sum exceeding MAX_EXTXYZ_COLUMNS while each individual property is within cap.
        let half_cap = (MAX_EXTXYZ_COLUMNS / 2) + 1;
        let cumulative_over_cap = format!("1\nProperties=a:R:{half_cap}:b:R:{half_cap}\n0\n");
        let err = read_extended_xyz_frames_from_reader(Cursor::new(cumulative_over_cap))
            .expect_err("cumulative column count above MAX_EXTXYZ_COLUMNS must return Err");
        assert!(
            err.to_string().contains("exceeds the maximum allowed"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn extxyz_limits_descriptor_fields_and_ignores_trailing_row_tokens() {
        let many = "extra:R:1:".repeat(MAX_EXTXYZ_COLUMNS);
        let input = format!("1\nProperties={many}pos:R:3\n1 2 3\n");
        let err = read_extended_xyz_frames_from_reader(Cursor::new(input)).unwrap_err();
        assert!(err
            .to_string()
            .contains("maximum allowed number of properties"));

        let width = MAX_EXTXYZ_COLUMNS - 3;
        let row = "0 ".repeat(width);
        let input = format!("1\nProperties=extra:R:{width}:pos:R:3\n{row}1 2 3 ignored\n");
        let frames = read_extended_xyz_frames_from_reader(Cursor::new(input)).unwrap();
        assert_eq!(frames[0].snapshot.positions, vec![[1.0, 2.0, 3.0]]);
    }

    #[test]
    fn rejects_scalar_extxyz_properties_with_multiple_columns() {
        for prop in [
            "species:S:2",
            "id:I:2",
            "pe:R:2",
            "local_count:R:2",
            "cluster_id:I:2",
            "mass:R:2",
            "radius:R:2",
            "psi4:R:2",
            "psi6:R:2",
            "q4:R:2",
            "q6:R:2",
        ] {
            let input = format!("1\nProperties={prop}:pos:R:3\n0 0 1.0 2.0 3.0\n");
            let err = read_extended_xyz_frames_from_reader(Cursor::new(input))
                .expect_err(&format!("scalar property `{prop}` with cols > 1 must fail"));
            assert!(
                err.to_string().contains("expected 1 column"),
                "unexpected error for `{prop}`: {err:#}"
            );
        }
    }

    #[test]
    fn parses_valid_extxyz_with_extra_other_columns() {
        let data = "\
2
Lattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\" Properties=species:S:1:custom_tag:S:1:pos:R:3:dipole:R:4:id:I:1 Step=7 Time=1.5
Ar tagA 1.0 2.0 3.0 0.1 0.2 0.3 0.4 42
Ne tagB 4.0 5.0 6.0 0.5 0.6 0.7 0.8 99
";
        let frames = read_extended_xyz_frames_from_reader(Cursor::new(data))
            .expect("valid Extended XYZ with extra Other columns should parse");
        assert_eq!(frames.len(), 1);
        let snap = &frames[0].snapshot;
        assert_eq!(snap.step, 7);
        assert_eq!(snap.species_names.as_ref(), &["Ar", "Ne"]);
        assert_eq!(snap.positions, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(snap.orig_ids, vec![42, 99]);
    }

    #[test]
    fn format_csv_field_neutralizes_formulas_and_applies_rfc4180_quoting() {
        // Normal identifiers remain untouched.
        assert_eq!(format_csv_field("ligand"), "ligand");
        assert_eq!(format_csv_field("monomer"), "monomer");
        assert_eq!(
            format_csv_field("thermodynamics.temperature"),
            "thermodynamics.temperature"
        );
        assert_eq!(format_csv_field(""), "");

        // Formula trigger characters at start are prefixed with single quote.
        assert_eq!(format_csv_field("=1+1"), "'=1+1");
        assert_eq!(format_csv_field("+1+1"), "'+1+1");
        assert_eq!(format_csv_field("-1+1"), "'-1+1");
        assert_eq!(format_csv_field("@SUM(A1)"), "'@SUM(A1)");
        assert_eq!(format_csv_field("\t=1+1"), "'\t=1+1");
        assert_eq!(format_csv_field("\r=1+1"), "\"'\r=1+1\"");
        assert_eq!(format_csv_field("\rfoo"), "\"'\rfoo\"");

        // Leading whitespace before a formula trigger is also neutralized.
        assert_eq!(format_csv_field("  =2+2"), "'  =2+2");
        assert_eq!(format_csv_field(" +cmd"), "' +cmd");
        assert_eq!(format_csv_field("\n=2+2"), "\"'\n=2+2\"");

        // RFC 4180 quoting for commas, quotes, newlines, and carriage returns.
        assert_eq!(
            format_csv_field("particles.a,+1+1.radius"),
            "\"particles.a,+1+1.radius\""
        );
        assert_eq!(format_csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(
            format_csv_field("thermodynamics.x,col2\n=2+2"),
            "\"thermodynamics.x,col2\n=2+2\""
        );

        // Combined formula trigger and RFC 4180 special characters.
        assert_eq!(format_csv_field("=1+1,\"a\"\nb"), "\"'=1+1,\"\"a\"\"\nb\"");
    }

    #[test]
    fn sanitize_csv_header_blocks_leading_formula_triggers() {
        assert_eq!(sanitize_csv_header("ligand", "species_0"), "ligand");
        assert_eq!(sanitize_csv_header("Host-Guest", "pair_0"), "Host-Guest");
        assert_eq!(
            sanitize_csv_header("Heavy \"A\", 1", "species_0"),
            "Heavy_A_1"
        );
        assert_eq!(sanitize_csv_header("   ", "species_1"), "species_1");

        assert_eq!(sanitize_csv_header("=1+1", "species_0"), "col_=1+1");
        assert_eq!(sanitize_csv_header("+1+1", "species_0"), "col_+1+1");
        assert_eq!(sanitize_csv_header("-1+1", "species_0"), "col_-1+1");
        assert_eq!(sanitize_csv_header("@SUM(A1)", "species_0"), "col_@SUM(A1)");
        assert_eq!(sanitize_csv_header("\t=1+1", "species_0"), "col_=1+1");
        assert_eq!(sanitize_csv_header("\r=1+1", "species_0"), "col_=1+1");
        assert_eq!(sanitize_csv_header("\"=1+1\"", "species_0"), "col_=1+1");
        assert_eq!(sanitize_csv_header("'=1+1", "species_0"), "col_=1+1");
        assert_eq!(sanitize_csv_header("=1+1-=1+1", "pair_0"), "col_=1+1-=1+1");
        assert_eq!(sanitize_csv_header("a,\n=2+2", "species_0"), "a_=2+2");
    }

    #[test]
    fn validate_json_value_allows_multi_condition_comparison_null_sems() {
        let valid = serde_json::json!({
            "sweep_dir": "results/sweep",
            "baseline_condition": 0,
            "comparisons": [
                {
                    "condition_index": 1,
                    "observables": [
                        {
                            "observable": "thermodynamics.temperature",
                            "baseline": { "n": 1, "mean": 1.0, "std": 0.0, "sem": null, "min": 1.0, "max": 1.0 },
                            "candidate": { "n": 1, "mean": 2.0, "std": 0.0, "sem": null, "min": 2.0, "max": 2.0 },
                            "delta": 1.0,
                            "rel_delta": 1.0,
                            "combined_sem": null,
                            "z_score": null
                        }
                    ]
                }
            ]
        });
        validate_json_value(&valid, "", None).expect("multi-condition comparison JSON should pass");

        let invalid = serde_json::json!({
            "comparisons": [
                {
                    "condition_index": 1,
                    "observables": [
                        {
                            "observable": "thermodynamics.temperature",
                            "baseline": { "mean": null }
                        }
                    ]
                }
            ]
        });
        assert!(
            validate_json_value(&invalid, "", None).is_err(),
            "unexpected null mean in multi-condition comparison should be rejected"
        );
    }

    #[test]
    fn aborts_repeated_zero_particle_frames_at_budget_and_frame_cap() {
        // Byte budget check on repeated zero-particle frames.
        let small_budget = 4096usize;
        let zero_frames = "0\n\n".repeat(100);
        let err = read_extended_xyz_frames_from_reader_with_budget(
            Cursor::new(&zero_frames),
            small_budget,
        )
        .expect_err("zero-particle frames exceeding byte budget must be rejected");
        assert!(
            format!("{err:#}").contains("exceeds budget"),
            "unexpected error: {err:#}"
        );

        // Frame cap check on repeated zero-particle frames with a large byte budget.
        let many_zero_frames = "0\n\n".repeat(MAX_TRAJECTORY_FRAMES + 1);
        let err = read_extended_xyz_frames_from_reader_with_budget(
            Cursor::new(&many_zero_frames),
            usize::MAX,
        )
        .expect_err("zero-particle frames exceeding frame cap must be rejected");
        assert!(
            format!("{err:#}").contains("trajectory frame count exceeds the maximum allowed"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn enforces_parsed_byte_budget_for_dense_particle_frames() {
        let mut frame = String::from("100\nProperties=species:S:1:pos:R:3\n");
        for i in 0..100 {
            frame.push_str(&format!("A {i}.0 0.0 0.0\n"));
        }
        let single_parsed = read_extended_xyz_frames_from_reader(Cursor::new(&frame))
            .expect("single dense frame should parse");
        let single_bytes = estimate_extended_xyz_frame_bytes(&single_parsed[0]);
        assert!(single_bytes > 6000);

        // Two frames fit comfortably within 2 * single_bytes + 128.
        let two_frames = format!("{frame}{frame}");
        let budget_for_two = single_bytes * 2 + 128;
        let ok_frames = read_extended_xyz_frames_from_reader_with_budget(
            Cursor::new(&two_frames),
            budget_for_two,
        )
        .expect("two dense frames within budget should parse");
        let total_estimated: usize = ok_frames
            .iter()
            .map(estimate_extended_xyz_frame_bytes)
            .sum();
        assert!(total_estimated <= budget_for_two);

        // Three frames exceed the budget for two and must be rejected.
        let three_frames = format!("{frame}{frame}{frame}");
        let err = read_extended_xyz_frames_from_reader_with_budget(
            Cursor::new(&three_frames),
            budget_for_two,
        )
        .expect_err("dense frames exceeding byte budget must be rejected");
        assert!(
            format!("{err:#}").contains("exceeds budget"),
            "unexpected error: {err:#}"
        );
    }
}
