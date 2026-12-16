use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use hive_core::{BoundaryMode, ParticleSnapshot, MAX_PARTICLE_COUNT};

use crate::order::OrderMetrics;
use hive_core::MAX_SPECIES_COUNT;
use std::sync::Arc;
/// Maximum number of frames `read_extended_xyz_frames_from_reader` will load from a trajectory.
pub const MAX_TRAJECTORY_FRAMES: usize = 50_000;

/// Maximum cumulative particle count across all frames in a single loaded trajectory.
pub const MAX_TRAJECTORY_TOTAL_PARTICLES: usize = 4_000_000;

/// Largest trajectory payload (in uncompressed bytes) `read_extended_xyz` will read.
pub const MAX_TRAJECTORY_BYTES: u64 = 256 * 1024 * 1024;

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

fn validate_property_columns(kind: PropKind, name: &str, cols: usize) -> Result<()> {
    match kind {
        PropKind::Pos | PropKind::Velo | PropKind::Force | PropKind::UnwrappedPos => {
            if cols != 3 {
                bail!("expected 3 columns for `{name}` property, got {cols}");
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
                bail!("expected 1 column for `{name}` property, got {cols}");
            }
        }
        PropKind::Other => {}
    }
    Ok(())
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
        validate_property_columns(kind, chunk[0], cols)?;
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

#[derive(Default)]
struct SpeciesMetadataAcc {
    species_map: HashMap<String, u32>,
    species_names: Vec<String>,
    masses_by_name: HashMap<String, f32>,
    radii_by_name: HashMap<String, f32>,
    positional_masses: Vec<f32>,
    positional_radii: Vec<f32>,
}

impl SpeciesMetadataAcc {
    fn intern_species(&mut self, sp_name: &str, line_no: usize) -> Result<u32> {
        if let Some(&existing) = self.species_map.get(sp_name) {
            Ok(existing)
        } else {
            if self.species_names.len() >= MAX_SPECIES_COUNT {
                bail!("line {line_no}: distinct species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})");
            }
            let new_id = self.species_names.len() as u32;
            self.species_names.push(sp_name.to_string());
            self.species_map.insert(sp_name.to_string(), new_id);
            Ok(new_id)
        }
    }
}

struct ParsedHeader {
    kvs: Vec<(String, String)>,
    lattice: Option<[f32; 3]>,
    pbc_flags: Option<[bool; 3]>,
    step_val: Option<u64>,
    time_val: Option<f64>,
    prop_specs: Vec<PropSpec>,
}

#[derive(Clone, Copy)]
struct OrderColumnFlags {
    has_psi4: bool,
    has_psi6: bool,
    has_q4: bool,
    has_q6: bool,
}

impl OrderColumnFlags {
    fn any(self) -> bool {
        self.has_psi4 || self.has_psi6 || self.has_q4 || self.has_q6
    }
}

fn read_next_particle_count<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_no: &mut usize,
) -> Result<Option<usize>> {
    let count_line = loop {
        line_buf.clear();
        let nread = reader.read_line(line_buf)?;
        if nread == 0 {
            break None;
        }
        *line_no += 1;
        let trimmed = line_buf.trim();
        if !trimmed.is_empty() {
            break Some(trimmed.to_string());
        }
    };
    let Some(count_str) = count_line else {
        return Ok(None);
    };
    let n_particles: usize = count_str.parse().with_context(|| {
        format!("line {line_no}: expected particle count integer, got `{count_str}`")
    })?;
    // The count is untrusted: bound it before it sizes any allocation.
    if n_particles > MAX_PARTICLE_COUNT as usize {
        bail!(
            "line {line_no}: particle count {n_particles} exceeds the maximum allowed ({MAX_PARTICLE_COUNT})"
        );
    }
    Ok(Some(n_particles))
}

fn parse_frame_header(
    header_line: &str,
    line_no: usize,
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<ParsedHeader> {
    let kvs = parse_extxyz_header_kv(header_line);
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
                    .map(str::parse::<f32>)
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
                    &mut species_meta.masses_by_name,
                    &mut species_meta.positional_masses,
                )?;
            }
            "speciesradii" => {
                parse_species_metadata(
                    v,
                    "SpeciesRadii",
                    line_no,
                    &mut species_meta.radii_by_name,
                    &mut species_meta.positional_radii,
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

    Ok(ParsedHeader {
        kvs,
        lattice,
        pbc_flags,
        step_val,
        time_val,
        prop_specs,
    })
}

struct ParsedRow {
    sp_id: u32,
    pos: [f32; 3],
    vel: [f32; 3],
    frc: [f32; 3],
    pe: f32,
    oid: u32,
    unwrapped: [f32; 3],
    local_count: f32,
    cluster_id: u32,
    psi4: f32,
    psi6: f32,
    q4: f32,
    q6: f32,
    has_nonzero_z: bool,
}

fn parse_vec3_finite<'a>(
    next: &mut impl FnMut() -> Result<&'a str>,
    names: [&str; 3],
    line_no: usize,
) -> Result<[f32; 3]> {
    Ok([
        parse_f32_finite(next()?, names[0], line_no)?,
        parse_f32_finite(next()?, names[1], line_no)?,
        parse_f32_finite(next()?, names[2], line_no)?,
    ])
}

impl ParsedRow {
    fn new(idx: usize) -> Self {
        Self {
            sp_id: 0,
            pos: [0.0; 3],
            vel: [0.0; 3],
            frc: [0.0; 3],
            pe: 0.0,
            oid: idx as u32,
            unwrapped: [0.0; 3],
            local_count: 0.0,
            cluster_id: u32::MAX,
            psi4: 0.0,
            psi6: 0.0,
            q4: 0.0,
            q6: 0.0,
            has_nonzero_z: false,
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
fn parse_particle_row(
    line: &str,
    required_cols: usize,
    idx: usize,
    line_no: usize,
    prop_specs: &[PropSpec],
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<ParsedRow> {
    let mut row = ParsedRow::new(idx);
    let mut sp_name_for_row: Option<&str> = None;
    let mut row_mass: Option<f32> = None;
    let mut row_radius: Option<f32> = None;
    let mut tokens = line.split_whitespace();
    let mut col = 0;
    let mut next_tok = || -> Result<&str> {
        if let Some(tok) = tokens.next() {
            col += 1;
            Ok(tok)
        } else {
            bail!("line {line_no}: expected at least {required_cols} columns, got {col}");
        }
    };

    // Known field widths are checked once when parsing the descriptor.
    for spec in prop_specs {
        match spec.kind {
            PropKind::Species => {
                let sp_name = next_tok()?;
                sp_name_for_row = Some(sp_name);
                row.sp_id = species_meta.intern_species(sp_name, line_no)?;
            }
            PropKind::Pos => {
                row.pos = parse_vec3_finite(&mut next_tok, ["pos.x", "pos.y", "pos.z"], line_no)?;
                row.has_nonzero_z |= row.pos[2].abs() > 1e-6;
            }
            PropKind::Velo => {
                row.vel =
                    parse_vec3_finite(&mut next_tok, ["velo.x", "velo.y", "velo.z"], line_no)?;
                row.has_nonzero_z |= row.vel[2].abs() > 1e-6;
            }
            PropKind::Force => {
                row.frc =
                    parse_vec3_finite(&mut next_tok, ["force.x", "force.y", "force.z"], line_no)?;
            }
            PropKind::Id => {
                let tok = next_tok()?;
                row.oid = tok
                    .parse::<u32>()
                    .with_context(|| format!("line {line_no}: invalid particle id `{tok}`"))?;
            }
            PropKind::PotentialEnergy => row.pe = parse_f32_finite(next_tok()?, "pe", line_no)?,
            PropKind::UnwrappedPos => {
                row.unwrapped = parse_vec3_finite(
                    &mut next_tok,
                    ["unwrapped_pos.x", "unwrapped_pos.y", "unwrapped_pos.z"],
                    line_no,
                )?;
            }
            PropKind::LocalCount => {
                row.local_count = parse_f32_finite(next_tok()?, "local_count", line_no)?;
            }
            PropKind::ClusterId => {
                let tok = next_tok()?;
                let raw_cid = tok
                    .parse::<i32>()
                    .with_context(|| format!("line {line_no}: invalid cluster_id `{tok}`"))?;
                row.cluster_id = if raw_cid < 0 {
                    u32::MAX
                } else {
                    raw_cid as u32
                };
            }
            PropKind::Mass => {
                let m = parse_f32_finite(next_tok()?, "mass", line_no)?;
                if m > 0.0 {
                    row_mass = Some(m);
                }
            }
            PropKind::Radius => {
                let r = parse_f32_finite(next_tok()?, "radius", line_no)?;
                if r > 0.0 {
                    row_radius = Some(r);
                }
            }
            PropKind::Psi4 => row.psi4 = parse_f32_finite(next_tok()?, "psi4", line_no)?,
            PropKind::Psi6 => row.psi6 = parse_f32_finite(next_tok()?, "psi6", line_no)?,
            PropKind::Q4 => row.q4 = parse_f32_finite(next_tok()?, "q4", line_no)?,
            PropKind::Q6 => row.q6 = parse_f32_finite(next_tok()?, "q6", line_no)?,
            PropKind::Other => {
                for _ in 0..spec.cols {
                    next_tok()?;
                }
            }
        }
    }

    if let Some(m) = row_mass {
        let key = sp_name_for_row.unwrap_or("A");
        if !species_meta.masses_by_name.contains_key(key) {
            if species_meta.masses_by_name.len() >= MAX_SPECIES_COUNT {
                bail!(
                            "line {line_no}: species mass metadata exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                        );
            }
            species_meta.masses_by_name.insert(key.to_string(), m);
        }
    }
    if let Some(r) = row_radius {
        let key = sp_name_for_row.unwrap_or("A");
        if !species_meta.radii_by_name.contains_key(key) {
            if species_meta.radii_by_name.len() >= MAX_SPECIES_COUNT {
                bail!(
                            "line {line_no}: species radius metadata exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                        );
            }
            species_meta.radii_by_name.insert(key.to_string(), r);
        }
    }

    Ok(row)
}

struct FrameColumns {
    positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    forces: Vec<[f32; 3]>,
    potential_energies: Vec<f32>,
    unwrapped_positions: Vec<[f32; 3]>,
    local_counts: Vec<f32>,
    cluster_ids: Option<Vec<u32>>,
    psi4_vals: Vec<f32>,
    psi6_vals: Vec<f32>,
    q4_vals: Vec<f32>,
    q6_vals: Vec<f32>,
    types: Vec<u32>,
    orig_ids: Vec<u32>,
    has_nonzero_z: bool,
    order_flags: OrderColumnFlags,
}

struct ParsedBudget {
    frame_number: usize,
    payload_bytes: usize,
    max_bytes: usize,
}

impl ParsedBudget {
    fn check(&self, names: &[String]) -> Result<()> {
        let projected = self.payload_bytes.saturating_add(
            self.frame_number
                .saturating_mul(estimate_species_metadata_bytes(names)),
        );
        if projected > self.max_bytes {
            bail!("frame {}: estimated parsed trajectory memory ({projected} bytes) exceeds budget of {} bytes",self.frame_number,self.max_bytes);
        }
        Ok(())
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
fn read_frame_particle_rows<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_no: &mut usize,
    budget: &mut ParsedBudget,
    n_particles: usize,
    prop_specs: &[PropSpec],
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<FrameColumns> {
    let header_line_no = *line_no;
    let required_cols = prop_specs
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.cols))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "line {header_line_no}: total Extended XYZ Properties column count overflowed"
            )
        })?;
    if required_cols > MAX_EXTXYZ_COLUMNS {
        bail!(
            "line {header_line_no}: total Extended XYZ Properties column count {required_cols} exceeds the maximum allowed ({MAX_EXTXYZ_COLUMNS})"
        );
    }
    let has_unwrapped = prop_specs.iter().any(|s| s.kind == PropKind::UnwrappedPos);
    let has_local_count = prop_specs.iter().any(|s| s.kind == PropKind::LocalCount);
    let has_cluster_id = prop_specs.iter().any(|s| s.kind == PropKind::ClusterId);
    let order_flags = OrderColumnFlags {
        has_psi4: prop_specs.iter().any(|s| s.kind == PropKind::Psi4),
        has_psi6: prop_specs.iter().any(|s| s.kind == PropKind::Psi6),
        has_q4: prop_specs.iter().any(|s| s.kind == PropKind::Q4),
        has_q6: prop_specs.iter().any(|s| s.kind == PropKind::Q6),
    };

    let frame_bytes = estimate_frame_payload_bytes(
        n_particles,
        has_cluster_id,
        order_flags.has_psi4,
        order_flags.has_psi6,
        order_flags.has_q4,
        order_flags.has_q6,
    )?;
    budget.frame_number += 1;
    let frame_number = budget.frame_number;
    budget.payload_bytes = budget.payload_bytes.saturating_add(frame_bytes);
    budget.check(&species_meta.species_names)?;

    fn alloc_if<T>(present: bool, cap: usize) -> Vec<T> {
        if present {
            Vec::with_capacity(cap)
        } else {
            Vec::new()
        }
    }
    let mut cols = FrameColumns {
        positions: Vec::with_capacity(n_particles),
        velocities: Vec::with_capacity(n_particles),
        forces: Vec::with_capacity(n_particles),
        potential_energies: Vec::with_capacity(n_particles),
        unwrapped_positions: alloc_if(has_unwrapped, n_particles),
        local_counts: alloc_if(has_local_count, n_particles),
        cluster_ids: has_cluster_id.then(|| Vec::with_capacity(n_particles)),
        psi4_vals: alloc_if(order_flags.has_psi4, n_particles),
        psi6_vals: alloc_if(order_flags.has_psi6, n_particles),
        q4_vals: alloc_if(order_flags.has_q4, n_particles),
        q6_vals: alloc_if(order_flags.has_q6, n_particles),
        types: Vec::with_capacity(n_particles),
        orig_ids: Vec::with_capacity(n_particles),
        has_nonzero_z: false,
        order_flags,
    };

    for idx in 0..n_particles {
        line_buf.clear();
        if reader.read_line(line_buf)? == 0 {
            bail!(
                "frame {frame_number}: truncated trajectory (expected {n_particles} particles, got {idx})"
            );
        }
        *line_no += 1;
        let species_count = species_meta.species_names.len();
        let row = parse_particle_row(
            line_buf,
            required_cols,
            idx,
            *line_no,
            prop_specs,
            species_meta,
        )?;
        if species_count != species_meta.species_names.len() {
            budget.check(&species_meta.species_names)?;
        }
        cols.has_nonzero_z |= row.has_nonzero_z;
        cols.positions.push(row.pos);
        cols.velocities.push(row.vel);
        cols.forces.push(row.frc);
        cols.potential_energies.push(row.pe);
        if has_unwrapped {
            cols.unwrapped_positions.push(row.unwrapped);
        }
        if has_local_count {
            cols.local_counts.push(row.local_count);
        }
        if let Some(cids) = &mut cols.cluster_ids {
            cids.push(row.cluster_id);
        }
        if order_flags.has_psi4 {
            cols.psi4_vals.push(row.psi4);
        }
        if order_flags.has_psi6 {
            cols.psi6_vals.push(row.psi6);
        }
        if order_flags.has_q4 {
            cols.q4_vals.push(row.q4);
        }
        if order_flags.has_q6 {
            cols.q6_vals.push(row.q6);
        }
        cols.types.push(row.sp_id);
        cols.orig_ids.push(row.oid);
    }

    if !has_unwrapped {
        cols.unwrapped_positions = cols.positions.clone();
    }
    if !has_local_count {
        cols.local_counts = vec![0.0; n_particles];
    }
    Ok(cols)
}

fn resolve_box_size(lattice: Option<[f32; 3]>, positions: &[[f32; 3]], is_3d: bool) -> [f32; 3] {
    if let Some(l) = lattice {
        [
            l[0].max(1e-3),
            l[1].max(1e-3),
            if is_3d { l[2].max(1e-3) } else { 0.0 },
        ]
    } else if !positions.is_empty() {
        let mut max_p = [10.0f32; 3];
        for p in positions {
            max_p[0] = max_p[0].max(p[0].abs() + 2.0);
            max_p[1] = max_p[1].max(p[1].abs() + 2.0);
            max_p[2] = max_p[2].max(p[2].abs() + 2.0);
        }
        [max_p[0], max_p[1], if is_3d { max_p[2] } else { 0.0 }]
    } else {
        [100.0, 100.0, if is_3d { 100.0 } else { 0.0 }]
    }
}

fn reconcile_order_metrics(
    frame: &mut ExtendedXyzFrame,
    kvs: &[(String, String)],
    flags: OrderColumnFlags,
    line_no: usize,
) -> Result<()> {
    let Some(ref mut ord) = frame.order else {
        return Ok(());
    };
    // Local magnitudes cannot reconstruct global phases. Read complete
    // metadata when present, otherwise recompute bounded legacy geometry.
    let mut scalars = [None; 11];
    for (key, value) in kvs {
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
            flags.has_q4 && flags.has_q6
        } else {
            flags.has_psi4 && flags.has_psi6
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
    Ok(())
}

fn backfill_species_metadata(
    frames: &mut [ExtendedXyzFrame],
    mut species_meta: SpeciesMetadataAcc,
) {
    if species_meta.species_names.is_empty() {
        species_meta.species_names.push("A".to_string());
    }
    let masses: Vec<f32> = species_meta
        .species_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            species_meta
                .masses_by_name
                .get(name)
                .copied()
                .or_else(|| species_meta.positional_masses.get(i).copied())
                .unwrap_or(1.0)
        })
        .collect();
    let radii: Vec<f32> = species_meta
        .species_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            species_meta
                .radii_by_name
                .get(name)
                .copied()
                .or_else(|| species_meta.positional_radii.get(i).copied())
                .unwrap_or(1.5)
        })
        .collect();
    let names: Arc<[String]> = species_meta.species_names.into();
    let masses: Arc<[f32]> = masses.into();
    let radii: Arc<[f32]> = radii.into();
    for frame in frames {
        frame.snapshot.species_names = Arc::clone(&names);
        frame.snapshot.species_masses = Arc::clone(&masses);
        frame.snapshot.species_radii = Arc::clone(&radii);
    }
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
    let mut budget = ParsedBudget {
        frame_number: 0,
        payload_bytes: 0,
        max_bytes,
    };
    let mut species_meta = SpeciesMetadataAcc::default();
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    while let Some(n_particles) =
        read_next_particle_count(&mut reader, &mut line_buf, &mut line_no)?
    {
        if frames.len() >= max_frames {
            bail!(
                "line {line_no}: trajectory frame count exceeds the maximum allowed ({max_frames})"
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

        line_buf.clear();
        if reader.read_line(&mut line_buf)? == 0 {
            bail!(
                "frame {}: unexpected EOF while reading header line after particle count {n_particles}",
                frames.len() + 1
            );
        }
        line_no += 1;
        let header_line = line_buf.trim().to_string();
        let header = parse_frame_header(&header_line, line_no, &mut species_meta)?;

        let cols = read_frame_particle_rows(
            &mut reader,
            &mut line_buf,
            &mut line_no,
            &mut budget,
            n_particles,
            &header.prop_specs,
            &mut species_meta,
        )?;

        let boundary = match header.pbc_flags {
            Some([true, _, _]) | Some([_, true, _]) => BoundaryMode::Periodic,
            _ => BoundaryMode::SoftWall,
        };
        let is_3d = match header.pbc_flags {
            Some([true, true, true]) => true,
            Some([true, true, false]) => false,
            _ => cols.has_nonzero_z || header.lattice.is_some_and(|l| l[2] > 1.0 + 1e-4),
        };
        let box_size = resolve_box_size(header.lattice, &cols.positions, is_3d);
        let order = cols.order_flags.any().then(|| OrderMetrics {
            per_particle_psi4: cols.psi4_vals,
            per_particle_psi6: cols.psi6_vals,
            per_particle_q4: cols.q4_vals,
            per_particle_q6: cols.q6_vals,
            ..OrderMetrics::default()
        });

        let mut frame = ExtendedXyzFrame {
            snapshot: ParticleSnapshot {
                positions: cols.positions,
                velocities: cols.velocities,
                forces: cols.forces,
                potential_energies: cols.potential_energies,
                unwrapped_positions: cols.unwrapped_positions,
                types: cols.types,
                orig_ids: cols.orig_ids,
                local_counts: cols.local_counts,
                cluster_ids: cols.cluster_ids,
                step: header.step_val.unwrap_or(frames.len() as u64),
                sim_time: header.time_val.unwrap_or(0.0),
                box_size,
                is_3d,
                boundary,
                species_names: Vec::new().into(),
                species_masses: Vec::new().into(),
                species_radii: Vec::new().into(),
            },
            order,
            order_complete: false,
        };
        reconcile_order_metrics(&mut frame, &header.kvs, cols.order_flags, line_no)?;
        frames.push(frame);
    }

    if frames.is_empty() {
        bail!("Extended XYZ file contains no frames");
    }

    budget.check(&species_meta.species_names)?;
    backfill_species_metadata(&mut frames, species_meta);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{write_extended_xyz, write_extended_xyz_trajectory};
    use hive_core::SimulationConfig;
    use std::fs;
    use std::io::{Cursor, Write};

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
        let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
        let path = _tmp_dir_1
            .path()
            .join(format!("hive_multiframe_{}.xyz.gz", std::process::id()));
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
        let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
        let tmp = _tmp_dir_2.path().join("hive_analytics_extxyz_rt_3d.xyz");
        write_extended_xyz_trajectory(&tmp, &[f0.clone(), f1.clone()], &cfg)
            .expect("write trajectory");

        let parsed = read_extended_xyz(&tmp).expect("read trajectory");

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
        let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
        let tmp = _tmp_dir_3.path().join("hive_analytics_extxyz_rt_2d.xyz");
        write_extended_xyz(&tmp, &f0, &cfg, None, None, false).expect("write 2d frame");

        let parsed = read_extended_xyz(&tmp).expect("read 2d frame");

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
        let yaml = include_str!("../../../../presets/18_oled_host_guest.yml");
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
        let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
        let tmp = _tmp_dir_4.path().join(format!(
            "hive_analytics_oled_rt_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        write_extended_xyz_trajectory(&tmp, &frames, &cfg).expect("write oled trajectory");
        let parsed = read_extended_xyz(&tmp).expect("read oled trajectory");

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
        let _tmp_dir_5 = tempfile::tempdir().expect("create temp dir");
        let path = _tmp_dir_5
            .path()
            .join(format!("hive_global_order_{}.xyz", std::process::id()));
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
        let _tmp_dir_6 = tempfile::tempdir().expect("create temp dir");
        let bomb_path = _tmp_dir_6.path().join(format!(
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
