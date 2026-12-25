//! Extended XYZ header parsing: key/value tokenization, `Properties` descriptor validation,
//! frame count parsing, and species metadata accumulation.

use std::collections::HashMap;
use std::io::BufRead;

use anyhow::{bail, Context, Result};
use hive_core::{MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};

use super::lattice::parse_orthorhombic_lattice;
use super::{shown, MAX_EXTXYZ_COLUMNS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PropKind {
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
pub(super) struct PropSpec {
    pub(super) kind: PropKind,
    pub(super) cols: usize,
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
                bail!(
                    "expected 3 columns for `{}` property, got {cols}",
                    shown(name)
                );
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
                bail!(
                    "expected 1 column for `{}` property, got {cols}",
                    shown(name)
                );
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
        bail!(
            "Extended XYZ Properties descriptor exceeds the maximum allowed number of properties ({MAX_EXTXYZ_COLUMNS})"
        );
    }
    let (chunks, remainder) = parts.as_chunks::<3>();
    if parts.is_empty() || !remainder.is_empty() {
        bail!(
            "invalid Extended XYZ Properties descriptor `{}`",
            shown(raw)
        );
    }
    let mut specs = Vec::with_capacity(chunks.len());
    let mut total_cols: usize = 0;
    for chunk in chunks {
        let name = chunk[0].to_ascii_lowercase();
        let cols: usize = chunk[2]
            .parse()
            .with_context(|| format!("invalid column count `{}` in Properties", shown(chunk[2])))?;
        if cols == 0 {
            bail!("zero column count for property `{}`", shown(chunk[0]));
        }
        if cols > MAX_EXTXYZ_COLUMNS {
            bail!(
                "column count {cols} for property `{}` exceeds the maximum allowed ({MAX_EXTXYZ_COLUMNS})",
                shown(chunk[0])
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

pub(super) fn parse_f32_finite(tok: &str, field: &str, line_no: usize) -> Result<f32> {
    let v: f32 = tok.parse().with_context(|| {
        format!(
            "line {line_no}: invalid float for {field}: `{}`",
            shown(tok)
        )
    })?;
    if !v.is_finite() {
        bail!(
            "line {line_no}: non-finite float for {field}: `{}`",
            shown(tok)
        );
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

#[derive(Clone, Default)]
pub(super) struct SpeciesMetadataAcc {
    pub(super) species_map: HashMap<String, u32>,
    pub(super) species_names: Vec<String>,
    pub(super) masses_by_name: HashMap<String, f32>,
    pub(super) radii_by_name: HashMap<String, f32>,
    pub(super) positional_masses: Vec<f32>,
    pub(super) positional_radii: Vec<f32>,
}

impl SpeciesMetadataAcc {
    pub(super) fn intern_species(&mut self, sp_name: &str, line_no: usize) -> Result<u32> {
        if let Some(&existing) = self.species_map.get(sp_name) {
            Ok(existing)
        } else {
            if self.species_names.len() >= MAX_SPECIES_COUNT {
                bail!(
                    "line {line_no}: distinct species count exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                );
            }
            let new_id = self.species_names.len() as u32;
            self.species_names.push(sp_name.to_string());
            self.species_map.insert(sp_name.to_string(), new_id);
            Ok(new_id)
        }
    }

    pub(super) fn record_row_metadata(
        &mut self,
        sp_name: Option<&str>,
        row_mass: Option<f32>,
        row_radius: Option<f32>,
        line_no: usize,
    ) -> Result<()> {
        let key = sp_name.unwrap_or("A");
        if let Some(m) = row_mass {
            if !self.masses_by_name.contains_key(key) {
                if self.masses_by_name.len() >= MAX_SPECIES_COUNT {
                    bail!(
                        "line {line_no}: species mass metadata exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                    );
                }
                self.masses_by_name.insert(key.to_string(), m);
            }
        }
        if let Some(r) = row_radius {
            if !self.radii_by_name.contains_key(key) {
                if self.radii_by_name.len() >= MAX_SPECIES_COUNT {
                    bail!(
                        "line {line_no}: species radius metadata exceeds the maximum allowed ({MAX_SPECIES_COUNT})"
                    );
                }
                self.radii_by_name.insert(key.to_string(), r);
            }
        }
        Ok(())
    }
}

pub(super) struct ParsedHeader {
    pub(super) kvs: Vec<(String, String)>,
    pub(super) lattice: Option<[f32; 3]>,
    pub(super) pbc_flags: Option<[bool; 3]>,
    pub(super) step_val: Option<u64>,
    pub(super) time_val: Option<f64>,
    pub(super) prop_specs: Vec<PropSpec>,
}

#[derive(Clone, Copy)]
pub(super) struct OrderColumnFlags {
    pub(super) has_psi4: bool,
    pub(super) has_psi6: bool,
    pub(super) has_q4: bool,
    pub(super) has_q6: bool,
}

impl OrderColumnFlags {
    pub(super) fn from_specs(prop_specs: &[PropSpec]) -> Self {
        Self {
            has_psi4: prop_specs.iter().any(|s| s.kind == PropKind::Psi4),
            has_psi6: prop_specs.iter().any(|s| s.kind == PropKind::Psi6),
            has_q4: prop_specs.iter().any(|s| s.kind == PropKind::Q4),
            has_q6: prop_specs.iter().any(|s| s.kind == PropKind::Q6),
        }
    }

    pub(super) fn any(self) -> bool {
        self.has_psi4 || self.has_psi6 || self.has_q4 || self.has_q6
    }
}

pub(super) fn read_next_particle_count<R: BufRead>(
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
        format!(
            "line {line_no}: expected particle count integer, got `{}`",
            shown(&count_str)
        )
    })?;
    // The count is untrusted: bound it before it sizes any allocation.
    if n_particles > MAX_PARTICLE_COUNT as usize {
        bail!(
            "line {line_no}: particle count {n_particles} exceeds the maximum allowed ({MAX_PARTICLE_COUNT})"
        );
    }
    Ok(Some(n_particles))
}

pub(super) fn parse_frame_header(
    header_line: &str,
    frame_no: usize,
    line_no: usize,
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<ParsedHeader> {
    let kvs = parse_extxyz_header_kv(header_line);
    let mut raw_lattice: Option<&str> = None;
    let mut pbc_flags: Option<[bool; 3]> = None;
    let mut step_val: Option<u64> = None;
    let mut time_val: Option<f64> = None;
    let mut props: Option<Vec<PropSpec>> = None;

    for (k, v) in &kvs {
        match k.to_ascii_lowercase().as_str() {
            "lattice" => {
                raw_lattice = Some(v.as_str());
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

    let lattice = if let Some(raw) = raw_lattice {
        let require_positive_z = matches!(pbc_flags, Some([true, true, true]));
        let diag = parse_orthorhombic_lattice(raw, require_positive_z, frame_no, line_no)?;
        let [lx, ly, lz] = [diag[0] as f32, diag[1] as f32, diag[2] as f32];
        if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
            bail!(
                "frame {frame_no}, line {line_no}: Lattice diagonal length overflows f32; HIVE requires an axis-aligned orthorhombic cell; orthogonalize the cell before import"
            );
        }
        if lx <= 0.0 || ly <= 0.0 || (require_positive_z && lz <= 0.0) {
            bail!(
                "frame {frame_no}, line {line_no}: degenerate zero-length Lattice after f32 conversion; HIVE requires an axis-aligned orthorhombic cell; orthogonalize the cell before import"
            );
        }
        Some([lx, ly, lz])
    } else {
        None
    };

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
