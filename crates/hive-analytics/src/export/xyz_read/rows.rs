//! Particle-row parsing and columnar accumulation for Extended XYZ frames.

use std::io::BufRead;

use anyhow::{bail, Context, Result};

use super::budget::{estimate_frame_payload_bytes, ParsedBudget};
use super::header::{parse_f32_finite, OrderColumnFlags, PropKind, PropSpec, SpeciesMetadataAcc};
use super::MAX_EXTXYZ_COLUMNS;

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

#[derive(Default)]
struct RowSpeciesMeta<'a> {
    sp_name: Option<&'a str>,
    mass: Option<f32>,
    radius: Option<f32>,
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

fn apply_property_spec<'a>(
    spec: PropSpec,
    next_tok: &mut impl FnMut() -> Result<&'a str>,
    line_no: usize,
    row: &mut ParsedRow,
    row_meta: &mut RowSpeciesMeta<'a>,
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<()> {
    match spec.kind {
        PropKind::Species => {
            let sp_name = next_tok()?;
            row_meta.sp_name = Some(sp_name);
            row.sp_id = species_meta.intern_species(sp_name, line_no)?;
        }
        PropKind::Pos => {
            row.pos = parse_vec3_finite(next_tok, ["pos.x", "pos.y", "pos.z"], line_no)?;
            row.has_nonzero_z |= row.pos[2].abs() > 1e-6;
        }
        PropKind::Velo => {
            row.vel = parse_vec3_finite(next_tok, ["velo.x", "velo.y", "velo.z"], line_no)?;
            row.has_nonzero_z |= row.vel[2].abs() > 1e-6;
        }
        PropKind::Force => {
            row.frc = parse_vec3_finite(next_tok, ["force.x", "force.y", "force.z"], line_no)?;
        }
        PropKind::Id => {
            let tok = next_tok()?;
            row.oid = tok.parse::<u32>().with_context(|| {
                format!(
                    "line {line_no}: invalid particle id `{}`",
                    super::shown(tok)
                )
            })?;
        }
        PropKind::PotentialEnergy => row.pe = parse_f32_finite(next_tok()?, "pe", line_no)?,
        PropKind::UnwrappedPos => {
            row.unwrapped = parse_vec3_finite(
                next_tok,
                ["unwrapped_pos.x", "unwrapped_pos.y", "unwrapped_pos.z"],
                line_no,
            )?;
        }
        PropKind::LocalCount => {
            row.local_count = parse_f32_finite(next_tok()?, "local_count", line_no)?;
        }
        PropKind::ClusterId => {
            let tok = next_tok()?;
            let raw_cid = tok.parse::<i32>().with_context(|| {
                format!("line {line_no}: invalid cluster_id `{}`", super::shown(tok))
            })?;
            row.cluster_id = if raw_cid < 0 {
                u32::MAX
            } else {
                raw_cid as u32
            };
        }
        PropKind::Mass => {
            let m = parse_f32_finite(next_tok()?, "mass", line_no)?;
            if m > 0.0 {
                row_meta.mass = Some(m);
            }
        }
        PropKind::Radius => {
            let r = parse_f32_finite(next_tok()?, "radius", line_no)?;
            if r > 0.0 {
                row_meta.radius = Some(r);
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
    Ok(())
}

fn parse_particle_row(
    line: &str,
    required_cols: usize,
    idx: usize,
    line_no: usize,
    prop_specs: &[PropSpec],
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<ParsedRow> {
    let mut row = ParsedRow::new(idx);
    let mut row_meta = RowSpeciesMeta::default();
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
    for &spec in prop_specs {
        apply_property_spec(
            spec,
            &mut next_tok,
            line_no,
            &mut row,
            &mut row_meta,
            species_meta,
        )?;
    }

    species_meta.record_row_metadata(row_meta.sp_name, row_meta.mass, row_meta.radius, line_no)?;
    Ok(row)
}

pub(super) struct FrameColumns {
    pub(super) positions: Vec<[f32; 3]>,
    pub(super) velocities: Vec<[f32; 3]>,
    pub(super) forces: Vec<[f32; 3]>,
    pub(super) potential_energies: Vec<f32>,
    pub(super) unwrapped_positions: Vec<[f32; 3]>,
    pub(super) local_counts: Vec<f32>,
    pub(super) cluster_ids: Option<Vec<u32>>,
    pub(super) psi4_vals: Vec<f32>,
    pub(super) psi6_vals: Vec<f32>,
    pub(super) q4_vals: Vec<f32>,
    pub(super) q6_vals: Vec<f32>,
    pub(super) types: Vec<u32>,
    pub(super) orig_ids: Vec<u32>,
    pub(super) has_nonzero_z: bool,
    pub(super) has_unwrapped: bool,
    pub(super) order_flags: OrderColumnFlags,
}

fn alloc_if<T>(present: bool, cap: usize) -> Vec<T> {
    if present {
        Vec::with_capacity(cap)
    } else {
        Vec::new()
    }
}

impl FrameColumns {
    fn with_capacity(
        n_particles: usize,
        has_unwrapped: bool,
        has_local_count: bool,
        has_cluster_id: bool,
        order_flags: OrderColumnFlags,
    ) -> Self {
        Self {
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
            has_unwrapped,
            order_flags,
        }
    }

    fn push_row(&mut self, row: ParsedRow, has_unwrapped: bool, has_local_count: bool) {
        self.has_nonzero_z |= row.has_nonzero_z;
        self.positions.push(row.pos);
        self.velocities.push(row.vel);
        self.forces.push(row.frc);
        self.potential_energies.push(row.pe);
        if has_unwrapped {
            self.unwrapped_positions.push(row.unwrapped);
        }
        if has_local_count {
            self.local_counts.push(row.local_count);
        }
        if let Some(cids) = &mut self.cluster_ids {
            cids.push(row.cluster_id);
        }
        if self.order_flags.has_psi4 {
            self.psi4_vals.push(row.psi4);
        }
        if self.order_flags.has_psi6 {
            self.psi6_vals.push(row.psi6);
        }
        if self.order_flags.has_q4 {
            self.q4_vals.push(row.q4);
        }
        if self.order_flags.has_q6 {
            self.q6_vals.push(row.q6);
        }
        self.types.push(row.sp_id);
        self.orig_ids.push(row.oid);
    }
}

fn required_column_count(prop_specs: &[PropSpec], header_line_no: usize) -> Result<usize> {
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
    Ok(required_cols)
}

pub(super) fn read_frame_particle_rows<R: BufRead>(
    reader: &mut R,
    line_buf: &mut String,
    line_no: &mut usize,
    budget: &mut ParsedBudget,
    n_particles: usize,
    prop_specs: &[PropSpec],
    species_meta: &mut SpeciesMetadataAcc,
) -> Result<FrameColumns> {
    let required_cols = required_column_count(prop_specs, *line_no)?;
    let has_unwrapped = prop_specs.iter().any(|s| s.kind == PropKind::UnwrappedPos);
    let has_local_count = prop_specs.iter().any(|s| s.kind == PropKind::LocalCount);
    let has_cluster_id = prop_specs.iter().any(|s| s.kind == PropKind::ClusterId);
    let order_flags = OrderColumnFlags::from_specs(prop_specs);

    let frame_bytes = estimate_frame_payload_bytes(
        n_particles,
        has_cluster_id,
        order_flags.has_psi4,
        order_flags.has_psi6,
        order_flags.has_q4,
        order_flags.has_q6,
    )?;
    budget.frame_number += 1;
    budget.kept_frames += 1;
    let frame_number = budget.frame_number;
    budget.payload_bytes = budget.payload_bytes.saturating_add(frame_bytes);
    budget.check(&species_meta.species_names)?;

    let mut cols = FrameColumns::with_capacity(
        n_particles,
        has_unwrapped,
        has_local_count,
        has_cluster_id,
        order_flags,
    );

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
        cols.push_row(row, has_unwrapped, has_local_count);
    }

    if !has_unwrapped {
        cols.unwrapped_positions = cols.positions.clone();
    }
    if !has_local_count {
        cols.local_counts = vec![0.0; n_particles];
    }
    Ok(cols)
}
