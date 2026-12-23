mod budget;
mod header;
mod lattice;
mod reconcile;
mod rows;

#[cfg(test)]
mod tests;

use std::io::BufRead;
use std::path::Path;

use anyhow::{bail, Context, Result};
use hive_core::{BoundaryMode, ParticleSnapshot};

use crate::order::OrderMetrics;

pub use budget::estimate_extended_xyz_frame_bytes;
pub(crate) use budget::trajectory_reader;
pub(crate) use header::parse_extxyz_header_kv;
pub(crate) use lattice::parse_orthorhombic_lattice;

use budget::{LineLimit, ParsedBudget};
use header::{parse_frame_header, read_next_particle_count, SpeciesMetadataAcc};
use reconcile::{backfill_species_metadata, reconcile_order_metrics, resolve_box_size};
use rows::read_frame_particle_rows;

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
    /// Whether the frame header supplied an explicit `time=` / `Time=` value.
    pub has_explicit_time: bool,
    /// Whether the frame supplied an explicit `unwrapped_pos` property column.
    pub has_unwrapped_positions: bool,
    /// Whether the frame header gave the box. Otherwise it was guessed from the coordinates.
    pub has_box: bool,
    /// Whether the frame header said which directions are periodic. Otherwise walls are assumed.
    pub has_boundary: bool,
    /// Whether the header made only some of the active directions periodic, which no
    /// [`BoundaryMode`] describes.
    pub has_mixed_boundary: bool,
}

/// Bounds on the memory that a trajectory may take.
struct Limits {
    frames: usize,
    particles: usize,
    bytes: usize,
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

/// The start of untrusted text, short enough for an error message.
fn shown(text: &str) -> String {
    const LIMIT: usize = 80;
    let mut short: String = text.chars().take(LIMIT).collect();
    if short.len() < text.len() {
        short.push('…');
    }
    short
}

fn resolve_frame_sim_time(time_val: Option<f64>, step: u64, prev_time: Option<f64>) -> f64 {
    match time_val {
        Some(t) => t,
        None => {
            let candidate = step as f64;
            match prev_time {
                Some(prev) if candidate <= prev => prev + 1.0,
                _ => candidate,
            }
        }
    }
}

fn build_extended_xyz_frame(
    header: header::ParsedHeader,
    cols: rows::FrameColumns,
    frame_idx: usize,
    header_line_no: usize,
    prev_time: Option<f64>,
    line_no: usize,
) -> Result<ExtendedXyzFrame> {
    let boundary = match header.pbc_flags {
        Some([true, _, _]) | Some([_, true, _]) => BoundaryMode::Periodic,
        _ => BoundaryMode::SoftWall,
    };
    let is_3d = match header.pbc_flags {
        Some([true, true, true]) => true,
        Some([true, true, false]) => false,
        _ => cols.has_nonzero_z || header.lattice.is_some_and(|l| l[2] > 1.0 + 1e-4),
    };
    let box_size = resolve_box_size(
        header.lattice,
        &cols.positions,
        is_3d,
        frame_idx + 1,
        header_line_no,
    )?;
    let order = cols.order_flags.any().then(|| OrderMetrics {
        per_particle_psi4: cols.psi4_vals,
        per_particle_psi6: cols.psi6_vals,
        per_particle_q4: cols.q4_vals,
        per_particle_q6: cols.q6_vals,
        ..OrderMetrics::default()
    });
    let step = header.step_val.unwrap_or(frame_idx as u64);
    let sim_time = resolve_frame_sim_time(header.time_val, step, prev_time);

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
            step,
            sim_time,
            box_size,
            is_3d,
            boundary,
            species_names: Vec::new().into(),
            species_masses: Vec::new().into(),
            species_radii: Vec::new().into(),
        },
        order,
        order_complete: false,
        has_explicit_time: header.time_val.is_some(),
        has_unwrapped_positions: cols.has_unwrapped,
        has_box: header.lattice.is_some(),
        has_boundary: header.pbc_flags.is_some(),
        has_mixed_boundary: header
            .pbc_flags
            .is_some_and(|[x, y, z]| x != y || (is_3d && z != x)),
    };
    reconcile_order_metrics(&mut frame, &header.kvs, cols.order_flags, line_no)?;
    Ok(frame)
}

fn read_extended_xyz_frames_from_reader_with_limits<R: BufRead>(
    reader: R,
    max_frames: usize,
    max_total_particles: usize,
    max_bytes: usize,
) -> Result<Vec<ExtendedXyzFrame>> {
    let limits = Limits {
        frames: max_frames,
        particles: max_total_particles,
        bytes: max_bytes,
    };
    parse_frames(reader, &limits, None).map(|(_, frames)| frames)
}

/// Parses a trajectory and returns the number of frames read with the frames kept.
///
/// `only` asks for a single frame, by index or the last one. Then no other frame stays in memory,
/// the limits apply to each frame on its own, and the reading ends at the wanted index.
fn parse_frames<R: BufRead>(
    mut reader: R,
    limits: &Limits,
    only: Option<Option<usize>>,
) -> Result<(usize, Vec<ExtendedXyzFrame>)> {
    let mut frames: Vec<ExtendedXyzFrame> = Vec::new();
    let mut count = 0usize;
    let mut prev_time = None;
    let mut total_particles = 0usize;
    let mut budget = ParsedBudget::new(limits.bytes);
    let mut species_meta = SpeciesMetadataAcc::default();
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    while let Some(n_particles) =
        read_next_particle_count(&mut reader, &mut line_buf, &mut line_no)?
    {
        if only.is_some() {
            frames.clear();
            total_particles = 0;
            budget.release();
        }
        if frames.len() >= limits.frames {
            bail!(
                "line {line_no}: trajectory frame count exceeds the maximum allowed ({})",
                limits.frames
            );
        }
        let max_total_particles = limits.particles;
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

        let frame_no = count + 1;
        line_buf.clear();
        if reader.read_line(&mut line_buf)? == 0 {
            bail!(
                "frame {frame_no}: unexpected EOF while reading header line after particle count {n_particles}"
            );
        }
        line_no += 1;
        let header_line_no = line_no;
        let header_line = line_buf.trim().to_string();
        let header = parse_frame_header(&header_line, frame_no, header_line_no, &mut species_meta)?;

        let cols = read_frame_particle_rows(
            &mut reader,
            &mut line_buf,
            &mut line_no,
            &mut budget,
            n_particles,
            &header.prop_specs,
            &mut species_meta,
        )?;
        let frame =
            build_extended_xyz_frame(header, cols, count, header_line_no, prev_time, line_no)?;
        prev_time = Some(frame.snapshot.sim_time);
        frames.push(frame);
        count += 1;
        if only.flatten() == Some(count - 1) {
            break;
        }
    }

    if frames.is_empty() {
        bail!("Extended XYZ file contains no frames");
    }

    budget.check(&species_meta.species_names)?;
    backfill_species_metadata(&mut frames, species_meta);
    Ok((count, frames))
}

/// Reads a multi-frame Extended XYZ trajectory from a `BufRead` stream into `Vec<ParticleSnapshot>`.
pub fn read_extended_xyz_from_reader<R: BufRead>(reader: R) -> Result<Vec<ParticleSnapshot>> {
    read_extended_xyz_frames_from_reader(reader)
        .map(|frames| frames.into_iter().map(|f| f.snapshot).collect())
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

/// Reads a multi-frame OVITO-compatible Extended XYZ trajectory (plain or `.gz`) from `path`,
/// returning both `ParticleSnapshot`s and any parsed per-frame `OrderMetrics`.
pub fn read_extended_xyz_frames(path: &Path) -> Result<Vec<ExtendedXyzFrame>> {
    let default_budget = usize::try_from(MAX_TRAJECTORY_BYTES).unwrap_or(usize::MAX);
    read_extended_xyz_frames_with_budget(path, default_budget)
}

/// Reads up to the frame at `index`, or to the end of the file without one, and returns the number
/// of frames read with the last of them. Only one frame is in memory at a time, so files beyond
/// the limits of a whole trajectory can be read too.
pub fn read_extended_xyz_frame(
    path: &Path,
    index: Option<usize>,
) -> Result<(usize, ExtendedXyzFrame)> {
    let (reader, _) = trajectory_reader(path, u64::MAX)?;
    let reader = LineLimit::new(reader);
    let limits = Limits {
        frames: MAX_TRAJECTORY_FRAMES,
        particles: MAX_TRAJECTORY_TOTAL_PARTICLES,
        bytes: usize::try_from(MAX_TRAJECTORY_BYTES).unwrap_or(usize::MAX),
    };
    let (count, mut frames) = parse_frames(reader, &limits, Some(index))
        .with_context(|| format!("failed to parse Extended XYZ file {}", path.display()))?;
    let frame = frames
        .pop()
        .context("Extended XYZ file contains no frames")?;
    Ok((count, frame))
}

/// Reads a multi-frame OVITO-compatible Extended XYZ trajectory (plain or `.gz`) from `path`.
pub fn read_extended_xyz(path: &Path) -> Result<Vec<ParticleSnapshot>> {
    read_extended_xyz_frames(path).map(|frames| frames.into_iter().map(|f| f.snapshot).collect())
}
