//! Strict, ID-aligned trajectories for correlations. Replay may infer missing
//! columns, but such defaults would silently invalidate transport measurements.
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use glam::DVec3;
use hive_core::MAX_PARTICLE_COUNT;

use crate::export::{
    parse_extxyz_header_kv, trajectory_reader, MAX_EXTXYZ_COLUMNS, MAX_TRAJECTORY_BYTES,
};

pub use crate::replicates::{
    aggregate_scalars, mean_finite, plateau_range, plateau_window_info, validate_replicates,
    PlateauWindow, ScalarAggregate, ValidatedReplicates,
};

#[derive(Clone, Copy)]
pub enum Fields {
    Positions,
    Unwrapped,
    UnwrappedAndVelocity,
}

pub struct Frame {
    pub step: u64,
    pub time: f64,
    pub positions: Vec<DVec3>,
    pub velocities: Vec<DVec3>,
}

pub struct Trajectory {
    pub dimensions: usize,
    pub cell: DVec3,
    pub identities: Vec<(u64, String)>,
    pub frames: Vec<Frame>,
}

struct Columns {
    width: usize,
    id: usize,
    species: usize,
    position: usize,
    velocity: Option<usize>,
}

impl Columns {
    fn parse(properties: &str, fields: Fields) -> Result<Self> {
        let mut columns = HashMap::new();
        let mut width = 0usize;
        let parts: Vec<_> = properties
            .split(':')
            .take(MAX_EXTXYZ_COLUMNS * 3 + 1)
            .collect();
        ensure!(
            parts.len() <= MAX_EXTXYZ_COLUMNS * 3,
            "too many trajectory properties"
        );
        let (triples, remainder) = parts.as_chunks::<3>();
        ensure!(remainder.is_empty(), "incomplete Properties descriptor");
        for &[key, kind, size] in triples {
            let size: usize = size.parse()?;
            ensure!(
                size > 0 && !columns.contains_key(key),
                "invalid or duplicate property {key}"
            );
            columns.insert(key, (kind, size, width));
            width = width.checked_add(size).context("column count overflow")?;
            ensure!(width <= MAX_EXTXYZ_COLUMNS, "too many trajectory columns");
        }
        let column = |name: &str, kind: &str, size: usize| {
            columns
                .get(name)
                .filter(|&&(k, s, _)| k == kind && s == size)
                .map(|&(_, _, offset)| offset)
                .with_context(|| format!("missing or invalid property {name}"))
        };
        let pos = if matches!(fields, Fields::Positions) {
            "pos"
        } else {
            "unwrapped_pos"
        };
        Ok(Self {
            width,
            id: column("id", "I", 1)?,
            species: column("species", "S", 1)?,
            position: column(pos, "R", 3)?,
            velocity: matches!(fields, Fields::UnwrappedAndVelocity)
                .then(|| column("velo", "R", 3))
                .transpose()?,
        })
    }
}

fn cell_geometry(lattice: &str, flags: &str) -> Result<(usize, DVec3)> {
    let dimensions = match flags.split_whitespace().collect::<Vec<_>>().as_slice() {
        ["T", "T", "F"] => 2,
        ["T", "T", "T"] => 3,
        _ => anyhow::bail!("expected a periodic HIVE film or bulk cell"),
    };
    let values: Vec<f64> = lattice
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    ensure!(
        values.len() == 9
            && values
                .iter()
                .enumerate()
                .all(|(i, &x)| { x.is_finite() && (i % 4 == 0 || x == 0.0) }),
        "expected a finite orthorhombic cell"
    );
    let cell = DVec3::new(
        values[0],
        values[4],
        if dimensions == 3 { values[8] } else { 1.0 },
    );
    ensure!(
        cell.min_element() > 0.0,
        "expected positive periodic lengths"
    );
    Ok((dimensions, cell))
}

/// Minimum-image periodic displacement in an orthorhombic cell.
#[inline]
pub fn minimum_image(dr: DVec3, cell: DVec3) -> DVec3 {
    dr - cell * (dr / cell).map(f64::round_ties_even)
}

struct ParsedTrajectoryHeader {
    step: u64,
    time: f64,
    dim: usize,
    cell: DVec3,
    columns: Columns,
}

fn parse_trajectory_header(header: &str, fields: Fields) -> Result<ParsedTrajectoryHeader> {
    let mut metadata = HashMap::new();
    for (key, value) in parse_extxyz_header_kv(header) {
        ensure!(
            metadata.insert(key, value).is_none(),
            "duplicate header field"
        );
    }
    let field = |key: &str| metadata.get(key).with_context(|| format!("missing {key}"));
    let step: u64 = field("Step")?.parse()?;
    let time: f64 = field("Time")?.parse()?;
    ensure!(time.is_finite(), "non-finite time at step {step}");
    let (dim, cell) = cell_geometry(field("Lattice")?, field("pbc")?)?;
    let columns = Columns::parse(field("Properties")?, fields)?;
    Ok(ParsedTrajectoryHeader {
        step,
        time,
        dim,
        cell,
        columns,
    })
}

struct ParsedFrameRows {
    identities: Vec<(u64, String)>,
    positions: Vec<DVec3>,
    velocities: Vec<DVec3>,
}

fn read_frame_rows<I>(
    lines: &mut I,
    count: usize,
    step: u64,
    dim: usize,
    columns: &Columns,
) -> Result<ParsedFrameRows>
where
    I: Iterator<Item = std::io::Result<String>>,
{
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let line = lines.next().context("truncated frame")??;
        let tokens: Vec<_> = line.split_whitespace().take(columns.width + 1).collect();
        ensure!(
            tokens.len() == columns.width,
            "wrong row width at step {step}"
        );
        let vector = |i: usize| -> Result<DVec3> {
            let v = DVec3::new(
                tokens[i].parse()?,
                tokens[i + 1].parse()?,
                tokens[i + 2].parse()?,
            );
            ensure!(
                v.is_finite() && (dim == 3 || v.z == 0.0),
                "invalid vector at step {step}"
            );
            Ok(v)
        };
        let id: u64 = tokens[columns.id].parse()?;
        rows.push((
            id,
            tokens[columns.species].to_owned(),
            vector(columns.position)?,
            columns.velocity.map(vector).transpose()?,
        ));
    }
    rows.sort_unstable_by_key(|row| row.0);
    ensure!(
        rows.windows(2).all(|w| w[0].0 != w[1].0),
        "duplicate particle ID"
    );
    let mut identities = Vec::with_capacity(count);
    let mut positions = Vec::with_capacity(count);
    let mut velocities = Vec::new();
    for (id, name, position, velocity) in rows {
        identities.push((id, name));
        positions.push(position);
        if let Some(v) = velocity {
            velocities.push(v);
        }
    }
    Ok(ParsedFrameRows {
        identities,
        positions,
        velocities,
    })
}

impl Trajectory {
    pub(crate) fn validate_frames(&self, require_velocity: bool) -> Result<()> {
        ensure!(
            matches!(self.dimensions, 2 | 3)
                && self.cell.is_finite()
                && self.cell.min_element() > 0.0,
            "invalid periodic cell"
        );
        ensure!(
            self.frames
                .iter()
                .all(|frame| frame.positions.len() == self.identities.len()
                    && (!require_velocity || frame.velocities.len() == self.identities.len())),
            "incomplete trajectory frame"
        );
        Ok(())
    }

    pub fn check_cutoff(&self, radius: f64) -> Result<()> {
        self.validate_frames(false)?;
        let limit = self.cell.to_array()[..self.dimensions]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        ensure!(
            radius.is_finite() && radius > 0.0 && radius <= limit / 2.0,
            "cutoff must be positive and at most half the shortest periodic length"
        );
        Ok(())
    }

    pub fn read(path: &Path, fields: Fields, start: u64, stop: Option<u64>) -> Result<Self> {
        ensure!(stop.is_none_or(|end| end >= start), "invalid step window");
        let (reader, _) = trajectory_reader(path, MAX_TRAJECTORY_BYTES)?;
        let mut lines = reader.lines();
        let mut trajectory = Self {
            dimensions: 0,
            cell: DVec3::ZERO,
            identities: Vec::new(),
            frames: Vec::new(),
        };
        let mut previous = None;
        while let Some(line) = lines.next() {
            let count = line?.trim().parse::<usize>()?;
            ensure!(
                (1..=MAX_PARTICLE_COUNT as usize).contains(&count),
                "invalid particle count"
            );
            let header_line = lines.next().context("missing frame header")??;
            let header = parse_trajectory_header(&header_line, fields)?;
            if let Some((s, t)) = previous {
                ensure!(
                    header.step > s && header.time > t,
                    "non-increasing step or time"
                );
                ensure!(
                    header.dim == trajectory.dimensions && header.cell == trajectory.cell,
                    "cell changed"
                );
            }
            let rows =
                read_frame_rows(&mut lines, count, header.step, header.dim, &header.columns)?;
            if previous.is_none() {
                trajectory.identities = rows.identities;
                trajectory.cell = header.cell;
                trajectory.dimensions = header.dim;
            } else {
                ensure!(
                    rows.identities == trajectory.identities,
                    "particle IDs or species changed"
                );
            }
            previous = Some((header.step, header.time));
            if header.step >= start && stop.is_none_or(|end| header.step <= end) {
                trajectory.frames.push(Frame {
                    step: header.step,
                    time: header.time,
                    positions: rows.positions,
                    velocities: rows.velocities,
                });
            }
        }
        ensure!(
            !trajectory.frames.is_empty(),
            "no frames in selected window"
        );
        Ok(trajectory)
    }

    pub fn species(&self, name: &str) -> Result<Vec<usize>> {
        let indices: Vec<_> = self
            .identities
            .iter()
            .enumerate()
            .filter_map(|(i, (_, s))| (s == name).then_some(i))
            .collect();
        ensure!(!indices.is_empty(), "unknown species {name}");
        Ok(indices)
    }

    pub fn lag_grid(&self, maximum: Option<usize>) -> Result<(usize, f64)> {
        let n = self.frames.len();
        ensure!(n >= 2, "need at least two selected frames");
        let stride = self.frames[1]
            .step
            .checked_sub(self.frames[0].step)
            .context("non-increasing step")?;
        let dt = (self.frames[n - 1].time - self.frames[0].time) / (n - 1) as f64;
        ensure!(
            dt.is_finite()
                && dt > 0.0
                && stride > 0
                && self.frames.windows(2).all(|w| {
                    w[1].step.checked_sub(w[0].step) == Some(stride)
                        && (w[1].time - w[0].time - dt).abs() <= 2e-8 + 1e-5 * dt
                }),
            "uneven sampling, omit a short final interval with --stop-step"
        );
        let max = maximum.unwrap_or(n / 2);
        ensure!((1..n).contains(&max), "invalid maximum lag");
        Ok((max, dt))
    }
}
