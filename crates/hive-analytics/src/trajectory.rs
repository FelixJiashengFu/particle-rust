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

const ID_ERR: &str = "particle IDs or species changed";
type Row<'a> = (u64, &'a str, DVec3, Option<DVec3>);
type FrameVecs = (Vec<DVec3>, Vec<DVec3>);

fn parse_row<'a>(line: &'a str, c: &Columns, dim: usize, step: u64) -> Result<Row<'a>> {
    let (mut id_tok, mut sp_tok, mut pos_t, mut vel_t, mut n) = (None, None, [""; 3], [""; 3], 0);
    for tok in line.split_whitespace() {
        ensure!(n < c.width, "wrong row width at step {step}");
        if n == c.id {
            id_tok = Some(tok);
        } else if n == c.species {
            sp_tok = Some(tok);
        } else if (c.position..c.position + 3).contains(&n) {
            pos_t[n - c.position] = tok;
        } else if let Some(v) = c.velocity {
            if (v..v + 3).contains(&n) {
                vel_t[n - v] = tok;
            }
        }
        n += 1;
    }
    ensure!(n == c.width, "wrong row width at step {step}");
    let parse_vec = |t: [&str; 3]| -> Result<DVec3> {
        let v = DVec3::new(t[0].parse()?, t[1].parse()?, t[2].parse()?);
        ensure!(
            v.is_finite() && (dim == 3 || v.z == 0.0),
            "invalid vector at step {step}"
        );
        Ok(v)
    };
    Ok((
        id_tok.context("missing id column")?.parse()?,
        sp_tok.context("missing species column")?,
        parse_vec(pos_t)?,
        c.velocity.map(|_| parse_vec(vel_t)).transpose()?,
    ))
}

struct FrameReader {
    reader: Box<dyn BufRead>,
    line_buf: String,
    id_to_index: Option<HashMap<u64, usize>>,
    seen: Vec<bool>,
}

impl FrameReader {
    fn next_line(&mut self) -> Result<bool> {
        self.line_buf.clear();
        Ok(self.reader.read_line(&mut self.line_buf)? > 0)
    }

    fn read_first(
        &mut self,
        n: usize,
        c: &Columns,
        dim: usize,
        step: u64,
        keep: bool,
    ) -> Result<(Vec<(u64, String)>, FrameVecs)> {
        let mut ids = Vec::with_capacity(n);
        let cap = if keep { n } else { 0 };
        let mut pos = Vec::with_capacity(cap);
        let mut vel = Vec::with_capacity(if c.velocity.is_some() { cap } else { 0 });
        let (mut sorted, mut last_id) = (true, None::<u64>);
        for _ in 0..n {
            ensure!(self.next_line()?, "truncated frame");
            let (id, sp, p, v) = parse_row(&self.line_buf, c, dim, step)?;
            sorted &= last_id.is_none_or(|prev| id > prev);
            last_id = Some(id);
            ids.push((id, sp.to_owned()));
            if keep {
                pos.push(p);
                vel.extend(v);
            }
        }
        if !sorted {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by_key(|&i| ids[i].0);
            ensure!(
                order.windows(2).all(|w| ids[w[0]].0 != ids[w[1]].0),
                "duplicate particle ID"
            );
            ids = order
                .iter()
                .map(|&i| (ids[i].0, std::mem::take(&mut ids[i].1)))
                .collect();
            if keep {
                pos = order.iter().map(|&i| pos[i]).collect();
                if !vel.is_empty() {
                    vel = order.iter().map(|&i| vel[i]).collect();
                }
            }
        }
        Ok((ids, (pos, vel)))
    }

    fn read_next(
        &mut self,
        ids: &[(u64, String)],
        c: &Columns,
        dim: usize,
        step: u64,
        keep: bool,
    ) -> Result<FrameVecs> {
        let (n, has_vel) = (ids.len(), c.velocity.is_some());
        let cap = if keep { n } else { 0 };
        let mut pos = Vec::with_capacity(cap);
        let mut vel = Vec::with_capacity(if has_vel { cap } else { 0 });
        let mut in_order = true;
        for idx in 0..n {
            ensure!(self.next_line()?, "truncated frame");
            let (id, sp, p, v) = parse_row(&self.line_buf, c, dim, step)?;
            if in_order {
                if id == ids[idx].0 {
                    ensure!(sp == ids[idx].1, ID_ERR);
                    if keep {
                        pos.push(p);
                        vel.extend(v);
                    }
                    continue;
                }
                in_order = false;
                self.id_to_index.get_or_insert_with(|| {
                    ids.iter().enumerate().map(|(i, (k, _))| (*k, i)).collect()
                });
                self.seen.resize(n, false);
                self.seen.fill(false);
                self.seen[..idx].fill(true);
                if keep {
                    pos.resize(n, DVec3::ZERO);
                    if has_vel {
                        vel.resize(n, DVec3::ZERO);
                    }
                }
            }
            let map = self.id_to_index.as_ref().context(ID_ERR)?;
            let &target = map.get(&id).context(ID_ERR)?;
            ensure!(!self.seen[target], "duplicate particle ID");
            ensure!(sp == ids[target].1, ID_ERR);
            self.seen[target] = true;
            if keep {
                pos[target] = p;
                if let Some(v) = v {
                    vel[target] = v;
                }
            }
        }
        Ok((pos, vel))
    }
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
        let mut fr = FrameReader {
            reader,
            line_buf: String::new(),
            id_to_index: None,
            seen: Vec::new(),
        };
        let mut trajectory = Self {
            dimensions: 0,
            cell: DVec3::ZERO,
            identities: Vec::new(),
            frames: Vec::new(),
        };
        let mut previous = None;
        while fr.next_line()? {
            let count = fr.line_buf.trim().parse::<usize>()?;
            ensure!(
                (1..=MAX_PARTICLE_COUNT as usize).contains(&count),
                "invalid particle count"
            );
            ensure!(fr.next_line()?, "missing frame header");
            let header =
                parse_trajectory_header(fr.line_buf.trim_end_matches(['\r', '\n']), fields)?;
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
            let keep = header.step >= start && stop.is_none_or(|end| header.step <= end);
            let (positions, velocities) = if previous.is_none() {
                let (identities, vecs) =
                    fr.read_first(count, &header.columns, header.dim, header.step, keep)?;
                trajectory.identities = identities;
                trajectory.cell = header.cell;
                trajectory.dimensions = header.dim;
                vecs
            } else {
                ensure!(count == trajectory.identities.len(), ID_ERR);
                fr.read_next(
                    &trajectory.identities,
                    &header.columns,
                    header.dim,
                    header.step,
                    keep,
                )?
            };
            previous = Some((header.step, header.time));
            if keep {
                trajectory.frames.push(Frame {
                    step: header.step,
                    time: header.time,
                    positions,
                    velocities,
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

#[cfg(test)]
mod tests;
