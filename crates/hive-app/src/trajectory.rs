use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use glam::DVec3;
use hive_analytics::scattering::direct_structure_factor;
use hive_analytics::spatial::{wrap_periodic_dvec3, SpatialGrid};
use hive_analytics::trajectory::{Fields, Frame, Trajectory};
use rayon::prelude::*;

#[derive(Debug, Clone, clap::Args)]
pub struct Window {
    /// Periodic HIVE Extended XYZ file, optionally gzip compressed
    trajectory: PathBuf,
    #[arg(long, default_value_t = 0)]
    start_step: u64,
    #[arg(long)]
    stop_step: Option<u64>,
}

impl Window {
    fn read(&self, fields: Fields) -> Result<Trajectory> {
        Trajectory::read(&self.trajectory, fields, self.start_step, self.stop_step)
    }
}

#[derive(Debug, Clone, clap::Subcommand)]
pub enum Analysis {
    /// Continuous pair survival and endpoint contact probabilities
    ContactSurvival {
        #[command(flatten)]
        window: Window,
        #[arg(long)]
        tracer: String,
        #[arg(long)]
        site: String,
        #[arg(long)]
        cutoff: f64,
        /// Maximum lag in frames (default half the window)
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Collective and independent-ion displacements in a neutral cell
    ChargeTransport {
        #[command(flatten)]
        window: Window,
        #[arg(long, required = true, value_name = "SPECIES=Q")]
        charge: Vec<String>,
        /// Thermal energy in model units
        #[arg(long)]
        kbt: f64,
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Velocity autocorrelation and moments of unwrapped displacement
    TracerDynamics {
        #[command(flatten)]
        window: Window,
        #[arg(long)]
        species: String,
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Direct static S(k) from the periodic cell's nonzero reciprocal vectors
    StructureFactor {
        #[command(flatten)]
        window: Window,
        /// Use only these particles, including for normalization (default all)
        #[arg(long)]
        species: Option<String>,
        /// Maximum angular wavenumber, inclusive (default 6 × 2π / longest side)
        #[arg(long)]
        k_max: Option<f64>,
        /// Radial bins, empty bins omitted
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..=65536))]
        bins: u32,
        /// Write one row per ±k pair, retaining directional information
        #[arg(long, conflicts_with = "bins")]
        per_mode: bool,
    },
    /// Tetrahedral order, coordination and neighbor exchange in 3D
    SiliconOrder {
        #[command(flatten)]
        window: Window,
        #[arg(long, default_value = "Si")]
        species: String,
        #[arg(long, default_value_t = 2.8)]
        cutoff: f64,
        #[arg(long)]
        per_site: bool,
    },
}

pub fn run(analysis: Analysis) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    match analysis {
        Analysis::ContactSurvival {
            window,
            tracer,
            site,
            cutoff,
            max_lag,
        } => contacts(
            &window.read(Fields::Positions)?,
            &tracer,
            &site,
            cutoff,
            max_lag,
            &mut out,
        )?,
        Analysis::ChargeTransport {
            window,
            charge,
            kbt,
            max_lag,
        } => transport(
            &window.read(Fields::Unwrapped)?,
            &charge,
            kbt,
            max_lag,
            &mut out,
        )?,
        Analysis::TracerDynamics {
            window,
            species,
            max_lag,
        } => dynamics(
            &window.read(Fields::UnwrappedAndVelocity)?,
            &species,
            max_lag,
            &mut out,
        )?,
        Analysis::StructureFactor {
            window,
            species,
            k_max,
            bins,
            per_mode,
        } => {
            let data = window.read(Fields::Positions)?;
            let spectrum = direct_structure_factor(&data, species.as_deref(), k_max)?;
            let frames = data.frames.len();
            let particles = spectrum.particles;
            let dimensions = data.dimensions;
            if per_mode {
                writeln!(
                    out,
                    "h,k,l,kx,ky,kz,k_magnitude,frames,particles,dimensions,s_k"
                )?;
                for mode in spectrum.modes {
                    let [h, k, l] = mode.indices;
                    let [x, y, z] = mode.wavevector.to_array();
                    writeln!(
                        out,
                        "{h},{k},{l},{x},{y},{z},{},{frames},{particles},{dimensions},{}",
                        mode.magnitude, mode.s_k
                    )?;
                }
            } else {
                writeln!(
                    out,
                    "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k"
                )?;
                for shell in spectrum.radial_average(bins as usize)? {
                    writeln!(
                        out,
                        "{},{},{},{},{frames},{particles},{dimensions},{}",
                        shell.k_min, shell.k_max, shell.k_mean, shell.modes, shell.s_k
                    )?;
                }
            }
        }
        Analysis::SiliconOrder {
            window,
            species,
            cutoff,
            per_site,
        } => silicon(
            &window.read(Fields::Positions)?,
            &species,
            cutoff,
            per_site,
            &mut out,
        )?,
    }
    out.flush()?;
    Ok(())
}

fn check_radius(data: &Trajectory, radius: f64) -> Result<()> {
    let limit = data.cell.to_array()[..data.dimensions]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    ensure!(
        radius > 0.0 && radius <= limit / 2.0,
        "cutoff must be positive and at most half the shortest periodic length"
    );
    Ok(())
}

fn minimum_image(dr: DVec3, cell: DVec3) -> DVec3 {
    dr - cell * (dr / cell).map(f64::round_ties_even)
}

fn ratio(numerator: f64, denominator: f64) -> Result<String> {
    if denominator == 0.0 {
        return Ok(String::new());
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(value.to_string())
}

fn contacts(
    data: &Trajectory,
    tracer: &str,
    site: &str,
    cutoff: f64,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    check_radius(data, cutoff)?;
    ensure!(tracer != site, "choose two different species");
    let left = data.species(tracer)?;
    let right = data.species(site)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let is_3d = data.dimensions == 3;
    let cutoff_sq = cutoff * cutoff;
    let history: Vec<_> = data
        .frames
        .par_iter()
        .map(|frame| {
            let grid = SpatialGrid::build_periodic_dvec3(
                &frame.positions,
                Some(&right),
                data.cell,
                is_3d,
                cutoff,
            );
            let mut pairs = HashSet::new();
            for &i in &left {
                let pi = frame.positions[i];
                let query = wrap_periodic_dvec3(pi, data.cell, is_3d);
                grid.for_each_candidate(query, |j| {
                    let dr = minimum_image(pi - frame.positions[j], data.cell);
                    if dr.length_squared() <= cutoff_sq {
                        pairs.insert((i, j));
                    }
                });
            }
            pairs
        })
        .collect();
    let mut counts = vec![(0u64, 0u64, 0u64); max + 1];
    for (origin, initial) in history.iter().enumerate() {
        let mut alive = initial.clone();
        for (current, (total, continuous, endpoint)) in history[origin..].iter().zip(&mut counts) {
            alive.retain(|pair| current.contains(pair));
            *total += initial.len() as u64;
            *continuous += alive.len() as u64;
            *endpoint += initial.intersection(current).count() as u64;
        }
    }
    writeln!(out, "lag_frames,lag_time,origins,pair_origins,continuous_pairs,endpoint_pairs,survival,endpoint_probability")?;
    for (lag, (total, continuous, endpoint)) in counts.into_iter().enumerate() {
        writeln!(
            out,
            "{lag},{},{},{total},{continuous},{endpoint},{},{}",
            lag as f64 * dt,
            history.len() - lag,
            ratio(continuous as f64, total as f64)?,
            ratio(endpoint as f64, total as f64)?
        )?;
    }
    Ok(())
}

fn charged_particles(data: &Trajectory, entries: &[String]) -> Result<Vec<(usize, f64)>> {
    let mut mapping = HashMap::new();
    for entry in entries {
        let (name, raw) = entry
            .split_once('=')
            .context("expected --charge Species=value")?;
        let q: f64 = raw.parse()?;
        ensure!(
            q.is_finite() && mapping.insert(name, q).is_none(),
            "invalid or duplicate charge for {name}"
        );
    }
    let mut ions = Vec::new();
    let mut species = HashSet::new();
    for (i, (_, name)) in data.identities.iter().enumerate() {
        species.insert(name);
        let &q = mapping
            .get(name.as_str())
            .with_context(|| format!("missing charge for {name}"))?;
        if q != 0.0 {
            ions.push((i, q));
        }
    }
    ensure!(
        species.len() == mapping.len() && !ions.is_empty(),
        "supply charges for exactly the species present, including neutrals"
    );
    let net: f64 = ions.iter().map(|(_, q)| q).sum();
    let total: f64 = ions.iter().map(|(_, q)| q.abs()).sum();
    ensure!(
        total.is_finite() && net.abs() <= 1e-12 * total,
        "non-neutral cell"
    );
    Ok(ions)
}

fn transport(
    data: &Trajectory,
    charges: &[String],
    kbt: f64,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(
        kbt.is_finite() && kbt > 0.0,
        "kbt must be positive and finite"
    );
    let ions = charged_particles(data, charges)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let dim = data.dimensions;
    let volume = data.cell.element_product();
    let frames = &data.frames;
    writeln!(out, "lag_frames,lag_time,origins,dimensions,cell_measure,kbt,charged_particles,collective_msd,self_msd,distinct_msd,collective_over_self,sigma_collective_lag,sigma_self_lag")?;
    for lag in 1..=max {
        let origins = frames.len() - lag;
        let time = lag as f64 * dt;
        let mut collective = 0.0;
        let mut independent = 0.0;
        for (a, b) in frames.iter().zip(&frames[lag..]) {
            let mut moment = DVec3::ZERO;
            for &(i, q) in &ions {
                let displacement = (b.positions[i] - a.positions[i]) * q;
                moment += displacement;
                independent += displacement.length_squared();
            }
            collective += moment.length_squared();
        }
        collective /= origins as f64;
        independent /= origins as f64;
        let denom = 2.0 * dim as f64 * volume * kbt * time;
        ensure!(
            denom.is_finite() && denom > 0.0 && collective.is_finite() && independent.is_finite(),
            "invalid transport result"
        );
        writeln!(
            out,
            "{lag},{time},{origins},{dim},{volume},{kbt},{},{collective},{independent},{},{},{},{}",
            ions.len(),
            collective - independent,
            ratio(collective, independent)?,
            ratio(collective, denom)?,
            ratio(independent, denom)?
        )?;
    }
    Ok(())
}

fn dynamics(
    data: &Trajectory,
    species: &str,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    let indices = data.species(species)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let frames = &data.frames;
    let d = data.dimensions as f64;
    let mut initial = 0.0;
    let mut previous = 0.0;
    let mut integral = 0.0;
    writeln!(out, "lag_frames,lag_time,origins,particles,dimensions,msd,fourth_moment,alpha2,vacf,normalized_vacf,diffusion_vacf_running,diffusion_msd_lag")?;
    for lag in 0..=max {
        let time = lag as f64 * dt;
        let origins = frames.len() - lag;
        let samples = (indices.len() * origins) as f64;
        let (mut msd, mut fourth, mut vacf) = (0.0, 0.0, 0.0);
        for (a, b) in frames.iter().zip(&frames[lag..]) {
            for &i in &indices {
                let r2 = a.positions[i].distance_squared(b.positions[i]);
                msd += r2;
                fourth += r2 * r2;
                vacf += a.velocities[i].dot(b.velocities[i]);
            }
        }
        msd /= samples;
        fourth /= samples;
        vacf /= samples;
        if lag == 0 {
            initial = vacf;
        } else {
            integral += (previous + vacf) * dt / (2.0 * d);
        }
        previous = vacf;
        let alpha = if msd == 0.0 {
            String::new()
        } else {
            let value = d * fourth / ((d + 2.0) * msd.powi(2)) - 1.0;
            ensure!(value.is_finite(), "invalid non-Gaussian parameter");
            value.to_string()
        };
        ensure!(
            vacf.is_finite() && integral.is_finite() && fourth.is_finite(),
            "invalid dynamics result"
        );
        writeln!(
            out,
            "{lag},{time},{origins},{},{d},{msd},{fourth},{alpha},{vacf},{},{integral},{}",
            indices.len(),
            ratio(vacf, initial)?,
            ratio(msd, 2.0 * d * time)?
        )?;
    }
    Ok(())
}

struct Site {
    q: f64,
    fourth: f64,
    shell: Vec<usize>,
}

#[inline]
fn insert_nearest(nearest: &mut [(f64, usize, DVec3); 4], r2: f64, j: usize, dr: DVec3) {
    // Keep just four neighbors in order. Breaking ties by smaller aligned index matches ID order.
    let rank =
        nearest.partition_point(|&(distance, idx, _)| distance < r2 || (distance == r2 && idx < j));
    if rank < 4 {
        nearest.copy_within(rank..3, rank + 1);
        nearest[rank] = (r2, j, dr);
    }
}

fn diff_sorted(current: &[usize], previous: &[usize]) -> (usize, usize) {
    let (mut a, mut b) = (0usize, 0usize);
    let (mut gained, mut lost) = (0usize, 0usize);
    while a < current.len() && b < previous.len() {
        match current[a].cmp(&previous[b]) {
            Ordering::Less => {
                gained += 1;
                a += 1;
            }
            Ordering::Greater => {
                lost += 1;
                b += 1;
            }
            Ordering::Equal => {
                a += 1;
                b += 1;
            }
        }
    }
    gained += current.len() - a;
    lost += previous.len() - b;
    (gained, lost)
}

fn tetrahedron(
    frame: &Frame,
    i: usize,
    indices: &[usize],
    grid: &SpatialGrid,
    cell: DVec3,
    cutoff: f64,
    site: &mut Site,
) -> Result<()> {
    site.shell.clear();
    let pi = frame.positions[i];
    let query = wrap_periodic_dvec3(pi, cell, true);
    let cutoff_sq = cutoff * cutoff;
    let mut nearest = [(f64::INFINITY, usize::MAX, DVec3::ZERO); 4];
    let mut err: Option<anyhow::Error> = None;
    grid.for_each_candidate(query, |j| {
        if err.is_some() || j == i {
            return;
        }
        let dr = minimum_image(frame.positions[j] - pi, cell);
        let r2 = dr.length_squared();
        if !(r2.is_finite() && r2 > 0.0) {
            err = Some(anyhow::anyhow!(
                "invalid or coincident particles at step {}",
                frame.step
            ));
            return;
        }
        if r2 < cutoff_sq {
            site.shell.push(j);
        }
        insert_nearest(&mut nearest, r2, j, dr);
    });
    if let Some(e) = err {
        return Err(e);
    }
    site.shell.sort_unstable();

    if nearest[3].0 > cutoff_sq {
        let max_radius = 0.5 * cell.length();
        let max_box_len = cell.max_element();
        let mut search_radius = cutoff * 2.0;
        let mut resolved = false;
        while search_radius < max_radius {
            nearest = [(f64::INFINITY, usize::MAX, DVec3::ZERO); 4];
            let query_radius = (search_radius * (1.0 + 1e-5)
                + 1e-5
                + 4.0 * f32::EPSILON as f64 * max_box_len) as f32;
            let mut expand_err: Option<anyhow::Error> = None;
            grid.for_each_candidate_within(query, query_radius, |j| {
                if expand_err.is_some() || j == i {
                    return;
                }
                let dr = minimum_image(frame.positions[j] - pi, cell);
                let r2 = dr.length_squared();
                if !(r2.is_finite() && r2 > 0.0) {
                    expand_err = Some(anyhow::anyhow!(
                        "invalid or coincident particles at step {}",
                        frame.step
                    ));
                    return;
                }
                insert_nearest(&mut nearest, r2, j, dr);
            });
            if let Some(e) = expand_err {
                return Err(e);
            }
            if nearest[3].0 <= search_radius * search_radius {
                resolved = true;
                break;
            }
            search_radius *= 2.0;
        }
        if !resolved {
            nearest = [(f64::INFINITY, usize::MAX, DVec3::ZERO); 4];
            for &j in indices {
                if j == i {
                    continue;
                }
                let dr = minimum_image(frame.positions[j] - pi, cell);
                let r2 = dr.length_squared();
                ensure!(
                    r2.is_finite() && r2 > 0.0,
                    "invalid or coincident particles at step {}",
                    frame.step
                );
                insert_nearest(&mut nearest, r2, j, dr);
            }
        }
    }

    let directions = nearest.map(|(r2, _, dr)| dr / r2.sqrt());
    let mut q = 1.0;
    for (j, direction) in directions.iter().enumerate() {
        for other in &directions[..j] {
            q -= 0.375 * (direction.dot(*other) + 1.0 / 3.0).powi(2);
        }
    }
    site.q = q;
    site.fourth = nearest[3].0.sqrt();
    Ok(())
}

fn silicon(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
    per_site: bool,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(
        data.dimensions == 3,
        "tetrahedral analysis requires a periodic 3D cell"
    );
    check_radius(data, cutoff)?;
    let indices = data.species(species)?;
    ensure!(indices.len() >= 5, "need at least four like neighbors");
    let count = indices.len() as f64;
    if per_site {
        writeln!(
            out,
            "step,time,id,coordination,tetrahedral_q,fourth_distance,previous_step,gained,lost"
        )?;
    } else {
        writeln!(out, "step,time,particles,mean_tetrahedral_q,mean_coordination,under_four_fraction,four_neighbors_fraction,over_four_fraction,previous_step,mean_gained,mean_lost")?;
    }
    let mut current: Vec<Site> = (0..indices.len())
        .map(|_| Site {
            q: 0.0,
            fourth: 0.0,
            shell: Vec::new(),
        })
        .collect();
    let mut previous: Vec<Site> = (0..indices.len())
        .map(|_| Site {
            q: 0.0,
            fourth: 0.0,
            shell: Vec::new(),
        })
        .collect();
    let mut has_previous = false;
    let mut previous_step = String::new();
    for frame in &data.frames {
        let grid = SpatialGrid::build_periodic_dvec3(
            &frame.positions,
            Some(&indices),
            data.cell,
            true,
            cutoff,
        );
        current
            .par_iter_mut()
            .zip(indices.par_iter())
            .try_for_each(|(site, &i)| {
                tetrahedron(frame, i, &indices, &grid, data.cell, cutoff, site)
            })?;
        let mut gained = 0;
        let mut lost = 0;
        let mut bins = [0usize; 3];
        let mut coordination = 0;
        let mut order = 0.0;
        for (k, site) in current.iter().enumerate() {
            let n = site.shell.len();
            bins[if n < 4 {
                0
            } else if n == 4 {
                1
            } else {
                2
            }] += 1;
            coordination += n;
            order += site.q;
            let exchange = has_previous.then(|| {
                let (new, gone) = diff_sorted(&site.shell, &previous[k].shell);
                gained += new;
                lost += gone;
                (new, gone)
            });
            if per_site {
                let changes = exchange.map_or_else(|| ",".to_owned(), |(a, b)| format!("{a},{b}"));
                writeln!(
                    out,
                    "{},{},{},{n},{},{},{previous_step},{changes}",
                    frame.step, frame.time, data.identities[indices[k]].0, site.q, site.fourth
                )?;
            }
        }
        if !per_site {
            let changes = if !has_previous {
                ",".to_owned()
            } else {
                format!("{},{}", gained as f64 / count, lost as f64 / count)
            };
            let [under, four, over] = bins.map(|n| n as f64 / count);
            writeln!(
                out,
                "{},{},{count},{},{},{under},{four},{over},{previous_step},{changes}",
                frame.step,
                frame.time,
                order / count,
                coordination as f64 / count
            )?;
        }
        previous_step = frame.step.to_string();
        std::mem::swap(&mut previous, &mut current);
        has_previous = true;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_contacts(
        data: &Trajectory,
        tracer: &str,
        site: &str,
        cutoff: f64,
        max_lag: Option<usize>,
    ) -> Result<Vec<u8>> {
        check_radius(data, cutoff)?;
        ensure!(tracer != site, "choose two different species");
        let left = data.species(tracer)?;
        let right = data.species(site)?;
        let (max, dt) = data.lag_grid(max_lag)?;
        let history: Vec<_> = data
            .frames
            .iter()
            .map(|frame| {
                let mut pairs = HashSet::new();
                for &i in &left {
                    for &j in &right {
                        let dr = minimum_image(frame.positions[i] - frame.positions[j], data.cell);
                        if dr.length_squared() <= cutoff * cutoff {
                            pairs.insert((i, j));
                        }
                    }
                }
                pairs
            })
            .collect();
        let mut counts = vec![(0u64, 0u64, 0u64); max + 1];
        for (origin, initial) in history.iter().enumerate() {
            let mut alive = initial.clone();
            for (current, (total, continuous, endpoint)) in
                history[origin..].iter().zip(&mut counts)
            {
                alive.retain(|pair| current.contains(pair));
                *total += initial.len() as u64;
                *continuous += alive.len() as u64;
                *endpoint += initial.intersection(current).count() as u64;
            }
        }
        let mut out = Vec::new();
        writeln!(out, "lag_frames,lag_time,origins,pair_origins,continuous_pairs,endpoint_pairs,survival,endpoint_probability")?;
        for (lag, (total, continuous, endpoint)) in counts.into_iter().enumerate() {
            writeln!(
                out,
                "{lag},{},{},{total},{continuous},{endpoint},{},{}",
                lag as f64 * dt,
                history.len() - lag,
                ratio(continuous as f64, total as f64)?,
                ratio(endpoint as f64, total as f64)?
            )?;
        }
        Ok(out)
    }

    fn brute_silicon(
        data: &Trajectory,
        species: &str,
        cutoff: f64,
        per_site: bool,
    ) -> Result<Vec<u8>> {
        ensure!(
            data.dimensions == 3,
            "tetrahedral analysis requires a periodic 3D cell"
        );
        check_radius(data, cutoff)?;
        let indices = data.species(species)?;
        ensure!(indices.len() >= 5, "need at least four like neighbors");
        let count = indices.len() as f64;
        let mut out = Vec::new();
        if per_site {
            writeln!(
                out,
                "step,time,id,coordination,tetrahedral_q,fourth_distance,previous_step,gained,lost"
            )?;
        } else {
            writeln!(out, "step,time,particles,mean_tetrahedral_q,mean_coordination,under_four_fraction,four_neighbors_fraction,over_four_fraction,previous_step,mean_gained,mean_lost")?;
        }
        let mut previous: Vec<HashSet<usize>> = Vec::new();
        let mut previous_step = String::new();
        for frame in &data.frames {
            let mut sites = Vec::with_capacity(indices.len());
            for &i in &indices {
                let mut shell = HashSet::new();
                let mut nearest = [(f64::INFINITY, DVec3::ZERO); 4];
                for &j in &indices {
                    if j == i {
                        continue;
                    }
                    let dr = minimum_image(frame.positions[j] - frame.positions[i], data.cell);
                    let r2 = dr.length_squared();
                    ensure!(
                        r2.is_finite() && r2 > 0.0,
                        "invalid or coincident particles at step {}",
                        frame.step
                    );
                    if r2 < cutoff * cutoff {
                        shell.insert(j);
                    }
                    let rank = nearest.partition_point(|(distance, _)| *distance <= r2);
                    if rank < 4 {
                        nearest.copy_within(rank..3, rank + 1);
                        nearest[rank] = (r2, dr);
                    }
                }
                let directions = nearest.map(|(r2, dr)| dr / r2.sqrt());
                let mut q = 1.0;
                for (j, direction) in directions.iter().enumerate() {
                    for other in &directions[..j] {
                        q -= 0.375 * (direction.dot(*other) + 1.0 / 3.0).powi(2);
                    }
                }
                sites.push((q, nearest[3].0.sqrt(), shell));
            }
            let mut gained = 0;
            let mut lost = 0;
            let mut bins = [0usize; 3];
            let mut coordination = 0;
            let mut order = 0.0;
            for (k, (q, fourth, shell)) in sites.iter().enumerate() {
                let n = shell.len();
                bins[if n < 4 {
                    0
                } else if n == 4 {
                    1
                } else {
                    2
                }] += 1;
                coordination += n;
                order += *q;
                let exchange = previous.get(k).map(|prev| {
                    let new = shell.difference(prev).count();
                    let gone = prev.difference(shell).count();
                    gained += new;
                    lost += gone;
                    (new, gone)
                });
                if per_site {
                    let changes =
                        exchange.map_or_else(|| ",".to_owned(), |(a, b)| format!("{a},{b}"));
                    writeln!(
                        out,
                        "{},{},{},{n},{q},{fourth},{previous_step},{changes}",
                        frame.step, frame.time, data.identities[indices[k]].0
                    )?;
                }
            }
            if !per_site {
                let changes = if previous.is_empty() {
                    ",".to_owned()
                } else {
                    format!("{},{}", gained as f64 / count, lost as f64 / count)
                };
                let [under, four, over] = bins.map(|n| n as f64 / count);
                writeln!(
                    out,
                    "{},{},{count},{},{},{under},{four},{over},{previous_step},{changes}",
                    frame.step,
                    frame.time,
                    order / count,
                    coordination as f64 / count
                )?;
            }
            previous_step = frame.step.to_string();
            previous = sites.into_iter().map(|(_, _, shell)| shell).collect();
        }
        Ok(out)
    }

    #[test]
    fn contacts_matches_brute_force_2d_and_3d_boundary_and_exact_cutoff() {
        // 2D periodic cell with boundary-straddling and exact-cutoff pairs
        let cell_2d = DVec3::new(10.0, 10.0, 1.0);
        let cutoff = 2.0;
        let data_2d = Trajectory {
            dimensions: 2,
            cell: cell_2d,
            identities: vec![
                (1, "Li".into()),
                (2, "Li".into()),
                (3, "O".into()),
                (4, "O".into()),
                (5, "O".into()),
            ],
            frames: vec![
                Frame {
                    step: 0,
                    time: 0.0,
                    positions: vec![
                        DVec3::new(0.1, 0.1, 0.0),
                        DVec3::new(5.0, 5.0, 0.0),
                        DVec3::new(9.9, 9.9, 0.0), // straddles corner within cutoff
                        DVec3::new(2.1, 0.1, 0.0), // exact cutoff = 2.0
                        DVec3::new(-0.1, 10.1, 0.0), // unwrapped negative/overflow coord
                    ],
                    velocities: Vec::new(),
                },
                Frame {
                    step: 10,
                    time: 1.0,
                    positions: vec![
                        DVec3::new(0.1, 0.1, 0.0),
                        DVec3::new(5.0, 5.0, 0.0),
                        DVec3::new(9.8, 9.8, 0.0),
                        DVec3::new(2.100001, 0.1, 0.0), // just outside cutoff
                        DVec3::new(5.0, 7.0, 0.0),      // exact cutoff from Li #2
                    ],
                    velocities: Vec::new(),
                },
                Frame {
                    step: 20,
                    time: 2.0,
                    positions: vec![
                        DVec3::new(0.1, 0.1, 0.0),
                        DVec3::new(5.0, 5.0, 0.0),
                        DVec3::new(9.9, 9.9, 0.0),
                        DVec3::new(2.1, 0.1, 0.0),
                        DVec3::new(5.0, 6.5, 0.0),
                    ],
                    velocities: Vec::new(),
                },
            ],
        };
        let expected_2d = brute_contacts(&data_2d, "Li", "O", cutoff, None).unwrap();
        let mut actual_2d = Vec::new();
        contacts(&data_2d, "Li", "O", cutoff, None, &mut actual_2d).unwrap();
        assert_eq!(actual_2d, expected_2d);

        // 3D periodic cell with boundary-straddling and exact-cutoff pairs
        let cell_3d = DVec3::new(12.0, 12.0, 12.0);
        let data_3d = Trajectory {
            dimensions: 3,
            cell: cell_3d,
            identities: vec![
                (10, "Li".into()),
                (20, "Li".into()),
                (30, "O".into()),
                (40, "O".into()),
                (50, "O".into()),
            ],
            frames: vec![
                Frame {
                    step: 0,
                    time: 0.0,
                    positions: vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(6.0, 6.0, 6.0),
                        DVec3::new(10.0, 0.0, 0.0), // exact cutoff across x=0
                        DVec3::new(11.5, 11.5, 11.5),
                        DVec3::new(6.0, 6.0, 8.0), // exact cutoff along z
                    ],
                    velocities: Vec::new(),
                },
                Frame {
                    step: 5,
                    time: 0.5,
                    positions: vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(6.0, 6.0, 6.0),
                        DVec3::new(9.99, 0.0, 0.0),
                        DVec3::new(11.5, 11.5, 11.5),
                        DVec3::new(6.0, 6.0, 7.9),
                    ],
                    velocities: Vec::new(),
                },
            ],
        };
        let expected_3d = brute_contacts(&data_3d, "Li", "O", cutoff, Some(1)).unwrap();
        let mut actual_3d = Vec::new();
        contacts(&data_3d, "Li", "O", cutoff, Some(1), &mut actual_3d).unwrap();
        assert_eq!(actual_3d, expected_3d);
    }

    #[test]
    fn silicon_matches_brute_force_ties_boundary_and_under_coordinated() {
        // 3D periodic cell with:
        // - equal-distance ties (6 equidistant neighbors on cubic axes at distance 2.0)
        // - boundary-straddling neighbors across x/y/z = 0
        // - exact-cutoff neighbor (excluded from shell because shell uses `< cutoff * cutoff`)
        // - under-coordinated sparse site (0 neighbors inside cutoff=2.5, requiring expansion & fallback)
        let cell = DVec3::new(24.0, 24.0, 24.0);
        let cutoff = 2.5;
        let data = Trajectory {
            dimensions: 3,
            cell,
            identities: (0..10).map(|id| (id as u64 + 1, "Si".into())).collect(),
            frames: vec![
                Frame {
                    step: 0,
                    time: 0.0,
                    positions: vec![
                        DVec3::new(0.0, 0.0, 0.0), // center with 6-way tie at r=2.0
                        DVec3::new(2.0, 0.0, 0.0),
                        DVec3::new(22.0, 0.0, 0.0), // -2.0 across periodic face
                        DVec3::new(0.0, 2.0, 0.0),
                        DVec3::new(0.0, 22.0, 0.0),
                        DVec3::new(0.0, 0.0, 2.0),
                        DVec3::new(0.0, 0.0, 22.0),
                        DVec3::new(2.5, 0.0, 0.0), // exact cutoff distance
                        DVec3::new(12.0, 12.0, 12.0), // sparse site: no neighbors within cutoff
                        DVec3::new(15.5, 12.0, 12.0), // 3.5 away from sparse site
                    ],
                    velocities: Vec::new(),
                },
                Frame {
                    step: 10,
                    time: 1.0,
                    positions: vec![
                        DVec3::new(0.0, 0.0, 0.0),
                        DVec3::new(2.0, 0.0, 0.0),
                        DVec3::new(21.4, 0.0, 0.0), // moved outside cutoff (lost)
                        DVec3::new(0.0, 2.0, 0.0),
                        DVec3::new(0.0, 22.0, 0.0),
                        DVec3::new(0.0, 0.0, 2.0),
                        DVec3::new(0.0, 0.0, 22.0),
                        DVec3::new(2.4, 0.0, 0.0), // moved inside cutoff (gained)
                        DVec3::new(12.0, 12.0, 12.0),
                        DVec3::new(14.0, 12.0, 12.0), // moved inside cutoff of sparse site
                    ],
                    velocities: Vec::new(),
                },
            ],
        };

        for per_site in [false, true] {
            let expected = brute_silicon(&data, "Si", cutoff, per_site).unwrap();
            let mut actual = Vec::new();
            silicon(&data, "Si", cutoff, per_site, &mut actual).unwrap();
            assert_eq!(
                String::from_utf8(actual).unwrap(),
                String::from_utf8(expected).unwrap(),
                "mismatch for per_site={per_site}"
            );
        }
    }

    #[test]
    fn silicon_rejects_coincident_particles() {
        let cell = DVec3::new(10.0, 10.0, 10.0);
        let data = Trajectory {
            dimensions: 3,
            cell,
            identities: (0..5).map(|id| (id as u64, "Si".into())).collect(),
            frames: vec![Frame {
                step: 42,
                time: 0.42,
                positions: vec![
                    DVec3::new(1.0, 1.0, 1.0),
                    DVec3::new(11.0, 1.0, 1.0), // periodically coincident with particle 0
                    DVec3::new(3.0, 1.0, 1.0),
                    DVec3::new(1.0, 3.0, 1.0),
                    DVec3::new(1.0, 1.0, 3.0),
                ],
                velocities: Vec::new(),
            }],
        };
        let mut out = Vec::new();
        let err = silicon(&data, "Si", 2.5, false, &mut out).unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid or coincident particles at step 42"
        );
    }
}
