//! Species-aware first-shell measurements with optional ID-aligned deformation analysis.
use crate::{deformation, spatial::SpatialGrid};
use anyhow::{ensure, Context, Result};
use glam::DVec3;
use hive_core::{BoundaryMode, ParticleSnapshot};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const MAX_LAB_PARTICLES: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    pub center: Option<usize>,
    pub neighbor: Option<usize>,
    pub cutoff: f32,
    /// None for shells without a known target. This is a geometric criterion.
    pub target: Option<u32>,
    pub angle_deg: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalMap {
    pub step: u64,
    pub reference_step: Option<u64>,
    pub lengths: [f32; 3],
    pub is_3d: bool,
    pub periodic: bool,
    pub species: Vec<String>,
    pub probe: Probe,
    pub sites: Vec<Site>,
    pub stats: ShellStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Site {
    pub id: u32,
    pub kind: u32,
    pub position: [f32; 3],
    /// Indices into LocalMap.sites. None marks a particle outside the center selection.
    pub neighbors: Option<Vec<usize>>,
    pub mean_distance: Option<f64>,
    pub shift: Option<f64>,
    pub d2_min: Option<f64>,
    pub dilation: Option<f64>,
    pub lost: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellStats {
    pub centers: usize,
    pub mean_coordination: f64,
    pub mismatches: Option<usize>,
    pub mean_distance: Option<f64>,
    pub distance_sd: Option<f64>,
    pub angle_rms_deg: Option<f64>,
    pub rms_shift: Option<f64>,
    pub fitted: usize,
    pub mean_d2_min: Option<f64>,
    pub histogram: Vec<usize>,
}

fn validate(s: &ParticleSnapshot, probe: Probe) -> Result<()> {
    let n = s.len();
    ensure!(
        (1..=MAX_LAB_PARTICLES).contains(&n),
        "Local analysis requires 1–{MAX_LAB_PARTICLES} particles"
    );
    ensure!(
        s.types.len() == n
            && s.orig_ids.len() == n
            && s.types
                .iter()
                .all(|&t| (t as usize) < s.species_names.len()),
        "Missing species or particle IDs"
    );
    ensure!(
        s.positions.iter().flatten().all(|x| x.is_finite()),
        "Non-finite position"
    );
    let dims = if s.is_3d { 3 } else { 2 };
    ensure!(
        probe.cutoff.is_finite() && probe.cutoff > 0.,
        "Choose a positive cutoff"
    );
    for &l in &s.box_size[..dims] {
        ensure!(l.is_finite() && l > 0., "Invalid box length");
        ensure!(
            s.boundary != BoundaryMode::Periodic || 2. * probe.cutoff < l,
            "Keep the cutoff below half the shortest periodic box length"
        );
    }
    for species in [probe.center, probe.neighbor].into_iter().flatten() {
        ensure!(species < s.species_names.len(), "Unknown probe species");
    }
    ensure!(
        probe.angle_deg.is_none_or(|x| (0.0..=180.0).contains(&x)),
        "Invalid reference angle"
    );
    Ok(())
}

fn delta(s: &ParticleSnapshot, i: usize, j: usize) -> DVec3 {
    DVec3::from_array(
        s.min_image_delta(s.positions[j], s.positions[i])
            .map(f64::from),
    )
}

fn neighbors(
    s: &ParticleSnapshot,
    grid: &SpatialGrid,
    probe: Probe,
    i: usize,
) -> Result<Vec<usize>> {
    let mut list = Vec::new();
    grid.for_each_candidate(s.positions[i], |j| {
        if i != j
            && probe.neighbor.is_none_or(|v| v == s.types[j] as usize)
            && delta(s, i, j).length_squared() < f64::from(probe.cutoff).powi(2)
        {
            list.push(j);
        }
    });
    ensure!(
        list.len() <= 96,
        "More than 96 neighbors per site. Reduce the cutoff"
    );
    Ok(list)
}

/// Reference-to-current index maps are sparse-ID safe and invariant to GPU sorting.
struct Alignment<'a> {
    start: &'a ParticleSnapshot,
    initial: Vec<usize>,
    current: Vec<usize>,
    grid: SpatialGrid,
    displacements: Option<Vec<DVec3>>,
}

impl<'a> Alignment<'a> {
    fn new(
        start: &'a ParticleSnapshot,
        now: &ParticleSnapshot,
        probe: Probe,
        ids: &HashMap<u32, usize>,
    ) -> Result<Self> {
        validate(start, probe)?;
        ensure!(
            start.len() == now.len()
                && start.is_3d == now.is_3d
                && start.boundary == now.boundary
                && start.species_names == now.species_names,
            "Incompatible reference frame"
        );
        let mut initial = vec![usize::MAX; now.len()];
        let mut current = Vec::with_capacity(now.len());
        for (j, id) in start.orig_ids.iter().enumerate() {
            let i = *ids.get(id).context("Particle ID changed between frames")?;
            ensure!(
                initial[i] == usize::MAX && start.types[j] == now.types[i],
                "Duplicate reference ID or changed species"
            );
            initial[i] = j;
            current.push(i);
        }
        let displacements = if start.unwrapped_positions.len() == start.len()
            && now.unwrapped_positions.len() == now.len()
        {
            let mut shifts: Vec<_> = initial
                .iter()
                .enumerate()
                .map(|(i, &j)| {
                    let v = |r: [f32; 3]| DVec3::from_array(r.map(f64::from));
                    let mut dr = v(now.unwrapped_positions[i]) - v(start.unwrapped_positions[j]);
                    if !now.is_3d {
                        dr.z = 0.;
                    }
                    dr
                })
                .collect();
            let drift = shifts.iter().copied().sum::<DVec3>() / now.len() as f64;
            ensure!(drift.is_finite(), "Non-finite displacement");
            for x in &mut shifts {
                *x -= drift;
            }
            Some(shifts)
        } else {
            None
        };
        let grid = SpatialGrid::build(start, None, probe.cutoff);
        Ok(Self {
            start,
            initial,
            current,
            grid,
            displacements,
        })
    }

    fn compare(
        &self,
        now: &ParticleSnapshot,
        probe: Probe,
        i: usize,
        list: &[usize],
        site: &mut Site,
    ) -> Result<()> {
        let j = self.initial[i];
        let old = neighbors(self.start, &self.grid, probe, j)?;
        let mut lost = 0;
        let mut pairs = Vec::with_capacity(old.len());
        for q in old {
            let p = self.current[q];
            lost += usize::from(!list.contains(&p));
            pairs.push((delta(self.start, j, q), delta(now, i, p)));
        }
        site.lost = Some(lost);
        if let Some((d2, dilation)) = deformation::fit(&pairs, now.is_3d) {
            site.d2_min = Some(d2);
            site.dilation = Some(dilation);
        }
        Ok(())
    }
}

#[derive(Default)]
struct Moments {
    n: usize,
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, value: f64) {
        self.n += 1;
        let d = value - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (value - self.mean);
    }
    fn average(&self) -> Option<f64> {
        (self.n > 0).then_some(self.mean)
    }
}

/// Neighbors use a strict radius. Distances and angles are directed from each selected center.
/// A missing fit stays absent, distinct from a measured zero residual.
pub fn local_map(
    now: &ParticleSnapshot,
    reference: Option<&ParticleSnapshot>,
    probe: Probe,
) -> Result<LocalMap> {
    validate(now, probe)?;
    let ids: HashMap<_, _> = now
        .orig_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    ensure!(ids.len() == now.len(), "Duplicate particle IDs");
    let alignment = reference
        .map(|old| Alignment::new(old, now, probe, &ids))
        .transpose()?;
    let grid = SpatialGrid::build(now, None, probe.cutoff);
    let mut sites = Vec::with_capacity(now.len());
    let (mut distances, mut angle_errors, mut shifts, mut residuals) = (
        Moments::default(),
        Moments::default(),
        Moments::default(),
        Moments::default(),
    );
    let (mut centers, mut contacts, mut mismatches) = (0usize, 0usize, 0usize);
    let mut histogram = vec![0usize];
    for (i, &kind) in now.types.iter().enumerate() {
        let shift = alignment
            .as_ref()
            .and_then(|a| a.displacements.as_ref())
            .map(|d| d[i].length());
        let mut site = Site {
            id: now.orig_ids[i],
            kind,
            position: now.positions[i],
            neighbors: None,
            mean_distance: None,
            shift,
            d2_min: None,
            dilation: None,
            lost: None,
        };
        if probe.center.is_none_or(|v| v == kind as usize) {
            let list = neighbors(now, &grid, probe, i)?;
            centers += 1;
            contacts += list.len();
            if histogram.len() <= list.len() {
                histogram.resize(list.len() + 1, 0);
            }
            histogram[list.len()] += 1;
            mismatches += usize::from(probe.target.is_some_and(|x| x as usize != list.len()));
            if let Some(d) = shift {
                shifts.add(d * d);
            }
            let mut local = Moments::default();
            let mut unit: Vec<DVec3> = Vec::new();
            for &j in &list {
                let r = delta(now, i, j);
                let d = r.length();
                local.add(d);
                distances.add(d);
                if let (Some(deg), Some(direction)) = (probe.angle_deg, r.try_normalize()) {
                    for &other in &unit {
                        let theta = other.dot(direction).clamp(-1., 1.).acos().to_degrees();
                        angle_errors.add((theta - deg).powi(2));
                    }
                    unit.push(direction);
                }
            }
            site.mean_distance = local.average();
            if let Some(a) = &alignment {
                a.compare(now, probe, i, &list, &mut site)?;
                if let Some(d2) = site.d2_min {
                    residuals.add(d2);
                }
            }
            site.neighbors = Some(list);
        }
        sites.push(site);
    }
    ensure!(centers > 0, "No matching centers");
    let stats = ShellStats {
        centers,
        mean_coordination: contacts as f64 / centers as f64,
        mismatches: probe.target.map(|_| mismatches),
        mean_distance: distances.average(),
        distance_sd: (distances.n > 0).then(|| (distances.m2 / distances.n as f64).max(0.).sqrt()),
        angle_rms_deg: angle_errors.average().map(f64::sqrt),
        rms_shift: shifts.average().map(f64::sqrt),
        fitted: residuals.n,
        mean_d2_min: residuals.average(),
        histogram,
    };
    Ok(LocalMap {
        step: now.step,
        reference_step: reference.map(|r| r.step),
        lengths: now.box_size,
        is_3d: now.is_3d,
        periodic: now.boundary == BoundaryMode::Periodic,
        species: now.species_names.to_vec(),
        probe,
        sites,
        stats,
    })
}
