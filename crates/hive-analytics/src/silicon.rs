//! Tetrahedral order, coordination, and neighbor-shell exchange in periodic 3D networks.
use std::cmp::Ordering;
use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use glam::DVec3;
use rayon::prelude::*;

use crate::replicates::mean_finite;
use crate::spatial::PeriodicGridF64;
use crate::trajectory::{minimum_image, Frame, Trajectory};

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SiliconFrameSummary {
    pub step: u64,
    pub time: f64,
    pub particles: usize,
    pub mean_tetrahedral_q: f64,
    pub mean_coordination: f64,
    pub under_four_fraction: f64,
    pub four_neighbors_fraction: f64,
    pub over_four_fraction: f64,
    pub previous_step: Option<u64>,
    pub mean_gained: Option<f64>,
    pub mean_lost: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SiliconSiteRow {
    pub step: u64,
    pub time: f64,
    pub id: u64,
    pub coordination: usize,
    pub tetrahedral_q: f64,
    pub fourth_distance: f64,
    pub previous_step: Option<u64>,
    pub gained: Option<usize>,
    pub lost: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct TetrahedralSite {
    pub q: f64,
    pub fourth_distance: f64,
    pub shell: Vec<usize>,
}

#[inline]
fn insert_nearest(nearest: &mut [(f64, usize, DVec3); 4], r2: f64, j: usize, dr: DVec3) {
    // Ties break deterministically by lower particle index (matching ascending ID order).
    let rank = nearest.partition_point(|&(d, idx, _)| d < r2 || (d == r2 && idx < j));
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

fn evaluate_site(
    frame: &Frame,
    i: usize,
    indices: &[usize],
    grid: &PeriodicGridF64,
    cell: DVec3,
    cutoff: f64,
    site: &mut TetrahedralSite,
) -> Result<()> {
    let cutoff_sq = cutoff * cutoff;
    let pos_i = frame.positions[i];
    site.shell.clear();
    let mut nearest = [(f64::INFINITY, usize::MAX, DVec3::ZERO); 4];
    let mut error: Option<anyhow::Error> = None;

    grid.for_each_candidate(pos_i, |j| {
        if j == i || error.is_some() {
            return;
        }
        let dr = minimum_image(frame.positions[j] - pos_i, cell);
        let r2 = dr.length_squared();
        if !(r2.is_finite() && r2 > 0.0) {
            error = Some(anyhow::anyhow!(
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
    if let Some(err) = error {
        return Err(err);
    }

    site.shell.sort_unstable();

    // With fewer than four nearby sites, widen the search before a full scan.
    // Rebuild the nearest list at each radius so revisited cells cannot contribute
    // a single neighbor twice. The coordination shell keeps its original cutoff.
    let mut radius = cutoff;
    while nearest[3].0 > radius * radius {
        radius *= 2.0;
        nearest = [(f64::INFINITY, usize::MAX, DVec3::ZERO); 4];
        let mut consider = |j: usize| {
            if j != i {
                let dr = minimum_image(frame.positions[j] - pos_i, cell);
                insert_nearest(&mut nearest, dr.length_squared(), j, dr);
            }
        };
        if radius >= 0.5 * cell.length() || !radius.is_finite() {
            for &j in indices {
                consider(j);
            }
            break;
        }
        grid.for_each_candidate_within(pos_i, radius, consider);
    }
    ensure!(
        nearest[0].0 > 0.0 && nearest[3].0.is_finite(),
        "invalid or coincident particles at step {}",
        frame.step
    );
    let directions = nearest.map(|(r2, _, dr)| dr / r2.sqrt());
    let mut q = 1.0;
    for (j, direction) in directions.iter().enumerate() {
        for other in &directions[..j] {
            q -= 0.375 * (direction.dot(*other) + 1.0 / 3.0).powi(2);
        }
    }
    site.q = q;
    site.fourth_distance = nearest[3].0.sqrt();
    Ok(())
}

/// Evaluates tetrahedral order and neighbor shells for all sites in a single frame.
pub fn frame_tetrahedral_sites(
    frame: &Frame,
    indices: &[usize],
    cell: DVec3,
    cutoff: f64,
) -> Result<Vec<TetrahedralSite>> {
    let mut sites = Vec::new();
    fill_sites(frame, indices, cell, cutoff, &mut sites)?;
    Ok(sites)
}

fn fill_sites(
    frame: &Frame,
    indices: &[usize],
    cell: DVec3,
    cutoff: f64,
    sites: &mut Vec<TetrahedralSite>,
) -> Result<()> {
    ensure!(
        cutoff > 0.0 && cutoff.is_finite() && cell.is_finite() && cell.min_element() > 0.0,
        "invalid cell or cutoff"
    );
    ensure!(
        indices.len() >= 5 && indices.iter().all(|&i| i < frame.positions.len()),
        "invalid silicon site indices"
    );
    for &i in indices {
        ensure!(
            frame.positions[i].is_finite(),
            "invalid or coincident particles at step {}",
            frame.step
        );
    }
    let grid = PeriodicGridF64::build(&frame.positions, indices, cell, true, cutoff);
    sites.resize_with(indices.len(), || TetrahedralSite {
        q: 0.0,
        fourth_distance: 0.0,
        shell: Vec::new(),
    });
    sites
        .par_iter_mut()
        .zip(indices.par_iter())
        .try_for_each(|(site, &i)| evaluate_site(frame, i, indices, &grid, cell, cutoff, site))
}

fn validate_silicon_inputs(data: &Trajectory, species: &str, cutoff: f64) -> Result<Vec<usize>> {
    ensure!(
        data.dimensions == 3,
        "tetrahedral analysis requires a periodic 3D cell"
    );
    data.check_cutoff(cutoff)?;
    let indices = data.species(species)?;
    ensure!(indices.len() >= 5, "need at least four like neighbors");
    Ok(indices)
}

/// Summary and optional per-site rows computed in a single pass.
pub struct SiliconResult {
    pub frames: Vec<SiliconFrameSummary>,
    pub sites: Vec<SiliconSiteRow>,
}

pub fn silicon_order(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
    per_site: bool,
) -> Result<SiliconResult> {
    let mut site_rows = Vec::new();
    let indices = validate_silicon_inputs(data, species, cutoff)?;
    let count = indices.len() as f64;
    let mut previous: Vec<TetrahedralSite> = Vec::new();
    let mut sites = Vec::new();
    let mut previous_step: Option<u64> = None;
    let mut rows = Vec::with_capacity(data.frames.len());
    for frame in &data.frames {
        fill_sites(frame, &indices, data.cell, cutoff, &mut sites)?;
        let mut gained = 0usize;
        let mut lost = 0usize;
        let mut bins = [0usize; 3];
        let mut coordination = 0usize;
        let mut order = 0.0;
        for (k, site) in sites.iter().enumerate() {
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
            let exchange = previous
                .get(k)
                .map(|prev| diff_sorted(&site.shell, &prev.shell));
            if let Some((added, removed)) = exchange {
                gained += added;
                lost += removed;
            }
            if per_site {
                site_rows.push(SiliconSiteRow {
                    step: frame.step,
                    time: frame.time,
                    id: data.identities[indices[k]].0,
                    coordination: n,
                    tetrahedral_q: site.q,
                    fourth_distance: site.fourth_distance,
                    previous_step,
                    gained: exchange.map(|e| e.0),
                    lost: exchange.map(|e| e.1),
                });
            }
        }
        let [under, four, over] = bins.map(|n| n as f64 / count);
        let (mean_gained, mean_lost) = if previous.is_empty() {
            (None, None)
        } else {
            (Some(gained as f64 / count), Some(lost as f64 / count))
        };
        rows.push(SiliconFrameSummary {
            step: frame.step,
            time: frame.time,
            particles: indices.len(),
            mean_tetrahedral_q: order / count,
            mean_coordination: coordination as f64 / count,
            under_four_fraction: under,
            four_neighbors_fraction: four,
            over_four_fraction: over,
            previous_step,
            mean_gained,
            mean_lost,
        });
        previous_step = Some(frame.step);
        std::mem::swap(&mut previous, &mut sites);
    }
    Ok(SiliconResult {
        frames: rows,
        sites: site_rows,
    })
}

/// Computes per-frame tetrahedral order, coordination fractions, and mean shell exchange.
pub fn silicon_order_summary(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
) -> Result<Vec<SiliconFrameSummary>> {
    Ok(silicon_order(data, species, cutoff, false)?.frames)
}

/// Computes per-site tetrahedral order, fourth-neighbor distance, coordination, and shell exchange.
pub fn silicon_order_per_site(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
) -> Result<Vec<SiliconSiteRow>> {
    Ok(silicon_order(data, species, cutoff, true)?.sites)
}

/// Summarizes per-frame silicon tetrahedral order into scalar observables:
/// `mean_tetrahedral_q`, `mean_coordination`, `four_neighbors_fraction`, and
/// `neighbor_exchange_rate` (mean `0.5 * (gained + lost) / dt` across consecutive frames).
pub fn silicon_scalars(frames: &[SiliconFrameSummary]) -> BTreeMap<String, Option<f64>> {
    let mean_q = mean_finite(
        &frames
            .iter()
            .map(|r| Some(r.mean_tetrahedral_q))
            .collect::<Vec<_>>(),
    );
    let mean_coord = mean_finite(
        &frames
            .iter()
            .map(|r| Some(r.mean_coordination))
            .collect::<Vec<_>>(),
    );
    let four_frac = mean_finite(
        &frames
            .iter()
            .map(|r| Some(r.four_neighbors_fraction))
            .collect::<Vec<_>>(),
    );
    let mut exchange_rates = Vec::new();
    for pair in frames.windows(2) {
        let dt = pair[1].time - pair[0].time;
        if let (Some(g), Some(l)) = (pair[1].mean_gained, pair[1].mean_lost) {
            if dt > 0.0 && dt.is_finite() {
                exchange_rates.push(Some(0.5 * (g + l) / dt));
            }
        }
    }
    let exchange_rate = mean_finite(&exchange_rates);
    let mut scalars = BTreeMap::new();
    scalars.insert("mean_tetrahedral_q".into(), mean_q);
    scalars.insert("mean_coordination".into(), mean_coord);
    scalars.insert("four_neighbors_fraction".into(), four_frac);
    scalars.insert("neighbor_exchange_rate".into(), exchange_rate);
    scalars
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::trajectory::Fields;

    fn sample_positions() -> Vec<DVec3> {
        [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, 1.0),
            DVec3::new(1.0, -1.0, -1.0),
            DVec3::new(-1.0, 1.0, -1.0),
            DVec3::new(-1.0, -1.0, 1.0),
            DVec3::new(3.0, 0.0, 0.0),
        ]
        .into_iter()
        .map(|p| {
            DVec3::new(
                p.x.rem_euclid(10.0),
                p.y.rem_euclid(10.0),
                p.z.rem_euclid(10.0),
            )
        })
        .collect()
    }

    fn sample_trajectory(frames: Vec<(u64, f64, Vec<DVec3>)>) -> Trajectory {
        Trajectory {
            dimensions: 3,
            cell: DVec3::splat(10.0),
            identities: (0..6).map(|i| (i as u64, "Si".to_owned())).collect(),
            frames: frames
                .into_iter()
                .map(|(step, time, positions)| Frame {
                    step,
                    time,
                    positions,
                    velocities: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn ideal_periodic_tetrahedron_and_strict_cutoff() {
        let data = sample_trajectory(vec![(0, 0.0, sample_positions())]);
        let indices = data.species("Si").unwrap();
        let sites = frame_tetrahedral_sites(&data.frames[0], &indices, data.cell, 3.0).unwrap();
        let center = &sites[0];
        assert!((center.q - 1.0).abs() < 1e-12);
        assert!((center.fourth_distance - 3.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(center.shell, vec![1, 2, 3, 4]);
    }

    #[test]
    fn exchange_at_fixed_coordination() {
        let p0 = sample_positions();
        let mut p1 = sample_positions();
        p1.swap(1, 5);
        let data = sample_trajectory(vec![(0, 0.0, p0), (1, 1.0, p1)]);
        let rows: Vec<_> = silicon_order_per_site(&data, "Si", 2.8)
            .unwrap()
            .into_iter()
            .filter(|r| r.id == 0)
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].gained, None);
        assert_eq!(rows[0].lost, None);
        assert_eq!(rows[1].coordination, rows[0].coordination);
        assert_eq!((rows[1].gained, rows[1].lost), (Some(1), Some(1)));
    }

    #[test]
    fn invalid_geometry_is_rejected() {
        let mut p = sample_positions();
        p[1] = DVec3::new(10.0, 0.0, 0.0);
        let coincident = sample_trajectory(vec![(0, 0.0, p)]);
        let err = silicon_order_summary(&coincident, "Si", 2.8).unwrap_err();
        assert!(err.to_string().contains("coincident"), "{err}");

        let mut two_d = sample_trajectory(vec![(0, 0.0, sample_positions())]);
        two_d.dimensions = 2;
        let err = silicon_order_summary(&two_d, "Si", 2.8).unwrap_err();
        assert!(err.to_string().contains("3D"), "{err}");

        let mut too_few = sample_trajectory(vec![(0, 0.0, sample_positions())]);
        too_few.identities[0].1 = "X".to_owned();
        too_few.identities[1].1 = "X".to_owned();
        let err = silicon_order_summary(&too_few, "Si", 2.8).unwrap_err();
        assert!(err.to_string().contains("four"), "{err}");
    }

    #[test]
    fn gallery_all_stages_match_measurements() {
        let gallery = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/phase-gallery");
        let traj = Trajectory::read(
            &gallery.join("frames/silicon-cycle.xyz.gz"),
            Fields::Positions,
            0,
            None,
        )
        .unwrap();
        let rows = silicon_order_summary(&traj, "Si", 2.8).unwrap();
        let csv_text = std::fs::read_to_string(gallery.join("measurements.csv")).unwrap();
        let mut lines = csv_text.lines();
        let header: Vec<_> = lines.next().unwrap().split(',').collect();
        let col = |name: &str| header.iter().position(|&h| h == name).unwrap();
        let expected: Vec<Vec<&str>> = lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split(',').collect::<Vec<_>>())
            .filter(|c| c[col("model")] == "silicon-cycle")
            .collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(expected.len(), 3);
        for (actual, reference) in rows.iter().zip(&expected) {
            assert_eq!(actual.step, reference[col("step")].parse::<u64>().unwrap());
            assert!(
                (actual.mean_tetrahedral_q
                    - reference[col("mean_tetrahedral_q")].parse::<f64>().unwrap())
                .abs()
                    < 1e-10
            );
            assert!(
                (actual.mean_coordination
                    - reference[col("mean_coordination")].parse::<f64>().unwrap())
                .abs()
                    < 1e-10
            );
            assert!(
                (actual.four_neighbors_fraction
                    - reference[col("four_neighbors_fraction")]
                        .parse::<f64>()
                        .unwrap())
                .abs()
                    < 1e-10
            );
            let frac_sum = actual.under_four_fraction
                + actual.four_neighbors_fraction
                + actual.over_four_fraction;
            assert!((frac_sum - 1.0).abs() < 1e-12);
        }
        for pair in rows.windows(2) {
            let gained = pair[1].mean_gained.unwrap();
            let lost = pair[1].mean_lost.unwrap();
            assert!(
                ((gained - lost) - (pair[1].mean_coordination - pair[0].mean_coordination)).abs()
                    < 1e-12
            );
        }
    }

    #[test]
    fn silicon_scalars_averages_order_and_computes_exchange_rate() {
        let p0 = sample_positions();
        let mut p1 = sample_positions();
        p1.swap(1, 5);
        let data = sample_trajectory(vec![(0, 0.0, p0), (1, 2.0, p1)]);
        let frames = silicon_order_summary(&data, "Si", 2.8).unwrap();
        let scalars = silicon_scalars(&frames);
        assert!(scalars["mean_tetrahedral_q"].is_some());
        assert!(scalars["mean_coordination"].is_some());
        assert!(scalars["four_neighbors_fraction"].is_some());
        let expected_rate =
            0.5 * (frames[1].mean_gained.unwrap() + frames[1].mean_lost.unwrap()) / 2.0;
        assert!((scalars["neighbor_exchange_rate"].unwrap() - expected_rate).abs() < 1e-12);

        // Single frame has no exchange rate
        let single = silicon_scalars(&frames[..1]);
        assert!(single["mean_tetrahedral_q"].is_some());
        assert_eq!(single["neighbor_exchange_rate"], None);
    }
}
