use std::io::Write;

use anyhow::{ensure, Result};
use hive_analytics::contacts::contact_survival as compute_contacts;
use hive_analytics::silicon::silicon_order as compute_silicon;
use hive_analytics::trajectory::Trajectory;

use super::super::contacts::write_contacts_csv;
use super::super::silicon::write_silicon_csv;

use glam::DVec3;
use hive_analytics::trajectory::{minimum_image, Frame};
use std::collections::HashSet;

fn contacts(
    data: &Trajectory,
    tracer: &str,
    site: &str,
    cutoff: f64,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    write_contacts_csv(&compute_contacts(data, tracer, site, cutoff, max_lag)?, out)
}

fn silicon(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
    per_site: bool,
    out: &mut impl Write,
) -> Result<()> {
    write_silicon_csv(
        &compute_silicon(data, species, cutoff, per_site)?,
        per_site,
        out,
    )
}

fn ratio(numerator: f64, denominator: f64) -> Result<String> {
    if denominator == 0.0 {
        return Ok(String::new());
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(value.to_string())
}

fn brute_contacts(
    data: &Trajectory,
    tracer: &str,
    site: &str,
    cutoff: f64,
    max_lag: Option<usize>,
) -> Result<Vec<u8>> {
    data.check_cutoff(cutoff)?;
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
        for (current, (total, continuous, endpoint)) in history[origin..].iter().zip(&mut counts) {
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

fn brute_silicon(data: &Trajectory, species: &str, cutoff: f64, per_site: bool) -> Result<Vec<u8>> {
    ensure!(
        data.dimensions == 3,
        "tetrahedral analysis requires a periodic 3D cell"
    );
    data.check_cutoff(cutoff)?;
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
                let changes = exchange.map_or_else(|| ",".to_owned(), |(a, b)| format!("{a},{b}"));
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
                    DVec3::new(2.5, 0.0, 0.0),    // exact cutoff distance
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
