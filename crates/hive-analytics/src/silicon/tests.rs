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
        let frac_sum =
            actual.under_four_fraction + actual.four_neighbors_fraction + actual.over_four_fraction;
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
    let expected_rate = 0.5 * (frames[1].mean_gained.unwrap() + frames[1].mean_lost.unwrap()) / 2.0;
    assert!((scalars["neighbor_exchange_rate"].unwrap() - expected_rate).abs() < 1e-12);

    // Single frame has no exchange rate
    let single = silicon_scalars(&frames[..1]);
    assert!(single["mean_tetrahedral_q"].is_some());
    assert_eq!(single["neighbor_exchange_rate"], None);
}
