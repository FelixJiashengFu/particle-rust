use super::*;
use crate::trajectory::{Fields, Frame};
use glam::DVec3;
use std::path::Path;

fn fixture(labels: &[&str], x: &[f64]) -> Trajectory {
    Trajectory {
        dimensions: 2,
        cell: DVec3::new(10., 10., 1.),
        identities: labels
            .iter()
            .enumerate()
            .map(|(i, s)| (i as u64, s.to_string()))
            .collect(),
        frames: vec![Frame {
            step: 7,
            time: 1.5,
            positions: x.iter().map(|&v| DVec3::new(v, 0., 0.)).collect(),
            velocities: vec![],
        }],
    }
}

#[test]
fn gallery_demixing_matches_published_contacts_and_components() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/phase-gallery/frames/colloid-demixing.xyz.gz");
    let tr = Trajectory::read(&path, Fields::Positions, 0, None).unwrap();
    let report = mixing_series(&tr, 3.6, 1).unwrap();
    assert_eq!(report.frames.len(), 3);
    for (row, (step, pairs, unlike, largest)) in report.frames.iter().zip([
        (0, 769, 378, 25),
        (2000, 963, 122, 74),
        (12000, 1187, 11, 163),
    ]) {
        assert_eq!(
            (row.step, row.contacts, row.unlike, row.largest_domain),
            (step, pairs, unlike, largest)
        );
        assert_eq!(row.species_counts, [256, 256]);
        assert_eq!(row.random_unlike, Some(256.0 / 511.0));
        assert_eq!(row.unlike_fraction, Some(unlike as f64 / pairs as f64));
        assert_eq!(row.pairs.iter().map(|p| p.contacts).sum::<u64>(), pairs);
    }
    let every_other = mixing_series(&tr, 3.6, 2).unwrap();
    assert_eq!(
        every_other
            .frames
            .iter()
            .map(|f| f.step)
            .collect::<Vec<_>>(),
        [0, 12000]
    );
    assert!(mixing_series(&tr, 3.6, 0).is_err());
}

#[test]
fn mixed_ternary_counts_wrap_and_exclude_cutoff_equality() {
    let tr = fixture(&["C", "A", "B", "A"], &[9.75, 0.25, 1.25, 1.75]);
    let report = mixing_series(&tr, 1., 1).unwrap();
    assert_eq!(report.species, ["A", "B", "C"]);
    let row = &report.frames[0];
    assert_eq!(
        (row.contacts, row.unlike, row.domains, row.largest_domain),
        (2, 2, 4, 1)
    );
    assert_eq!(row.unlike_fraction, Some(1.));
    assert_eq!(row.random_unlike, Some(5. / 6.));
    assert_eq!(row.mixing_ratio, Some(1.2));
    assert_eq!(row.pairs[0].enrichment, Some(0.));
    assert_eq!(row.pairs[1].enrichment, Some(1.5));
    assert_eq!(row.pairs[2].contacts, 1);
    assert_eq!(row.pairs[3].enrichment, None);
    assert_eq!(row.pairs[4].contacts, 0);
    assert!(
        (row.pairs
            .iter()
            .filter_map(|p| p.random_fraction)
            .sum::<f64>()
            - 1.)
            .abs()
            < 1e-12
    );
}

#[test]
fn null_is_distinct_from_zero_for_contacts_and_random_labels() {
    for (labels, x) in [(vec!["A"], vec![0.]), (vec!["A", "B"], vec![0., 3.])] {
        let tr = fixture(&labels, &x);
        let report = mixing_series(&tr, 1., 1).unwrap();
        let row = &report.frames[0];
        assert!(row.mixing_ratio.is_none() && row.unlike_fraction.is_none());
        assert_eq!(row.largest_domain, 1);
        assert!(row.pairs.iter().all(|p| p.enrichment.is_none()));
        serde_json::to_value(&report).unwrap();
    }
    let tr = fixture(&["A", "A", "A"], &[0., 0.5, 1.]);
    let report = mixing_series(&tr, 1., 1).unwrap();
    let row = &report.frames[0];
    assert_eq!(
        (row.unlike_fraction, row.random_unlike, row.mixing_ratio),
        (Some(0.), Some(0.), None)
    );
    assert_eq!((row.domains, row.largest_domain), (1, 3));
    for r in [0., -1., f64::NAN, f64::INFINITY, 5.01] {
        assert!(mixing_series(&tr, r, 1).is_err());
    }
}
