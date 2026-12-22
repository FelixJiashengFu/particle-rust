use super::*;
use std::sync::atomic::AtomicBool;

const X: Axis = Axis {
    min: 0.0,
    max: 4.0,
    bins: 4,
    periodic: false,
};
const Y: Axis = Axis {
    min: -180.0,
    max: 180.0,
    bins: 4,
    periodic: true,
};
const A: Region = Region {
    x_start: 0,
    x_end: 0,
    y_start: 3,
    y_end: 0,
};
const B: Region = Region {
    x_start: 2,
    x_end: 3,
    y_start: 0,
    y_end: 3,
};
const BOOT: Bootstrap = Bootstrap {
    replicates: 100,
    block_size: 2,
    seed: 32,
};

fn obs(x: f64, y: f64, weight: f64) -> Observation {
    Observation { x, y, weight }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

#[test]
fn weighted_histogram_marginals_and_kish() {
    let data = [
        obs(0.5, -135., 2.),
        obs(0.6, -135., 4.),
        obs(1.5, -135., 1.),
        obs(0.5, 45., 3.),
        obs(2.5, 45., 0.),
    ];
    let h = analyze(&data, X, Y).unwrap();
    assert_eq!((h.count, h.positive_count, h.occupied_cells), (5, 4, 3));
    close(h.kish_ess, 100.0 / 30.0);
    close(h.max_weight_fraction, 0.4);
    close(h.cells[0].probability, 0.6);
    close(h.cells[0].kish_ess, 36.0 / 20.0);
    close(h.cells[0].free_energy_kbt.unwrap(), 0.0);
    close(h.cells[8].free_energy_kbt.unwrap(), 2.0_f64.ln());
    close(h.marginal_y[0].probability, 0.7);
    close(h.marginal_x[1].free_energy_kbt.unwrap(), 9.0_f64.ln());
    close(h.marginal_x[0].kish_ess, 81.0 / 29.0);
    for cells in [&h.cells, &h.marginal_x, &h.marginal_y] {
        close(cells.iter().map(|c| c.probability).sum(), 1.);
        assert_eq!(cells.iter().map(|c| c.count).sum::<usize>(), 5);
    }
    assert_eq!(h.cells[10].count, 1);
    assert_eq!(h.cells[10].free_energy_kbt, None);
    assert_eq!(h.cells[10].kish_ess, 0.0);
    assert_eq!(h.cells[9].count, 0);
    assert_eq!(h.cells[9].free_energy_kbt, None);
    close(h.low_ess_mass, 1.0);
}

#[test]
fn edges_wrap_periods_and_components_respect_gaps() {
    let data = [
        obs(0.0, 180., 1.),
        obs(1.0, 540., 1.),
        obs(4.0, -540., 1.),
        obs(0., 179., 1.),
        obs(2., -135., 0.),
    ];
    let h = analyze(&data, X, Y).unwrap();
    assert_eq!(h.cells[0].count, 1);
    assert_eq!(h.cells[1].count, 1);
    assert_eq!(h.cells[3].count, 1);
    assert_eq!(h.cells[12].count, 1);
    assert_eq!(h.components, 2);
    let wrapped = analyze(
        &data,
        Axis {
            periodic: true,
            ..X
        },
        Y,
    )
    .unwrap();
    assert_eq!(wrapped.cells[0].count, 2);
    assert_eq!(wrapped.components, 1);
    assert_eq!(Y.index(-181.).unwrap(), 3);
    assert_eq!(Y.index(270.).unwrap(), 1);
    assert_eq!(Y.index(360.).unwrap(), 2);
    assert_eq!(X.index(1_f64.next_down()).unwrap(), 0);
    let dx = Axis {
        min: -1.,
        max: 1.,
        bins: 20,
        periodic: false,
    };
    for i in 1..dx.bins {
        let edge = dx.min + i as f64 * dx.width();
        assert_eq!(dx.index(edge).unwrap(), i);
        assert_eq!(dx.index(edge.next_down()).unwrap(), i - 1);
    }
}

#[test]
fn split_omits_odd_middle_and_normalizes_each_half() {
    let p = obs(0., 0., 1.);
    let q = obs(1., 0., 1.);
    let z = obs(0., 0., 0.);
    let data = [p, q, obs(2., 0., 9.), p, obs(1., 0., 3.)];
    close(analyze(&data, X, Y).unwrap().split_tv.unwrap(), 0.25);
    assert_eq!(analyze(&[z, z, q, p], X, Y).unwrap().split_tv, None);
    let stable = analyze(&[q; 10], X, Y).unwrap();
    assert_eq!((stable.split_tv, stable.low_ess_mass), (Some(0.0), 0.));
    assert_eq!(analyze(&[p, q], X, Y).unwrap().split_tv, Some(1.));
}

#[test]
fn extreme_weights_do_not_poison_energy_or_totals() {
    let samples = [
        obs(0., 180., f64::MAX),
        obs(0., 180., f64::MAX),
        obs(3., 180., f64::from_bits(1)),
    ];
    let h = analyze(&samples, X, Y).unwrap();
    close(h.kish_ess, 2.);
    close(h.cells[3].kish_ess, 1.);
    let f = h.cells[3].free_energy_kbt.unwrap();
    assert!(f.is_finite() && f > 1400.);
    let comparison = compare_regions(&samples, X, Y, A, B, None).unwrap();
    close(comparison.delta_f_kbt.unwrap(), f);
    close(h.cells[0].probability, 1.);
    assert!(serde_json::to_value(h).unwrap()["cells"][3]["free_energy_kbt"].is_number());
}

#[test]
fn integrates_rectangles_and_finds_nearest_positive_sample_in_modal_bin() {
    let samples = [
        obs(0.2, -172., 4.),
        obs(0.5, 225., 0.),
        obs(0.5, 220., 2.),
        obs(0.3, 131., 3.),
        obs(2.5, 52., 2.),
        obs(3.5, -25., 1.),
        obs(1.2, 0., 6.),
    ];
    let c = compare_regions(&samples, X, Y, A, B, None).unwrap();
    assert_eq!(
        (c.a.count, c.a.positive_count, c.a.representative),
        (4, 3, Some(2))
    );
    assert_eq!(c.b.representative, Some(4));
    close(c.a.probability, 0.5);
    close(c.b.probability, 1. / 6.);
    close(c.a.kish_ess, 81. / 29.);
    close(c.delta_f_kbt.unwrap(), 3.0_f64.ln());
    assert_eq!(c.interval, None);
}

#[test]
fn circular_blocks_keep_weighted_pairs_together() {
    let a = obs(0.2, -120., 3.);
    let b = obs(3., -60., 1.);
    let samples = [a, b].repeat(20);
    let result = compare_regions(&samples, X, Y, A, B, Some(BOOT)).unwrap();
    let interval = result.interval.unwrap();
    assert_eq!(interval.valid, BOOT.replicates);
    close(interval.lower_kbt.unwrap(), 3.0_f64.ln());
    close(interval.upper_kbt.unwrap(), 3.0_f64.ln());
    let cfg = Bootstrap {
        block_size: 3,
        ..BOOT
    };
    let run = || compare_regions(&samples, X, Y, A, B, Some(cfg)).unwrap();
    let sampled = run();
    assert_eq!(sampled, run());
    let bounds = sampled.interval.unwrap();
    assert!(bounds.lower_kbt.unwrap() < bounds.upper_kbt.unwrap());
}

#[test]
fn no_pseudocounts_for_missing_regions_or_bootstrap_draws() {
    let mut samples = [obs(0., 180., 1.); 40];
    let run = |values: &[Observation]| compare_regions(values, X, Y, A, B, Some(BOOT)).unwrap();
    let empty = run(&samples);
    assert_eq!(empty.delta_f_kbt, None);
    assert_eq!(empty.b.representative, None);
    assert_eq!(empty.interval.unwrap().valid, 0);
    samples[4] = obs(2., 0., 1.);
    let rare = run(&samples).interval.unwrap();
    assert!(rare.valid > 0 && rare.valid < 90);
    assert_eq!((rare.lower_kbt, rare.upper_kbt), (None, None));
}

#[test]
fn rejects_invalid_rows_axes_and_regions() {
    let p = obs(0.4, 0., 1.);
    for bad in [
        obs(-0.1, 0., 0.),
        obs(f64::NAN, 0., 1.),
        obs(0., f64::INFINITY, 1.),
        obs(0., 0., -1.),
        obs(0., 0., f64::NAN),
    ] {
        assert!(analyze(&[p, bad], X, Y).is_err());
        assert!(compare_regions(&[p, bad], X, Y, A, B, None).is_err());
    }
    for axis in [
        Axis { bins: 1, ..X },
        Axis {
            bins: MAX_BINS + 1,
            ..X
        },
        Axis { min: 4., ..X },
        Axis { max: f64::NAN, ..X },
        Axis {
            min: 1.,
            max: 1.0_f64.next_up(),
            ..X
        },
    ] {
        assert!(analyze(&[p, p], axis, Y).is_err());
    }
    assert!(validate(MAX_SAMPLES + 1, X, Y).is_err());
    assert!(analyze(&[p], X, Y).is_err());
    assert!(analyze(&[obs(0., 0., 0.); 2], X, Y).is_err());
    for a in [
        Region { x_start: 2, ..A },
        Region { y_end: 4, ..A },
        Region { x_end: 2, ..A },
    ] {
        assert!(compare_regions(&[p, p], X, Y, a, B, None).is_err());
    }
    for cfg in [
        Bootstrap {
            replicates: 49,
            ..BOOT
        },
        Bootstrap {
            block_size: 0,
            ..BOOT
        },
        Bootstrap {
            block_size: 3,
            ..BOOT
        },
    ] {
        assert!(compare_regions(&[p; 8], X, Y, A, B, Some(cfg)).is_err());
    }
    assert!(
        compare_regions_interruptible(&[p; 8], X, Y, A, B, Some(BOOT), &AtomicBool::new(true))
            .is_err()
    );
}
