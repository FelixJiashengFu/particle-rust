use std::f64::consts::LN_2;

use super::*;

const GRID: Options = Options {
    min: -1.5,
    max: 1.5,
    bins: 3,
    tolerance: 1e-12,
    max_iterations: 5000,
};

fn window(label: &str, center: f64, counts: [usize; 3]) -> Window {
    let samples = counts
        .into_iter()
        .enumerate()
        .flat_map(|(i, n)| std::iter::repeat_n(i as f64 - 1.0, n))
        .collect();
    Window {
        label: label.into(),
        center,
        kappa: 2.0 * LN_2,
        samples,
    }
}

fn exact_windows() -> [Window; 2] {
    // Unbiased masses 1:4:2. Restraints multiply by (1, 1/2, 1/16)
    // and (1/16, 1/2, 1), with different sample totals per window.
    [
        window("left", -1.0, [8, 16, 1]),
        window("right", 1.0, [1, 32, 32]),
    ]
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 5e-12, "{a} vs {b}");
}

#[test]
fn recovers_exact_asymmetric_distribution_and_offsets() {
    let profile = solve(&exact_windows(), GRID).unwrap();
    assert!(profile.residual <= GRID.tolerance);
    assert!(profile.iterations > 1);
    close(profile.bin_width, 1.0);
    close(profile.bins.iter().map(|bin| bin.probability).sum(), 1.0);
    close(profile.windows[0].offset_kbt, -(25.0_f64 / 56.0).ln());
    close(profile.windows[1].offset_kbt, -(65.0_f64 / 112.0).ln());
    for (i, b) in profile.bins.iter().enumerate() {
        close(b.probability, [1.0, 4.0, 2.0][i] / 7.0);
        close(b.free_energy_kbt.unwrap(), [2.0, 0.0, 1.0][i] * LN_2);
        assert_eq!(b.count, [9, 48, 33][i]);
        assert_eq!(b.contributing_windows, 2);
    }
    close(
        profile.adjacent_overlap[0].coefficient,
        33.0 / 65.0 + 1.0 / 25.0,
    );
}

#[test]
fn handles_large_restraints_without_exponentiating_raw_energies() {
    let mut windows = exact_windows();
    for w in &mut windows {
        w.center = 0.0;
        w.kappa = 2000.0;
    }
    let p = solve(&windows, GRID).unwrap();
    // Reweighting removes a 1000 kBT penalty in both outer bins.
    close(p.bins[0].probability, 9.0 / 42.0);
    close(
        p.bins[1].free_energy_kbt.unwrap(),
        1000.0 + (33.0_f64 / 48.0).ln(),
    );
    close(p.bins[2].probability, 33.0 / 42.0);
    close(p.bins[2].free_energy_kbt.unwrap(), 0.0);
    assert!(p.windows.iter().all(|w| w.offset_kbt.is_finite()));
}

#[test]
fn edges_belong_to_right_bin_except_inclusive_upper_bound() {
    let mut windows = exact_windows();
    windows[0].samples = vec![GRID.min, -0.5, 0.5, GRID.max];
    windows[1].samples = vec![GRID.max];
    let p = solve(&windows, GRID).unwrap();
    for (i, b) in p.bins.iter().enumerate() {
        assert_eq!(b.count, [1, 1, 3][i]);
        assert_eq!(b.contributing_windows, [1, 1, 2][i]);
    }
}

#[test]
fn retains_empty_bins_with_null_free_energy() {
    let windows = [window("a", -1.0, [1, 0, 3]), window("b", 1.0, [2, 0, 1])];
    let profile = solve(&windows, GRID).unwrap();
    let value = serde_json::to_value(profile).unwrap();
    let b = &value["bins"][1];
    assert_eq!(b["count"], 0);
    assert_eq!(b["probability"], 0.0);
    assert_eq!(b["free_energy_kbt"], serde_json::Value::Null);
}

#[test]
fn accepts_indirect_overlap_and_orders_pairs_by_center() {
    let windows = [
        window("right", 1.0, [2, 2, 0]),
        window("left", -1.0, [1, 0, 0]),
        window("middle", 0.0, [0, 4, 1]),
    ];
    let p = solve(&windows, GRID).unwrap();
    assert_eq!(p.windows[0].label, "right");
    assert_eq!(p.adjacent_overlap[0].left, "left");
    assert_eq!(p.adjacent_overlap[0].right, "middle");
    close(p.adjacent_overlap[0].coefficient, 0.0);
    close(p.adjacent_overlap[1].coefficient, 0.5);
    let reverse = solve(
        &[windows[2].clone(), windows[1].clone(), windows[0].clone()],
        GRID,
    )
    .unwrap();
    for (a, b) in p.bins.iter().zip(reverse.bins) {
        close(a.probability, b.probability);
    }
}

#[test]
fn rejects_disconnected_windows_and_degenerate_data() {
    let mut w = [window("a", -1.0, [1, 0, 0]), window("b", 1.0, [0, 0, 2])];
    assert!(solve(&w, GRID)
        .unwrap_err()
        .to_string()
        .contains("disconnected"));
    w[1].samples = vec![-1.0];
    assert!(solve(&w, GRID).is_err());
    w[1].samples.clear();
    assert!(solve(&w, GRID).is_err());
    assert!(solve(&w[..1], GRID).is_err());
    assert!(solve(&[], GRID).is_err());
}

#[test]
fn rejects_invalid_options_and_nonconvergence() {
    let windows = exact_windows();
    for options in [
        Options {
            min: GRID.max,
            ..GRID
        },
        Options {
            min: -f64::MAX,
            max: f64::MAX,
            ..GRID
        },
        Options {
            min: 1.0,
            max: 1.0 + f64::EPSILON,
            ..GRID
        },
        Options {
            max: f64::NAN,
            ..GRID
        },
        Options { bins: 1, ..GRID },
        Options {
            bins: usize::MAX,
            ..GRID
        },
        Options {
            tolerance: 0.0,
            ..GRID
        },
        Options {
            tolerance: f64::INFINITY,
            ..GRID
        },
        Options {
            max_iterations: 0,
            ..GRID
        },
        Options {
            max_iterations: usize::MAX,
            ..GRID
        },
    ] {
        assert!(solve(&windows, options).is_err(), "{options:?}");
    }
    let err = solve(
        &windows,
        Options {
            max_iterations: 1,
            ..GRID
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("did not converge"));
}

#[test]
fn rejects_invalid_samples_bias_and_labels() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.0, 1.500001] {
        let mut w = exact_windows();
        w[0].samples.push(bad);
        assert!(solve(&w, GRID).is_err());
    }
    for k in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::MAX] {
        let mut w = exact_windows();
        w[0].kappa = k;
        assert!(solve(&w, GRID).is_err());
    }
    for label in ["", " ", "right ", "right"] {
        let mut w = exact_windows();
        w[0].label = label.into();
        assert!(solve(&w, GRID).is_err());
    }
    let mut w = exact_windows();
    w[0].center = f64::NAN;
    assert!(solve(&w, GRID).is_err());
}
