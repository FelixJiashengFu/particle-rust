use std::f64::consts::PI;

use super::ar1;
use crate::msd::MsdPoint;
use crate::stats::*;
use crate::thermo::ThermoPoint;

#[test]
fn blocking_sees_correlations_the_naive_error_misses() {
    let y = ar1(16384, 0.9, 3);
    let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
    let s = series_stats(&t, &y, 0.0).unwrap();
    // For AR(1) the statistical inefficiency is (1+φ)/(1−φ) = 19.
    assert!(
        s.inefficiency > 9.0 && s.inefficiency < 30.0,
        "{}",
        s.inefficiency
    );
    let white = ar1(16384, 0.0, 5);
    let s = series_stats(&t, &white, 0.0).unwrap();
    assert!(s.inefficiency < 1.6, "{}", s.inefficiency);
    assert!(
        s.drift.abs() < 3.0 * s.drift_err.unwrap(),
        "noise is not a trend"
    );
}

#[test]
fn blocking_evaluates_blocked_level_for_32_to_63_samples() {
    for n in [32usize, 41, 48, 63] {
        let y = ar1(n, 0.9, 17);
        let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let s = series_stats(&t, &y, 0.0).unwrap();
        assert_eq!(s.n, n);
        assert!(
            s.inefficiency > 1.2,
            "n={n}: expected multi-level blocking to detect correlation, got inefficiency={}",
            s.inefficiency
        );
    }
    // Boundary checks: n < 8 returns 0.0; n = 8..15 evaluates level 0; n = 16..31 uses threshold 8.
    assert_eq!(blocked_sem(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]), 0.0);
    let y10 = ar1(10, 0.9, 17);
    assert!(blocked_sem(&y10) > 0.0);
    let y24 = ar1(24, 0.9, 17);
    let t24: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let s24 = series_stats(&t24, &y24, 0.0).unwrap();
    assert!(s24.inefficiency > 1.2, "n=24: {}", s24.inefficiency);
    let y64 = ar1(64, 0.9, 17);
    let t64: Vec<f64> = (0..64).map(|i| i as f64).collect();
    let s64 = series_stats(&t64, &y64, 0.0).unwrap();
    assert!(s64.inefficiency > 1.2, "n=64: {}", s64.inefficiency);
}

#[test]
fn linear_fit_and_drift_are_exact_on_a_line() {
    let t: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    let y: Vec<f64> = t.iter().map(|x| 3.0 * x - 1.0).collect();
    let s = series_stats(&t, &y, 0.2).unwrap();
    assert!((s.drift - 3.0).abs() < 1e-9);
    assert!(
        s.drift.abs() > 3.0 * s.drift_err.unwrap(),
        "a line is a trend"
    );
    assert_eq!(s.n, 40);
    let (m, b, r2) = linear_fit(&t.iter().copied().zip(y).collect::<Vec<_>>()).unwrap();
    assert!((m - 3.0).abs() < 1e-12 && (b + 1.0).abs() < 1e-12 && (r2 - 1.0).abs() < 1e-12);
    assert!(series_stats(&t[..3], &[1.0, 2.0, 3.0], 0.0).is_none());
}

#[test]
fn heat_capacity_of_an_ideal_gas_like_history() {
    // NVT with Etot fluctuations σ_E² = (d/2) N T² gives C_V/N = d/2.
    let n = 1000usize;
    let temp = 1.5f64;
    let sigma = (1.5 * n as f64).sqrt() * temp;
    let noise = ar1(4000, 0.0, 9);
    let pts: Vec<ThermoPoint> = noise
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let e = 1500.0 * temp + sigma * z;
            ThermoPoint {
                step: i as u64,
                time: i as f64,
                kinetic_energy: e as f32,
                potential_energy: 0.0,
                total_energy: e as f32,
                temperature: temp as f32,
                msqv: 0.0,
                pressure: 1.0,
                per_species_msqv: vec![],
                per_species_counts: vec![],
                volume: None,
            }
        })
        .collect();
    let s = thermo_summary(&pts, n, true, Ensemble::Nvt, 0.1).unwrap();
    let cv = s.cv_per_particle.unwrap();
    assert!((cv - 1.5).abs() < 0.12, "{cv}");
    // NVE: with K fluctuations that large, C_V is unbounded (x ≈ 1): no estimate.
    let s = thermo_summary(&pts, n, true, Ensemble::Nve, 0.1).unwrap();
    assert!(s.cv_per_particle.is_none());
}

#[test]
fn diffusion_fit_recovers_d_and_the_exponent() {
    // MSD = 6 D t in 3D with D = 0.25.
    let hist: Vec<MsdPoint> = (0..100)
        .map(|i| {
            let t = i as f64 * 0.1;
            MsdPoint {
                time: t,
                msd: (6.0 * 0.25 * t) as f32,
                diffusion_coeff: 0.0,
                per_species_msd: vec![],
                per_species_diffusion: vec![],
            }
        })
        .collect();
    let f = diffusion_fit(&hist, true, 0.3).unwrap();
    assert!((f.d - 0.25).abs() < 1e-4, "{}", f.d);
    assert!((f.alpha.unwrap() - 1.0).abs() < 1e-3);
    assert!(f.r2 > 0.9999);
    // Ballistic: MSD ∝ t² gives α ≈ 2.
    let ballistic: Vec<MsdPoint> = (0..100)
        .map(|i| {
            let t = i as f64 * 0.1;
            MsdPoint {
                time: t,
                msd: (t * t) as f32,
                diffusion_coeff: 0.0,
                per_species_msd: vec![],
                per_species_diffusion: vec![],
            }
        })
        .collect();
    let f = diffusion_fit(&ballistic, false, 0.3).unwrap();
    assert!((f.alpha.unwrap() - 2.0).abs() < 1e-3);
}

#[test]
fn rdf_shells_and_coordination_of_an_ideal_shell() {
    // g = 0 inside 1, a peak of height 3 around 1.1, a minimum at ~1.5, then 1.
    let r: Vec<f32> = (0..200).map(|i| 0.025 + i as f32 * 0.05).collect();
    let g: Vec<f32> = r
        .iter()
        .map(|&x| {
            if x < 0.95 {
                0.0
            } else {
                let x = x as f64;
                (1.0 + 2.0 * (-(x - 1.1).powi(2) / 0.01).exp()
                    - 0.6 * (-(x - 1.5).powi(2) / 0.01).exp()) as f32
            }
        })
        .collect();
    let shells = rdf_shells(&r, &g, 0.8, true).unwrap();
    assert!((shells.first_peak_r - 1.1).abs() < 0.06, "{shells:?}");
    assert!(
        (shells.first_min_r.unwrap() - 1.5).abs() < 0.08,
        "{shells:?}"
    );
    let c = shells.coordination.unwrap();
    assert!(c > 4.0 && c < 14.0, "{c}");
    assert!(
        rdf_shells(&r, &vec![1.0; r.len()], 0.8, true).is_none(),
        "no structure, no shell"
    );
}

#[test]
fn bessel_j0_matches_known_values() {
    for (x, v) in [
        (0.0, 1.0),
        (1.0, 0.765_197_686_6),
        (2.404_825_557_7, 0.0),
        (5.0, -0.177_596_771_3),
        (10.0, -0.245_935_764_5),
    ] {
        assert!(
            (bessel_j0(x) - v).abs() < 2e-7,
            "J0({x}) = {} vs {v}",
            bessel_j0(x)
        );
    }
}

#[test]
fn structure_factor_of_an_ideal_gas_is_flat_and_of_a_liquid_has_a_peak() {
    let synthetic_liquid = |r: &[f32]| -> Vec<f32> {
        r.iter()
            .map(|&x| {
                let x = x as f64;
                if x < 0.9 {
                    0.0
                } else {
                    (1.0 + 1.6 * (-(x - 0.8) * 1.2).exp() * (2.0 * PI * (x - 1.05) / 1.0).cos())
                        as f32
                }
            })
            .collect()
    };

    let r: Vec<f32> = (0..300).map(|i| 0.025 + i as f32 * 0.05).collect();
    let liquid = synthetic_liquid(&r);
    let expected_q_star = 2.0 * PI / 1.05;
    for is_3d in [true, false] {
        let flat = structure_factor(&r, &vec![1.0; r.len()], 0.8, is_3d, 64).unwrap();
        assert!(flat.s.iter().all(|s| (s - 1.0).abs() < 1e-9));
        assert_eq!(flat.peak, None, "{is_3d}: ideal gas should have no peak");

        let sq = structure_factor(&r, &liquid, 0.8, is_3d, 160).unwrap();
        let (q_star, s_star) = sq.peak.unwrap();
        // The first peak sits near 2π / (nearest-neighbour distance ≈ 1.05).
        assert!(
            (q_star - expected_q_star).abs() < 0.75,
            "{is_3d}: q* {q_star} not near {expected_q_star}"
        );
        assert!(s_star > 1.3, "{is_3d}: S(q*) {s_star}");
    }

    // Fine radial grid (r_max = 8.0, bins = 120, q_points = 140) where q_max = 40.0
    // previously pushed q[q_points / 6] past the first peak.
    let bins = 120;
    let r_max = 8.0_f32;
    let dr = r_max / bins as f32;
    let fine_r: Vec<f32> = (0..bins).map(|i| (i as f32 + 0.5) * dr).collect();
    let fine_liquid = synthetic_liquid(&fine_r);
    for is_3d in [true, false] {
        let sq = structure_factor(&fine_r, &fine_liquid, 0.8, is_3d, 140).unwrap();
        let (q_star, s_star) = sq.peak.unwrap();
        let q_first = *sq.q.first().unwrap();
        let q_last = *sq.q.last().unwrap();
        assert!(
            q_star > q_first && q_star < q_last,
            "{is_3d}: q* {q_star} clamped to boundary [{q_first}, {q_last}]"
        );
        assert!(
            (q_star - expected_q_star).abs() < 0.75,
            "{is_3d}: fine-grid q* {q_star} not near {expected_q_star}"
        );
        assert!(s_star > 1.3, "{is_3d}: fine-grid S(q*) {s_star}");
    }
}

#[test]
fn structure_factor_falls_back_to_first_interior_index_when_q_range_is_narrow() {
    // Small r_max so q_min = 2π / 0.25 ≈ 25.13 and 2 * q_min > q_max (= 40.0).
    let bins = 32;
    let r_max = 0.25_f32;
    let dr = r_max / bins as f32;
    let r: Vec<f32> = (0..bins).map(|i| (i as f32 + 0.5) * dr).collect();
    let g: Vec<f32> = r
        .iter()
        .map(|&x| (1.0 + (32.0 * x as f64).sin()) as f32)
        .collect();
    let sq = structure_factor(&r, &g, 1.0, true, 32).unwrap();
    let q_first = *sq.q.first().unwrap();
    let q_last = *sq.q.last().unwrap();
    assert!(2.0 * q_first >= q_last);
    let (q_star, _) = sq
        .peak
        .expect("fallback to start = 1 should find interior peak");
    assert!(q_star > q_first && q_star < q_last);
}

#[test]
fn density_profiles_and_segregation() {
    use hive_core::{BoundaryMode, ParticleSnapshot};
    let mut snap = ParticleSnapshot {
        positions: vec![],
        velocities: vec![],
        forces: vec![],
        potential_energies: vec![],
        unwrapped_positions: vec![],
        types: vec![],
        orig_ids: vec![],
        local_counts: vec![],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [10.0, 4.0, 1.0],
        is_3d: false,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![0.5, 0.5].into(),
    };
    // A on the left half, B on the right: fully separated.
    for i in 0..200 {
        let left = i % 2 == 0;
        let x = if left {
            0.1 + (i as f32 * 0.023) % 4.8
        } else {
            5.1 + (i as f32 * 0.023) % 4.8
        };
        snap.positions.push([x, (i as f32 * 0.37) % 4.0, 0.0]);
        snap.types.push(if left { 0 } else { 1 });
    }
    let p = density_profile(&snap, 0, 10).unwrap();
    assert_eq!(p.centers.len(), 10);
    let total: f64 = p.total.iter().sum::<f64>() * (10.0 / 10.0) * 4.0;
    assert!((total - 200.0).abs() < 1e-6, "{total}");
    assert!(p.segregation > 0.95, "{}", p.segregation);
    // Interleaved: well mixed.
    for (i, t) in snap.types.iter_mut().enumerate() {
        *t = (i / 2 % 2) as u32;
    }
    let p = density_profile(&snap, 0, 10).unwrap();
    assert!(p.segregation < 0.1, "{}", p.segregation);
}

#[test]
fn blocked_sem_runs_blocking_on_length_41_correlated_series() {
    let y = ar1(41, 0.9, 17);
    let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();
    let s = series_stats(&t, &y, 0.0).unwrap();
    assert_eq!(s.n, 41);
    assert!(
        s.inefficiency > 1.5,
        "expected blocked SEM to exceed naive SEM on n=41 correlated series, got inefficiency={}",
        s.inefficiency
    );
}

#[test]
fn structure_factor_detects_low_q_primary_peak_below_one_sixth_index() {
    // Nearest-neighbour spacing d ≈ 2.61 -> primary diffraction peak near q* ≈ 2π / 2.61 ≈ 2.41.
    // With dr = 0.1 and n = 120, r_max = 12.0, q_min ≈ 0.524, q_max ≈ 31.4, so q[140/6] ≈ 5.6 > 2.41.
    let r: Vec<f32> = (0..120).map(|i| 0.05 + i as f32 * 0.1).collect();
    let d_spacing = 2.6137f64;
    let g: Vec<f32> = r
        .iter()
        .map(|&x| {
            let x = x as f64;
            if x < 2.0 {
                0.0
            } else {
                (1.0 + 1.8
                    * (-(x - 2.0) * 0.35).exp()
                    * (2.0 * PI * (x - d_spacing) / d_spacing).cos()) as f32
            }
        })
        .collect();
    let q_points = 140;
    let sq = structure_factor(&r, &g, 0.08, true, q_points).unwrap();
    let (q_star, s_star) = sq.peak.unwrap();
    let old_cutoff_q = sq.q[q_points / 6];
    assert!(
        q_star < old_cutoff_q,
        "expected primary peak q*={q_star} below old cutoff q[q_points/6]={old_cutoff_q}"
    );
    assert!(
        (q_star - 2.0 * PI / d_spacing).abs() < 0.6,
        "expected q* near {:.3}, got {q_star:.3}",
        2.0 * PI / d_spacing
    );
    assert!(s_star > 1.2, "expected S(q*) > 1.2, got {s_star}");
}

#[test]
fn diffusion_fit_with_origin_preserves_alpha_after_ring_buffer_wrap() {
    // Simulate an MSD ring buffer that drained early points (t < 400) while t0 = 0.0.
    let wrapped: Vec<MsdPoint> = (400..500)
        .map(|i| {
            let t = i as f64 * 0.1;
            MsdPoint {
                time: t,
                msd: (6.0 * 0.25 * t) as f32,
                diffusion_coeff: 0.25,
                per_species_msd: vec![],
                per_species_diffusion: vec![],
            }
        })
        .collect();
    let with_origin = diffusion_fit_with_origin(&wrapped, true, 0.3, Some(0.0)).unwrap();
    assert!((with_origin.d - 0.25).abs() < 1e-4, "d = {}", with_origin.d);
    assert!(
        (with_origin.alpha.unwrap() - 1.0).abs() < 1e-3,
        "expected alpha ≈ 1.0 with true origin, got {:?}",
        with_origin.alpha
    );

    // Without origin_time, t0 falls back to pts[0].0, depressing alpha.
    let without_origin = diffusion_fit(&wrapped, true, 0.3).unwrap();
    assert!(without_origin.alpha.unwrap() < 0.5);

    // Non-finite or future origin_time safely falls back to pts[0].0.
    let nan_origin = diffusion_fit_with_origin(&wrapped, true, 0.3, Some(f64::NAN)).unwrap();
    let future_origin =
        diffusion_fit_with_origin(&wrapped, true, 0.3, Some(wrapped[0].time + 10.0)).unwrap();
    assert_eq!(nan_origin.alpha, without_origin.alpha);
    assert_eq!(future_origin.alpha, without_origin.alpha);
}
