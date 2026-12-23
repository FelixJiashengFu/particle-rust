use hive_core::BoundaryMode;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;

fn frame(positions: Vec<[f32; 3]>, orig_ids: Vec<u32>, types: Vec<u32>) -> ParticleSnapshot {
    let n = positions.len();
    ParticleSnapshot {
        velocities: vec![[0.0; 3]; n],
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        unwrapped_positions: positions.clone(),
        positions,
        types,
        orig_ids,
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [10.0; 3],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![0.5, 0.5].into(),
    }
}

/// Uniform steps in `[−a, a]` have variance `a²/3`, so `D = a²/(6·interval)`.
#[test]
fn a_random_walk_gives_its_diffusion_coefficient_per_species() {
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let n = 600usize;
    let steps = [0.3f32, 0.6];
    let mut positions = vec![[0.0f32; 3]; n];
    let mut tracker = Displacements::new(20, 2);
    for step in 0..400usize {
        for (i, p) in positions.iter_mut().enumerate() {
            let a = steps[i % 2];
            for x in p.iter_mut() {
                *x += a * (2.0 * rng.gen::<f32>() - 1.0);
            }
        }
        // Engines may change the order of particles from frame to frame.
        let order: Vec<usize> = (0..n).map(|i| (i * 7 + step) % n).collect();
        tracker
            .push(&frame(
                order.iter().map(|&i| positions[i]).collect(),
                order.iter().map(|&i| i as u32).collect(),
                order.iter().map(|&i| (i % 2) as u32).collect(),
            ))
            .unwrap();
    }
    let interval = 0.5;
    for (species, a) in steps.iter().enumerate() {
        let curves = tracker.curves(species);
        assert_eq!((curves.len(), curves[0]), (21, [0.0; 3]));
        let exact = f64::from(a * a) / (6.0 * interval);
        let axes = slope_coefficients(&curves, interval, 3).unwrap();
        assert_eq!(slope_coefficients(&curves, interval, 2).unwrap(), axes[..2]);
        let d = Estimate::of_independent(&axes).unwrap();
        assert!((d.value / exact - 1.0).abs() < 0.05, "{d:?}, exact {exact}");
        for axis in curves[1] {
            assert!((axis / (2.0 * exact * interval) - 1.0).abs() < 0.03);
        }
        let growth = slope_growth(&curves, interval, 3).unwrap();
        let late_change = Estimate::of_independent(&growth).unwrap();
        assert!(settled(d, late_change), "{late_change:?}");
    }
}

fn settled(periodic: Estimate, late_change: Estimate) -> bool {
    let diffusion = Diffusion {
        species: "A".into(),
        periodic,
        late_change,
        infinite: None,
        per_run: Vec::new(),
    };
    diffusion.is_diffusive()
}

/// Displacements of particles that lose their velocity over the time `τ`:
/// `⟨Δx²⟩ = 2D·[t − τ·(1 − e^(−t/τ))]`.
#[test]
fn a_window_shorter_than_the_memory_of_the_velocity_is_noticed() {
    let (d, tau) = (2.0, 4.0);
    let axes = |window: f64| -> (Vec<f64>, Vec<f64>) {
        let interval = window / 20.0;
        let curve: Vec<[f64; 3]> = (0..=20)
            .map(|k| {
                let t = f64::from(k) * interval;
                [2.0 * d * (t - tau * (1.0 - (-t / tau).exp())); 3]
            })
            .collect();
        (
            slope_coefficients(&curve, interval, 3).unwrap(),
            slope_growth(&curve, interval, 3).unwrap(),
        )
    };
    for (window, diffusive) in [(4.0, false), (12.0, false), (40.0, true)] {
        let (slopes, growth) = axes(window);
        assert!(slopes[0] < d && growth[0] > 0.0, "{slopes:?} {growth:?}");
        // The third quarter of the window ends where the fourth begins.
        let slope = |t: f64| d * (1.0 - (-t / tau).exp());
        let expected = slope(0.875 * window) - slope(0.625 * window);
        assert!(
            (growth[0] - expected).abs() < 0.1 * expected + 1e-3,
            "{growth:?} {expected}"
        );
        let value = |v: f64| Estimate {
            value: v,
            sem: 0.005 * d,
        };
        assert_eq!(settled(value(slopes[0]), value(growth[0])), diffusive);
        assert_eq!((slopes[0] / d - 1.0).abs() < 0.03, diffusive);
    }
    assert!(slope_growth(&[[0.0; 3]; 4], 1.0, 3).is_none());
}

#[test]
fn changed_particles_are_an_error() {
    let mut tracker = Displacements::new(4, 2);
    let start = vec![[0.0; 3]; 3];
    tracker
        .push(&frame(start.clone(), vec![0, 1, 2], vec![0, 0, 1]))
        .unwrap();
    let error = tracker
        .push(&frame(start, vec![0, 1, 2], vec![0, 1, 1]))
        .unwrap_err();
    assert!(error.to_string().contains("reactions"));
    assert!(slope_coefficients(&tracker.curves(0), 1.0, 3).is_none());
}

#[test]
fn size_correction_follows_the_hydrodynamic_formula() {
    let periodic = Estimate {
        value: 0.03,
        sem: 3e-4,
    };
    let viscosity = Estimate {
        value: 3.0,
        sem: 0.15,
    };
    let d = infinite_size(periodic, viscosity, 0.722, 10.0);
    let shift = 2.837297 * 0.722 / (6.0 * std::f64::consts::PI * 3.0 * 10.0);
    assert!((d.value - 0.03 - shift).abs() < 1e-12);
    assert!((d.sem - 3e-4f64.hypot(0.05 * shift)).abs() < 1e-12);
}
