use super::*;
use crate::gpu_types::{PAIR_LENNARD_JONES, PAIR_WCA};

const SEED: u32 = 0x1234_5678;

/// Mean and variance of the volume for momenta redrawn before every move, as an ideal thermostat
/// would do, and a potential energy that depends on the volume only.
fn sample_volumes(
    barostat: &Barostat,
    particles: usize,
    kt: f64,
    start: f64,
    energy: impl Fn(f64) -> (f64, f64),
) -> (f64, f64, f64) {
    let moves = 120_000u64;
    let burn_in = 4_000u64;
    // Half the squares of an even number of normals add up to a sum of half as many exponentials.
    let exponentials = (particles as f64 * barostat.dimensions / 2.0) as u64;
    let unit = |index: u64| {
        let word = pcg_hash(pcg_hash(SEED ^ 0xabcd ^ index as u32) ^ (index >> 32) as u32);
        (f64::from(word) + 0.5) / 4_294_967_296.0
    };
    let (mut volume, mut accepted) = (start, 0u64);
    let (mut sum, mut square) = (0.0, 0.0);
    for step in 0..moves + burn_in {
        let product: f64 = (0..exponentials).map(|k| unit(step * 64 + k)).product();
        let kinetic = -kt * product.ln();
        let state = |volume: f64, kinetic: f64| {
            let (potential, slope) = energy(volume);
            BoxState {
                volume,
                kinetic,
                potential,
                virial: -barostat.dimensions * volume * slope,
            }
        };
        let (normal, uniform) = volume_move_draws(SEED, step);
        if let Some(proposal) = barostat.propose(state(volume, kinetic), kt, normal) {
            let next = volume * proposal.scale.powf(barostat.dimensions);
            let after = state(next, kinetic / (proposal.scale * proposal.scale));
            if barostat.accepts(&proposal, &after, uniform) {
                volume = next;
                accepted += u64::from(step >= burn_in);
            }
        }
        if step >= burn_in {
            sum += volume;
            square += volume * volume;
        }
    }
    let mean = sum / moves as f64;
    (
        mean,
        square / moves as f64 - mean * mean,
        accepted as f64 / moves as f64,
    )
}

fn barostat(pressure: f64, rate: f64, dimensions: f64) -> Barostat {
    Barostat {
        pressure,
        rate,
        every: 1,
        interval: 1.0,
        dimensions,
    }
}

fn close(actual: f64, expected: f64, relative: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{what}: got {actual}, expected {expected} within {relative}"
    );
}

/// `p(V) ∝ V^N exp(−PV/kT)`, so `⟨V⟩ = (N+1)kT/P` and `Var V = (N+1)(kT/P)²`, whatever the
/// size of the moves. Without the acceptance test the largest rate here would be far off.
#[test]
fn ideal_gas_volume_follows_the_gamma_distribution_for_any_move_size() {
    for (particles, dimensions) in [(12usize, 3.0), (20, 2.0)] {
        let (kt, pressure) = (1.4, 0.7);
        let shape = particles as f64 + 1.0;
        for rate in [0.3, 1.0, 2.5] {
            let (mean, variance, acceptance) = sample_volumes(
                &barostat(pressure, rate, dimensions),
                particles,
                kt,
                3.0 * shape * kt / pressure,
                |_| (0.0, 0.0),
            );
            let label = format!("N={particles} d={dimensions} rate={rate}");
            close(mean, shape * kt / pressure, 0.012, &label);
            close(
                variance,
                shape * (kt / pressure).powi(2),
                0.05,
                &format!("variance {label}"),
            );
            println!("{label}: mean {mean:.3}, variance {variance:.3}, accepted {acceptance:.3}");
            assert!(acceptance > 0.3, "{label}: acceptance {acceptance}");
        }
    }
}

/// An elastic energy `½k(V−V₀)²` has a volume distribution that a one-dimensional integral gives.
#[test]
fn elastic_box_matches_the_exact_integral() {
    let (particles, kt, pressure) = (10usize, 0.8, 1.2);
    let (stiffness, rest) = (0.35, 14.0);
    let weight = |v: f64| {
        let energy = 0.5 * stiffness * (v - rest) * (v - rest) + pressure * v;
        (particles as f64 * v.ln() - energy / kt).exp()
    };
    let (mut norm, mut first, mut second) = (0.0, 0.0, 0.0);
    for i in 1..40_000 {
        let v = f64::from(i) * 1e-3;
        let w = weight(v);
        norm += w;
        first += w * v;
        second += w * v * v;
    }
    let exact_mean = first / norm;
    let exact_variance = second / norm - exact_mean * exact_mean;
    for rate in [0.05, 0.2, 0.6] {
        let (mean, variance, _) =
            sample_volumes(&barostat(pressure, rate, 3.0), particles, kt, rest, |v| {
                (0.5 * stiffness * (v - rest).powi(2), stiffness * (v - rest))
            });
        close(mean, exact_mean, 0.004, &format!("mean at rate {rate}"));
        close(
            variance,
            exact_variance,
            0.05,
            &format!("variance at rate {rate}"),
        );
    }
}

#[test]
fn draws_are_reproducible_standard_normals_and_open_uniforms() {
    let n = 200_000u64;
    let (mut sum, mut square, mut lag, mut uniform_sum, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut previous = volume_move_draws(SEED, 0).0;
    for step in 1..=n {
        // Moves happen every tenth step.
        let (normal, uniform) = volume_move_draws(SEED, step * 10);
        assert!(uniform > 0.0 && uniform < 1.0);
        sum += normal;
        square += normal * normal;
        lag += normal * previous;
        uniform_sum += uniform;
        cross += normal * (uniform - 0.5);
        previous = normal;
    }
    let n = n as f64;
    assert!((sum / n).abs() < 0.01);
    assert!((square / n - 1.0).abs() < 0.015);
    assert!((lag / n).abs() < 0.01);
    assert!((uniform_sum / n - 0.5).abs() < 0.003);
    assert!((cross / n).abs() < 0.003);
    assert_eq!(volume_move_draws(7, 90), volume_move_draws(7, 90));
    assert_ne!(volume_move_draws(7, 90), volume_move_draws(8, 90));
    // The step counter keeps all 64 bits.
    assert_ne!(
        volume_move_draws(7, 90),
        volume_move_draws(7, 90 + (1 << 32))
    );
}

#[test]
fn move_schedule_counts_from_completed_steps() {
    let b = Barostat {
        every: 10,
        ..barostat(1.0, 1.0, 3.0)
    };
    assert!(!b.is_due(0));
    assert!(!b.is_due(9));
    assert!(b.is_due(10) && b.is_due(20));
    assert_eq!(b.steps_until_due(0), 10);
    assert_eq!(b.steps_until_due(7), 3);
    assert_eq!(b.steps_until_due(10), 10);
}

#[test]
fn impossible_moves_are_refused() {
    let b = barostat(1.0, 0.1, 3.0);
    let state = BoxState {
        volume: 10.0,
        kinetic: 15.0,
        potential: 0.0,
        virial: 0.0,
    };
    assert_eq!(b.propose(state, 0.0, 1.0), None, "no temperature");
    let nan = BoxState {
        virial: f64::NAN,
        ..state
    };
    assert_eq!(b.propose(nan, 1.0, 1.0), None, "unknown pressure");
    let proposal = b.propose(state, 1.0, 0.5).expect("ordinary move");
    let overlap = BoxState {
        potential: f64::INFINITY,
        ..state
    };
    assert!(!b.accepts(&proposal, &overlap, 1e-300));
    assert!(!b.accepts(&proposal, &nan, 1e-300));
}

#[test]
fn drift_is_limited_for_a_badly_prepared_box() {
    let b = barostat(0.0, 1.0, 3.0);
    let state = BoxState {
        volume: 100.0,
        kinetic: 1e7,
        potential: 0.0,
        virial: 0.0,
    };
    let proposal = b.propose(state, 1.0, 0.0).expect("limited move");
    let growth = proposal.scale.powi(3);
    assert!((growth - 1.02f64.powi(2)).abs() < 1e-12, "growth {growth}");
}

#[test]
fn range_combines_every_pair_and_limits_the_box() {
    let pair = |flags: u32, shifted: f32, wca: f32| PairInteractionGpu {
        meta: [flags, 0, 0, 0],
        lj_wca: [1.0, 1.0, wca, 1.0],
        harm_gauss: [0.0, 0.0, shifted, 0.0],
        ..PairInteractionGpu::default()
    };
    let none = pair(0, 0.0, 0.0);
    let lj = pair(PAIR_LENNARD_JONES, 2.5, 0.0);
    let wca = pair(PAIR_WCA, 0.0, 1.0);
    let open = pair(PAIR_LENNARD_JONES, 0.0, 0.0);
    assert_eq!(interaction_range(&[none, none]), PairCutoff::Empty);
    assert_eq!(
        interaction_range(&[none, wca, lj, none]),
        PairCutoff::Finite(2.5)
    );
    assert_eq!(interaction_range(&[lj, open, wca]), PairCutoff::Unbounded);

    let size = BoxSize {
        width: 6.0,
        height: 7.0,
        depth: 4.0,
    };
    let range = PairCutoff::Finite(2.5);
    assert!(!box_fits_range(&size, true, range), "depth is too short");
    assert!(box_fits_range(&size, false, range), "2D ignores the depth");
    assert!(!box_fits_range(&size, true, PairCutoff::Unbounded));
    assert!(box_fits_range(&size, true, PairCutoff::Empty));
}

#[test]
fn a_live_box_survives_unrelated_updates_only() {
    let base = SimulationConfig::default();
    let live = base.simulation.size.scaled(0.9, true);
    let mut old = RuntimeOverrides::default();
    old.sim.target_pressure = Some(1.0);
    let mut new = old.clone();
    new.sim.target_pressure = Some(2.0);
    let updated = updated_live_config(&base, &old, &new, live);
    assert_eq!(updated.simulation.size, live);
    assert_eq!(updated.simulation.target_pressure, 2.0);

    new.params.insert("simulation.size.width".into(), 1200.0);
    let resized = updated_live_config(&base, &old, &new, live);
    let configured = base.simulation.size;
    let requested = BoxSize {
        width: 1200.0,
        ..configured
    };
    assert_eq!(resized.simulation.size, requested);
    // Another change later leaves the box alone again.
    let again = updated_live_config(&base, &new, &new, live);
    assert_eq!(again.simulation.size, live);
}
