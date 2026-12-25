use super::correlated_series::Noise;
use crate::stats::*;
use crate::thermo::ThermoPoint;

const PARTICLES: usize = 4;
const TEMPERATURE: f64 = 1.3;

fn history(kinetic: &[f64], potential: &[f64]) -> Vec<ThermoPoint> {
    let point = |(i, (&k, &u)): (usize, (&f64, &f64))| ThermoPoint {
        step: i as u64,
        time: i as f64 * 0.1,
        kinetic_energy: k as f32,
        potential_energy: u as f32,
        total_energy: (k + u) as f32,
        temperature: (2.0 * k / (3 * PARTICLES) as f64) as f32,
        msqv: 0.0,
        pressure: 1.0,
        per_species_msqv: vec![],
        per_species_counts: vec![],
        volume: None,
    };
    kinetic
        .iter()
        .zip(potential)
        .enumerate()
        .map(point)
        .collect()
}

/// Energy of `3·PARTICLES` quadratic degrees of freedom that each hold `T/2`.
fn quadratic_energy(noise: &mut Noise, n: usize) -> Vec<f64> {
    let mut energy = vec![0.0; n];
    for _ in 0..3 * PARTICLES {
        for (sum, x) in energy.iter_mut().zip(noise.series(n)) {
            *sum += 0.5 * TEMPERATURE * x * x;
        }
    }
    energy
}

fn nvt(points: &[ThermoPoint]) -> ThermoSummary {
    thermo_summary(points, PARTICLES, true, Ensemble::Nvt, 0.0).unwrap()
}

/// Particles in harmonic wells have `C_V = 3 k_B` each, half of it from the positions. The energy
/// of a coordinate that is correlated over 20 samples is correlated over 10, so that short runs
/// hold 21 independent energies and long ones 150.
#[test]
fn harmonic_wells_have_their_exact_heat_capacity_in_short_and_long_runs() {
    let mut positions = Noise::new(20.0, 41);
    let mut momenta = Noise::new(20.0, 43);
    // Mean over the runs with a value, next to what the bare variance of the total energy gives.
    let mut mean_of = |n: usize, runs: usize| {
        let (mut value, mut bare, mut count) = (0.0, 0.0, 0.0);
        for _ in 0..runs {
            let kinetic = quadratic_energy(&mut momenta, n);
            let summary = nvt(&history(&kinetic, &quadratic_energy(&mut positions, n)));
            assert_ne!(
                summary.cv_per_particle.is_some(),
                summary.cv_omitted_reason.is_some()
            );
            if let Some(cv) = summary.cv_per_particle {
                assert!(cv > 1.5, "{cv} is less than the kinetic part");
                let size = PARTICLES as f64 * summary.temperature.mean.powi(2);
                value += cv;
                bare += summary.total.std.powi(2) / size;
                count += 1.0;
            }
        }
        assert!(count > 0.75 * runs as f64, "{count} of {runs} runs");
        (value / count, bare / count)
    };
    let (short, bare) = mean_of(420, 200);
    let (long, _) = mean_of(3000, 16);
    assert!((short - 3.0).abs() < 0.15, "{short}");
    assert!(
        (short - 3.0).abs() < 0.6 * (bare - 3.0).abs(),
        "{short}, {bare}"
    );
    assert!((long - 3.0).abs() < 0.15, "{long}");
}

#[test]
fn an_ideal_gas_has_exactly_its_kinetic_heat_capacity() {
    let kinetic = quadratic_energy(&mut Noise::new(0.0, 47), 40);
    let summary = nvt(&history(&kinetic, &[0.0; 40]));
    assert_eq!(summary.cv_per_particle, Some(1.5));
    let json = serde_json::to_value(&summary).unwrap();
    assert!(json.get("cv_omitted_reason").is_none(), "{json}");
}

#[test]
fn an_untrustworthy_heat_capacity_is_left_out_with_its_reason() {
    let mut noise = Noise::new(0.0, 53);
    let kinetic = quadratic_energy(&mut noise, 200);
    let settling: Vec<f64> = (0..)
        .zip(noise.series(200))
        .map(|(i, x)| x - 0.1 * f64::from(i))
        .collect();
    let slow: Vec<f64> = (-100..100)
        .zip(noise.series(200))
        .map(|(i, x)| x - f64::from(i * i) / 500.0)
        .collect();
    // This start is too short to tilt the fitted line, but would nearly triple the value.
    let relaxing: Vec<f64> = (0..)
        .zip(noise.series(200))
        .map(|(i, x)| x + 40.0 * (-f64::from(i) / 4.0).exp())
        .collect();
    for (potential, reason) in [
        (settling, "the energy still drifts"),
        (relaxing, "the energy still settles in the first samples"),
        (slow, "fewer than 10 independent energy samples"),
    ] {
        let summary = nvt(&history(&kinetic, &potential));
        assert_eq!(summary.cv_per_particle, None);
        assert_eq!(summary.cv_omitted_reason.as_deref(), Some(reason));
    }
    let frozen = nvt(&history(&[0.0; 40], &[-1.0; 40]));
    assert_eq!(
        frozen.cv_omitted_reason.as_deref(),
        Some("the temperature is zero")
    );
    // A file written before the reason existed.
    let mut old = serde_json::to_value(&frozen).unwrap();
    old.as_object_mut().unwrap().remove("cv_omitted_reason");
    let old: ThermoSummary = serde_json::from_value(old).unwrap();
    assert_eq!(old.cv_omitted_reason, None);
}
