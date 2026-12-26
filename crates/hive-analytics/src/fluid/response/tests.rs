use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;

/// A gamma variate of integer shape as a sum of exponentials.
fn gamma(rng: &mut ChaCha8Rng, shape: usize, scale: f64) -> f64 {
    let product: f64 = (0..shape)
        .map(|_| 1.0 - rng.gen::<f64>())
        .map(f64::ln)
        .sum();
    -product * scale
}

/// `V ~ Gamma(N+1, kT/P)` makes every result exact, including `⟨NkT/V⟩ = P`.
#[test]
fn ideal_gas_draws_give_the_exact_response() {
    let (n, kt, p) = (30usize, 1.3, 0.6);
    for dimensions in [2usize, 3] {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let runs: Vec<Vec<Sample>> = (0..4)
            .map(|_| {
                (0..5_000)
                    .map(|_| Sample {
                        volume: gamma(&mut rng, n + 1, kt / p),
                        potential: 0.0,
                        kinetic: gamma(&mut rng, dimensions * n / 2, kt),
                        virial: 0.0,
                    })
                    .collect()
            })
            .collect();
        let state = State {
            particles: n,
            dimensions,
            temperature: kt,
            pressure: p,
        };
        let r = response(&runs, state, 10).unwrap();
        let (count, half) = (n as f64, 0.5 * dimensions as f64);
        for (name, estimate, exact) in [
            ("density", r.density, count * p / ((count + 1.0) * kt)),
            ("potential", r.potential_per_particle, 0.0),
            (
                "enthalpy",
                r.enthalpy_per_particle,
                kt * (half + 1.0 + 1.0 / count),
            ),
            ("compressibility", r.compressibility, 1.0 / p),
            ("expansion", r.expansion, 1.0 / kt),
            ("heat capacity", r.heat_capacity, half + 1.0 + 1.0 / count),
            ("internal pressure", r.internal_pressure, p),
            ("temperature", r.kinetic_temperature, kt),
        ] {
            let slack = 3.5 * estimate.sem + 1e-12;
            assert!(
                (estimate.value - exact).abs() <= slack,
                "{name} in {dimensions}D: {estimate:?}, exact {exact}"
            );
            assert!(estimate.sem <= 0.03 * exact.abs(), "{name}: {estimate:?}");
        }
        assert_eq!((r.samples, r.blocks), (20_000, 40));
        assert!(
            r.inefficiency < 1.5 && r.independent_per_run > 3000.0,
            "{r:?}"
        );
        assert!(r.volume_rhat.is_some_and(|v| v < 1.01));
    }
}

/// Averages over `V^N·exp(−(U+PV)/kT)` by quadrature, for a box with elastic energy.
struct Elastic {
    n: f64,
    kt: f64,
    p: f64,
}

impl Elastic {
    const STEP: f64 = 2e-3;

    fn energy(v: f64) -> f64 {
        0.5 * 0.4 * (v - 25.0) * (v - 25.0)
    }

    fn weights(&self) -> Vec<(f64, f64)> {
        let grid = (1..40_000).map(|i| f64::from(i) * Self::STEP);
        let log = |v: f64| self.n * v.ln() - (Self::energy(v) + self.p * v) / self.kt;
        let peak = grid.clone().map(log).fold(f64::NEG_INFINITY, f64::max);
        grid.map(|v| (v, (log(v) - peak).exp())).collect()
    }

    /// Mean volume and mean enthalpy without the kinetic part.
    fn means(&self) -> [f64; 2] {
        let (mut norm, mut volume, mut enthalpy) = (0.0, 0.0, 0.0);
        for (v, w) in self.weights() {
            norm += w;
            volume += w * v;
            enthalpy += w * (Self::energy(v) + self.p * v);
        }
        [volume / norm, enthalpy / norm]
    }

    /// Equally likely volumes in an order that spreads them evenly over all blocks.
    fn samples(&self, count: usize) -> Vec<Sample> {
        let weights = self.weights();
        let norm: f64 = weights.iter().map(|w| w.1).sum();
        let (mut quantiles, mut below) = (Vec::with_capacity(count), 0.0);
        for (v, w) in weights {
            below += w / norm;
            while quantiles.len() < count && (quantiles.len() as f64 + 0.5) / count as f64 <= below
            {
                quantiles.push(v);
            }
        }
        quantiles.resize(count, *quantiles.last().unwrap());
        (0..count)
            .map(|i| quantiles[(i * 7_919) % count])
            .map(|volume| Sample {
                volume,
                potential: Self::energy(volume),
                kinetic: 1.0,
                virial: -3.0 * volume * 0.4 * (volume - 25.0),
            })
            .collect()
    }
}

/// The fluctuation formulas against derivatives of the averages themselves.
#[test]
fn fluctuations_equal_thermodynamic_derivatives() {
    let (n, kt, p) = (20.0, 0.9, 1.1);
    let at = |kt: f64, p: f64| Elastic { n, kt, p }.means();
    let [volume, enthalpy] = at(kt, p);
    let h = 1e-3;
    let dp = (at(kt, p + h)[0] - at(kt, p - h)[0]) / (2.0 * h);
    let dt: [f64; 2] = std::array::from_fn(|k| (at(kt + h, p)[k] - at(kt - h, p)[k]) / (2.0 * h));

    let system = Elastic { n, kt, p };
    let runs = [system.samples(40_000), system.samples(40_000)];
    let state = State {
        particles: 20,
        dimensions: 3,
        temperature: kt,
        pressure: p,
    };
    let r = response(&runs, state, 4).unwrap();
    // Identical nonconstant traces cannot establish agreement between independent runs.
    assert_eq!(r.volume_rhat, None);
    assert!(!r.runs_agree());
    for (name, estimate, exact) in [
        ("density", r.density, n / volume),
        ("enthalpy", r.enthalpy_per_particle, enthalpy / n + 1.5 * kt),
        ("compressibility", r.compressibility, -dp / volume),
        ("expansion", r.expansion, dt[0] / volume),
        ("heat capacity", r.heat_capacity, dt[1] / n + 1.5),
        ("internal pressure", r.internal_pressure, p),
    ] {
        assert!(
            (estimate.value / exact - 1.0).abs() < 2e-3,
            "{name}: {estimate:?}, derivative {exact}"
        );
    }
}

/// Runs of a stationary volume with only some twenty independent values each.
#[test]
fn short_runs_neither_seem_to_drift_nor_to_disagree() {
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let state = State {
        particles: 10,
        dimensions: 3,
        temperature: 1.0,
        pressure: 1.0,
    };
    let mut study = |trend: f64, spread: f64| -> (usize, bool) {
        let runs: Vec<Vec<Sample>> = (0..4)
            .map(|run| {
                let mut noise = 0.0;
                let sample = |k: usize| {
                    noise += -0.04 * noise + 0.28 * (rng.gen::<f64>() - 0.5) * 12f64.sqrt();
                    Sample {
                        volume: 100.0 + noise + trend * k as f64 / 1000.0 + spread * f64::from(run),
                        potential: 0.0,
                        kinetic: 1.0,
                        virial: 0.0,
                    }
                };
                (0..1000).map(sample).collect()
            })
            .collect();
        let drifting = runs.iter().filter(|run| {
            let volumes: Vec<f64> = run.iter().map(|s| s.volume).collect();
            drift_significance(&volumes).is_some_and(|z| z.abs() > 3.0)
        });
        let count = drifting.count();
        (count, response(&runs, state, 10).unwrap().runs_agree())
    };
    let calm: Vec<(usize, bool)> = (0..50).map(|_| study(0.0, 0.0)).collect();
    let alarms: usize = calm.iter().map(|(drifting, _)| drifting).sum();
    assert!(alarms <= 10, "{alarms} of 200 runs seem to drift");
    assert!(calm.iter().filter(|(_, agree)| !agree).count() <= 2);
    // The volume itself has a standard deviation of one.
    assert_eq!(study(8.0, 0.0).0, 4);
    assert!(!study(0.0, 2.0).1);
    assert!(drift_significance(&[1.0; 50]).is_none());
}

/// An autoregressive series with factor `a` has `(1+a)/(1-a)` samples per independent one. Series
/// above 8192 samples are averaged in groups first, which must not change the result.
#[test]
fn grouping_long_series_keeps_the_inefficiency() {
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    for (factor, exact) in [(0.0, 1.0), (0.5, 3.0), (0.9, 19.0)] {
        for length in [8_000, 60_000] {
            let mut value = 0.0;
            let series: Vec<f64> = (0..length)
                .map(|_| {
                    value = factor * value + rng.gen::<f64>() - 0.5;
                    50.0 + value
                })
                .collect();
            let found = inefficiency(&series);
            assert!(
                (found / exact - 1.0).abs() < 0.25,
                "{found} instead of {exact} for {length} samples"
            );
        }
    }
    assert_eq!(inefficiency(&[2.0; 20_000]), 1.0);
}

#[test]
fn slow_volumes_are_reported_as_correlated() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let mut volume = 100.0;
    let run: Vec<Sample> = (0..20_000)
        .map(|_| {
            volume += -0.02 * (volume - 100.0) + 0.2 * (rng.gen::<f64>() - 0.5);
            Sample {
                volume,
                potential: 0.0,
                kinetic: 1.0,
                virial: 0.0,
            }
        })
        .collect();
    let state = State {
        particles: 10,
        dimensions: 3,
        temperature: 1.0,
        pressure: 1.0,
    };
    let r = response(std::slice::from_ref(&run), state, 10).unwrap();
    // An autoregressive series with factor 0.98 has 1.98/0.02 = 99 samples per independent one.
    assert!(
        (60.0..140.0).contains(&r.inefficiency),
        "{}",
        r.inefficiency
    );
    assert_eq!(r.volume_rhat, None);
    // Blocks get as short as five independent volumes, but not shorter.
    assert_eq!(r.blocks, 10);
    let fine = response(std::slice::from_ref(&run), state, 1000).unwrap();
    let independent = 20_000.0 / fine.inefficiency;
    assert_eq!(fine.blocks, (independent / 5.0) as usize);

    // Eight runs that are shorter than the memory of the volume hold hardly any information.
    let slow: Vec<Vec<Sample>> = (0..8)
        .map(|_| {
            let mut volume = 100.0 + 5.0 * (rng.gen::<f64>() - 0.5);
            (0..5_000)
                .map(|_| {
                    volume += -1e-4 * (volume - 100.0) + 0.1 * (rng.gen::<f64>() - 0.5);
                    Sample { volume, ..run[0] }
                })
                .collect()
        })
        .collect();
    let r = response(&slow, state, 5).unwrap();
    assert!(r.independent_per_run < 10.0, "{}", r.independent_per_run);
    assert_eq!(r.blocks, 8);

    assert!(response(&[run[..30].to_vec()], state, 10).is_err());
    assert!(response(std::slice::from_ref(&run), state, 3).is_err());
    assert!(response(&[], state, 10).is_err());
    let mut broken = run;
    broken[5].potential = f64::NAN;
    assert!(response(&[broken], state, 10).is_err());
}
