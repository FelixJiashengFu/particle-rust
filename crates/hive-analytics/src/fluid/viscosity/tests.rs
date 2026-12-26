use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;

fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let radius = (-2.0 * (1.0 - rng.gen::<f64>()).ln()).sqrt();
    radius * (std::f64::consts::TAU * rng.gen::<f64>()).cos()
}

#[test]
fn components_preserve_the_traceless_contraction() {
    let tensor = PressureTensor([1.7, -0.4, 2.9, 0.3, -1.1, 0.8]);
    let [xx, yy, zz, xy, xz, yz] = tensor.0;
    let square = |v: [f64; 5]| v.iter().map(|x| x * x).sum::<f64>();
    let p = (xx + yy + zz) / 3.0;
    let shear = 2.0 * (xy * xy + xz * xz + yz * yz);
    let full = [xx, yy, zz].iter().map(|v| (v - p).powi(2)).sum::<f64>() + shear;
    assert!((square(components(&tensor, true)) - full).abs() < 1e-12);
    let p = (xx + yy) / 2.0;
    let flat = (xx - p).powi(2) + (yy - p).powi(2) + 2.0 * xy * xy;
    assert!((square(components(&tensor, false)) - flat).abs() < 1e-12);

    let shifted = PressureTensor([xx + 5.0, yy + 5.0, zz + 5.0, xy, xz, yz]);
    for (a, b) in components(&tensor, true)
        .iter()
        .zip(components(&shifted, true))
    {
        assert!((a - b).abs() < 1e-12);
    }
}

/// A stress whose correlation is `c₀·exp(−t/τ)`, on top of a fluctuating isotropic pressure.
fn exponential_stress(
    rng: &mut ChaCha8Rng,
    is_3d: bool,
    c0: f64,
    decay: f64,
    count: usize,
) -> Vec<PressureTensor> {
    let spread = (2.0 * c0).sqrt();
    let mut q: [f64; 5] = std::array::from_fn(|_| spread * normal(rng));
    (0..count)
        .map(|_| {
            for value in &mut q {
                *value = decay * *value + spread * (1.0 - decay * decay).sqrt() * normal(rng);
            }
            let p = 3.0 + normal(rng);
            let (r2, r6) = (2f64.sqrt(), 6f64.sqrt());
            if is_3d {
                let [a, b, c, d, e] = q;
                PressureTensor([
                    p + d / r2 - e / r6,
                    p - d / r2 - e / r6,
                    p + 2.0 * e / r6,
                    a / r2,
                    b / r2,
                    c / r2,
                ])
            } else {
                PressureTensor([p + q[1] / r2, p - q[1] / r2, 0.0, q[0] / r2, 0.0, 0.0])
            }
        })
        .collect()
}

#[test]
fn an_exponential_stress_gives_the_exact_integral() {
    let (c0, tau, interval, volume, kt) = (0.02, 0.5, 0.05, 400.0, 0.8);
    let exact = volume / kt * c0 * tau;
    for is_3d in [true, false] {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let correlations: Vec<Vec<Vec<f64>>> = (0..8)
            .map(|_| {
                let decay = f64::exp(-interval / tau);
                let series = exponential_stress(&mut rng, is_3d, c0, decay, 12_000);
                shear_correlations(&series, is_3d, 100).unwrap()
            })
            .collect();
        let result = viscosity(&correlations, &[kt; 8], interval, volume).unwrap();
        assert!(
            result.value.deviation(exact).abs() < 3.5,
            "3D {is_3d}: {:?}, exact {exact}",
            result.value
        );
        assert!(result.value.sem < 0.05 * exact, "{:?}", result.value);
        assert!((result.correlation[0] / c0 - 1.0).abs() < 0.05);
        assert!(result.is_settled(), "{:?}", result.late_change);
        assert_eq!(result.running.len(), 101);
        assert_eq!(result.running[0].value, 0.0);
        let mean = result.per_run.iter().sum::<f64>() / 8.0;
        assert_eq!(result.per_run.len(), 8);
        assert!((mean - result.value.value).abs() < 1e-12);
        // The error follows from 5 or 2 components of 8 runs of 1200 decay times each.
        let count = if is_3d { 5.0 } else { 2.0 } * 8.0 * 1200.0;
        let scale = exact * f64::sqrt(2.0 * 10.0 / count);
        let ratio = result.value.sem / scale;
        assert!(
            (0.5..2.0).contains(&ratio),
            "3D {is_3d}: error ratio {ratio}"
        );
    }
}

/// A stress that never relaxes, as in a solid, has no viscosity.
#[test]
fn a_persistent_stress_is_not_settled() {
    let correlations: Vec<Vec<Vec<f64>>> = (0..4)
        .map(|run| vec![vec![1.0 + 0.01 * f64::from(run); 51]])
        .collect();
    let result = viscosity(&correlations, &[1.0; 4], 0.1, 10.0).unwrap();
    assert!(!result.is_settled());
    assert!((result.late_change.value / result.value.value - 0.5).abs() < 1e-12);
}

#[test]
fn unusable_input_is_refused() {
    let series = vec![PressureTensor::default(); 100];
    assert!(shear_correlations(&series, true, 50).is_err());
    assert!(shear_correlations(&series, true, usize::MAX).is_err());
    assert!(shear_correlations(&series, true, 1).is_err());
    assert_eq!(shear_correlations(&series, true, 20).unwrap().len(), 5);
    assert_eq!(shear_correlations(&series, false, 20).unwrap().len(), 2);
    let mut broken = series;
    broken[3].0[4] = f64::INFINITY;
    assert!(shear_correlations(&broken, true, 20).is_err());

    let run: Vec<Vec<f64>> = (0..2)
        .map(|k| vec![1.0, 0.5, 0.1, 0.01 * f64::from(k)])
        .collect();
    let pair = [run.clone(), run.clone()];
    assert!(viscosity(&pair, &[1.0; 2], 0.1, 1.0).is_ok());
    assert!(viscosity(&pair, &[1.0], 0.1, 1.0).is_err());
    assert!(viscosity(&pair[..1], &[1.0], 0.1, 1.0).is_err());
    assert!(viscosity(&pair, &[1.0, 0.0], 0.1, 1.0).is_err());
    let short = vec![vec![1.0; 3]; 2];
    assert!(viscosity(&[run, short], &[1.0; 2], 0.1, 1.0).is_err());
}
