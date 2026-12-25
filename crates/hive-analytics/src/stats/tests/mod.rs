mod correlated_series;
mod heat_capacity;
mod inference_and_rhat;
mod series_and_structure;

/// A deterministic AR(1) series: correlated noise with a known statistical inefficiency.
pub(super) fn ar1(n: usize, phi: f64, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut rnd = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Sum of uniforms ≈ normal.
        (0..12)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 11) as f64 / (1u64 << 53) as f64
            })
            .sum::<f64>()
            - 6.0
    };
    let mut x = 0.0;
    (0..n)
        .map(|_| {
            x = phi * x + rnd();
            x
        })
        .collect()
}
