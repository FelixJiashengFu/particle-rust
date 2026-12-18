use hive_core::ParticleSnapshot;
use rayon::prelude::*;

use crate::spatial::SpatialGrid;

use super::OrderMetrics;

#[derive(Default)]
pub(super) struct LocalSteinhardt {
    pub c4: [f64; 5],
    pub s4: [f64; 5],
    pub c6: [f64; 7],
    pub s6: [f64; 7],
    pub q4: f32,
    pub q6: f32,
    pub nb: usize,
    pub qualified: bool,
}

const STEINHARDT_WEIGHTS_L4: [f64; 5] =
    [1.0, 2.0 / 20.0, 2.0 / 360.0, 2.0 / 5_040.0, 2.0 / 40_320.0];

const STEINHARDT_WEIGHTS_L6: [f64; 7] = [
    1.0,
    2.0 / 42.0,
    2.0 / 1_680.0,
    2.0 / 60_480.0,
    2.0 / 1_814_400.0,
    2.0 / 39_916_800.0,
    2.0 / 479_001_600.0,
];

#[inline]
fn steinhardt_norm<const N: usize>(
    weights: &[f64; N],
    sum_c: &[f64; N],
    sum_s: &[f64; N],
    inv_nb2: f64,
) -> f64 {
    let mut acc = weights[0] * sum_c[0] * sum_c[0];
    for m in 1..N {
        acc += weights[m] * (sum_c[m] * sum_c[m] + sum_s[m] * sum_s[m]);
    }
    (acc * inv_nb2).max(0.0).sqrt()
}

/// Evaluates local 3D Steinhardt `q_4` and `q_6` via real spherical harmonics without pole singularities.
pub(super) fn local_steinhardt_q4_q6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> LocalSteinhardt {
    let pos_i = snapshot.positions[i];
    let mut sum_c4 = [0.0f64; 5];
    let mut sum_s4 = [0.0f64; 5];
    let mut sum_c6 = [0.0f64; 7];
    let mut sum_s6 = [0.0f64; 7];
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let dz = d[2] as f64;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        let x = dx * inv_r;
        let y = dy * inv_r;
        let z = (dz * inv_r).clamp(-1.0, 1.0);

        // Powers (x + i*y)^m for m = 1..=6
        let r1 = x;
        let i1 = y;
        let r2 = r1 * x - i1 * y;
        let i2 = r1 * y + i1 * x;
        let r3 = r2 * x - i2 * y;
        let i3 = r2 * y + i2 * x;
        let r4 = r3 * x - i3 * y;
        let i4 = r3 * y + i3 * x;
        let r5 = r4 * x - i4 * y;
        let i5 = r4 * y + i4 * x;
        let r6 = r5 * x - i5 * y;
        let i6 = r5 * y + i5 * x;

        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z4 * z2;

        // Closed-form unnormalized Legendre derivatives P_4^m(z) / (1 - z^2)^(m/2)
        let p4_0 = 0.125 * (35.0 * z4 - 30.0 * z2 + 3.0);
        let p4_1 = 2.5 * z * (7.0 * z2 - 3.0);
        let p4_2 = 7.5 * (7.0 * z2 - 1.0);
        let p4_3 = 105.0 * z;
        let p4_4 = 105.0;

        sum_c4[0] += p4_0;
        sum_c4[1] += p4_1 * r1;
        sum_s4[1] += p4_1 * i1;
        sum_c4[2] += p4_2 * r2;
        sum_s4[2] += p4_2 * i2;
        sum_c4[3] += p4_3 * r3;
        sum_s4[3] += p4_3 * i3;
        sum_c4[4] += p4_4 * r4;
        sum_s4[4] += p4_4 * i4;

        // Closed-form unnormalized Legendre derivatives P_6^m(z) / (1 - z^2)^(m/2)
        let p6_0 = 0.0625 * (231.0 * z6 - 315.0 * z4 + 105.0 * z2 - 5.0);
        let p6_1 = 2.625 * z * (33.0 * z4 - 30.0 * z2 + 5.0);
        let p6_2 = 13.125 * (33.0 * z4 - 18.0 * z2 + 1.0);
        let p6_3 = 157.5 * z * (11.0 * z2 - 3.0);
        let p6_4 = 472.5 * (11.0 * z2 - 1.0);
        let p6_5 = 10_395.0 * z;
        let p6_6 = 10_395.0;

        sum_c6[0] += p6_0;
        sum_c6[1] += p6_1 * r1;
        sum_s6[1] += p6_1 * i1;
        sum_c6[2] += p6_2 * r2;
        sum_s6[2] += p6_2 * i2;
        sum_c6[3] += p6_3 * r3;
        sum_s6[3] += p6_3 * i3;
        sum_c6[4] += p6_4 * r4;
        sum_s6[4] += p6_4 * i4;
        sum_c6[5] += p6_5 * r5;
        sum_s6[5] += p6_5 * i5;
        sum_c6[6] += p6_6 * r6;
        sum_s6[6] += p6_6 * i6;

        nb += 1;
    });

    if nb < min_neighbors {
        return LocalSteinhardt {
            nb,
            ..Default::default()
        };
    }
    let inv_nb = 1.0 / nb as f64;
    for m in 0..5 {
        sum_c4[m] *= inv_nb;
        sum_s4[m] *= inv_nb;
    }
    for m in 0..7 {
        sum_c6[m] *= inv_nb;
        sum_s6[m] *= inv_nb;
    }
    let q4 = steinhardt_norm(&STEINHARDT_WEIGHTS_L4, &sum_c4, &sum_s4, 1.0) as f32;
    let q6 = steinhardt_norm(&STEINHARDT_WEIGHTS_L6, &sum_c6, &sum_s6, 1.0) as f32;
    LocalSteinhardt {
        c4: sum_c4,
        s4: sum_s4,
        c6: sum_c6,
        s6: sum_s6,
        q4,
        q6,
        nb,
        qualified: true,
    }
}

/// Evaluates only the local 3D Steinhardt `l = 6` spherical harmonic sums for a qualified particle.
fn local_steinhardt_q6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> Option<([f64; 7], [f64; 7])> {
    let pos_i = snapshot.positions[i];
    let mut sum_c6 = [0.0f64; 7];
    let mut sum_s6 = [0.0f64; 7];
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let dz = d[2] as f64;
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        let x = dx * inv_r;
        let y = dy * inv_r;
        let z = (dz * inv_r).clamp(-1.0, 1.0);

        // Powers (x + i*y)^m for m = 1..=6
        let r1 = x;
        let i1 = y;
        let r2 = r1 * x - i1 * y;
        let i2 = r1 * y + i1 * x;
        let r3 = r2 * x - i2 * y;
        let i3 = r2 * y + i2 * x;
        let r4 = r3 * x - i3 * y;
        let i4 = r3 * y + i3 * x;
        let r5 = r4 * x - i4 * y;
        let i5 = r4 * y + i4 * x;
        let r6 = r5 * x - i5 * y;
        let i6 = r5 * y + i5 * x;

        let z2 = z * z;
        let z4 = z2 * z2;
        let z6 = z4 * z2;

        // Closed-form unnormalized Legendre derivatives P_6^m(z) / (1 - z^2)^(m/2)
        let p6_0 = 0.0625 * (231.0 * z6 - 315.0 * z4 + 105.0 * z2 - 5.0);
        let p6_1 = 2.625 * z * (33.0 * z4 - 30.0 * z2 + 5.0);
        let p6_2 = 13.125 * (33.0 * z4 - 18.0 * z2 + 1.0);
        let p6_3 = 157.5 * z * (11.0 * z2 - 3.0);
        let p6_4 = 472.5 * (11.0 * z2 - 1.0);
        let p6_5 = 10_395.0 * z;
        let p6_6 = 10_395.0;

        sum_c6[0] += p6_0;
        sum_c6[1] += p6_1 * r1;
        sum_s6[1] += p6_1 * i1;
        sum_c6[2] += p6_2 * r2;
        sum_s6[2] += p6_2 * i2;
        sum_c6[3] += p6_3 * r3;
        sum_s6[3] += p6_3 * i3;
        sum_c6[4] += p6_4 * r4;
        sum_s6[4] += p6_4 * i4;
        sum_c6[5] += p6_5 * r5;
        sum_s6[5] += p6_5 * i5;
        sum_c6[6] += p6_6 * r6;
        sum_s6[6] += p6_6 * i6;

        nb += 1;
    });

    if nb < min_neighbors {
        return None;
    }
    let inv_nb = 1.0 / nb as f64;
    for m in 0..7 {
        sum_c6[m] *= inv_nb;
        sum_s6[m] *= inv_nb;
    }
    Some((sum_c6, sum_s6))
}

pub(super) fn compute_primary_3d_order(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    active_indices: &[usize],
    cutoff_sq: f64,
    min_neighbors: usize,
) -> f32 {
    let denom = active_indices.len() as f64;
    let (global_c6, global_s6) = active_indices
        .par_iter()
        .fold(
            || ([0.0f64; 7], [0.0f64; 7]),
            |(mut acc_c6, mut acc_s6), &i| {
                if let Some((c6, s6)) =
                    local_steinhardt_q6(snapshot, grid, i, cutoff_sq, min_neighbors)
                {
                    for m in 0..7 {
                        acc_c6[m] += c6[m];
                        acc_s6[m] += s6[m];
                    }
                }
                (acc_c6, acc_s6)
            },
        )
        .reduce(
            || ([0.0f64; 7], [0.0f64; 7]),
            |(mut c_a, mut s_a), (c_b, s_b)| {
                for m in 0..7 {
                    c_a[m] += c_b[m];
                    s_a[m] += s_b[m];
                }
                (c_a, s_a)
            },
        );

    let inv_denom2 = 1.0 / (denom * denom);
    steinhardt_norm(&STEINHARDT_WEIGHTS_L6, &global_c6, &global_s6, inv_denom2) as f32
}

pub(super) fn compute_3d_order_metrics(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    active_indices: &[usize],
    cutoff: f32,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> OrderMetrics {
    let n = snapshot.len();
    let mut per_q4 = vec![0.0f32; n];
    let mut per_q6 = vec![0.0f32; n];
    let denom = active_indices.len() as f64;

    let local_vals: Vec<(usize, LocalSteinhardt)> = active_indices
        .par_iter()
        .map(|&i| {
            let local = local_steinhardt_q4_q6(snapshot, grid, i, cutoff_sq, min_neighbors);
            (i, local)
        })
        .collect();

    let mut global_c4 = [0.0f64; 5];
    let mut global_s4 = [0.0f64; 5];
    let mut global_c6 = [0.0f64; 7];
    let mut global_s6 = [0.0f64; 7];
    let mut sum_q4_local = 0.0f64;
    let mut sum_q6_local = 0.0f64;
    let mut qualified_count = 0usize;
    let mut total_neighbors = 0usize;

    for (i, local) in local_vals {
        per_q4[i] = local.q4;
        per_q6[i] = local.q6;
        sum_q4_local += local.q4 as f64;
        sum_q6_local += local.q6 as f64;
        total_neighbors += local.nb;
        if local.qualified {
            qualified_count += 1;
            for m in 0..5 {
                global_c4[m] += local.c4[m];
                global_s4[m] += local.s4[m];
            }
            for m in 0..7 {
                global_c6[m] += local.c6[m];
                global_s6[m] += local.s6[m];
            }
        }
    }

    let inv_denom2 = 1.0 / (denom * denom);
    let q4_global =
        steinhardt_norm(&STEINHARDT_WEIGHTS_L4, &global_c4, &global_s4, inv_denom2) as f32;
    let q6_global =
        steinhardt_norm(&STEINHARDT_WEIGHTS_L6, &global_c6, &global_s6, inv_denom2) as f32;

    OrderMetrics {
        psi4_global: 0.0,
        psi6_global: 0.0,
        q4_global,
        q6_global,
        psi4_local_mean: 0.0,
        psi6_local_mean: 0.0,
        q4_local_mean: (sum_q4_local / denom) as f32,
        q6_local_mean: (sum_q6_local / denom) as f32,
        cutoff_used: cutoff,
        qualified_fraction: (qualified_count as f64 / denom) as f32,
        mean_neighbors: (total_neighbors as f64 / denom) as f32,
        per_particle_psi4: vec![0.0f32; n],
        per_particle_psi6: vec![0.0f32; n],
        per_particle_q4: per_q4,
        per_particle_q6: per_q6,
    }
}
