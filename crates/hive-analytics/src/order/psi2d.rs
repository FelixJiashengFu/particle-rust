use hive_core::ParticleSnapshot;
use rayon::prelude::*;

use crate::spatial::SpatialGrid;

use super::OrderMetrics;

#[derive(Default)]
struct LocalPsi {
    re4: f64,
    im4: f64,
    re6: f64,
    im6: f64,
    psi4_mag: f32,
    psi6_mag: f32,
    nb: usize,
    qualified: bool,
}

fn local_psi4_psi6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> LocalPsi {
    let pos_i = snapshot.positions[i];
    let mut re4 = 0.0f64;
    let mut im4 = 0.0f64;
    let mut re6 = 0.0f64;
    let mut im6 = 0.0f64;
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let d2 = dx * dx + dy * dy;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        // Unit vector u = cos(theta) + i * sin(theta); compute u^4 and u^6 directly without trig.
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let u2x = ux * ux - uy * uy;
        let u2y = 2.0 * ux * uy;
        let u4x = u2x * u2x - u2y * u2y;
        let u4y = 2.0 * u2x * u2y;
        let u6x = u4x * u2x - u4y * u2y;
        let u6y = u4x * u2y + u4y * u2x;

        re4 += u4x;
        im4 += u4y;
        re6 += u6x;
        im6 += u6y;
        nb += 1;
    });

    if nb < min_neighbors {
        return LocalPsi {
            nb,
            ..Default::default()
        };
    }
    let inv_nb = 1.0 / nb as f64;
    let re4_n = re4 * inv_nb;
    let im4_n = im4 * inv_nb;
    let re6_n = re6 * inv_nb;
    let im6_n = im6 * inv_nb;
    LocalPsi {
        re4: re4_n,
        im4: im4_n,
        re6: re6_n,
        im6: im6_n,
        psi4_mag: re4_n.hypot(im4_n) as f32,
        psi6_mag: re6_n.hypot(im6_n) as f32,
        nb,
        qualified: true,
    }
}

/// Evaluates only the local 2D `psi_6` complex components `(re6, im6)` for a qualified particle.
fn local_psi6(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    i: usize,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> Option<(f64, f64)> {
    let pos_i = snapshot.positions[i];
    let mut re6 = 0.0f64;
    let mut im6 = 0.0f64;
    let mut nb = 0usize;

    grid.for_each_candidate(pos_i, |j| {
        if j == i {
            return;
        }
        let d = snapshot.min_image_delta(snapshot.positions[j], pos_i);
        let dx = d[0] as f64;
        let dy = d[1] as f64;
        let d2 = dx * dx + dy * dy;
        if d2 <= 1e-12 || d2 > cutoff_sq || !d2.is_finite() {
            return;
        }
        let inv_r = 1.0 / d2.sqrt();
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let u2x = ux * ux - uy * uy;
        let u2y = 2.0 * ux * uy;
        let u4x = u2x * u2x - u2y * u2y;
        let u4y = 2.0 * u2x * u2y;
        let u6x = u4x * u2x - u4y * u2y;
        let u6y = u4x * u2y + u4y * u2x;

        re6 += u6x;
        im6 += u6y;
        nb += 1;
    });

    if nb < min_neighbors {
        return None;
    }
    let inv_nb = 1.0 / nb as f64;
    Some((re6 * inv_nb, im6 * inv_nb))
}

pub(super) fn compute_primary_2d_order(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    active_indices: &[usize],
    cutoff_sq: f64,
    min_neighbors: usize,
) -> f32 {
    let denom = active_indices.len() as f64;
    let (sum_re6, sum_im6) = active_indices
        .par_iter()
        .fold(
            || (0.0f64, 0.0f64),
            |(acc_re6, acc_im6), &i| {
                if let Some((re6, im6)) = local_psi6(snapshot, grid, i, cutoff_sq, min_neighbors) {
                    (acc_re6 + re6, acc_im6 + im6)
                } else {
                    (acc_re6, acc_im6)
                }
            },
        )
        .reduce(|| (0.0f64, 0.0f64), |(ra, ia), (rb, ib)| (ra + rb, ia + ib));

    (sum_re6.hypot(sum_im6) / denom) as f32
}

pub(super) fn compute_2d_order_metrics(
    snapshot: &ParticleSnapshot,
    grid: &SpatialGrid,
    active_indices: &[usize],
    cutoff: f32,
    cutoff_sq: f64,
    min_neighbors: usize,
) -> OrderMetrics {
    let n = snapshot.len();
    let mut per_psi4 = vec![0.0f32; n];
    let mut per_psi6 = vec![0.0f32; n];
    let denom = active_indices.len() as f64;

    let local_vals: Vec<(usize, LocalPsi)> = active_indices
        .par_iter()
        .map(|&i| {
            let local = local_psi4_psi6(snapshot, grid, i, cutoff_sq, min_neighbors);
            (i, local)
        })
        .collect();

    let mut sum_re4 = 0.0f64;
    let mut sum_im4 = 0.0f64;
    let mut sum_re6 = 0.0f64;
    let mut sum_im6 = 0.0f64;
    let mut sum_p4_local = 0.0f64;
    let mut sum_p6_local = 0.0f64;
    let mut qualified_count = 0usize;
    let mut total_neighbors = 0usize;

    for (i, local) in local_vals {
        per_psi4[i] = local.psi4_mag;
        per_psi6[i] = local.psi6_mag;
        sum_p4_local += local.psi4_mag as f64;
        sum_p6_local += local.psi6_mag as f64;
        total_neighbors += local.nb;
        if local.qualified {
            qualified_count += 1;
            sum_re4 += local.re4;
            sum_im4 += local.im4;
            sum_re6 += local.re6;
            sum_im6 += local.im6;
        }
    }

    OrderMetrics {
        psi4_global: (sum_re4.hypot(sum_im4) / denom) as f32,
        psi6_global: (sum_re6.hypot(sum_im6) / denom) as f32,
        q4_global: 0.0,
        q6_global: 0.0,
        psi4_local_mean: (sum_p4_local / denom) as f32,
        psi6_local_mean: (sum_p6_local / denom) as f32,
        q4_local_mean: 0.0,
        q6_local_mean: 0.0,
        cutoff_used: cutoff,
        qualified_fraction: (qualified_count as f64 / denom) as f32,
        mean_neighbors: (total_neighbors as f64 / denom) as f32,
        per_particle_psi4: per_psi4,
        per_particle_psi6: per_psi6,
        per_particle_q4: vec![0.0f32; n],
        per_particle_q6: vec![0.0f32; n],
    }
}
