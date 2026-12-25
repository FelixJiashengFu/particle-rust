use hive_core::BoundaryMode;

use crate::spatial::SpatialGrid;
use crate::test_support::make_snap;

use super::cutoff::estimate_first_shell_cutoff;
use super::steinhardt3d::local_steinhardt_q4_q6;
use super::*;

fn reference_steinhardt_q4_q6(bond_vectors: &[[f64; 3]]) -> (f64, f64) {
    let mut sum_c4 = [0.0f64; 5];
    let mut sum_s4 = [0.0f64; 5];
    let mut sum_c6 = [0.0f64; 7];
    let mut sum_s6 = [0.0f64; 7];
    let mut nb = 0usize;

    for &[dx, dy, dz] in bond_vectors {
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 <= 1e-12 || !d2.is_finite() {
            continue;
        }
        let inv_r = 1.0 / d2.sqrt();
        let x = dx * inv_r;
        let y = dy * inv_r;
        let z = (dz * inv_r).clamp(-1.0, 1.0);

        let mut re_m = [0.0f64; 7];
        let mut im_m = [0.0f64; 7];
        re_m[0] = 1.0;
        for m in 1..=6 {
            re_m[m] = re_m[m - 1] * x - im_m[m - 1] * y;
            im_m[m] = re_m[m - 1] * y + im_m[m - 1] * x;
        }

        let mut p_mm = 1.0f64;
        for m in 0..=6 {
            if m > 0 {
                p_mm *= (2 * m - 1) as f64;
            }
            let p_m = p_mm;
            let p_m1 = if m < 6 {
                (2 * m + 1) as f64 * z * p_m
            } else {
                0.0
            };

            let mut p_prev2 = p_m;
            let mut p_prev1 = p_m1;

            if m == 4 {
                sum_c4[4] += p_m * re_m[4];
                sum_s4[4] += p_m * im_m[4];
            } else if m == 3 {
                sum_c4[3] += p_m1 * re_m[3];
                sum_s4[3] += p_m1 * im_m[3];
            }

            if m == 6 {
                sum_c6[6] += p_m * re_m[6];
                sum_s6[6] += p_m * im_m[6];
            } else if m == 5 {
                sum_c6[5] += p_m1 * re_m[5];
                sum_s6[5] += p_m1 * im_m[5];
            }

            for l in (m + 2)..=6 {
                let p_l = ((2 * l - 1) as f64 * z * p_prev1 - (l + m - 1) as f64 * p_prev2)
                    / (l - m) as f64;
                if l == 4 {
                    sum_c4[m] += p_l * re_m[m];
                    sum_s4[m] += p_l * im_m[m];
                } else if l == 6 {
                    sum_c6[m] += p_l * re_m[m];
                    sum_s6[m] += p_l * im_m[m];
                }
                p_prev2 = p_prev1;
                p_prev1 = p_l;
            }
        }
        nb += 1;
    }

    if nb == 0 {
        return (0.0, 0.0);
    }
    let inv_nb2 = 1.0 / ((nb as f64) * (nb as f64));
    let norm_ref = |l: usize, sc: &[f64], ss: &[f64]| {
        let mut acc = sc[0] * sc[0];
        for m in 1..=l {
            let ratio = ((l - m + 1)..=(l + m)).map(|k| k as f64).product::<f64>();
            acc += (2.0 / ratio) * (sc[m] * sc[m] + ss[m] * ss[m]);
        }
        (acc * inv_nb2).max(0.0).sqrt()
    };
    (norm_ref(4, &sum_c4, &sum_s4), norm_ref(6, &sum_c6, &sum_s6))
}

#[test]
fn closed_form_steinhardt_matches_reference_legendre_recurrence() {
    let mut seed = 0x5EED_1234_ABCD_EF01u64;
    let mut next_f64 = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        let v = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };

    for trial in 0..64 {
        let n_bonds = 1 + (trial % 16);
        let center = [50.0f32, 50.0, 50.0];
        let mut positions = vec![center];
        let mut bonds = Vec::with_capacity(n_bonds);

        for b in 0..n_bonds {
            // Include near-pole and general 3D bond vectors
            let (dx, dy, dz) = if trial == 0 && b == 0 {
                (0.0, 0.0, 1.5)
            } else if trial == 0 && b == 1 {
                (1e-4, -1e-4, -1.5)
            } else {
                (next_f64() * 2.0, next_f64() * 2.0, next_f64() * 2.0)
            };
            let p = [
                center[0] + dx as f32,
                center[1] + dy as f32,
                center[2] + dz as f32,
            ];
            // Use the exact f32-rounded delta that snapshot.min_image_delta will see
            bonds.push([
                (p[0] - center[0]) as f64,
                (p[1] - center[1]) as f64,
                (p[2] - center[2]) as f64,
            ]);
            positions.push(p);
        }

        let snap = make_snap(
            positions,
            true,
            BoundaryMode::SoftWall,
            [100.0, 100.0, 100.0],
        );
        let grid = SpatialGrid::build(&snap, None, 10.0);
        let local = local_steinhardt_q4_q6(&snap, &grid, 0, 100.0, 1);
        let (q4_fast, q6_fast) = (local.q4, local.q6);
        let (q4_ref, q6_ref) = reference_steinhardt_q4_q6(&bonds);

        assert!(
            (q4_fast as f64 - q4_ref).abs() < 1e-6,
            "trial {trial}: q4_fast={q4_fast}, q4_ref={q4_ref}"
        );
        assert!(
            (q6_fast as f64 - q6_ref).abs() < 1e-6,
            "trial {trial}: q6_fast={q6_fast}, q6_ref={q6_ref}"
        );
    }
}

#[test]
fn estimate_cutoff_returns_grid_only_when_above_threshold_and_flags_clustered_rebuild() {
    // Small snapshot (m <= 256): returns None for grid
    let small_pos: Vec<[f32; 3]> = (0..100)
        .map(|i| [(i % 10) as f32 * 2.0, (i / 10) as f32 * 2.0, 0.0])
        .collect();
    let small_snap = make_snap(small_pos, false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let small_active: Vec<usize> = (0..100).collect();
    let (small_cutoff, small_grid) = estimate_first_shell_cutoff(&small_snap, &small_active);
    assert!(small_cutoff > 0.0);
    assert!(small_grid.is_none());

    // Uniform snapshot (m > 256): returns Some((grid, r_search)) within reusable range
    let large_pos: Vec<[f32; 3]> = (0..400)
        .map(|i| [(i % 20) as f32 * 2.0, (i / 20) as f32 * 2.0, 0.0])
        .collect();
    let large_snap = make_snap(
        large_pos.clone(),
        false,
        BoundaryMode::Periodic,
        [40.0, 40.0, 0.0],
    );
    let large_active: Vec<usize> = (0..400).collect();
    let (large_cutoff, large_grid) = estimate_first_shell_cutoff(&large_snap, &large_active);
    let (_, r_search) = large_grid.expect("expected estimation grid for m > 256");
    assert!(large_cutoff <= r_search && r_search <= large_cutoff * 2.5);

    // Clustered snapshot (m > 256) in a huge box: r_search > cutoff * 2.5 triggers rebuild
    let clustered_snap = make_snap(
        large_pos,
        false,
        BoundaryMode::SoftWall,
        [2000.0, 2000.0, 0.0],
    );
    let (cl_cutoff, cl_grid) = estimate_first_shell_cutoff(&clustered_snap, &large_active);
    let (_, cl_r_search) = cl_grid.expect("expected estimation grid for clustered m > 256");
    assert!(cl_r_search > cl_cutoff * 2.5);
}

#[test]
fn compute_primary_global_order_matches_compute_order_metrics_2d_and_3d() {
    let mut seed = 0xCAFE_BABE_1234_5678u64;
    let mut next_jitter = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        let v = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (((v >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0) as f32 * 0.15
    };

    // 2D small (N = 100 <= 256) and large (N = 400 > 256)
    for &(side, label) in &[(10usize, "2d_small"), (20usize, "2d_large")] {
        let spacing = 2.0f32;
        let box_len = side as f32 * spacing;
        let mut positions = Vec::with_capacity(side * side);
        for iy in 0..side {
            for ix in 0..side {
                positions.push([
                    (ix as f32 * spacing + next_jitter()).rem_euclid(box_len),
                    (iy as f32 * spacing + next_jitter()).rem_euclid(box_len),
                    0.0,
                ]);
            }
        }
        let snap = make_snap(
            positions,
            false,
            BoundaryMode::Periodic,
            [box_len, box_len, 0.0],
        );
        for cutoff in [None, Some(2.8)] {
            let full = compute_order_metrics(&snap, cutoff);
            let fast = compute_primary_global_order(&snap, cutoff);
            assert!(
                (fast - full.psi6_global).abs() <= 1e-6,
                "{label} cutoff={cutoff:?}: fast={fast}, full={}",
                full.psi6_global
            );
        }
    }

    // 3D small (N = 125 <= 256) and large (N = 343 > 256)
    for &(side, label) in &[(5usize, "3d_small"), (7usize, "3d_large")] {
        let spacing = 2.0f32;
        let box_len = side as f32 * spacing;
        let mut positions = Vec::with_capacity(side * side * side);
        for iz in 0..side {
            for iy in 0..side {
                for ix in 0..side {
                    positions.push([
                        (ix as f32 * spacing + next_jitter()).rem_euclid(box_len),
                        (iy as f32 * spacing + next_jitter()).rem_euclid(box_len),
                        (iz as f32 * spacing + next_jitter()).rem_euclid(box_len),
                    ]);
                }
            }
        }
        let snap = make_snap(
            positions,
            true,
            BoundaryMode::Periodic,
            [box_len, box_len, box_len],
        );
        for cutoff in [None, Some(2.8)] {
            let full = compute_order_metrics(&snap, cutoff);
            let fast = compute_primary_global_order(&snap, cutoff);
            assert!(
                (fast - full.q6_global).abs() <= 1e-6,
                "{label} cutoff={cutoff:?}: fast={fast}, full={}",
                full.q6_global
            );
        }
    }

    // Degenerate N < 2
    let empty = make_snap(vec![], true, BoundaryMode::Periodic, [10.0, 10.0, 10.0]);
    assert_eq!(compute_primary_global_order(&empty, None), 0.0);
    let single = make_snap(
        vec![[1.0, 2.0, 3.0]],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    assert_eq!(compute_primary_global_order(&single, None), 0.0);
}

#[test]
fn a_restored_cutoff_cache_continues_with_the_cached_cutoff() {
    // The box grows, so that a cutoff estimated anew would select other neighbors.
    let frame = |k: usize| {
        let scale = 1.0 + 0.08 * k as f32;
        let positions = (0..64)
            .map(|i| {
                let (x, y) = ((i % 8) as f32, (i / 8) as f32);
                let shift = 0.3 * (i as f32 * 1.7).sin();
                [scale * (2.0 * x + shift), scale * 2.0 * y, 0.0]
            })
            .collect();
        let edge = 16.0 * scale;
        let mut snap = make_snap(positions, false, BoundaryMode::Periodic, [edge, edge, 0.0]);
        snap.sim_time = k as f64;
        snap
    };
    let record = |cache: &mut OrderCutoffCache, frames: std::ops::Range<usize>| {
        let mut history = Vec::new();
        for k in frames {
            cache.record_sample(&mut history, &frame(k), usize::MAX);
        }
        history
    };
    let mut whole = OrderCutoffCache::new();
    let first = record(&mut whole, 0..5);
    assert_eq!(first.len(), 5);
    let mut restored = OrderCutoffCache::restored(whole.state());
    let rest = record(&mut whole, 5..12);
    assert_eq!(record(&mut restored, 5..12), rest);
    assert_ne!(record(&mut OrderCutoffCache::new(), 5..12), rest);
}
