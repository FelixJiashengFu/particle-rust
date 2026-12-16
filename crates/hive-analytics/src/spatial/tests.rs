use std::collections::HashSet;

use super::*;

use crate::test_support::make_snap;

fn snapshot_with_positions(
    positions: Vec<[f32; 3]>,
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> ParticleSnapshot {
    ParticleSnapshot {
        positions,
        velocities: Vec::new(),
        forces: Vec::new(),
        potential_energies: Vec::new(),
        unwrapped_positions: Vec::new(),
        types: Vec::new(),
        orig_ids: Vec::new(),
        local_counts: Vec::new(),
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary,
        species_names: Vec::new().into(),
        species_masses: Vec::new().into(),
        species_radii: Vec::new().into(),
    }
}

fn make_periodic_3d_snapshot(box_size: [f32; 3], pos: [f32; 3]) -> ParticleSnapshot {
    ParticleSnapshot {
        positions: vec![pos],
        velocities: vec![[0.0, 0.0, 0.0]],
        forces: vec![[0.0, 0.0, 0.0]],
        potential_energies: vec![0.0],
        unwrapped_positions: vec![pos],
        types: vec![0],
        orig_ids: vec![0],
        local_counts: vec![0.0],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".to_string()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![1.0].into(),
    }
}

fn lcg_positions(n: usize, is_3d: bool, lo: [f32; 3], hi: [f32; 3]) -> Vec<[f32; 3]> {
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut next_f = || -> f32 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 40) as f32) / ((1u32 << 24) as f32)
    };
    (0..n)
        .map(|_| {
            [
                lo[0] + (hi[0] - lo[0]) * next_f(),
                lo[1] + (hi[1] - lo[1]) * next_f(),
                if is_3d {
                    lo[2] + (hi[2] - lo[2]) * next_f()
                } else {
                    0.0
                },
            ]
        })
        .collect()
}

#[test]
fn periodic_extreme_box_caps_dims_without_overflow() {
    for is_3d in [false, true] {
        let snap = snapshot_with_positions(
            vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
            is_3d,
            BoundaryMode::Periodic,
            [1e38, 1e38, 1e38],
        );
        let grid = SpatialGrid::build(&snap, None, 1.0);
        match &grid.backend {
            GridBackend::Dense(dense) => {
                let dims = dense.dims;
                assert!(dims[0] >= 1 && dims[1] >= 1 && dims[2] >= 1);
                assert!(dims[0] * dims[1] * dims[2] <= MAX_DENSE_CELLS);
            }
            GridBackend::Hash(_) => panic!("periodic grid should use dense backend"),
        }
        let mut visited = Vec::new();
        grid.for_each_candidate([0.0, 0.0, 0.0], |idx| visited.push(idx));
        assert!(visited.contains(&0));
    }
}

#[test]
fn non_periodic_saturated_span_falls_back_to_hash() {
    let snap = snapshot_with_positions(
        vec![[-1e38, -1e38, -1e38], [1e38, 1e38, 1e38]],
        true,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 100.0],
    );
    let grid = SpatialGrid::build(&snap, None, 1.0);
    assert!(matches!(grid.backend, GridBackend::Hash(_)));

    let mut found_min = Vec::new();
    grid.for_each_candidate([-1e38, -1e38, -1e38], |idx| found_min.push(idx));
    assert!(found_min.contains(&0));

    let mut found_max = Vec::new();
    grid.for_each_candidate([1e38, 1e38, 1e38], |idx| found_max.push(idx));
    assert!(found_max.contains(&1));
}

#[test]
fn dense_non_periodic_query_handles_extreme_out_of_bounds_positions() {
    let snap = snapshot_with_positions(
        vec![[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]],
        true,
        BoundaryMode::SoftWall,
        [10.0, 10.0, 10.0],
    );
    let grid = SpatialGrid::build(&snap, None, 1.0);
    assert!(matches!(grid.backend, GridBackend::Dense(_)));

    let mut visited = Vec::new();
    grid.for_each_candidate([-1e38, -1e38, -1e38], |idx| visited.push(idx));
    grid.for_each_candidate([1e38, 1e38, 1e38], |idx| visited.push(idx));
    assert!(visited.is_empty());
}

#[test]
fn cap_dims_handles_u64_overflow_and_extreme_dimensions() {
    let mut exact_u64_wrap = [4_194_304usize, 4_194_304, 1_048_576];
    cap_dims(&mut exact_u64_wrap, true);
    let prod = exact_u64_wrap[0] as u128 * exact_u64_wrap[1] as u128 * exact_u64_wrap[2] as u128;
    assert!(prod >= 1 && prod <= MAX_DENSE_CELLS as u128);

    let mut extreme = [usize::MAX, usize::MAX, usize::MAX];
    cap_dims(&mut extreme, true);
    let prod_ext = extreme[0] as u128 * extreme[1] as u128 * extreme[2] as u128;
    assert!(prod_ext >= 1 && prod_ext <= MAX_DENSE_CELLS as u128);
}

#[test]
fn periodic_spatial_grid_handles_extreme_3d_boxes() {
    for &(box_size, pos) in &[
        (
            [4_194_304.0f32, 4_194_304.0, 1_048_576.0],
            [10.0, 20.0, 30.0],
        ),
        ([1e20f32, 1e20, 1e20], [1e10, 2e10, 3e10]),
    ] {
        let snap = make_periodic_3d_snapshot(box_size, pos);
        let grid = SpatialGrid::build(&snap, None, 1.0);
        match &grid.backend {
            GridBackend::Dense(dense) => {
                let dims = dense.dims;
                let prod = dims[0] as u128 * dims[1] as u128 * dims[2] as u128;
                assert!(
                    prod >= 1 && prod <= MAX_DENSE_CELLS as u128,
                    "dense grid dims {dims:?} exceeded MAX_DENSE_CELLS for box {box_size:?}"
                );
            }
            GridBackend::Hash(_) => {
                panic!("periodic spatial grid should use Dense backend");
            }
        }
        let mut found = Vec::new();
        grid.for_each_candidate(pos, |idx| found.push(idx));
        assert!(
            found.contains(&0),
            "expected particle 0 in candidate neighborhood for box {box_size:?}"
        );
    }
}

#[test]
fn for_each_candidate_within_prunes_distant_cells_and_never_duplicates_periodic() {
    let box_size = [40.0, 40.0, 40.0];
    let r_max = 0.45 * 40.0;
    let positions = lcg_positions(1000, true, [0.0; 3], box_size);
    let snap = make_snap(positions.clone(), true, BoundaryMode::Periodic, box_size);
    let grid = SpatialGrid::build(&snap, None, r_max / 4.0);

    let mut total_visited = 0usize;
    for (i, &pos) in positions.iter().enumerate().take(64) {
        let mut seen = HashSet::new();
        grid.for_each_candidate_within(pos, r_max, |j| {
            assert!(
                seen.insert(j),
                "duplicate candidate {j} visited for center {i}"
            );
        });
        total_visited += seen.len();

        let r_sq = (r_max as f64) * (r_max as f64);
        for (j, &pos_j) in positions.iter().enumerate() {
            let d = snap.min_image_delta(pos_j, pos);
            let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
            if d2 < r_sq {
                assert!(
                    seen.contains(&j),
                    "missed neighbor {j} for center {i} at d={}",
                    d2.sqrt()
                );
            }
        }
    }

    let avg_visited = total_visited as f64 / 64.0;
    assert!(
        avg_visited < 800.0,
        "expected cell pruning to visit < 800 candidates on average, got {avg_visited:.1}"
    );
}

#[test]
fn for_each_candidate_within_handles_small_dims_and_capped_dims() {
    let box_size = [10.0, 10.0, 10.0];
    let positions = lcg_positions(80, true, [0.0; 3], box_size);
    let snap = make_snap(positions.clone(), true, BoundaryMode::Periodic, box_size);
    let grid_small = SpatialGrid::build(&snap, None, 4.5);
    let mut seen = HashSet::new();
    grid_small.for_each_candidate_within(positions[0], 4.5, |j| {
        assert!(seen.insert(j), "duplicate candidate in small periodic grid");
    });
    assert!(seen.contains(&0));

    let grid_capped = SpatialGrid::build(&snap, None, 0.05);
    let mut seen_capped = HashSet::new();
    let radius = 2.0;
    grid_capped.for_each_candidate_within(positions[0], radius, |j| {
        assert!(seen_capped.insert(j), "duplicate candidate in capped grid");
    });
    for (j, &pos_j) in positions.iter().enumerate() {
        let d = snap.min_image_delta(pos_j, positions[0]);
        let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
        if d2 < (radius as f64).powi(2) {
            assert!(
                seen_capped.contains(&j),
                "missed neighbor {j} in capped dims grid"
            );
        }
    }
}

#[test]
fn for_each_candidate_within_non_periodic_dense_and_hash() {
    let positions = lcg_positions(300, true, [-5.0; 3], [25.0; 3]);
    let snap = make_snap(
        positions.clone(),
        true,
        BoundaryMode::SoftWall,
        [20.0, 20.0, 20.0],
    );
    let radius = 6.0f32;
    let dense_grid = SpatialGrid::build(&snap, None, radius / 4.0);
    let mut seen_dense = HashSet::new();
    dense_grid.for_each_candidate_within(positions[0], radius, |j| {
        assert!(seen_dense.insert(j));
    });
    assert!(seen_dense.len() < positions.len());
    for (j, &pos_j) in positions.iter().enumerate() {
        let d = snap.min_image_delta(pos_j, positions[0]);
        let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
        if d2 < (radius as f64).powi(2) {
            assert!(seen_dense.contains(&j));
        }
    }

    let mut hash_positions = lcg_positions(100, true, [0.0; 3], [20.0; 3]);
    hash_positions.push([10_000.0, 10_000.0, 10_000.0]);
    let hash_snap = make_snap(
        hash_positions.clone(),
        true,
        BoundaryMode::SoftWall,
        [20.0, 20.0, 20.0],
    );
    let hash_grid = SpatialGrid::build(&hash_snap, None, 1.5);
    assert!(matches!(hash_grid.backend, GridBackend::Hash(_)));
    let mut seen_hash = HashSet::new();
    hash_grid.for_each_candidate_within(hash_positions[0], radius, |j| {
        assert!(seen_hash.insert(j));
    });
    assert!(
        !seen_hash.contains(&100),
        "distant outlier in hash grid should be pruned"
    );
    for (j, &pos_j) in hash_positions.iter().enumerate() {
        let d = hash_snap.min_image_delta(pos_j, hash_positions[0]);
        let d2 = (d[0] as f64).powi(2) + (d[1] as f64).powi(2) + (d[2] as f64).powi(2);
        if d2 < (radius as f64).powi(2) {
            assert!(seen_hash.contains(&j));
        }
    }
}

#[test]
fn build_periodic_dvec3_2d_and_3d_exact_boundary_and_unwrapped() {
    let min_image = |dr: DVec3, cell: DVec3| dr - cell * (dr / cell).map(f64::round_ties_even);

    let cell_3d = DVec3::new(10.0, 12.0, 14.0);
    let cutoff = 2.5;
    let positions_3d = vec![
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(10.0 - cutoff, 0.0, 0.0),
        DVec3::new(-cutoff, 12.0, 14.0),
        DVec3::new(1e7 * 10.0 + 1.0, -1e7 * 12.0 + 1.0, 14.0 - 1.0),
        DVec3::new(5.0, 6.0, 7.0),
    ];
    let grid_3d = PeriodicGridF64::build(
        &positions_3d,
        &(0..positions_3d.len()).collect::<Vec<_>>(),
        cell_3d,
        true,
        cutoff,
    );
    for (i, &pi) in positions_3d.iter().enumerate() {
        let mut seen = HashSet::new();
        grid_3d.for_each_candidate(pi, |j| {
            assert!(seen.insert(j));
        });
        for (j, &pj) in positions_3d.iter().enumerate() {
            let r2 = min_image(pj - pi, cell_3d).length_squared();
            if r2 <= cutoff * cutoff {
                assert!(seen.contains(&j), "3D missed neighbor {j} for {i}");
            }
        }
    }

    let cell_2d = DVec3::new(10.0, 10.0, 1.0);
    let positions_2d = vec![
        DVec3::new(0.2, 0.2, 0.0),
        DVec3::new(9.8, 9.8, 0.0),
        DVec3::new(2.7, 0.2, 0.0),
        DVec3::new(5.0, 5.0, 0.0),
    ];
    let subset = [1usize, 2, 3];
    let grid_2d = PeriodicGridF64::build(&positions_2d, &subset, cell_2d, false, cutoff);
    let mut seen = HashSet::new();
    grid_2d.for_each_candidate(positions_2d[0], |j| {
        assert!(seen.insert(j));
    });
    assert!(!seen.contains(&0), "excluded index should not appear");
    assert!(seen.contains(&1), "corner-straddling 2D neighbor missing");
    assert!(seen.contains(&2), "exact-cutoff 2D neighbor missing");
}
