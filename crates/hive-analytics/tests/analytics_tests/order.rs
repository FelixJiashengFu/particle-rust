use std::f32::consts::SQRT_2;

#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn test_order_2d_square_and_hex_lattices() {
    // 1) 2D ideal square lattice (10x10, spacing = 2.0, PBC)
    let a = 2.0f32;
    let nx = 10usize;
    let ny = 10usize;
    let mut sq_pos = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            sq_pos.push([ix as f32 * a + 1.0, iy as f32 * a + 1.0, 0.0]);
        }
    }
    let sq_snap = make_snapshot_from_positions(
        sq_pos,
        false,
        BoundaryMode::Periodic,
        [nx as f32 * a, ny as f32 * a, 0.0],
    );
    let sq_order = compute_order_metrics(&sq_snap, None);
    assert!(
        sq_order.psi4_global > 0.99,
        "expected psi4_global > 0.99 for square lattice, got {}",
        sq_order.psi4_global
    );
    assert!(
        sq_order.psi6_global < 0.05,
        "expected psi6_global < 0.05 for square lattice, got {}",
        sq_order.psi6_global
    );

    // 2) 2D ideal hexagonal (triangular) lattice (10x10, even ny for PBC!)
    let mut hex_pos = Vec::with_capacity(nx * ny);
    let row_h = a * (3.0f32).sqrt() * 0.5;
    for iy in 0..ny {
        let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..nx {
            hex_pos.push([ix as f32 * a + x_off + 0.5, iy as f32 * row_h + 0.5, 0.0]);
        }
    }
    let hex_snap = make_snapshot_from_positions(
        hex_pos,
        false,
        BoundaryMode::Periodic,
        [nx as f32 * a, ny as f32 * row_h, 0.0],
    );
    let hex_order = compute_order_metrics(&hex_snap, None);
    assert!(
        hex_order.psi6_global > 0.99,
        "expected psi6_global > 0.99 for hex lattice, got {}",
        hex_order.psi6_global
    );
    assert!(
        hex_order.psi4_global < 0.05,
        "expected psi4_global < 0.05 for hex lattice, got {}",
        hex_order.psi4_global
    );
}

#[test]
fn test_order_3d_tetrahedral_and_fcc_and_orig_id_remap() {
    // 1) Isolated 5-atom regular tetrahedral cluster (center + 4 vertices)
    let r_bond = 2.0f32;
    let s = r_bond / (3.0f32).sqrt();
    let c = [50.0, 50.0, 50.0];
    let tet_pos = vec![
        c,
        [c[0] + s, c[1] + s, c[2] + s],
        [c[0] + s, c[1] - s, c[2] - s],
        [c[0] - s, c[1] + s, c[2] - s],
        [c[0] - s, c[1] - s, c[2] + s],
    ];
    let mut tet_snap =
        make_snapshot_from_positions(tet_pos, true, BoundaryMode::SoftWall, [100.0, 100.0, 100.0]);
    // Permute orig_ids to test by_orig_id remapping
    tet_snap.orig_ids = vec![4, 1, 3, 0, 2];
    let tet_order = compute_order_metrics(&tet_snap, Some(2.5));
    let expected_tet_q4 = (21.0f32).sqrt() / 9.0; // ~0.509175
    let expected_tet_q6 = 0.628_539_4f32;
    assert!(
        (tet_order.per_particle_q4[0] - expected_tet_q4).abs() < 1e-4,
        "tetrahedral center q4: got {}, expected {}",
        tet_order.per_particle_q4[0],
        expected_tet_q4
    );
    assert!(
        (tet_order.per_particle_q6[0] - expected_tet_q6).abs() < 1e-4,
        "tetrahedral center q6: got {}, expected {}",
        tet_order.per_particle_q6[0],
        expected_tet_q6
    );
    let q6_remapped = tet_order.by_orig_id(&tet_snap, OrderKind::Q6);
    assert!((q6_remapped[4] - tet_order.per_particle_q6[0]).abs() < 1e-6);

    // 2) Periodic 3D diamond lattice (2x2x2 unit cells = 64 atoms, every atom has 4 tet bonds)
    let a_dia = 4.0f32;
    let basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ];
    let mut dia_pos = Vec::new();
    for iz in 0..2 {
        for iy in 0..2 {
            for ix in 0..2 {
                for b in &basis {
                    dia_pos.push([
                        (ix as f32 + b[0]) * a_dia,
                        (iy as f32 + b[1]) * a_dia,
                        (iz as f32 + b[2]) * a_dia,
                    ]);
                }
            }
        }
    }
    let dia_snap = make_snapshot_from_positions(
        dia_pos,
        true,
        BoundaryMode::Periodic,
        [2.0 * a_dia, 2.0 * a_dia, 2.0 * a_dia],
    );
    let dia_order = compute_order_metrics(&dia_snap, None);
    assert!(
        (dia_order.q4_global - expected_tet_q4).abs() < 1e-4,
        "diamond q4_global: got {}, expected {}",
        dia_order.q4_global,
        expected_tet_q4
    );
    assert!(
        (dia_order.q6_global - expected_tet_q6).abs() < 1e-4,
        "diamond q6_global: got {}, expected {}",
        dia_order.q6_global,
        expected_tet_q6
    );

    // 3) 3D FCC 13-atom cluster + periodic 4x4x4 FCC crystal (256 atoms)
    let fcc_nn = SQRT_2; // for conventional cell a = 2.0
    let mut fcc_cluster = vec![[50.0, 50.0, 50.0]];
    for (dx, dy, dz) in [
        (1.0, 1.0, 0.0),
        (1.0, -1.0, 0.0),
        (-1.0, 1.0, 0.0),
        (-1.0, -1.0, 0.0),
        (1.0, 0.0, 1.0),
        (1.0, 0.0, -1.0),
        (-1.0, 0.0, 1.0),
        (-1.0, 0.0, -1.0),
        (0.0, 1.0, 1.0),
        (0.0, 1.0, -1.0),
        (0.0, -1.0, 1.0),
        (0.0, -1.0, -1.0),
    ] {
        fcc_cluster.push([50.0 + dx, 50.0 + dy, 50.0 + dz]);
    }
    let fcc_cluster_snap = make_snapshot_from_positions(
        fcc_cluster,
        true,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 100.0],
    );
    let fcc_c_order = compute_order_metrics(&fcc_cluster_snap, Some(fcc_nn * 1.2));
    assert!((fcc_c_order.per_particle_q4[0] - 0.190_941).abs() < 1e-4);
    assert!((fcc_c_order.per_particle_q6[0] - 0.574_524).abs() < 1e-4);

    let a_fcc = 2.0f32;
    let fcc_basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut fcc_pos = Vec::new();
    for iz in 0..4 {
        for iy in 0..4 {
            for ix in 0..4 {
                for b in &fcc_basis {
                    fcc_pos.push([
                        (ix as f32 + b[0]) * a_fcc,
                        (iy as f32 + b[1]) * a_fcc,
                        (iz as f32 + b[2]) * a_fcc,
                    ]);
                }
            }
        }
    }
    let fcc_snap = make_snapshot_from_positions(
        fcc_pos,
        true,
        BoundaryMode::Periodic,
        [4.0 * a_fcc, 4.0 * a_fcc, 4.0 * a_fcc],
    );
    let fcc_order = compute_order_metrics(&fcc_snap, None);
    assert!(
        (fcc_order.q4_global - 0.190_941).abs() < 1e-4,
        "FCC q4_global: got {}",
        fcc_order.q4_global
    );
    assert!(
        (fcc_order.q6_global - 0.574_524).abs() < 1e-4,
        "FCC q6_global: got {}",
        fcc_order.q6_global
    );

    // Species filter excludes all unmatched species cleanly
    let filtered = compute_order_metrics_with_options(
        &fcc_snap,
        &OrderOptions {
            cutoff: None,
            species_filter: Some(vec![99]),
            ..Default::default()
        },
    );
    assert_eq!(filtered.q6_global, 0.0);
}

#[test]
fn test_order_dimer_gases_2d_and_3d() {
    let mut rng = TestRng::new(12345);

    // 1) 2D dimer gas: 100 well-separated dimers on a 10x10 coarse grid (cell = 20, bond = 2.0)
    let mut pos_2d = Vec::with_capacity(200);
    for iy in 0..10 {
        for ix in 0..10 {
            let cx = ix as f32 * 20.0 + 10.0;
            let cy = iy as f32 * 20.0 + 10.0;
            let theta = rng.gen_range(0.0, std::f32::consts::TAU);
            let dx = 1.0 * theta.cos();
            let dy = 1.0 * theta.sin();
            pos_2d.push([cx - dx, cy - dy, 0.0]);
            pos_2d.push([cx + dx, cy + dy, 0.0]);
        }
    }
    let snap_2d =
        make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, [200.0, 200.0, 0.0]);
    let ord_2d = compute_order_metrics(&snap_2d, None);
    assert!(
        ord_2d.psi4_global < 1e-6 && ord_2d.psi6_global < 1e-6,
        "2D dimer gas should have ~0 global order, got psi4={}, psi6={}",
        ord_2d.psi4_global,
        ord_2d.psi6_global
    );
    assert!(
        ord_2d.psi4_local_mean < 1e-6 && ord_2d.psi6_local_mean < 1e-6,
        "2D dimer gas should have ~0 local mean with default min_neighbors=3"
    );
    assert_eq!(ord_2d.qualified_fraction, 0.0);
    assert!((ord_2d.mean_neighbors - 1.0).abs() < 1e-4);
    assert!(ord_2d.cutoff_used > 2.0);
    assert!(ord_2d.per_particle_psi6.iter().all(|&v| v == 0.0));

    // Configurable min_neighbors = 1 allows single-neighbor dimers to contribute locally,
    // while phase-coherent global aggregation still suppresses random orientations.
    let ord_2d_min1 = compute_order_metrics_with_options(
        &snap_2d,
        &OrderOptions {
            cutoff: Some(3.0),
            species_filter: None,
            min_neighbors: 1,
        },
    );
    assert!((ord_2d_min1.qualified_fraction - 1.0).abs() < 1e-6);
    assert!((ord_2d_min1.psi6_local_mean - 1.0).abs() < 1e-4);
    assert!(
        ord_2d_min1.psi6_global < 0.20,
        "random-orientation dimers should cancel coherently even at min_neighbors=1, got {}",
        ord_2d_min1.psi6_global
    );

    // 2) 3D dimer gas: 64 well-separated dimers on a 4x4x4 coarse grid (cell = 20, bond = 2.0)
    let mut pos_3d = Vec::with_capacity(128);
    for iz in 0..4 {
        for iy in 0..4 {
            for ix in 0..4 {
                let cx = ix as f32 * 20.0 + 10.0;
                let cy = iy as f32 * 20.0 + 10.0;
                let cz = iz as f32 * 20.0 + 10.0;
                let z = rng.gen_range(-1.0, 1.0);
                let phi = rng.gen_range(0.0, std::f32::consts::TAU);
                let r_xy = (1.0 - z * z).max(0.0).sqrt();
                let dx = r_xy * phi.cos();
                let dy = r_xy * phi.sin();
                let dz = z;
                pos_3d.push([cx - dx, cy - dy, cz - dz]);
                pos_3d.push([cx + dx, cy + dy, cz + dz]);
            }
        }
    }
    let snap_3d =
        make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, [80.0, 80.0, 80.0]);
    let ord_3d = compute_order_metrics(&snap_3d, None);
    assert!(
        ord_3d.q4_global < 1e-6 && ord_3d.q6_global < 1e-6,
        "3D dimer gas should have ~0 global order, got q4={}, q6={}",
        ord_3d.q4_global,
        ord_3d.q6_global
    );
    assert!(ord_3d.q4_local_mean < 1e-6 && ord_3d.q6_local_mean < 1e-6);
    assert_eq!(ord_3d.qualified_fraction, 0.0);
    assert!((ord_3d.mean_neighbors - 1.0).abs() < 1e-4);
}

#[test]
fn test_order_random_liquids_2d_and_3d() {
    let mut rng = TestRng::new(2026);

    // 2D dense random liquid
    let n = 1000;
    let pos_2d: Vec<[f32; 3]> = (0..n)
        .map(|_| [rng.gen_range(0.0, 35.0), rng.gen_range(0.0, 35.0), 0.0])
        .collect();
    let snap_2d =
        make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, [35.0, 35.0, 0.0]);
    let ord_2d = compute_order_metrics(&snap_2d, Some(2.5));
    assert!(
        ord_2d.psi4_global < 0.10 && ord_2d.psi6_global < 0.10,
        "2D random liquid should have near-zero global order, got psi4={}, psi6={}",
        ord_2d.psi4_global,
        ord_2d.psi6_global
    );
    assert!(ord_2d.cutoff_used > 0.0 && ord_2d.mean_neighbors > 3.0);
    assert!(ord_2d.qualified_fraction > 0.5);

    // 3D dense random liquid
    let pos_3d: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
            ]
        })
        .collect();
    let snap_3d =
        make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, [15.0, 15.0, 15.0]);
    let ord_3d = compute_order_metrics(&snap_3d, Some(2.5));
    assert!(
        ord_3d.q4_global < 0.10 && ord_3d.q6_global < 0.10,
        "3D random liquid should have near-zero global order, got q4={}, q6={}",
        ord_3d.q4_global,
        ord_3d.q6_global
    );
    assert!(ord_3d.cutoff_used > 0.0 && ord_3d.mean_neighbors > 3.0);
    assert!(ord_3d.qualified_fraction > 0.5);
}

#[test]
fn test_order_misaligned_2d_polycrystal() {
    // Two equal hexagonal domains rotated by 30 deg (pi/6) so their psi6 phases are opposite (+1 vs -1).
    let a = 2.0f32;
    let row_h = a * (3.0f32).sqrt() * 0.5;
    let nx = 8usize;
    let ny = 8usize;

    let mut base_grain = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..nx {
            base_grain.push([
                ix as f32 * a + x_off - (nx as f32 * a * 0.5),
                iy as f32 * row_h - (ny as f32 * row_h * 0.5),
            ]);
        }
    }

    let angle = std::f32::consts::FRAC_PI_6; // 30 degrees => 6 * angle = pi => e^(i*6*angle) = -1
    let (s, c) = angle.sin_cos();

    let mut positions = Vec::with_capacity(2 * base_grain.len());
    // Grain 1 centered at (30, 50)
    for &[x, y] in &base_grain {
        positions.push([30.0 + x, 50.0 + y, 0.0]);
    }
    // Grain 2 centered at (70, 50), rotated by 30 deg
    for &[x, y] in &base_grain {
        let rx = c * x - s * y;
        let ry = s * x + c * y;
        positions.push([70.0 + rx, 50.0 + ry, 0.0]);
    }

    let snap = make_snapshot_from_positions(
        positions,
        false,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 0.0],
    );
    let ord = compute_order_metrics(&snap, Some(2.4));
    assert!(
        ord.psi6_global < 0.05,
        "misaligned 2D polycrystal should have low psi6_global, got {}",
        ord.psi6_global
    );
    assert!(
        ord.psi6_local_mean > 0.85,
        "misaligned 2D polycrystal should have high psi6_local_mean, got {}",
        ord.psi6_local_mean
    );
    assert!(ord.qualified_fraction > 0.90);
}

#[test]
fn test_order_serde_backward_compatibility() {
    let legacy_opts_json = r#"{"cutoff": 2.5, "species_filter": null}"#;
    let opts: OrderOptions =
        serde_json::from_str(legacy_opts_json).expect("deserialize legacy OrderOptions");
    assert_eq!(opts.cutoff, Some(2.5));
    assert_eq!(opts.species_filter, None);
    assert_eq!(opts.min_neighbors, 3);

    let legacy_metrics_json = r#"{
        "psi4_global": 0.1,
        "psi6_global": 0.2,
        "q4_global": 0.3,
        "q6_global": 0.4,
        "per_particle_psi4": [0.1],
        "per_particle_psi6": [0.2],
        "per_particle_q4": [0.3],
        "per_particle_q6": [0.4]
    }"#;
    let metrics: hive_analytics::OrderMetrics =
        serde_json::from_str(legacy_metrics_json).expect("deserialize legacy OrderMetrics");
    assert!((metrics.psi6_global - 0.2).abs() < 1e-6);
    assert_eq!(metrics.psi4_local_mean, 0.0);
    assert_eq!(metrics.psi6_local_mean, 0.0);
    assert_eq!(metrics.q4_local_mean, 0.0);
    assert_eq!(metrics.q6_local_mean, 0.0);
    assert_eq!(metrics.cutoff_used, 0.0);
    assert_eq!(metrics.qualified_fraction, 0.0);
    assert_eq!(metrics.mean_neighbors, 0.0);
}

#[test]
fn test_order_grid_reuse_periodic_nonperiodic_and_clustered() {
    // 1) Periodic 2D hexagonal lattice with m > 256 (20x20 = 400 particles) -> reuses estimation grid
    let a = 2.0f32;
    let nx = 20usize;
    let ny = 20usize;
    let row_h = a * (3.0f32).sqrt() * 0.5;
    let mut hex_pos = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
        for ix in 0..nx {
            hex_pos.push([ix as f32 * a + x_off + 0.5, iy as f32 * row_h + 0.5, 0.0]);
        }
    }
    let hex_snap = make_snapshot_from_positions(
        hex_pos,
        false,
        BoundaryMode::Periodic,
        [nx as f32 * a, ny as f32 * row_h, 0.0],
    );
    let hex_auto = compute_order_metrics(&hex_snap, None);
    let hex_explicit = compute_order_metrics(&hex_snap, Some(1.30 * a));
    assert!(
        hex_auto.psi6_global > 0.99,
        "expected psi6_global > 0.99 for 400-particle periodic hex, got {}",
        hex_auto.psi6_global
    );
    assert!((hex_auto.psi4_global - hex_explicit.psi4_global).abs() < 1e-5);
    assert!((hex_auto.psi6_global - hex_explicit.psi6_global).abs() < 1e-5);
    for (u, v) in hex_auto
        .per_particle_psi6
        .iter()
        .zip(&hex_explicit.per_particle_psi6)
    {
        assert!((u - v).abs() < 1e-5);
    }

    // 2) Non-periodic 3D FCC lattice with m > 256 (5x5x5 unit cells = 500 atoms) -> reuses estimation grid
    let a_fcc = 2.0f32;
    let fcc_nn = SQRT_2;
    let fcc_basis = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ];
    let mut fcc_pos = Vec::with_capacity(5 * 5 * 5 * 4);
    for iz in 0..5 {
        for iy in 0..5 {
            for ix in 0..5 {
                for b in &fcc_basis {
                    fcc_pos.push([
                        (ix as f32 + b[0]) * a_fcc + 1.0,
                        (iy as f32 + b[1]) * a_fcc + 1.0,
                        (iz as f32 + b[2]) * a_fcc + 1.0,
                    ]);
                }
            }
        }
    }
    let fcc_snap = make_snapshot_from_positions(
        fcc_pos.clone(),
        true,
        BoundaryMode::SoftWall,
        [12.0, 12.0, 12.0],
    );
    let fcc_auto = compute_order_metrics(&fcc_snap, None);
    let fcc_explicit = compute_order_metrics(&fcc_snap, Some(1.30 * fcc_nn));
    assert!((fcc_auto.q4_global - fcc_explicit.q4_global).abs() < 1e-5);
    assert!((fcc_auto.q6_global - fcc_explicit.q6_global).abs() < 1e-5);
    for (u, v) in fcc_auto
        .per_particle_q6
        .iter()
        .zip(&fcc_explicit.per_particle_q6)
    {
        assert!((u - v).abs() < 1e-5);
    }

    // 3) Clustered snapshot with m > 256 inside a huge bounding box:
    //    mean_spacing >> cutoff so r_search > cutoff * 2.5 triggers tight grid rebuild.
    let clustered_snap =
        make_snapshot_from_positions(fcc_pos, true, BoundaryMode::SoftWall, [200.0, 200.0, 200.0]);
    let clustered_auto = compute_order_metrics(&clustered_snap, None);
    assert!(
        (clustered_auto.q4_global - fcc_explicit.q4_global).abs() < 1e-5,
        "clustered q4 mismatch: auto={}, explicit={}",
        clustered_auto.q4_global,
        fcc_explicit.q4_global
    );
    assert!(
        (clustered_auto.q6_global - fcc_explicit.q6_global).abs() < 1e-5,
        "clustered q6 mismatch: auto={}, explicit={}",
        clustered_auto.q6_global,
        fcc_explicit.q6_global
    );
}

#[test]
#[ignore]
fn bench_order_metrics_2d_3d() {
    use std::time::Instant;

    let make_2d_gas = |n: usize, box_l: f32, boundary: BoundaryMode| {
        let mut rng = TestRng::new(1001 + n as u64);
        let pos: Vec<[f32; 3]> = (0..n)
            .map(|_| [rng.gen_range(0.0, box_l), rng.gen_range(0.0, box_l), 0.0])
            .collect();
        make_snapshot_from_positions(pos, false, boundary, [box_l, box_l, 0.0])
    };
    let make_3d_gas = |n: usize, box_l: f32, boundary: BoundaryMode| {
        let mut rng = TestRng::new(2002 + n as u64);
        let pos: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, box_l),
                    rng.gen_range(0.0, box_l),
                    rng.gen_range(0.0, box_l),
                ]
            })
            .collect();
        make_snapshot_from_positions(pos, true, boundary, [box_l, box_l, box_l])
    };

    let make_2d_hex = |nx: usize, ny: usize, boundary: BoundaryMode| {
        let mut rng = TestRng::new(3003 + (nx * ny) as u64);
        let a = 2.0f32;
        let row_h = a * (3.0f32).sqrt() * 0.5;
        let box_x = nx as f32 * a;
        let box_y = ny as f32 * row_h;
        let mut pos = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            let x_off = if iy % 2 == 1 { 0.5 * a } else { 0.0 };
            for ix in 0..nx {
                let x = (ix as f32 * a + x_off + 0.5 + rng.gen_range(-0.1, 0.1)).rem_euclid(box_x);
                let y = (iy as f32 * row_h + 0.5 + rng.gen_range(-0.1, 0.1)).rem_euclid(box_y);
                pos.push([x, y, 0.0]);
            }
        }
        make_snapshot_from_positions(pos, false, boundary, [box_x, box_y, 0.0])
    };
    let make_3d_fcc = |nc: usize, boundary: BoundaryMode| {
        let mut rng = TestRng::new(4004 + nc as u64);
        let a = 2.0f32;
        let box_l = nc as f32 * a;
        let basis = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ];
        let mut pos = Vec::with_capacity(nc * nc * nc * 4);
        for iz in 0..nc {
            for iy in 0..nc {
                for ix in 0..nc {
                    for b in &basis {
                        let x =
                            ((ix as f32 + b[0]) * a + rng.gen_range(-0.08, 0.08)).rem_euclid(box_l);
                        let y =
                            ((iy as f32 + b[1]) * a + rng.gen_range(-0.08, 0.08)).rem_euclid(box_l);
                        let z =
                            ((iz as f32 + b[2]) * a + rng.gen_range(-0.08, 0.08)).rem_euclid(box_l);
                        pos.push([x, y, z]);
                    }
                }
            }
        }
        make_snapshot_from_positions(pos, true, boundary, [box_l, box_l, box_l])
    };

    let cases: Vec<(&str, ParticleSnapshot, usize)> = vec![
        (
            "2D dense periodic N=4000",
            make_2d_hex(64, 62, BoundaryMode::Periodic),
            15,
        ),
        (
            "2D dense periodic N=12000",
            make_2d_hex(120, 100, BoundaryMode::Periodic),
            15,
        ),
        (
            "2D dense non-per N=12000",
            make_2d_hex(120, 100, BoundaryMode::SoftWall),
            15,
        ),
        (
            "3D dense periodic N=4000",
            make_3d_fcc(10, BoundaryMode::Periodic),
            15,
        ),
        (
            "3D dense periodic N=10976",
            make_3d_fcc(14, BoundaryMode::Periodic),
            15,
        ),
        (
            "3D dense non-per N=10976",
            make_3d_fcc(14, BoundaryMode::SoftWall),
            15,
        ),
        (
            "2D gas periodic N=12000",
            make_2d_gas(12_000, 173.2, BoundaryMode::Periodic),
            15,
        ),
        (
            "3D gas periodic N=12000",
            make_3d_gas(12_000, 43.3, BoundaryMode::Periodic),
            15,
        ),
    ];

    for (label, snap, iters) in &cases {
        // Warmup
        let warm = compute_order_metrics(snap, None);
        let mut times_ms = Vec::with_capacity(*iters);
        let mut last = warm;
        for _ in 0..*iters {
            let t0 = Instant::now();
            last = compute_order_metrics(snap, None);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = times_ms[times_ms.len() / 2];
        let min_ms = times_ms[0];
        println!(
            "{label:<25} median={median_ms:7.3} ms  min={min_ms:7.3} ms  (psi4={:.6}, psi6={:.6}, q4={:.6}, q6={:.6})",
            last.psi4_global, last.psi6_global, last.q4_global, last.q6_global
        );
    }
}
