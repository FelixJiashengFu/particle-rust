#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn test_dbscan_clustering_universal_and_pbc() {
    // Non-monomer species ("Silica", "Oxygen", "Water") + cluster wrapping across PBC!
    let positions = vec![
        // Cluster A (size 4) wrapping across x=0 / x=100 Periodic boundary!
        [0.5, 50.0, 0.0],
        [99.5, 50.0, 0.0],
        [0.5, 51.0, 0.0],
        [99.5, 51.0, 0.0],
        // Cluster B (size 3) inside box
        [40.0, 40.0, 0.0],
        [41.0, 40.0, 0.0],
        [40.5, 41.0, 0.0],
        // Noise (2 isolated points too far apart)
        [75.0, 75.0, 0.0],
        [20.0, 80.0, 0.0],
    ];
    let mut snap = make_snapshot_from_positions(
        positions,
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    snap.species_names = vec![
        "Silica".to_string(),
        "Oxygen".to_string(),
        "Water".to_string(),
    ]
    .into();
    snap.types = vec![0, 1, 0, 2, 1, 1, 2, 0, 2];
    snap.orig_ids = vec![8, 3, 5, 1, 7, 2, 6, 4, 0];

    // 1) species_filter: None on non-monomer species works without error
    let res_all = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.6,
            min_points: 3,
        },
    );
    assert_eq!(res_all.num_clusters, 2);
    assert_eq!(res_all.sizes, vec![4, 3]);
    assert_eq!(res_all.largest_cluster, 4);
    assert_eq!(res_all.noise_count, 2);
    assert!((res_all.mean_size - 3.5).abs() < 1e-6);
    assert_eq!(res_all.size_histogram, vec![(3, 1), (4, 1)]);
    // Verify PBC cluster A members all share cluster 0 by orig_id
    assert_eq!(res_all.assignments_by_orig_id[8], 0);
    assert_eq!(res_all.assignments_by_orig_id[3], 0);
    assert_eq!(res_all.assignments_by_orig_id[5], 0);
    assert_eq!(res_all.assignments_by_orig_id[1], 0);
    // Noise points are -1
    assert_eq!(res_all.assignments_by_orig_id[4], -1);
    assert_eq!(res_all.assignments_by_orig_id[0], -1);

    // 2) Filter to species 1 ("Oxygen") only: indices 1, 4, 5 -> 2 near 40,40 (too small for min_points=3)
    let res_sp1 = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: Some(vec![1]),
            radius: 1.6,
            min_points: 3,
        },
    );
    assert_eq!(res_sp1.num_clusters, 0);
    assert_eq!(res_sp1.noise_count, 3);
}

fn reference_dbscan_clusters(
    snapshot: &ParticleSnapshot,
    options: &ClusterOptions,
) -> hive_analytics::ClusterResult {
    use std::collections::{BTreeMap, HashSet, VecDeque};

    let n = snapshot.len();
    let max_oid = snapshot
        .orig_ids
        .iter()
        .copied()
        .max()
        .map_or(0, |id| id as usize + 1);
    let out_len = n.max(max_oid);
    let mut assignments_by_orig_id = vec![-1i32; out_len];

    if n == 0 || options.radius <= 0.0 || !options.radius.is_finite() {
        return hive_analytics::ClusterResult {
            assignments_by_orig_id,
            sparse_assignments: None,
            sizes: Vec::new(),
            num_clusters: 0,
            noise_count: 0,
            size_histogram: Vec::new(),
            mean_size: 0.0,
            largest_cluster: 0,
        };
    }

    let is_finite_pos = |pos: [f32; 3]| -> bool {
        pos[0].is_finite() && pos[1].is_finite() && (!snapshot.is_3d || pos[2].is_finite())
    };
    let filter_set: Option<HashSet<u32>> = options
        .species_filter
        .as_ref()
        .map(|v| v.iter().copied().collect());

    let mut selected: Vec<usize> = (0..n)
        .filter(|&i| {
            is_finite_pos(snapshot.positions[i])
                && filter_set
                    .as_ref()
                    .is_none_or(|set| snapshot.types.get(i).is_some_and(|t| set.contains(t)))
        })
        .collect();
    selected.sort_by_key(|&i| snapshot.orig_ids.get(i).copied().unwrap_or(i as u32));

    let m = selected.len();
    if m == 0 {
        return hive_analytics::ClusterResult {
            assignments_by_orig_id,
            sparse_assignments: None,
            sizes: Vec::new(),
            num_clusters: 0,
            noise_count: 0,
            size_histogram: Vec::new(),
            mean_size: 0.0,
            largest_cluster: 0,
        };
    }

    let min_pts = options.min_points.max(1);
    let radius_sq = (options.radius as f64) * (options.radius as f64);

    let brute_neighbors = |sel_i: usize| -> Vec<usize> {
        let snap_i = selected[sel_i];
        let pos_i = snapshot.positions[snap_i];
        let mut out = Vec::new();
        for (sel_j, &snap_j) in selected.iter().enumerate() {
            if snap_j == snap_i {
                out.push(sel_j);
                continue;
            }
            let d = snapshot.min_image_delta(snapshot.positions[snap_j], pos_i);
            let d2 = (d[0] as f64) * (d[0] as f64)
                + (d[1] as f64) * (d[1] as f64)
                + if snapshot.is_3d {
                    (d[2] as f64) * (d[2] as f64)
                } else {
                    0.0
                };
            if d2 <= radius_sq && d2.is_finite() {
                out.push(sel_j);
            }
        }
        out
    };

    const UNVISITED: i32 = -2;
    const NOISE: i32 = -1;
    let mut labels = vec![UNVISITED; m];
    let mut queued = vec![false; m];
    let mut queue = VecDeque::new();
    let mut raw_sizes: Vec<(usize, u32)> = Vec::new();

    for start in 0..m {
        if labels[start] != UNVISITED {
            continue;
        }
        let nbs = brute_neighbors(start);
        if nbs.len() < min_pts {
            labels[start] = NOISE;
            continue;
        }
        let cid = raw_sizes.len() as i32;
        labels[start] = cid;
        let mut count = 1usize;
        let mut min_oid = snapshot
            .orig_ids
            .get(selected[start])
            .copied()
            .unwrap_or(selected[start] as u32);
        queue.clear();
        for &nb in &nbs {
            if nb != start && !queued[nb] && (labels[nb] == UNVISITED || labels[nb] == NOISE) {
                queued[nb] = true;
                queue.push_back(nb);
            }
        }
        while let Some(q) = queue.pop_front() {
            if labels[q] == NOISE {
                labels[q] = cid;
                count += 1;
                let oid = snapshot
                    .orig_ids
                    .get(selected[q])
                    .copied()
                    .unwrap_or(selected[q] as u32);
                min_oid = min_oid.min(oid);
                continue;
            }
            if labels[q] != UNVISITED {
                continue;
            }
            labels[q] = cid;
            count += 1;
            let oid = snapshot
                .orig_ids
                .get(selected[q])
                .copied()
                .unwrap_or(selected[q] as u32);
            min_oid = min_oid.min(oid);

            let q_nbs = brute_neighbors(q);
            if q_nbs.len() >= min_pts {
                for &nb in &q_nbs {
                    if !queued[nb] && (labels[nb] == UNVISITED || labels[nb] == NOISE) {
                        queued[nb] = true;
                        queue.push_back(nb);
                    }
                }
            }
        }
        raw_sizes.push((count, min_oid));
    }

    let mut order: Vec<usize> = (0..raw_sizes.len()).collect();
    order.sort_by(|&a, &b| {
        raw_sizes[b]
            .0
            .cmp(&raw_sizes[a].0)
            .then_with(|| raw_sizes[a].1.cmp(&raw_sizes[b].1))
    });
    let mut remap = vec![0i32; raw_sizes.len()];
    for (new_id, &old_id) in order.iter().enumerate() {
        remap[old_id] = new_id as i32;
    }

    let sizes: Vec<usize> = order.iter().map(|&old_id| raw_sizes[old_id].0).collect();
    let mut noise_count = 0usize;
    for (sel_idx, &snap_idx) in selected.iter().enumerate() {
        let oid = snapshot
            .orig_ids
            .get(snap_idx)
            .copied()
            .unwrap_or(snap_idx as u32) as usize;
        let lbl = labels[sel_idx];
        if lbl >= 0 {
            if oid < assignments_by_orig_id.len() {
                assignments_by_orig_id[oid] = remap[lbl as usize];
            }
        } else {
            noise_count += 1;
        }
    }

    let num_clusters = sizes.len();
    let largest_cluster = sizes.first().copied().unwrap_or(0);
    let mean_size = if num_clusters > 0 {
        sizes.iter().sum::<usize>() as f32 / num_clusters as f32
    } else {
        0.0
    };
    let mut hist_map: BTreeMap<usize, usize> = BTreeMap::new();
    for &sz in &sizes {
        *hist_map.entry(sz).or_insert(0) += 1;
    }
    let size_histogram = hist_map.into_iter().collect();

    hive_analytics::ClusterResult {
        assignments_by_orig_id,
        sparse_assignments: None,
        sizes,
        num_clusters,
        noise_count,
        size_histogram,
        mean_size,
        largest_cluster,
    }
}

#[test]
fn test_dbscan_dense_streaming_fallback_matches_reference() {
    // More than 256 neighbors per core forces the bounded cache's streaming path.
    let mut snap = make_snapshot_from_positions(
        (0..384)
            .map(|i| [(i % 24) as f32 * 0.01, (i / 24) as f32 * 0.01, 0.0])
            .collect(),
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.orig_ids.reverse();
    for min_points in [1, 384, 385] {
        let opts = ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts)
        );
    }
}

#[test]
fn test_dbscan_parallel_equivalence_reference() {
    let mut rng = TestRng::new(0xDB5C_A110);

    // 1) 2D periodic random snapshot (m = 400 >= 256, shuffled orig_ids)
    {
        let n = 400usize;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| [rng.gen_range(0.0, 40.0), rng.gen_range(0.0, 40.0), 0.0])
            .collect();
        let mut snap = make_snapshot_from_positions(
            positions,
            false,
            BoundaryMode::Periodic,
            [40.0, 40.0, 0.0],
        );
        snap.orig_ids = (0..n as u32).rev().collect();
        let opts = ClusterOptions {
            species_filter: None,
            radius: 2.6,
            min_points: 4,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "2D periodic DBSCAN mismatch"
        );
    }

    // 2) 2D non-periodic snapshot with species filter and non-finite positions
    {
        let n = 450usize;
        let mut positions: Vec<[f32; 3]> = (0..n)
            .map(|_| [rng.gen_range(0.0, 45.0), rng.gen_range(0.0, 45.0), 0.0])
            .collect();
        positions[17] = [f32::NAN, 10.0, 0.0];
        positions[99] = [5.0, f32::INFINITY, 0.0];
        let mut snap = make_snapshot_from_positions(
            positions,
            false,
            BoundaryMode::SoftWall,
            [45.0, 45.0, 0.0],
        );
        snap.species_names = vec!["A".into(), "B".into(), "C".into()].into();
        snap.types = (0..n).map(|i| (i % 3) as u32).collect();
        // Fisher-Yates shuffle orig_ids
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            snap.orig_ids.swap(i, j);
        }
        let opts = ClusterOptions {
            species_filter: Some(vec![0, 2]),
            radius: 3.1,
            min_points: 3,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "2D non-periodic species-filtered DBSCAN mismatch"
        );
    }

    // 3) 3D periodic random snapshot (m = 500 >= 256, radius = 4.0, min_points = 3)
    {
        let n = 500usize;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, 28.0),
                    rng.gen_range(0.0, 28.0),
                    rng.gen_range(0.0, 28.0),
                ]
            })
            .collect();
        let mut snap = make_snapshot_from_positions(
            positions,
            true,
            BoundaryMode::Periodic,
            [28.0, 28.0, 28.0],
        );
        for i in (1..n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            snap.orig_ids.swap(i, j);
        }
        let opts = ClusterOptions {
            species_filter: None,
            radius: 4.0,
            min_points: 3,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "3D periodic DBSCAN mismatch"
        );
    }

    // 4) 3D non-periodic snapshot (m = 350 >= 256)
    {
        let n = 350usize;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, 25.0),
                    rng.gen_range(0.0, 25.0),
                    rng.gen_range(0.0, 25.0),
                ]
            })
            .collect();
        let snap = make_snapshot_from_positions(
            positions,
            true,
            BoundaryMode::SoftWall,
            [25.0, 25.0, 25.0],
        );
        let opts = ClusterOptions {
            species_filter: None,
            radius: 3.5,
            min_points: 4,
        };
        assert_eq!(
            dbscan_clusters(&snap, &opts),
            reference_dbscan_clusters(&snap, &opts),
            "3D non-periodic DBSCAN mismatch"
        );
    }

    // 5) Shared border point + tie-breaking across orig_id permutations
    {
        // Two core triads (each 3 points within radius=1.5) sharing a single border point
        // at x=2.3 (distance 1.3 from right core of left triad at x=1.0, and distance 1.3
        // from left core of right triad at x=3.6; border point has only 2 neighbors + self = 3
        // when min_points=4 so it is non-core).
        let positions = vec![
            // Left triad (core at x=1.0 has 4 neighbors incl. self & border)
            [0.0, 5.0, 0.0],
            [0.5, 5.0, 0.0],
            [1.0, 5.0, 0.0],
            [0.5, 5.5, 0.0],
            // Shared non-core border point (only within 1.5 of [1.0,5.0] and [3.6,5.0] -> 3 < 4)
            [2.3, 5.0, 0.0],
            // Right triad (core at x=3.6 has 4 neighbors incl. self & border)
            [3.6, 5.0, 0.0],
            [4.1, 5.0, 0.0],
            [4.6, 5.0, 0.0],
            [4.1, 5.5, 0.0],
        ];
        for orig_ids in [
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
            vec![8, 7, 6, 5, 4, 3, 2, 1, 0],
            vec![5, 6, 7, 8, 0, 1, 2, 3, 4],
        ] {
            let mut snap = make_snapshot_from_positions(
                positions.clone(),
                false,
                BoundaryMode::SoftWall,
                [20.0, 20.0, 0.0],
            );
            snap.orig_ids = orig_ids;
            let opts = ClusterOptions {
                species_filter: None,
                radius: 1.5,
                min_points: 4,
            };
            let actual = dbscan_clusters(&snap, &opts);
            let expected = reference_dbscan_clusters(&snap, &opts);
            assert_eq!(actual, expected, "shared-border-point DBSCAN mismatch");
            assert_eq!(actual.num_clusters, 2);
            assert_eq!(actual.sizes, vec![5, 4]);
        }
    }
}

#[test]
#[ignore = "manual release benchmark for dbscan_clusters on 12k and 20k 3D periodic particles"]
fn bench_dbscan_12k_and_20k_3d_periodic() {
    use std::time::Instant;

    let opts = ClusterOptions {
        species_filter: None,
        radius: 4.0,
        min_points: 3,
    };

    for &n in &[12_000usize, 20_000usize] {
        let mut rng = TestRng::new(0xBEEF_0000 + n as u64);
        let box_len = 60.0f32;
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|_| {
                [
                    rng.gen_range(0.0, box_len),
                    rng.gen_range(0.0, box_len),
                    rng.gen_range(0.0, box_len),
                ]
            })
            .collect();
        let snap = make_snapshot_from_positions(
            positions,
            true,
            BoundaryMode::Periodic,
            [box_len, box_len, box_len],
        );

        // Warmup
        let warm = dbscan_clusters(&snap, &opts);
        let iters = 5;
        let start = Instant::now();
        let mut last = warm;
        for _ in 0..iters {
            last = dbscan_clusters(&snap, &opts);
        }
        let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        println!(
            "DBSCAN n={n} (3D periodic, box={box_len}, r={}, min_pts={}): avg={avg_ms:.2} ms (clusters={}, noise={}, largest={})",
            opts.radius, opts.min_points, last.num_clusters, last.noise_count, last.largest_cluster
        );
    }
}

#[test]
fn default_cluster_radius_matches_analytics_params_for_config() {
    let nacl = hive_core::find_preset("07_ionic_nacl_crystal").expect("nacl preset");
    let nacl_cfg = hive_core::parse_yaml_config(nacl.yaml).expect("parse nacl preset");
    let nacl_radius = hive_analytics::default_cluster_radius(&nacl_cfg);
    assert!(
        (nacl_radius - 3.25).abs() < 1e-6,
        "expected NaCl default cluster radius 3.25 from bond_rules, got {nacl_radius}"
    );
    let nacl_params = hive_analytics::AnalyticsParams::for_config(&nacl_cfg);
    assert_eq!(nacl_params.dbscan_radius, nacl_radius);

    let mut no_bonds_cfg = nacl_cfg.clone();
    no_bonds_cfg.bond_rules.clear();
    no_bonds_cfg.simulation.min_grid_size = 12.5;
    let fallback_radius = hive_analytics::default_cluster_radius(&no_bonds_cfg);
    assert!(
        (fallback_radius - 5.0).abs() < 1e-6,
        "expected grid-spacing fallback 5.0, got {fallback_radius}"
    );
    assert_eq!(
        hive_analytics::AnalyticsParams::for_config(&no_bonds_cfg).dbscan_radius,
        fallback_radius
    );
}

#[test]
fn test_default_cluster_radius_and_gravity_density_axis_inference() {
    use hive_analytics::{default_cluster_radius, AnalyticsParams};
    use hive_core::{find_preset, parse_yaml_config, ForceKind, IndividualForceRule};
    use std::collections::BTreeMap;

    // 1. Without bond rules, radius is (min_grid_size * 0.4).clamp(2.0, 8.0)
    let mut cfg = default_test_config(false, BoundaryMode::Periodic, [40.0, 40.0, 40.0]);
    cfg.simulation.min_grid_size = 3.0;
    assert_eq!(default_cluster_radius(&cfg), 2.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 2.0);

    cfg.simulation.min_grid_size = 10.0;
    assert_eq!(default_cluster_radius(&cfg), 4.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 4.0);

    cfg.simulation.min_grid_size = 30.0;
    assert_eq!(default_cluster_radius(&cfg), 8.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 8.0);

    // 2. With bond rules, radius is bond_rules[0].cutoff.max(1.0)
    cfg.bond_rules.push(BondRule {
        pair: "Alpha-Alpha".into(),
        cutoff: 2.75,
        style: BondStyle::Solid,
        color: None,
        radius: None,
    });
    assert_eq!(default_cluster_radius(&cfg), 2.75);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 2.75);

    cfg.bond_rules[0].cutoff = 0.4;
    assert_eq!(default_cluster_radius(&cfg), 1.0);
    assert_eq!(AnalyticsParams::for_config(&cfg).dbscan_radius, 1.0);

    // 3. Density axis defaults to 0 (x) when there is no gravity
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 0);

    // 4. Explicit zero gravity keeps density_axis == 0
    cfg.individual.push(IndividualForceRule {
        target: None,
        kind: ForceKind::Gravity,
        params: BTreeMap::from([("force".to_string(), 0.0)]),
    });
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 0);

    // 5. Non-zero gravity infers density_axis == 1 (y)
    cfg.individual[0].params.insert("force".to_string(), -1.25);
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 1);

    // 6. Gravity with empty params uses default -0.05 -> density_axis == 1
    cfg.individual[0].params.clear();
    assert_eq!(AnalyticsParams::for_config(&cfg).density_axis, 1);

    // 7. Preset 19 (OLED bilayer) and Preset 08 (Gravity sedimentation) infer density_axis == 1
    let oled = parse_yaml_config(find_preset("19_oled_bilayer_interface").unwrap().yaml)
        .expect("parse preset 19");
    let oled_params = AnalyticsParams::for_config(&oled);
    assert_eq!(oled_params.density_axis, 1);
    assert_eq!(oled_params.dbscan_radius, default_cluster_radius(&oled));

    let grav = parse_yaml_config(find_preset("08_gravity_sedimentation").unwrap().yaml)
        .expect("parse preset 08");
    let grav_params = AnalyticsParams::for_config(&grav);
    assert_eq!(grav_params.density_axis, 1);
    assert_eq!(grav_params.dbscan_radius, default_cluster_radius(&grav));
}

#[test]
fn sparse_clusters_csv_preserves_real_ids_noise_and_unselected_species() {
    let mut snap = make_snapshot_from_positions(
        vec![[6., 20., 0.], [5., 20., 0.], [35., 20., 0.], [6., 21., 0.]],
        false,
        BoundaryMode::Periodic,
        [40., 40., 0.],
    );
    snap.types = vec![0, 0, 0, 1];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("clusters.csv");
    for id in [20, u32::MAX] {
        snap.orig_ids = vec![id, 10, 42, 7];
        let clusters = dbscan_clusters(
            &snap,
            &ClusterOptions {
                radius: 2.,
                min_points: 2,
                species_filter: Some(vec![0]),
            },
        );
        write_clusters_csv(&path, &clusters).unwrap();
        let csv = std::fs::read_to_string(&path).unwrap();
        assert_eq!(csv.lines().count(), 5);
        assert!(csv.lines().any(|s| s == format!("{id},0,2")));
        assert!(csv.contains("10,0,2\n"));
        assert!(csv.contains("42,-1,0\n"));
        assert!(csv.contains("7,-1,0\n"));
    }
}
