#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn test_rdf_uniform_random_gas_2d_and_3d_and_sampled() {
    let mut rng = TestRng::new(42);

    // 2D uniform gas (4000 particles in 100x100 PBC)
    let n_2d = 4000;
    let pos_2d: Vec<[f32; 3]> = (0..n_2d)
        .map(|_| [rng.gen_range(0.0, 100.0), rng.gen_range(0.0, 100.0), 0.0])
        .collect();
    let mut snap_2d =
        make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, [100.0, 100.0, 0.0]);
    snap_2d.species_names = vec!["GasA".to_string(), "GasB".to_string()].into();
    snap_2d.species_masses = vec![1.0, 1.0].into();
    snap_2d.species_radii = vec![0.5, 0.5].into();
    snap_2d.types = (0..n_2d).map(|i| (i % 2) as u32).collect();
    let cfg_2d = default_test_config(false, BoundaryMode::Periodic, [100.0, 100.0, 0.0]);
    let rdf_2d = compute_rdf(&snap_2d, &cfg_2d, 12.0, 24);
    assert_eq!(rdf_2d.r_bins.len(), 24);
    assert_eq!(rdf_2d.pair_gr.len(), 3); // GasA-GasA, GasA-GasB, GasB-GasB
    for &g in &rdf_2d.total_gr[4..] {
        assert!(
            (g - 1.0).abs() < 0.08,
            "2D uniform gas g(r) expected near 1.0, got {g}"
        );
    }
    for (_, pair_vals) in &rdf_2d.pair_gr {
        for &g in &pair_vals[6..] {
            assert!(
                (g - 1.0).abs() < 0.12,
                "2D uniform gas pair g(r) expected near 1.0, got {g}"
            );
        }
    }

    // 3D uniform gas with N > 8000 (tests center sampling cap and 3D shell normalization)
    let n_3d = 9500;
    let pos_3d: Vec<[f32; 3]> = (0..n_3d)
        .map(|_| {
            [
                rng.gen_range(0.0, 50.0),
                rng.gen_range(0.0, 50.0),
                rng.gen_range(0.0, 50.0),
            ]
        })
        .collect();
    let snap_3d =
        make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, [50.0, 50.0, 50.0]);
    let cfg_3d = default_test_config(true, BoundaryMode::Periodic, [50.0, 50.0, 50.0]);
    let rdf_3d = compute_rdf(&snap_3d, &cfg_3d, 10.0, 20);
    assert_eq!(rdf_3d.r_bins.len(), 20);
    for &g in &rdf_3d.total_gr[5..] {
        assert!(
            (g - 1.0).abs() < 0.08,
            "3D uniform gas g(r) expected near 1.0, got {g}"
        );
    }
}

fn brute_force_rdf(
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    r_max: f32,
    bins: usize,
) -> hive_analytics::RdfResult {
    use std::f64::consts::PI;

    let n = snapshot.len();
    if n < 2 || bins == 0 || r_max <= 0.0 || !r_max.is_finite() {
        return hive_analytics::RdfResult {
            r_bins: Vec::new(),
            total_gr: Vec::new(),
            pair_gr: Vec::new(),
        };
    }

    let is_finite_pos = |pos: [f32; 3]| -> bool {
        pos[0].is_finite() && pos[1].is_finite() && (!snapshot.is_3d || pos[2].is_finite())
    };

    let max_type = snapshot
        .types
        .iter()
        .copied()
        .max()
        .map_or(0, |t| t as usize + 1);
    let num_species = snapshot
        .species_names
        .len()
        .max(config.species_count())
        .max(max_type)
        .max(1);

    let species_names: Vec<String> = (0..num_species)
        .map(|i| {
            snapshot
                .species_names
                .get(i)
                .or_else(|| config.particles.get(i).map(|s| &s.name))
                .cloned()
                .unwrap_or_else(|| format!("S{i}"))
        })
        .collect();

    let mut total_species_counts = vec![0usize; num_species];
    for &t in &snapshot.types {
        if (t as usize) < num_species {
            total_species_counts[t as usize] += 1;
        }
    }

    const MAX_CENTERS: usize = 8000;
    let centers: Vec<usize> = if n <= MAX_CENTERS {
        (0..n).collect()
    } else {
        (0..MAX_CENTERS).map(|k| (k * n) / MAX_CENTERS).collect()
    };

    let mut sampled_species_counts = vec![0usize; num_species];
    let mut valid_centers = 0usize;
    for &idx in &centers {
        if is_finite_pos(snapshot.positions[idx]) {
            valid_centers += 1;
            let sp = snapshot.types.get(idx).copied().unwrap_or(0) as usize;
            if sp < num_species {
                sampled_species_counts[sp] += 1;
            }
        }
    }

    let num_pairs = num_species * (num_species + 1) / 2;
    let pair_slot = |a: usize, b: usize| -> usize {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        lo * num_species - (lo * (lo.saturating_sub(1))) / 2 + (hi - lo)
    };

    let dr = r_max as f64 / bins as f64;
    let r_max_sq = (r_max as f64) * (r_max as f64);

    let mut total_hist = vec![0u64; bins];
    let mut pair_hists = vec![vec![0u64; bins]; num_pairs];

    for &i in &centers {
        let pos_i = snapshot.positions[i];
        if !is_finite_pos(pos_i) {
            continue;
        }
        let type_i = snapshot.types.get(i).copied().unwrap_or(0) as usize;
        for (j, &pos_j) in snapshot.positions.iter().enumerate() {
            if j == i || !is_finite_pos(pos_j) {
                continue;
            }
            let delta = snapshot.min_image_delta(pos_j, pos_i);
            let d2 = (delta[0] as f64) * (delta[0] as f64)
                + (delta[1] as f64) * (delta[1] as f64)
                + if snapshot.is_3d {
                    (delta[2] as f64) * (delta[2] as f64)
                } else {
                    0.0
                };
            if d2 >= r_max_sq || !d2.is_finite() {
                continue;
            }
            let r = d2.sqrt();
            let bin = ((r / dr).floor() as usize).min(bins - 1);
            total_hist[bin] += 1;
            let type_j = snapshot.types.get(j).copied().unwrap_or(0) as usize;
            if type_i < num_species && type_j < num_species {
                let slot = pair_slot(type_i, type_j);
                pair_hists[slot][bin] += 1;
            }
        }
    }

    let w = snapshot.box_size[0];
    let h = snapshot.box_size[1];
    let d = snapshot.box_size[2];
    let vol = if w > 0.0 && h > 0.0 && (!snapshot.is_3d || d > 0.0) {
        if snapshot.is_3d {
            (w * h * d) as f64
        } else {
            (w * h) as f64
        }
    } else {
        config.simulation.size.volume(snapshot.is_3d).max(1e-6) as f64
    };
    let rho_total = n as f64 / vol.max(1e-9);
    let m_total = valid_centers as f64;

    let mut r_bins = Vec::with_capacity(bins);
    let mut shell_vols = Vec::with_capacity(bins);
    for b in 0..bins {
        let r_lo = b as f64 * dr;
        let r_hi = (b + 1) as f64 * dr;
        let r_mid = 0.5 * (r_lo + r_hi);
        r_bins.push(r_mid as f32);
        let shell = if snapshot.is_3d {
            (4.0 / 3.0) * PI * (r_hi.powi(3) - r_lo.powi(3))
        } else {
            2.0 * PI * r_mid * dr
        };
        shell_vols.push(shell);
    }

    let total_gr: Vec<f32> = (0..bins)
        .map(|b| {
            let expected = m_total * rho_total * shell_vols[b];
            if expected > 1e-12 {
                (total_hist[b] as f64 / expected) as f32
            } else {
                0.0
            }
        })
        .collect();

    let mut pair_gr = Vec::with_capacity(num_pairs);
    for a in 0..num_species {
        for b in a..num_species {
            let slot = pair_slot(a, b);
            let hist = &pair_hists[slot];
            let pair_factor = if a == b {
                (sampled_species_counts[a] as f64) * (total_species_counts[a] as f64)
                    / vol.max(1e-9)
            } else {
                ((sampled_species_counts[a] as f64) * (total_species_counts[b] as f64)
                    + (sampled_species_counts[b] as f64) * (total_species_counts[a] as f64))
                    / vol.max(1e-9)
            };
            let gr: Vec<f32> = (0..bins)
                .map(|bin| {
                    let expected = pair_factor * shell_vols[bin];
                    if expected > 1e-12 {
                        (hist[bin] as f64 / expected) as f32
                    } else {
                        0.0
                    }
                })
                .collect();
            let label = format!("{}-{}", species_names[a], species_names[b]);
            pair_gr.push((label, gr));
        }
    }

    hive_analytics::RdfResult {
        r_bins,
        total_gr,
        pair_gr,
    }
}

fn assert_rdf_eq(
    actual: &hive_analytics::RdfResult,
    expected: &hive_analytics::RdfResult,
    label: &str,
) {
    assert_eq!(actual.r_bins, expected.r_bins, "{label}: r_bins mismatch");
    assert_eq!(
        actual.total_gr.len(),
        expected.total_gr.len(),
        "{label}: total_gr len mismatch"
    );
    for (idx, (a, e)) in actual
        .total_gr
        .iter()
        .zip(expected.total_gr.iter())
        .enumerate()
    {
        assert!(
            (a - e).abs() <= 1e-6,
            "{label}: total_gr[{idx}] mismatch: got {a}, expected {e}"
        );
    }
    assert_eq!(
        actual.pair_gr.len(),
        expected.pair_gr.len(),
        "{label}: pair_gr len mismatch"
    );
    for ((name_a, vals_a), (name_e, vals_e)) in actual.pair_gr.iter().zip(expected.pair_gr.iter()) {
        assert_eq!(name_a, name_e, "{label}: pair name mismatch");
        for (idx, (a, e)) in vals_a.iter().zip(vals_e.iter()).enumerate() {
            assert!(
                (a - e).abs() <= 1e-6,
                "{label}: pair_gr[{name_a}][{idx}] mismatch: got {a}, expected {e}"
            );
        }
    }
}

#[test]
fn test_rdf_matches_brute_force_reference() {
    let mut rng = TestRng::new(2026);

    // 1) 2D Periodic multi-species (n <= 8000, default 0.45 * box_min cutoff)
    let box_2d = [40.0, 35.0, 0.0];
    let n_2d = 700;
    let pos_2d: Vec<[f32; 3]> = (0..n_2d)
        .map(|_| {
            [
                rng.gen_range(0.0, box_2d[0]),
                rng.gen_range(0.0, box_2d[1]),
                0.0,
            ]
        })
        .collect();
    let mut snap_2d = make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, box_2d);
    snap_2d.species_names = vec!["A".into(), "B".into(), "C".into()].into();
    snap_2d.types = (0..n_2d).map(|i| (i % 3) as u32).collect();
    let cfg_2d = default_test_config(false, BoundaryMode::Periodic, box_2d);
    let r_max_2d = 0.45 * box_2d[0].min(box_2d[1]);
    assert_rdf_eq(
        &compute_rdf(&snap_2d, &cfg_2d, r_max_2d, 40),
        &brute_force_rdf(&snap_2d, &cfg_2d, r_max_2d, 40),
        "2D Periodic multi-species",
    );

    // 2) 3D Periodic multi-species (n <= 8000, default 0.45 * box_min cutoff)
    let box_3d = [25.0, 22.0, 20.0];
    let n_3d = 750;
    let pos_3d: Vec<[f32; 3]> = (0..n_3d)
        .map(|_| {
            [
                rng.gen_range(0.0, box_3d[0]),
                rng.gen_range(0.0, box_3d[1]),
                rng.gen_range(0.0, box_3d[2]),
            ]
        })
        .collect();
    let mut snap_3d = make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, box_3d);
    snap_3d.species_names = vec!["O".into(), "H".into()].into();
    snap_3d.types = (0..n_3d).map(|i| (i % 2) as u32).collect();
    let cfg_3d = default_test_config(true, BoundaryMode::Periodic, box_3d);
    let r_max_3d = 0.45 * box_3d[0].min(box_3d[1]).min(box_3d[2]);
    assert_rdf_eq(
        &compute_rdf(&snap_3d, &cfg_3d, r_max_3d, 30),
        &brute_force_rdf(&snap_3d, &cfg_3d, r_max_3d, 30),
        "3D Periodic multi-species",
    );

    // 3) 2D SoftWall multi-species (including slightly out-of-box coords)
    let pos_sw2: Vec<[f32; 3]> = (0..600)
        .map(|_| [rng.gen_range(-2.0, 32.0), rng.gen_range(-2.0, 32.0), 0.0])
        .collect();
    let mut snap_sw2 =
        make_snapshot_from_positions(pos_sw2, false, BoundaryMode::SoftWall, [30.0, 30.0, 0.0]);
    snap_sw2.species_names = vec!["X".into(), "Y".into()].into();
    snap_sw2.types = (0..600).map(|i| (i % 2) as u32).collect();
    let cfg_sw2 = default_test_config(false, BoundaryMode::SoftWall, [30.0, 30.0, 0.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_sw2, &cfg_sw2, 13.5, 25),
        &brute_force_rdf(&snap_sw2, &cfg_sw2, 13.5, 25),
        "2D SoftWall multi-species",
    );

    // 4) 3D SoftWall multi-species
    let pos_sw3: Vec<[f32; 3]> = (0..650)
        .map(|_| {
            [
                rng.gen_range(-1.0, 21.0),
                rng.gen_range(-1.0, 21.0),
                rng.gen_range(-1.0, 21.0),
            ]
        })
        .collect();
    let mut snap_sw3 =
        make_snapshot_from_positions(pos_sw3, true, BoundaryMode::SoftWall, [20.0, 20.0, 20.0]);
    snap_sw3.species_names = vec!["P".into(), "Q".into()].into();
    snap_sw3.types = (0..650).map(|i| (i % 2) as u32).collect();
    let cfg_sw3 = default_test_config(true, BoundaryMode::SoftWall, [20.0, 20.0, 20.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_sw3, &cfg_sw3, 9.0, 25),
        &brute_force_rdf(&snap_sw3, &cfg_sw3, 9.0, 25),
        "3D SoftWall multi-species",
    );

    // 5) Small snapshot (n < 256) with non-finite positions mixed in
    let mut pos_nf: Vec<[f32; 3]> = (0..120)
        .map(|_| {
            [
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
                rng.gen_range(0.0, 15.0),
            ]
        })
        .collect();
    pos_nf[10] = [f32::NAN, 5.0, 5.0];
    pos_nf[50] = [3.0, f32::INFINITY, 2.0];
    pos_nf[99] = [1.0, 2.0, f32::NEG_INFINITY];
    let mut snap_nf =
        make_snapshot_from_positions(pos_nf, true, BoundaryMode::Periodic, [15.0, 15.0, 15.0]);
    snap_nf.species_names = vec!["A".into(), "B".into()].into();
    snap_nf.types = (0..120).map(|i| (i % 2) as u32).collect();
    let cfg_nf = default_test_config(true, BoundaryMode::Periodic, [15.0, 15.0, 15.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_nf, &cfg_nf, 6.75, 20),
        &brute_force_rdf(&snap_nf, &cfg_nf, 6.75, 20),
        "3D Periodic small with non-finite positions",
    );

    // 6) Large snapshot (n > 8000, sampled centers path) with multi-species
    let n_large = 8200;
    let pos_large: Vec<[f32; 3]> = (0..n_large)
        .map(|_| {
            [
                rng.gen_range(0.0, 40.0),
                rng.gen_range(0.0, 40.0),
                rng.gen_range(0.0, 40.0),
            ]
        })
        .collect();
    let mut snap_large =
        make_snapshot_from_positions(pos_large, true, BoundaryMode::Periodic, [40.0, 40.0, 40.0]);
    snap_large.species_names = vec!["A".into(), "B".into()].into();
    snap_large.types = (0..n_large).map(|i| (i % 2) as u32).collect();
    let cfg_large = default_test_config(true, BoundaryMode::Periodic, [40.0, 40.0, 40.0]);
    assert_rdf_eq(
        &compute_rdf(&snap_large, &cfg_large, 8.0, 20),
        &brute_force_rdf(&snap_large, &cfg_large, 8.0, 20),
        "3D Periodic n > 8000 sampled centers",
    );
}

#[test]
fn test_rdf_default_cutoff_runtime() {
    let mut rng = TestRng::new(777);

    let n = 5000;
    let box_3d = [40.0, 40.0, 40.0];
    let pos_3d: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.gen_range(0.0, box_3d[0]),
                rng.gen_range(0.0, box_3d[1]),
                rng.gen_range(0.0, box_3d[2]),
            ]
        })
        .collect();
    let snap_3d = make_snapshot_from_positions(pos_3d, true, BoundaryMode::Periodic, box_3d);
    let cfg_3d = default_test_config(true, BoundaryMode::Periodic, box_3d);
    let r_max_3d = 0.45 * box_3d[0];

    let t0 = std::time::Instant::now();
    let rdf_3d = compute_rdf(&snap_3d, &cfg_3d, r_max_3d, 50);
    let elapsed_3d = t0.elapsed();
    eprintln!(
        "compute_rdf 3D Periodic (N={n}, r_max={r_max_3d}): {:.2} ms",
        elapsed_3d.as_secs_f64() * 1000.0
    );
    assert_eq!(rdf_3d.total_gr.len(), 50);
    assert!(rdf_3d.total_gr.iter().all(|v| v.is_finite()));

    let box_2d = [100.0, 100.0, 0.0];
    let pos_2d: Vec<[f32; 3]> = (0..n)
        .map(|_| {
            [
                rng.gen_range(0.0, box_2d[0]),
                rng.gen_range(0.0, box_2d[1]),
                0.0,
            ]
        })
        .collect();
    let snap_2d = make_snapshot_from_positions(pos_2d, false, BoundaryMode::Periodic, box_2d);
    let cfg_2d = default_test_config(false, BoundaryMode::Periodic, box_2d);
    let r_max_2d = 0.45 * box_2d[0];

    let t1 = std::time::Instant::now();
    let rdf_2d = compute_rdf(&snap_2d, &cfg_2d, r_max_2d, 50);
    let elapsed_2d = t1.elapsed();
    eprintln!(
        "compute_rdf 2D Periodic (N={n}, r_max={r_max_2d}): {:.2} ms",
        elapsed_2d.as_secs_f64() * 1000.0
    );
    assert_eq!(rdf_2d.total_gr.len(), 50);
    assert!(rdf_2d.total_gr.iter().all(|v| v.is_finite()));
}

#[test]
fn test_compute_rdf_enforces_species_limit() {
    // #27 compacts RDF species to at most 32 observed/configured IDs, so huge species counts
    // (#26's concern) stay bounded in memory while the total g(r) is still computed.
    use hive_core::{ParticleDef, SpeciesSpec, MAX_SPECIES_COUNT};
    const MAX_RDF_PAIRS: usize = 32 * 33 / 2;

    let base_positions = vec![[2.0, 2.0, 0.0], [4.0, 2.0, 0.0], [6.0, 2.0, 0.0]];

    // At MAX_SPECIES_COUNT: succeeds with a bounded pair table
    let mut cfg_at = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    cfg_at.particles = (0..MAX_SPECIES_COUNT)
        .map(|i| SpeciesSpec {
            name: format!("S{i}"),
            def: ParticleDef::default(),
        })
        .collect();
    let snap_at = make_snapshot_from_positions(
        base_positions.clone(),
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    let rdf_at = compute_rdf(&snap_at, &cfg_at, 6.0, 12);
    assert_eq!(rdf_at.r_bins.len(), 12);
    assert_eq!(rdf_at.total_gr.len(), 12);
    assert!(!rdf_at.pair_gr.is_empty() && rdf_at.pair_gr.len() <= MAX_RDF_PAIRS);

    // Above MAX_SPECIES_COUNT via config: bounded, no OOM
    let mut cfg_over = cfg_at.clone();
    cfg_over.particles.push(SpeciesSpec {
        name: "Overflow".into(),
        def: ParticleDef::default(),
    });
    let rdf_over = compute_rdf(&snap_at, &cfg_over, 6.0, 12);
    assert_eq!(rdf_over.total_gr.len(), 12);
    assert!(rdf_over.pair_gr.len() <= MAX_RDF_PAIRS);

    // Adversarial snapshot.types: bounded, no OOM
    let mut snap_bad_types = make_snapshot_from_positions(
        base_positions,
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap_bad_types.types[0] = 5000;
    let cfg_small = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let rdf_bad = compute_rdf(&snap_bad_types, &cfg_small, 6.0, 12);
    assert_eq!(rdf_bad.total_gr.len(), 12);
    assert!(rdf_bad.pair_gr.len() <= MAX_RDF_PAIRS);
}
