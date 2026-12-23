#[allow(unused_imports)]
use crate::common::*;
#[allow(unused_imports)]
use hive_analytics::*;
#[allow(unused_imports)]
use hive_core::*;

#[test]
fn test_thermo_velocity_and_msd() {
    // 1) Thermo 2D vs 3D DOF and virial pressure + ThermoHistory bounding
    let mut snap2 = make_snapshot_from_positions(
        vec![[10.0, 10.0, 0.0], [20.0, 20.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    snap2.species_names = vec!["A".to_string(), "B".to_string()].into();
    snap2.species_masses = vec![1.0, 2.0].into();
    snap2.types = vec![0, 1];
    snap2.velocities = vec![[2.0, 0.0, 99.0], [0.0, 1.0, 99.0]]; // z must be ignored in 2D
    snap2.potential_energies = vec![-1.5, -2.5];
    snap2.step = 10;
    snap2.sim_time = 0.5;

    let mut cfg = default_test_config(false, BoundaryMode::Periodic, [100.0, 100.0, 0.0]);
    cfg.particles = vec![
        SpeciesSpec {
            name: "A".into(),
            def: ParticleDef {
                mass: 1.0,
                ..Default::default()
            },
        },
        SpeciesSpec {
            name: "B".into(),
            def: ParticleDef {
                mass: 2.0,
                ..Default::default()
            },
        },
    ];

    let tp = compute_thermo(&snap2, &cfg, 100.0);
    // KE = 0.5*1*4 + 0.5*2*1 = 3.0; dof = 2*2 = 4 => T = 2*3/4 = 1.5
    assert!((tp.kinetic_energy - 3.0).abs() < 1e-5);
    assert!((tp.potential_energy - (-4.0)).abs() < 1e-5);
    assert!((tp.total_energy - (-1.0)).abs() < 1e-5);
    assert!((tp.temperature - 1.5).abs() < 1e-5);
    assert!((tp.msqv - 2.5).abs() < 1e-5);
    assert!((tp.per_species_msqv[0] - 4.0).abs() < 1e-5);
    assert!((tp.per_species_msqv[1] - 1.0).abs() < 1e-5);
    // P = (2*3 + 100) / (2 * 10000) = 106 / 20000 = 0.0053
    assert!((tp.pressure - 0.0053).abs() < 1e-6);

    let mut hist = ThermoHistory::new(2);
    let mut tp1 = tp.clone();
    tp1.step = 11;
    tp1.time = 0.6;
    let mut tp2 = tp.clone();
    tp2.step = 12;
    tp2.time = 0.7;
    hist.push(tp.clone());
    hist.push(tp1);
    hist.push(tp2);
    assert_eq!(hist.points().len(), 2);
    assert_eq!(hist.points()[0].step, 11);
    assert_eq!(hist.points()[1].step, 12);
    assert!(hist.latest().is_some());
    hist.clear();
    assert!(hist.points().is_empty());

    // 2) Velocity histogram + Maxwell-Boltzmann 2D & 3D normalization & match
    let mut rng = TestRng::new(7);
    let temp = 2.0f32;
    let n_vel = 8000;
    let sigma = temp.sqrt();

    let mut snap2_vel = make_snapshot_from_positions(
        vec![[0.0; 3]; n_vel],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    snap2_vel.velocities = (0..n_vel)
        .map(|_| [rng.normal() * sigma, rng.normal() * sigma, 0.0])
        .collect();
    let vhist2 = compute_velocity_histogram(&snap2_vel, 40);
    let dv2 = vhist2.bin_centers[1] - vhist2.bin_centers[0];
    let int_hist2: f32 = vhist2.densities.iter().map(|&d| d * dv2).sum();
    let int_mb2: f32 = vhist2.maxwell_boltzmann.iter().map(|&d| d * dv2).sum();
    assert!((int_hist2 - 1.0).abs() < 1e-3);
    assert!((int_mb2 - 1.0).abs() < 0.02);
    let max_diff2 = vhist2
        .densities
        .iter()
        .zip(vhist2.maxwell_boltzmann.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff2 < 0.05, "2D MB mismatch max_diff={max_diff2}");

    let mut snap3 = make_snapshot_from_positions(
        vec![[0.0; 3]; n_vel],
        true,
        BoundaryMode::Periodic,
        [50.0, 50.0, 50.0],
    );
    snap3.velocities = (0..n_vel)
        .map(|_| {
            [
                rng.normal() * sigma,
                rng.normal() * sigma,
                rng.normal() * sigma,
            ]
        })
        .collect();
    let vhist = compute_velocity_histogram(&snap3, 40);
    let dv = vhist.bin_centers[1] - vhist.bin_centers[0];
    let integral_hist: f32 = vhist.densities.iter().map(|&d| d * dv).sum();
    let integral_mb: f32 = vhist.maxwell_boltzmann.iter().map(|&d| d * dv).sum();
    assert!((integral_hist - 1.0).abs() < 1e-3);
    assert!((integral_mb - 1.0).abs() < 0.02);
    let max_diff = vhist
        .densities
        .iter()
        .zip(vhist.maxwell_boltzmann.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 0.04, "MB mismatch max_diff={max_diff}");

    // 3) MSD tracker with shuffled orig_ids
    let mut msd_snap0 = make_snapshot_from_positions(
        vec![[0.0, 0.0, 0.0], [10.0, 10.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    msd_snap0.orig_ids = vec![10, 20];
    msd_snap0.sim_time = 1.0;

    let mut tracker = MsdTracker::new();
    tracker.reset(&msd_snap0);

    // Shuffle snapshot order in step 1 and move particle 10 by (3, 4) and particle 20 by (0, 0)
    let mut msd_snap1 = make_snapshot_from_positions(
        vec![[10.0, 10.0, 0.0], [3.0, 4.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [100.0, 100.0, 0.0],
    );
    msd_snap1.orig_ids = vec![20, 10];
    msd_snap1.sim_time = 3.0; // dt_elapsed = 2.0

    let pt = tracker.sample(&msd_snap1);
    // MSD = (0 + 25) / 2 = 12.5; D = 12.5 / (2 * 2 * 2.0) = 1.5625
    assert!((pt.msd - 12.5).abs() < 1e-5);
    assert!((pt.diffusion_coeff - 1.5625).abs() < 1e-5);
    assert_eq!(tracker.history().len(), 1);

    // Repeated sample at the same or earlier sim_time must not append a duplicate.
    let pt_dup = tracker.sample(&msd_snap1);
    assert_eq!(pt_dup, pt);
    assert_eq!(tracker.history().len(), 1);

    let mut msd_snap_earlier = msd_snap1.clone();
    msd_snap_earlier.sim_time = 2.0;
    let pt_earlier = tracker.sample(&msd_snap_earlier);
    assert_eq!(pt_earlier, pt);
    assert_eq!(tracker.history().len(), 1);
}

#[test]
fn test_thermo_history_deduplication_and_backward_reset() {
    let make_pt = |step: u64, time: f64, temp: f32| ThermoPoint {
        step,
        time,
        kinetic_energy: temp,
        potential_energy: 0.0,
        total_energy: temp,
        temperature: temp,
        msqv: temp,
        pressure: 0.0,
        per_species_msqv: vec![temp],
        per_species_counts: vec![1],
        volume: None,
    };

    let mut hist = ThermoHistory::new(8);
    hist.push(make_pt(10, 0.5, 1.0));
    // Exact duplicate (same step and time) must be skipped.
    hist.push(make_pt(10, 0.5, 99.0));
    assert_eq!(hist.len(), 1);
    assert!((hist.latest().unwrap().temperature - 1.0).abs() < 1e-6);

    // Monotonic increase appends normally.
    hist.push(make_pt(20, 1.0, 2.0));
    hist.push(make_pt(30, 1.5, 3.0));
    assert_eq!(hist.len(), 3);

    // Backward step resets history and records the new point.
    hist.push(make_pt(5, 2.0, 4.0));
    assert_eq!(hist.len(), 1);
    assert_eq!(hist.latest().unwrap().step, 5);

    // Backward time resets history and records the new point.
    hist.push(make_pt(6, 0.1, 5.0));
    assert_eq!(hist.len(), 1);
    assert_eq!(hist.latest().unwrap().step, 6);
    assert!((hist.latest().unwrap().time - 0.1).abs() < 1e-9);
}

#[test]
fn test_bonds_detection_skips_pbc_wrapped_edges() {
    let mut cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    cfg.bond_rules.push(BondRule {
        pair: "Alpha-Alpha".into(),
        cutoff: 2.0,
        style: BondStyle::Solid,
        color: None,
        radius: None,
    });
    let snap = make_snapshot_from_positions(
        vec![
            [1.0, 5.0, 0.0],
            [2.2, 5.0, 0.0], // intra-box bond length 1.2
            [9.5, 5.0, 0.0], // MIC distance 1.5 to particle 0, but wraps across x=0/10!
        ],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    let bonds = detect_bonds(&snap, &cfg);
    assert_eq!(bonds.len(), 1);
    assert_eq!((bonds[0].a, bonds[0].b), (0, 1));
    assert!((bonds[0].length - 1.2).abs() < 1e-5);
}

#[test]
fn test_edge_cases_empty_and_small_counts() {
    let mut rng = TestRng::new(99);
    for count in [0usize, 1, 7, 31] {
        let positions: Vec<[f32; 3]> = (0..count)
            .map(|_| [rng.gen_range(0.0, 20.0), rng.gen_range(0.0, 20.0), 0.0])
            .collect();
        let snap = make_snapshot_from_positions(
            positions,
            false,
            BoundaryMode::SoftWall,
            [20.0, 20.0, 0.0],
        );
        let cfg = default_test_config(false, BoundaryMode::SoftWall, [20.0, 20.0, 0.0]);
        let tp = compute_thermo(&snap, &cfg, 0.0);
        assert!(tp.temperature.is_finite() && tp.pressure.is_finite());

        let vh = compute_velocity_histogram(&snap, 16);
        assert!(vh.mean_speed.is_finite() && vh.rms_speed.is_finite());

        let rdf = compute_rdf(&snap, &cfg, 5.0, 10);
        assert!(rdf.total_gr.iter().all(|v| v.is_finite()));

        let ord = compute_order_metrics(&snap, None);
        assert_eq!(ord.per_particle_psi6.len(), count);
        assert!(ord.psi6_global.is_finite());

        let cl = dbscan_clusters(&snap, &ClusterOptions::default());
        assert_eq!(cl.assignments_by_orig_id.len(), count);

        let bonds = detect_bonds(&snap, &cfg);
        assert!(bonds.is_empty());

        let mut msd = MsdTracker::new();
        let pt = msd.sample(&snap);
        assert!(pt.msd.is_finite() && pt.diffusion_coeff.is_finite());
    }
}

#[test]
fn test_spatial_grid_hardening_extreme_domains_and_hash_keys() {
    // 1) Extreme periodic box (would overflow unchecked dims[0] * dims[1] * dims[2] in cap_dims)
    let periodic_snap = make_snapshot_from_positions(
        vec![[1.0, 1.0, 1.0], [1.5, 1.0, 1.0], [2.0, 1.0, 1.0]],
        true,
        BoundaryMode::Periodic,
        [1e38, 1e38, 1e38],
    );
    let cl_p = dbscan_clusters(
        &periodic_snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    assert_eq!(cl_p.num_clusters, 1);
    assert_eq!(cl_p.largest_cluster, 3);

    // 2) Non-periodic saturated span (max - min = inf) and i32::MAX / i32::MIN hash coordinates
    let non_periodic_snap = make_snapshot_from_positions(
        vec![
            [-1e38, -1e38, -1e38],
            [1e38, 1e38, 1e38],
            [1e38, 1e38, 1e38],
        ],
        true,
        BoundaryMode::SoftWall,
        [100.0, 100.0, 100.0],
    );
    let cl_np = dbscan_clusters(
        &non_periodic_snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    assert_eq!(cl_np.num_clusters, 1);
    assert_eq!(cl_np.largest_cluster, 2);
    assert_eq!(cl_np.noise_count, 1);

    let cfg = default_test_config(true, BoundaryMode::SoftWall, [100.0, 100.0, 100.0]);
    let rdf = compute_rdf(&non_periodic_snap, &cfg, 5.0, 10);
    assert_eq!(rdf.total_gr.len(), 10);
    assert!(rdf.total_gr.iter().all(|v| v.is_finite()));
}

#[test]
fn test_position_only_and_corrupt_velocities_in_thermo_and_histogram() {
    // Position-only snapshot: velocities is empty while positions has 3 particles
    let mut snap = make_empty_snapshot(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    snap.positions = vec![[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]];
    snap.types = vec![0, 0, 0];
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);

    let tp = compute_thermo(&snap, &cfg, 0.0);
    assert_eq!(tp.kinetic_energy, 0.0);
    assert_eq!(tp.temperature, 0.0);
    assert_eq!(tp.msqv, 0.0);
    assert!(tp.pressure.is_finite());

    let vh = compute_velocity_histogram(&snap, 8);
    assert_eq!(vh.bin_centers.len(), 8);
    assert_eq!(vh.mean_speed, 0.0);
    assert_eq!(vh.rms_speed, 0.0);
    assert!(vh.densities.iter().all(|v| v.is_finite()));
    assert!(vh.maxwell_boltzmann.iter().all(|v| v.is_finite()));

    // Non-finite velocities must not poison aggregates
    snap.velocities = vec![
        [2.0, 0.0, 0.0],
        [f32::NAN, 1.0, 0.0],
        [f32::INFINITY, 0.0, 0.0],
    ];
    let tp_bad = compute_thermo(&snap, &cfg, 0.0);
    assert!(tp_bad.kinetic_energy.is_finite());
    assert!(tp_bad.temperature.is_finite());
    assert!(tp_bad.msqv.is_finite());
    assert!(tp_bad.per_species_msqv.iter().all(|v| v.is_finite()));
    assert!((tp_bad.kinetic_energy - 2.0).abs() < 1e-5);
    assert!((tp_bad.per_species_msqv[0] - 4.0).abs() < 1e-5);

    let vh_bad = compute_velocity_histogram(&snap, 8);
    assert!(vh_bad.mean_speed.is_finite());
    assert!(vh_bad.rms_speed.is_finite());
    assert!(vh_bad.densities.iter().all(|v| v.is_finite()));
    assert!(vh_bad.maxwell_boltzmann.iter().all(|v| v.is_finite()));
}

#[test]
fn test_sparse_u32_max_ids_and_many_species_caps() {
    // 1) Sparse u32::MAX orig_ids and types across dbscan, order remap, rdf, thermo, density_profile
    let mut snap = make_snapshot_from_positions(
        vec![
            [1.0, 1.0, 0.0],
            [1.5, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [8.0, 8.0, 0.0],
        ],
        false,
        BoundaryMode::Periodic,
        [10.0, 10.0, 0.0],
    );
    snap.orig_ids = vec![0, 1, u32::MAX, 2];
    snap.types = vec![0, u32::MAX, 0, u32::MAX];
    snap.velocities = vec![
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    let cfg = default_test_config(false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);

    let cl = dbscan_clusters(
        &snap,
        &ClusterOptions {
            species_filter: None,
            radius: 1.0,
            min_points: 2,
        },
    );
    assert_eq!(cl.num_clusters, 1);
    assert_eq!(cl.largest_cluster, 3);
    assert_eq!(cl.noise_count, 1);
    assert_eq!(cl.assignments_by_orig_id[0], 0);
    assert_eq!(cl.assignments_by_orig_id[1], 0);
    assert_eq!(cl.assignments_by_orig_id[2], -1);

    let remapped = OrderMetrics::values_by_orig_id(&snap, &[0.1, 0.2, 0.3, 0.4]);
    assert!((remapped[0] - 0.1).abs() < 1e-6);
    assert!((remapped[1] - 0.2).abs() < 1e-6);
    assert!((remapped[2] - 0.4).abs() < 1e-6);

    let tp = compute_thermo(&snap, &cfg, 0.0);
    // All 4 particles have v^2 = 4, mass = 1 -> KE = 4 * 0.5 * 4 = 8.0, msqv = 4.0
    assert!((tp.kinetic_energy - 8.0).abs() < 1e-5);
    assert!((tp.msqv - 4.0).abs() < 1e-5);
    assert!(tp.per_species_msqv.len() <= 256);

    let rdf = compute_rdf(&snap, &cfg, 3.0, 10);
    assert_eq!(rdf.total_gr.len(), 10);
    assert_eq!(rdf.pair_gr.len(), 3); // 2 compacted species: 0 and u32::MAX -> 3 pairs
    assert!(rdf.total_gr.iter().any(|&g| g > 0.0));

    let dp = density_profile(&snap, 0, 5).unwrap();
    assert_eq!(dp.per_species.len(), 2);
    let slab_vol = (10.0 / 5.0) * 10.0;
    let total_particles: f64 = dp.total.iter().sum::<f64>() * slab_vol;
    assert!((total_particles - 4.0).abs() < 1e-6);

    // 2) Many distinct species (> caps) still preserve exact total_gr, total density, and global thermo
    let many_n = 300usize;
    let many_pos: Vec<[f32; 3]> = (0..many_n)
        .map(|i| {
            [
                (i as f32 * 0.03) % 10.0,
                ((i * 7) as f32 * 0.05) % 10.0,
                0.0,
            ]
        })
        .collect();
    let mut many_snap =
        make_snapshot_from_positions(many_pos, false, BoundaryMode::Periodic, [10.0, 10.0, 0.0]);
    many_snap.types = (0..many_n as u32).map(|i| i * 1000).collect();
    many_snap.velocities = vec![[1.0, 0.0, 0.0]; many_n];

    let many_tp = compute_thermo(&many_snap, &cfg, 0.0);
    assert!((many_tp.kinetic_energy - 0.5 * many_n as f32).abs() < 1e-3);
    assert!((many_tp.msqv - 1.0).abs() < 1e-5);
    assert!(many_tp.per_species_msqv.len() <= 256);

    let many_rdf = compute_rdf(&many_snap, &cfg, 2.0, 10);
    assert!(many_rdf.pair_gr.len() <= 32 * 33 / 2);
    // Compare total_gr against identical geometry with a single species ID
    let mut single_sp_snap = many_snap.clone();
    single_sp_snap.types = vec![0; many_n];
    let single_rdf = compute_rdf(&single_sp_snap, &cfg, 2.0, 10);
    assert_eq!(many_rdf.total_gr, single_rdf.total_gr);

    let many_dp = density_profile(&many_snap, 0, 10).unwrap();
    assert!(many_dp.per_species.len() <= 256);
    let many_total: f64 = many_dp.total.iter().sum::<f64>() * (10.0 / 10.0) * 10.0;
    assert!((many_total - many_n as f64).abs() < 1e-6);
}

#[test]
fn test_analytics_functions_stay_finite_on_corrupted_inputs() {
    let mut snap = make_snapshot_from_positions(
        vec![[2.0, 2.0, 0.0], [5.0, 5.0, 0.0], [8.0, 8.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap.velocities = vec![
        [1.0, 0.5, 0.0],
        [f32::NAN, 2.0, 0.0],
        [f32::INFINITY, -1.0, 0.0],
    ];
    snap.potential_energies = vec![-1.0, f32::NAN, f32::NEG_INFINITY];

    let cfg = default_test_config(false, BoundaryMode::Periodic, [20.0, 20.0, 0.0]);
    let tp = compute_thermo(&snap, &cfg, f32::NAN);
    assert!(tp.kinetic_energy.is_finite());
    assert!(tp.potential_energy.is_finite());
    assert!(tp.total_energy.is_finite());
    assert!(tp.temperature.is_finite());
    assert!(tp.msqv.is_finite());
    assert!(tp.pressure.is_finite());
    assert!(tp.per_species_msqv.iter().all(|v| v.is_finite()));

    let vh = compute_velocity_histogram(&snap, 16);
    assert!(vh.mean_speed.is_finite() && vh.rms_speed.is_finite());
    assert!(vh.bin_centers.iter().all(|v| v.is_finite()));
    assert!(vh.densities.iter().all(|v| v.is_finite()));
    assert!(vh.maxwell_boltzmann.iter().all(|v| v.is_finite()));

    // Zero time span must yield drift_err = None rather than f64::INFINITY.
    let t_const = vec![1.0; 10];
    let y_vals: Vec<f64> = (0..10).map(|i| i as f64).collect();
    let st = hive_analytics::series_stats(&t_const, &y_vals, 0.0).unwrap();
    assert!(st.drift_err.is_none());
    assert!(st.mean.is_finite() && st.std.is_finite() && st.sem.is_finite());

    // rdf_shells and structure_factor with non-finite rho, r, and g.
    let mut r: Vec<f32> = (0..64).map(|i| 0.05 + i as f32 * 0.1).collect();
    let mut g: Vec<f32> = r
        .iter()
        .map(|&x| {
            if x < 0.9 {
                0.0
            } else {
                1.0 + 2.0 * (-((x - 1.2) as f64).powi(2) / 0.02).exp() as f32
            }
        })
        .collect();
    assert!(hive_analytics::rdf_shells(&r, &g, f64::INFINITY, true).is_none());
    assert!(hive_analytics::structure_factor(&r, &g, f64::INFINITY, true, 32).is_none());

    r[3] = f32::NAN;
    g[5] = f32::INFINITY;
    if let Some(sh) = hive_analytics::rdf_shells(&r, &g, 0.8, true) {
        assert!(sh.first_peak_r.is_finite() && sh.first_peak_g.is_finite());
        assert!(sh.first_min_r.is_none_or(f64::is_finite));
        assert!(sh.coordination.is_none_or(f64::is_finite));
    }
    if let Some(sq) = hive_analytics::structure_factor(&r, &g, 0.8, true, 32) {
        assert!(sq.q.iter().all(|v| v.is_finite()));
        assert!(sq.s.iter().all(|v| v.is_finite()));
        assert!(sq.peak.is_none_or(|(q, s)| q.is_finite() && s.is_finite()));
    }
}

#[test]
fn fluctuation_classification_uses_the_integrators_active_thermostat() {
    use hive_analytics::pipeline::{ensemble_of, non_canonical_reason};
    use hive_core::{IntegratorMode, ThermostatMode};

    let mut cfg = SimulationConfig::default();
    cfg.simulation.integrator = IntegratorMode::Minimize;
    cfg.simulation.thermostat = ThermostatMode::NoseHoover;
    assert!(!ensemble_of(&cfg, false).1);
    assert!(non_canonical_reason(&cfg, false)
        .unwrap()
        .contains("minimization"));

    cfg.simulation.integrator = IntegratorMode::Langevin;
    cfg.simulation.langevin_gamma = 0.0;
    assert!(!ensemble_of(&cfg, false).1);
    cfg.simulation.langevin_gamma = 0.5;
    assert!(ensemble_of(&cfg, false).1);
    assert!(!ensemble_of(&cfg, true).1);
}

#[test]
fn msd_tracker_push_sample_rejects_points_before_origin_time_when_empty_after_reset() {
    let mut snap0 = make_snapshot_from_positions(
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        false,
        BoundaryMode::Periodic,
        [20.0, 20.0, 0.0],
    );
    snap0.sim_time = 5.0;

    let mut tracker = MsdTracker::new();
    tracker.reset(&snap0);
    assert!(tracker.is_initialized());
    assert!(tracker.history().is_empty());
    assert_eq!(tracker.origin_time(), 5.0);
    // Pre-reset point (time < origin_time) must be rejected even when history is empty.
    tracker.push_sample(MsdPoint {
        time: 4.9,
        msd: 12.0,
        diffusion_coeff: 0.5,
        per_species_msd: vec![12.0],
        per_species_diffusion: vec![0.5],
    });
    assert!(
        tracker.history().is_empty(),
        "push_sample must reject points with pt.time < origin_time() after reset"
    );
    // Point at or after origin_time is accepted.
    tracker.push_sample(MsdPoint {
        time: 5.5,
        msd: 1.5,
        diffusion_coeff: 0.75,
        per_species_msd: vec![1.5],
        per_species_diffusion: vec![0.75],
    });
    assert_eq!(tracker.history().len(), 1);
    assert!((tracker.history()[0].time - 5.5).abs() < 1e-9);
}

#[test]
fn thermo_history_push_monotonic_ignores_out_of_order_without_clearing() {
    let make_pt = |step: u64, time: f64| ThermoPoint {
        step,
        time,
        kinetic_energy: 1.0,
        potential_energy: 0.0,
        total_energy: 1.0,
        temperature: 1.0,
        msqv: 1.0,
        pressure: 0.0,
        per_species_msqv: vec![1.0],
        per_species_counts: vec![1],
        volume: None,
    };

    let mut hist = ThermoHistory::new(8);
    assert!(hist.push_monotonic(make_pt(10, 0.5)));
    assert!(hist.push_monotonic(make_pt(20, 1.0)));
    // Duplicate and out-of-order samples are ignored without wiping history.
    assert!(!hist.push_monotonic(make_pt(20, 1.0)));
    assert!(!hist.push_monotonic(make_pt(15, 1.2)));
    assert!(!hist.push_monotonic(make_pt(25, 0.9)));
    assert_eq!(hist.len(), 2);
    assert_eq!(hist.points()[0].step, 10);
    assert_eq!(hist.points()[1].step, 20);

    // Explicit clear still resets history.
    hist.clear();
    assert!(hist.is_empty());
}
