use std::fs;

use hive_analytics::{
    AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, RunProvenance,
    ThermoHistory,
};
use hive_core::{parse_yaml_config, CpuSimulation, RuntimeOverrides};

use super::super::export::ComputedObservables;
use super::{cpu_run_args, SMALL_TEST_CONFIG_YAML};
use crate::export_helpers::APP_VERSION;

#[test]
fn computed_observables_populates_cached_observables_and_reuses_in_pipeline() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = CpuSimulation::try_new(&cfg, 42).expect("create cpu sim");
    sim.step(15);
    let final_snap = sim.snapshot();
    let final_virial = sim.stats().sum_virial;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = export_cfg.params.sanitized();

    let mut args = cpu_run_args(
        dir.path().join("cfg.yml"),
        15,
        dir.path().join("summary.json"),
    );
    args.out_xyz = Some(dir.path().join("final.xyz"));
    args.out_rdf = Some(dir.path().join("rdf.csv"));
    args.out_clusters = Some(dir.path().join("clusters.csv"));
    args.out_speeds = Some(dir.path().join("speeds.csv"));
    args.out_sq = Some(dir.path().join("sq.csv"));
    args.out_density = Some(dir.path().join("density.csv"));
    args.out_dir = Some(dir.path().join("bundle"));

    let mut computed =
        ComputedObservables::compute_for_run(&args, &cfg, &final_snap, &export_cfg, None);

    // Verify all 6 snapshot observables are populated in CachedObservables with step: Some(final_snap.step).
    let cached = computed.as_cached(
        final_snap.step,
        final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );
    assert_eq!(cached.step, Some(final_snap.step));
    assert!(cached.rdf.is_some(), "cached.rdf should be populated");
    assert!(cached.order.is_some(), "cached.order should be populated");
    assert!(
        cached.clusters.is_some(),
        "cached.clusters should be populated"
    );
    assert!(
        cached.velocity_hist.is_some(),
        "cached.velocity_hist should be populated"
    );
    assert!(
        cached.structure_factor.is_some(),
        "cached.structure_factor should be populated"
    );
    assert!(
        cached.density_profile.is_some(),
        "cached.density_profile should be populated"
    );

    // Tag each cached observable with a distinct sentinel to prove AnalyticsExportPipeline::build
    // reuses all 6 cached values instead of recomputing them.
    computed.velocity_hist.as_mut().unwrap().mean_speed = 999.25;
    computed.density_profile.as_mut().unwrap().segregation = 0.777;
    computed.rdf.as_mut().unwrap().total_gr[0] = 42.5;
    computed.structure_factor.as_mut().unwrap().s[0] = 123.5;
    computed.order.as_mut().unwrap().psi6_global = 0.888;
    computed.clusters.as_mut().unwrap().noise_count = 777;

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let history = ThermoHistory::new(4);
    let cached_sentinels = computed.as_cached(
        final_snap.step,
        final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(final_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached: cached_sentinels,
        force_recompute: false,
    });

    assert_eq!(bundle.velocity_hist.mean_speed, 999.25);
    assert_eq!(bundle.density_profile.as_ref().unwrap().segregation, 0.777);
    assert_eq!(bundle.rdf.as_ref().unwrap().total_gr[0], 42.5);
    assert_eq!(bundle.structure_factor.as_ref().unwrap().s[0], 123.5);
    assert_eq!(bundle.order.as_ref().unwrap().psi6_global, 0.888);
    assert_eq!(bundle.clusters.as_ref().unwrap().noise_count, 777);
}

#[test]
fn computed_observables_respects_max_heavy_particles_guard() {
    let dir = tempfile::tempdir().expect("create temp test dir");
    let cfg = parse_yaml_config(SMALL_TEST_CONFIG_YAML).expect("parse config");
    let mut sim = CpuSimulation::try_new(&cfg, 42).expect("create cpu sim");
    sim.step(5);
    let final_snap = sim.snapshot();
    assert_eq!(final_snap.len(), 64);

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params.max_heavy_particles = 16; // Below final_snap.len() (64)
    export_cfg.params = export_cfg.params.sanitized();

    let mut args = cpu_run_args(
        dir.path().join("cfg.yml"),
        5,
        dir.path().join("summary.json"),
    );
    args.out_xyz = Some(dir.path().join("final.xyz"));
    args.out_rdf = Some(dir.path().join("rdf.csv"));
    args.out_clusters = Some(dir.path().join("clusters.csv"));
    args.out_speeds = Some(dir.path().join("speeds.csv"));
    args.out_sq = Some(dir.path().join("sq.csv"));
    args.out_density = Some(dir.path().join("density.csv"));

    let computed =
        ComputedObservables::compute_for_run(&args, &cfg, &final_snap, &export_cfg, None);
    let cached = computed.as_cached(
        final_snap.step,
        final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );

    assert_eq!(cached.step, Some(final_snap.step));
    // O(N) observables remain cached even when above max_heavy_particles.
    assert!(cached.velocity_hist.is_some());
    assert!(cached.density_profile.is_some());
    // Heavy observables are withheld so AnalyticsExportPipeline enforces max_heavy_particles.
    assert!(cached.rdf.is_none());
    assert!(cached.structure_factor.is_none());
    assert!(cached.order.is_none());
    assert!(cached.clusters.is_none());

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: None,
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    let history = ThermoHistory::new(4);
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &final_snap,
        thermo_history: Some(&history),
        virial: Some(sim.stats().sum_virial),
        msd_history: None,
        msd_origin_time: None,
        order_history: None,
        wall_secs: Some(0.1),
        export_config: export_cfg,
        provenance,
        cached,
        force_recompute: false,
    });

    assert!(bundle.rdf.is_none());
    assert!(bundle.structure_factor.is_none());
    assert!(bundle.order.is_none());
    assert!(bundle.clusters.is_none());
    assert!(!bundle.caveats.omitted_observables.is_empty());
}

#[test]
fn adapt_config_clears_initial_cell_for_cropped_crystal_snapshots() {
    use crate::config_io::load_config_source;
    use hive_analytics::adapt_config_to_trajectory_frame;
    use hive_core::{ensure_valid_config, BoundaryMode, ParticleSnapshot};

    let make_snap = |count: usize, is_3d: bool, box_size: [f32; 3]| ParticleSnapshot {
        positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        velocities: vec![[0.0; 3]; count],
        forces: vec![[0.0; 3]; count],
        potential_energies: vec![0.0; count],
        unwrapped_positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        types: vec![0; count],
        orig_ids: (0..count as u32).collect(),
        local_counts: vec![0.0; count],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["C".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    };

    let loaded_2d = load_config_source(None, Some("21_graphene"), "01_morse_liquids").unwrap();
    let snap_2d = make_snap(100, false, [20.0, 20.0, 1.0]);
    let adapted_2d = adapt_config_to_trajectory_frame(&loaded_2d.config, &snap_2d)
        .expect("cropped graphene snapshot should adapt cleanly");
    assert_eq!(adapted_2d.simulation.count, 100);
    assert!(adapted_2d.simulation.initial_cell.is_none());
    assert!(!adapted_2d.simulation.initial_lattice);
    ensure_valid_config(&adapted_2d).expect("adapted graphene config should be valid");

    let loaded_3d = load_config_source(None, Some("30_nial_b2"), "01_morse_liquids").unwrap();
    let snap_3d = make_snap(100, true, [12.0, 12.0, 12.0]);
    let adapted_3d = adapt_config_to_trajectory_frame(&loaded_3d.config, &snap_3d)
        .expect("cropped NiAl snapshot should adapt cleanly");
    assert_eq!(adapted_3d.simulation.count, 100);
    assert!(adapted_3d.simulation.initial_cell.is_none());
    assert!(!adapted_3d.simulation.initial_lattice);
    ensure_valid_config(&adapted_3d).expect("adapted NiAl config should be valid");
}

#[test]
fn adapt_config_clears_initial_lattice_for_non_square_and_non_cube_snapshots() {
    use crate::config_io::load_config_source;
    use hive_analytics::adapt_config_to_trajectory_frame;
    use hive_core::{ensure_valid_config, BoundaryMode, ParticleSnapshot};

    let make_snap = |count: usize, is_3d: bool, box_size: [f32; 3]| ParticleSnapshot {
        positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        velocities: vec![[0.0; 3]; count],
        forces: vec![[0.0; 3]; count],
        potential_energies: vec![0.0; count],
        unwrapped_positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
        types: vec![0; count],
        orig_ids: (0..count as u32).collect(),
        local_counts: vec![0.0; count],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    };

    let dir = tempfile::tempdir().expect("create temp dir");
    let cfg_2d_path = dir.path().join("lattice_2d.yml");
    fs::write(
        &cfg_2d_path,
        r#"
name: "2D Lattice Config"
simulation:
  count: 64
  threeDimensions: false
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#,
    )
    .expect("write 2D lattice yaml");
    let loaded_2d = load_config_source(Some(&cfg_2d_path), None, "01_morse_liquids").unwrap();
    let adapted_2d = adapt_config_to_trajectory_frame(
        &loaded_2d.config,
        &make_snap(99, false, [40.0, 40.0, 1.0]),
    )
    .expect("non-square 2D lattice snapshot should adapt cleanly");
    assert_eq!(adapted_2d.simulation.count, 99);
    assert!(adapted_2d.simulation.initial_cell.is_none());
    assert!(!adapted_2d.simulation.initial_lattice);
    ensure_valid_config(&adapted_2d).expect("adapted 2D config should be valid");

    let cfg_3d_path = dir.path().join("lattice_3d.yml");
    fs::write(
        &cfg_3d_path,
        r#"
name: "3D Lattice Config"
simulation:
  count: 64
  threeDimensions: true
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0, depth: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#,
    )
    .expect("write 3D lattice yaml");
    let loaded_3d = load_config_source(Some(&cfg_3d_path), None, "01_morse_liquids").unwrap();
    let adapted_3d = adapt_config_to_trajectory_frame(
        &loaded_3d.config,
        &make_snap(100, true, [40.0, 40.0, 40.0]),
    )
    .expect("non-cube 3D lattice snapshot should adapt cleanly");
    assert_eq!(adapted_3d.simulation.count, 100);
    assert!(adapted_3d.simulation.initial_cell.is_none());
    assert!(!adapted_3d.simulation.initial_lattice);
    ensure_valid_config(&adapted_3d).expect("adapted 3D config should be valid");
}
