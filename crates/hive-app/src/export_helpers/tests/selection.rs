use super::*;

fn fixture() -> (StudioState, ParticleSnapshot) {
    let yaml = r#"
simulation:
  count: 3
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).expect("state");
    let snap = ParticleSnapshot {
        step: 10,
        sim_time: 1.0,
        box_size: [40.0, 40.0, 40.0],
        is_3d: false,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
        unwrapped_positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
        velocities: vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        forces: vec![[0.0; 3]; 3],
        types: vec![0, 0, 1],
        cluster_ids: None,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.0, 1.0].into(),
        orig_ids: vec![0, 1, 2],
        potential_energies: vec![-1.0, -2.0, -5.0],
        local_counts: vec![1.0, 2.0, 3.0],
    };

    (state, snap)
}

#[test]
fn active_selection_export_filters_bundle_records_provenance_and_handles_empty() {
    let (mut state, snap) = fixture();
    let cache = AnalyticsCache::new();
    // 1. Default AllParticles scope -> full snapshot, provenance.selection is None.
    let full = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(full.summary_json["particle_count"].as_u64(), Some(3));
    assert!(full.provenance.selection.is_none());

    // 2. ActiveSelection scope with ScalarFilterMode::Dim + slab + plot brush ->
    //    excludes dimmed outlier and records full SelectionProvenance.
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Dim;
    state.filters.scalar_filter_metric = ColorModeChoice::Speed;
    state.filters.scalar_filter_min = 0.0;
    state.filters.scalar_filter_max = 5.0;
    state.filters.slab_enabled[0] = true;
    state.filters.slab_min[0] = 0.0;
    state.filters.slab_max[0] = 20.0;
    state.analytics_sim.active_brush = Some(ActivePlotBrush::Velocity { min: 0.0, max: 5.0 });

    let subset = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(subset.summary_json["particle_count"].as_u64(), Some(2));
    let sel = subset
        .provenance
        .selection
        .as_ref()
        .expect("selection provenance");
    assert_eq!(sel.scope, "active_selection");
    assert_eq!(sel.matched_particles, 2);
    assert_eq!(sel.total_particles, 3);
    assert!(sel.scalar_filter.is_some());
    assert!(sel.slab_slices.is_some());
    assert!(sel.plot_brush.is_some());

    let json = serde_json::to_string(&subset.summary_json).expect("serialize summary");
    assert!(json.contains("\"selection\""));
    assert!(json.contains("\"matched_particles\":2"));

    // 3. Empty selection (0 matching particles) produces valid summary + XYZ without panicking.
    state.filters.species_visibility_mask = 0;
    let empty = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(empty.summary_json["particle_count"].as_u64(), Some(0));
    let empty_sel = empty
        .provenance
        .selection
        .as_ref()
        .expect("empty selection provenance");
    assert_eq!(empty_sel.matched_particles, 0);
    assert_eq!(empty_sel.total_particles, 3);

    let dir = tempfile::tempdir().expect("tempdir");
    let xyz_path = dir.path().join("empty_subset.xyz");
    let indices = selection_indices_for_snapshot(&state, &snap, None, None);
    assert!(indices.is_empty());
    let empty_snap = snap.filter_by_indices(&indices);
    save_xyz(
        &xyz_path,
        &empty_snap,
        state.sim.effective_config(),
        None,
        None,
        false,
    )
    .expect("write empty xyz");
    let content = std::fs::read_to_string(&xyz_path).expect("read empty xyz");
    assert!(content.starts_with("0\n"));
}

#[test]
fn selection_excludes_full_system_samples_and_virial() {
    let (mut state, snap) = fixture();
    let mut cache = AnalyticsCache::new();
    let mut first = snap.clone();
    first.step = 0;
    first.sim_time = 0.0;
    for frame in [&first, &snap] {
        cache
            .thermo_history
            .push(compute_thermo(frame, state.sim.effective_config(), 70.0));
        cache.msd_tracker.sample(frame);
        cache.order_history.push([frame.sim_time, 0.75]);
    }
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.species_visibility_mask = 1;
    let subset = build_studio_export_bundle(&state, &cache, &snap, 70.0, "cpu", true);
    let thermo = &subset.summary_json["thermodynamics"];
    assert_eq!(thermo["kinetic_energy"], 5.0);
    assert_eq!(thermo["per_species_counts"], serde_json::json!([2, 0]));
    assert_eq!(subset.thermo_history.len(), 1);
    assert_eq!(
        subset.thermo_history.latest().unwrap().pressure,
        5.0 / 1600.0
    );
    assert_eq!(
        subset.provenance.kinetic_only_pressure_through_step,
        Some(10)
    );
    assert!(subset.msd_history.is_empty());
    assert!(subset.diffusion.is_none());
    assert_eq!(subset.order_history.len(), 1);
    assert_eq!(subset.summary_json["curves"]["msd"], serde_json::json!([]));
    state.filters.species_visibility_mask = 0;
    let empty = build_studio_export_bundle(&state, &cache, &snap, 70.0, "cpu", true);
    assert_eq!(empty.thermo_history.latest().unwrap().total_energy, 0.0);
    state.filters.export_scope = crate::app_state::ExportScope::AllParticles;
    let full = build_studio_export_bundle(&state, &cache, &snap, 70.0, "cpu", true);
    assert_eq!(full.thermo_history, cache.thermo_history);
    assert_eq!(full.msd_history, cache.msd_tracker.history());
    assert_eq!(full.order_history.len(), 2);
}

#[test]
fn selection_clusters_use_current_frame_even_after_a_dialog_delay() {
    let (mut state, mut snap) = fixture();
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.analytics_sim.dbscan_min_points = 2;
    state.analytics_sim.dbscan_radius = 3.5;
    state.filters.hide_cluster_noise = true;
    let mut cache = AnalyticsCache::new();
    cache.set_clusters(Some(dbscan_clusters(
        &snap,
        &ClusterOptions {
            radius: 3.5,
            min_points: 2,
            species_filter: None,
        },
    )));
    cache.last_heavy_step = Some(snap.step);
    snap.step += 1;
    snap.positions[1][0] = 19.0;
    let bundle = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
    assert_eq!(bundle.summary_json["particle_count"], 0);
}

#[test]
fn selection_bundle_clusters_only_list_particles_present() {
    let (mut state, snap) = fixture();
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.species_visibility_mask = 2;
    let bundle =
        build_studio_export_bundle(&state, &AnalyticsCache::new(), &snap, 0.0, "cpu", false);
    let dir = tempfile::tempdir().unwrap();
    let manifest = bundle.write_bundle_dir(dir.path()).unwrap();
    let rows = std::fs::read_to_string(dir.path().join("clusters.csv")).unwrap();
    assert_eq!(rows.lines().skip(1).collect::<Vec<_>>(), ["2,-1,0"]);
    assert_eq!(
        manifest
            .files
            .iter()
            .find(|f| f.dataset == "clusters")
            .unwrap()
            .rows,
        Some(1)
    );
}

#[test]
fn studio_export_ends_at_displayed_frame_without_mutating_history() {
    let (mut state, mut snap) = fixture();
    let mut cache = AnalyticsCache::new();
    for step in [0, 10, 20] {
        snap.step = step;
        snap.sim_time = step as f64;
        snap.velocities[0][0] = step as f32;
        cache
            .thermo_history
            .push(compute_thermo(&snap, state.sim.effective_config(), 20.0));
        cache.msd_tracker.sample(&snap);
        cache.order_history.push([snap.sim_time, 0.5]);
    }
    for step in [10, 15, 25] {
        if step <= 20 {
            state.sim.enter_replay();
        } else {
            state.sim.enter_live();
        }
        snap.step = step;
        snap.sim_time = step as f64;
        snap.velocities[0][0] = step as f32;
        let bundle = build_studio_export_bundle(&state, &cache, &snap, 20.0, "cpu", true);
        assert_eq!(
            bundle.thermo_history.latest().unwrap(),
            &compute_thermo(
                &snap,
                state.sim.effective_config(),
                if step == 15 { 0.0 } else { 20.0 }
            )
        );
        assert!(bundle.msd_history.iter().all(|pt| pt.time <= snap.sim_time));
        assert_eq!(bundle.order_history.last().unwrap()[0], snap.sim_time);
        assert_eq!(cache.thermo_history.latest().unwrap().step, 20);
        assert_eq!(cache.order_history.len(), 3);
    }
}

#[test]
fn selection_filters_respect_the_heavy_limit_and_preserve_large_ids() {
    use crate::export_helpers::selection;
    let (mut state, mut snap) = fixture();
    snap.orig_ids = vec![u32::MAX, 10, 8];
    state.filters.hide_cluster_noise = true;
    state.analytics_sim.dbscan_min_points = 2;
    state.analytics_sim.dbscan_radius = 3.5;
    assert!(selection::can_export(
        &mut state,
        DEFAULT_MAX_HEAVY_PARTICLES + 1
    ));
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    assert!(selection::can_export(
        &mut state,
        DEFAULT_MAX_HEAVY_PARTICLES
    ));
    assert!(!selection::can_export(
        &mut state,
        DEFAULT_MAX_HEAVY_PARTICLES + 1
    ));
    let selected = selection::filtered_snapshot(&state, &snap);
    assert_eq!(selected.orig_ids, vec![u32::MAX, 10]);
    state.filters.hide_cluster_noise = false;
    state.filters.species_visibility_mask = 1;
    assert!(selection::can_export(
        &mut state,
        DEFAULT_MAX_HEAVY_PARTICLES + 1
    ));
}

#[test]
fn active_selection_with_populated_caches_omits_full_system_stats_and_records_caveats() {
    let (mut state, mut snap) = fixture();
    let mut cache = AnalyticsCache::new();

    // Populate 8 frames so AllParticles produces thermo_stats, diffusion, and order_stats.
    for i in 0..8u64 {
        let mut frame = snap.clone();
        frame.step = i * 5;
        frame.sim_time = i as f64 * 0.5;
        frame.positions[0][0] = 5.0 + i as f32 * 0.2;
        frame.positions[1][0] = 8.0 + i as f32 * 0.2;
        frame.positions[2][0] = 35.0 - i as f32 * 0.3;
        frame.unwrapped_positions = frame.positions.clone();
        frame.velocities[0][0] = 1.0 + (i % 3) as f32 * 0.25;
        frame.velocities[2][0] = 20.0 + (i % 2) as f32 * 0.5;
        cache
            .thermo_history
            .push(compute_thermo(&frame, state.sim.effective_config(), 70.0));
        cache.msd_tracker.sample(&frame);
        cache
            .order_history
            .push([frame.sim_time, 0.5 + 0.02 * i as f64]);
        snap = frame;
    }

    // Seed stale cached clusters from an earlier step where particles 0 and 1 were clustered.
    state.analytics_sim.dbscan_min_points = 2;
    state.analytics_sim.dbscan_radius = 3.5;
    let mut stale_snap = snap.clone();
    stale_snap.step = snap.step - 5;
    cache.set_clusters(Some(dbscan_clusters(
        &stale_snap,
        &ClusterOptions {
            radius: 3.5,
            min_points: 2,
            species_filter: None,
        },
    )));
    cache.last_heavy_step = Some(stale_snap.step);

    // 1. AllParticles export retains full-system stats with no subset caveats.
    state.filters.export_scope = crate::app_state::ExportScope::AllParticles;
    let full = build_studio_export_bundle(&state, &cache, &snap, 70.0, "cpu", true);
    assert!(full.thermo_stats.is_some());
    assert!(full.diffusion.is_some());
    assert!(full.summary_json["order_history"]["stats"].is_object());
    assert!(full.caveats.omitted_observables.is_empty());
    assert!(full.caveats.omitted_reason.is_none());
    assert_eq!(full.order_history.len(), 8);

    // 2. ActiveSelection with species filter + populated caches + non-zero virial.
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.species_visibility_mask = 1; // Species A only (particles 0 and 1)
    let subset = build_studio_export_bundle(&state, &cache, &snap, 70.0, "cpu", true);

    assert_eq!(subset.summary_json["particle_count"].as_u64(), Some(2));
    assert!(subset.thermo_stats.is_none());
    assert!(subset.summary_json["statistics"]["thermo"].is_null());
    assert!(subset.diffusion.is_none());
    assert!(subset.summary_json["statistics"]["diffusion"].is_null());
    assert!(subset.per_species_diffusion.is_empty());
    assert!(subset.msd_history.is_empty());
    assert!(subset.summary_json["order_history"]["stats"].is_null());
    assert!(subset.order_history.len() <= 1);
    if let Some(pt) = subset.order_history.first() {
        assert!((pt[0] - snap.sim_time).abs() <= 1e-12);
    }

    let expected_snap = snap.filter_by_indices(&[0, 1]);
    let expected_thermo = compute_thermo(&expected_snap, state.sim.effective_config(), 0.0);
    let thermo_json = &subset.summary_json["thermodynamics"];
    assert_eq!(
        thermo_json["kinetic_energy"].as_f64().unwrap() as f32,
        expected_thermo.kinetic_energy
    );
    assert_eq!(
        thermo_json["potential_energy"].as_f64().unwrap() as f32,
        expected_thermo.potential_energy
    );
    assert_eq!(
        thermo_json["pressure"].as_f64().unwrap() as f32,
        expected_thermo.pressure
    );
    assert_eq!(thermo_json["per_species_counts"], serde_json::json!([2, 0]));
    assert_eq!(
        subset.provenance.kinetic_only_pressure_through_step,
        Some(snap.step)
    );

    for omitted in [
        "thermo_stats",
        "diffusion",
        "per_species_diffusion",
        "order_stats",
        "msd",
        "order_history",
    ] {
        assert!(
            subset
                .caveats
                .omitted_observables
                .iter()
                .any(|o| o == omitted),
            "expected {omitted} in caveats.omitted_observables: {:?}",
            subset.caveats.omitted_observables
        );
    }
    let reason = subset
        .caveats
        .omitted_reason
        .as_deref()
        .expect("subset omitted_reason");
    assert!(reason.contains("subset"));
    assert!(reason.contains("kinetic-only"));

    let dir = tempfile::tempdir().expect("tempdir");
    let manifest = subset.write_bundle_dir(dir.path()).expect("write bundle");
    let thermo_csv =
        std::fs::read_to_string(dir.path().join("thermodynamics.csv")).expect("read thermo csv");
    assert_eq!(thermo_csv.lines().count(), 2); // header + 1 snapshot row
    assert!(!dir.path().join("msd.csv").exists());
    assert!(!dir.path().join("order_history.csv").exists());
    assert!(!manifest.files.iter().any(|f| f.dataset == "msd"));
    assert!(!manifest.files.iter().any(|f| f.dataset == "order_history"));
    assert!(manifest
        .files
        .iter()
        .any(|f| f.dataset == "thermodynamics" && f.rows == Some(1)));

    // 3. Stale cached clusters are recomputed on the live snapshot step before filtering.
    snap.positions[1][0] = 20.0; // Breaks the 0-1 cluster on the current step
    state.filters.species_visibility_mask = u64::MAX;
    state.filters.hide_cluster_noise = true;
    assert_ne!(cache.last_heavy_step, Some(snap.step));
    let cluster_filtered = build_studio_export_bundle(&state, &cache, &snap, 70.0, "cpu", false);
    assert_eq!(
        cluster_filtered.summary_json["particle_count"].as_u64(),
        Some(0)
    );
    assert!(cluster_filtered.thermo_stats.is_none());
    assert!(cluster_filtered.diffusion.is_none());
    assert!(!cluster_filtered.caveats.omitted_observables.is_empty());
}
