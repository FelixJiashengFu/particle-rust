use super::*;

#[test]
fn selection_xyz_order_is_computed_on_the_saved_particles() {
    let mut state =
        StudioState::from_yaml(builtin_presets()[0].yaml, None, None, 1, UiLang::En).unwrap();
    let mut snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 9, 10);
    snap.positions[0][0] = 1.9;
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.slab_enabled[0] = true;
    state.filters.slab_min[0] = 0.0;
    state.filters.slab_max[0] = 1.95;
    let sim = MockSimBackend::new(snap.clone());
    let mut analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    analytics
        .cache
        .set_order(hive_analytics::compute_order_metrics(&snap, None), &snap);
    let mut session = make_session(state, sim, analytics);
    session.state.sim.paused = true;
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("single.xyz");
    export_dispatch::apply_trajectory_export(
        DialogKind::ExportXyz,
        path.clone(),
        &ctx,
        &mut session,
    );
    drain_exports_for_test(&mut session, &ctx);
    let frames = hive_analytics::read_extended_xyz_frames(&path).unwrap();
    assert_eq!(frames[0].snapshot.len(), 1);
    let metric = frames[0].order.as_ref().unwrap();
    assert_eq!(metric.mean_neighbors, 0.0);
    assert_eq!(metric.psi6_global, 0.0);
}

#[test]
fn selection_trajectory_applies_cluster_brush_even_with_embedded_labels() {
    let mut state =
        StudioState::from_yaml(builtin_presets()[0].yaml, None, None, 1, UiLang::En).unwrap();
    let mut snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 3, 10);
    snap.cluster_ids = Some(vec![0, 0, 0]);
    snap.positions[2][0] += 15.0;
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.analytics_sim.dbscan_min_points = 2;
    state.analytics_sim.dbscan_radius = 3.0;
    state.analytics_sim.active_brush = Some(crate::app_state::ActivePlotBrush::ClusterSize {
        min_size: 2.0,
        max_size: 2.0,
    });
    let sim = MockSimBackend::new(snap.clone());
    let mut analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    analytics.cache.set_clusters(None);
    let frames = replay::trajectory_frames_for_export(&mut state, &sim, &analytics).unwrap();
    assert_eq!(frames[0].orig_ids, vec![0, 1]);
}

fn multi_species_selection_session() -> StudioSession<MockSimBackend> {
    let yaml = r#"
simulation:
  count: 4
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 2 }
"#;
    let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).unwrap();
    let snap = hive_core::ParticleSnapshot {
        step: 20,
        sim_time: 2.0,
        box_size: [40.0, 40.0, 40.0],
        is_3d: false,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![
            [5.0, 20.0, 0.0],
            [7.0, 20.0, 0.0],
            [30.0, 20.0, 0.0],
            [32.0, 20.0, 0.0],
        ],
        unwrapped_positions: vec![
            [5.0, 20.0, 0.0],
            [7.0, 20.0, 0.0],
            [30.0, 20.0, 0.0],
            [32.0, 20.0, 0.0],
        ],
        velocities: vec![
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
        ],
        forces: vec![[0.0; 3]; 4],
        types: vec![0, 0, 1, 1],
        cluster_ids: None,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.0, 1.0].into(),
        orig_ids: vec![0, 1, 2, 3],
        potential_energies: vec![-1.0, -2.0, -10.0, -10.0],
        local_counts: vec![1.0, 1.0, 1.0, 1.0],
    };
    let sim = MockSimBackend::new(snap.clone());
    let mut analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    // Populate full-system cache with multiple history samples and stale clusters (step 10 != 20).
    let cfg = state.sim.effective_config();
    for step in [10u64, 20u64] {
        let mut s = snap.clone();
        s.step = step;
        s.sim_time = step as f64 * 0.1;
        analytics
            .cache
            .thermo_history
            .push(hive_analytics::compute_thermo(&s, cfg, 90.0));
        analytics.cache.msd_tracker.sample(&s);
        analytics.cache.order_history.push([s.sim_time, 0.5]);
    }
    analytics
        .cache
        .set_velocity_hist(Some(hive_analytics::compute_velocity_histogram(&snap, 16)));
    analytics
        .cache
        .set_rdf(hive_analytics::compute_rdf(&snap, cfg, 12.0, 24), &snap);
    analytics
        .cache
        .set_density_profile(hive_analytics::density_profile(&snap, 0, 10));
    let mut stale_snap = snap.clone();
    stale_snap.step = 10;
    stale_snap.positions[1][0] = 20.0;
    analytics
        .cache
        .set_clusters(Some(hive_analytics::dbscan_clusters(
            &stale_snap,
            &hive_analytics::ClusterOptions {
                radius: 3.0,
                min_points: 2,
                species_filter: None,
            },
        )));
    analytics.cache.last_heavy_step = Some(10);
    analytics.cache.materials =
        hive_analytics::materials_morphology(&snap, state.analytics_sim.materials).ok();

    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.species_visibility_mask = 1; // Only species A (particles 0 and 1)
    state.analytics_sim.dbscan_radius = 3.0;
    state.analytics_sim.dbscan_min_points = 2;

    let mut session = make_session(state, sim, analytics);
    session.io.materials_to_export = session.analytics.cache.materials.clone();
    session
}

#[test]
fn active_selection_snapshot_csvs_filter_recompute_stale_clusters_and_preserve_cache() {
    let mut session = multi_species_selection_session();
    let orig_thermo_len = session.analytics.cache.thermo_history.len();
    let orig_heavy_step = session.analytics.cache.last_heavy_step;
    let dir = tempfile::tempdir().unwrap();

    // 1. ExportCsv: single-row subset thermo with provenance comment header and zero virial.
    let thermo_path = dir.path().join("thermo.csv");
    apply_analytics_export(
        DialogKind::ExportCsv,
        thermo_path.clone(),
        &egui::Context::default(),
        &mut session,
        UiLang::En,
    );
    let thermo_text = std::fs::read_to_string(&thermo_path).unwrap();
    let lines: Vec<&str> = thermo_text.lines().collect();
    assert!(lines[0].starts_with("# "));
    assert!(lines[0].contains("active_selection"));
    assert!(lines[0].contains("selection=2/4"));
    assert_eq!(lines.len(), 3); // comment + header + 1 subset row
    let cols: Vec<&str> = lines[2].split(',').collect();
    let ke: f64 = cols[2].parse().unwrap();
    assert!((ke - 5.0).abs() < 1e-6, "expected subset KE=5.0, got {ke}");

    // 2. ExportClustersCsv: only selected particles (0, 1) and fresh clusters on step 20 (clustered together).
    let clusters_path = dir.path().join("clusters.csv");
    apply_analytics_export(
        DialogKind::ExportClustersCsv,
        clusters_path.clone(),
        &egui::Context::default(),
        &mut session,
        UiLang::En,
    );
    let cl_text = std::fs::read_to_string(&clusters_path).unwrap();
    let cl_rows: Vec<&str> = cl_text.lines().skip(1).collect();
    assert_eq!(cl_rows.len(), 2);
    assert!(cl_rows[0].starts_with("0,0,2"));
    assert!(cl_rows[1].starts_with("1,0,2"));

    // 3. ExportSpeedsCsv: max speed bin reflects subset speeds (<= 3.0), not full-system 20.0.
    let speeds_path = dir.path().join("speeds.csv");
    apply_analytics_export(
        DialogKind::ExportSpeedsCsv,
        speeds_path.clone(),
        &egui::Context::default(),
        &mut session,
        UiLang::En,
    );
    let speeds_text = std::fs::read_to_string(&speeds_path).unwrap();
    let last_speed_bin: f64 = speeds_text
        .lines()
        .last()
        .unwrap()
        .split(',')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        last_speed_bin < 10.0,
        "expected subset speeds <= ~3, got bin {last_speed_bin}"
    );

    // 4. ExportRdfCsv, ExportStructureFactorCsv, ExportDensityProfileCsv, ExportMaterialsCsv succeed on subset.
    for (kind, name) in [
        (DialogKind::ExportRdfCsv, "rdf.csv"),
        (DialogKind::ExportStructureFactorCsv, "sq.csv"),
        (DialogKind::ExportDensityProfileCsv, "density.csv"),
        (DialogKind::ExportMaterialsCsv, "materials.csv"),
    ] {
        let p = dir.path().join(name);
        apply_analytics_export(
            kind,
            p.clone(),
            &egui::Context::default(),
            &mut session,
            UiLang::En,
        );
        assert!(p.exists(), "{name} should be written");
    }
    assert!(session.io.materials_to_export.is_none());
    let mat_text = std::fs::read_to_string(dir.path().join("materials.csv")).unwrap();
    let mat_header: Vec<&str> = mat_text.lines().next().unwrap().split(',').collect();
    let mat_row: Vec<&str> = mat_text.lines().nth(1).unwrap().split(',').collect();
    let count_a_idx = mat_header.iter().position(|&c| c == "count_a").unwrap();
    let count_b_idx = mat_header.iter().position(|&c| c == "count_b").unwrap();
    assert_eq!(mat_row[count_a_idx], "2");
    assert_eq!(mat_row[count_b_idx], "0");

    // Cache must remain untouched.
    assert_eq!(
        session.analytics.cache.thermo_history.len(),
        orig_thermo_len
    );
    assert_eq!(session.analytics.cache.last_heavy_step, orig_heavy_step);
}

#[test]
fn active_selection_empty_snapshot_csvs_emit_warning() {
    let mut session = multi_species_selection_session();
    session.state.filters.species_visibility_mask = 0; // 0 matching particles
    let dir = tempfile::tempdir().unwrap();
    let warn = UiLang::En.tr(Msg::ExportEmptySelectionWarning);

    for (kind, name) in [
        (DialogKind::ExportCsv, "empty_thermo.csv"),
        (DialogKind::ExportSpeedsCsv, "empty_speeds.csv"),
        (DialogKind::ExportRdfCsv, "empty_rdf.csv"),
        (DialogKind::ExportStructureFactorCsv, "empty_sq.csv"),
        (DialogKind::ExportDensityProfileCsv, "empty_density.csv"),
        (DialogKind::ExportClustersCsv, "empty_clusters.csv"),
        (DialogKind::ExportMaterialsCsv, "empty_materials.csv"),
    ] {
        session.state.chrome.toasts.clear();
        let p = dir.path().join(name);
        apply_analytics_export(
            kind,
            p.clone(),
            &egui::Context::default(),
            &mut session,
            UiLang::En,
        );
        assert!(p.exists(), "{name} should be written");
        assert!(
            session
                .state
                .chrome
                .toasts
                .iter()
                .any(|t| t.text.contains(warn)),
            "expected empty selection warning toast for {name}"
        );
    }
}

#[test]
fn active_selection_history_csvs_add_full_system_header_and_toast_notice() {
    let mut session = multi_species_selection_session();
    let dir = tempfile::tempdir().unwrap();
    let note = UiLang::En.tr(Msg::ExportHistoryAllParticlesNote);

    for (kind, name) in [
        (DialogKind::ExportMsdCsv, "msd.csv"),
        (DialogKind::ExportOrderHistoryCsv, "order_history.csv"),
    ] {
        session.state.chrome.toasts.clear();
        let p = dir.path().join(name);
        apply_analytics_export(
            kind,
            p.clone(),
            &egui::Context::default(),
            &mut session,
            UiLang::En,
        );
        let text = std::fs::read_to_string(&p).unwrap();
        let first_line = text.lines().next().unwrap_or_default();
        assert!(
            first_line.starts_with("# ") && first_line.contains("scope=all_particles"),
            "expected full-system comment header in {name}, got: {first_line}"
        );
        assert!(
            session
                .state
                .chrome
                .toasts
                .iter()
                .any(|t| t.text.contains(note)),
            "expected full-system scope note in toast for {name}"
        );
    }

    // Switching back to AllParticles writes without comment header or scope note.
    session.state.filters.export_scope = crate::app_state::ExportScope::AllParticles;
    session.state.chrome.toasts.clear();
    let full_msd = dir.path().join("full_msd.csv");
    let ctx = egui::Context::default();
    apply_analytics_export(
        DialogKind::ExportMsdCsv,
        full_msd.clone(),
        &ctx,
        &mut session,
        UiLang::En,
    );
    drain_exports_for_test(&mut session, &ctx);
    let full_text = std::fs::read_to_string(&full_msd).unwrap();
    assert!(!full_text.starts_with('#'));
    assert!(
        !session
            .state
            .chrome
            .toasts
            .iter()
            .any(|t| t.text.contains(note)),
        "AllParticles toast should not include active-selection history note"
    );
}
