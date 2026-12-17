use std::time::Duration;

use super::super::*;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::UiLang;
use hive_core::builtin_presets;

#[test]
fn spawn_reallocation_preserves_msd_continuity_diffusion_fit_and_csv() {
    use hive_core::{init_particles, AuxParticleGpu, ParticleGpu};
    use hive_gpu::{build_particle_snapshot, RawSnapshotReadback};

    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let mut init = init_particles(state.sim.effective_config(), 7);
    let initial_count = init.particles.len();
    assert!(
        initial_count >= 96,
        "built-in preset should have >= 96 particles"
    );
    let snap0 = build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        state.sim.effective_config(),
        0,
        0.0,
    );
    let backend = MockSimBackend::new(snap0.clone());
    let mut ctrl = AnalyticsController::new(&state, snap0, GpuStatsOut::default());
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    let push_frame = |ctrl: &mut AnalyticsController,
                      state: &mut StudioState,
                      backend: &MockSimBackend,
                      step: u64,
                      sim_time: f64,
                      particles: &[ParticleGpu],
                      aux: &[AuxParticleGpu],
                      expected_len: usize| {
        backend.enqueue_async_snapshot(RawSnapshotReadback {
            buffer_generation: backend.current_buffer_generation(),
            step,
            sim_time,
            stats: GpuStatsOut::default(),
            particles: particles.to_vec(),
            aux: aux.to_vec(),
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.cache.msd_tracker.history().len() < expected_len && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(state, backend);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(ctrl.cache.msd_tracker.history().len(), expected_len);
    };

    // Pre-spawn frames with monotonic displacement growth along X: dx = 1, 2, 3 -> MSD = 1, 4, 9.
    for (idx, (step, time)) in [(10u64, 0.1), (20, 0.2), (30, 0.3)].into_iter().enumerate() {
        for aux in &mut init.aux {
            aux.unwrapped_local[0] += 1.0;
        }
        push_frame(
            &mut ctrl,
            &mut state,
            &backend,
            step,
            time,
            &init.particles,
            &init.aux,
            idx + 1,
        );
    }

    // Simulate GPU buffer reallocation caused by spawn_particle: buffer_generation bumps,
    // sim_epoch stays unchanged, and a new particle with a fresh orig_id is appended.
    let epoch_before = backend.sim_epoch().unwrap();
    let buf_gen_before = backend.current_buffer_generation();
    let buf_gen_after = backend.simulate_spawn_reallocation();
    assert_ne!(buf_gen_after, buf_gen_before);
    assert_eq!(backend.sim_epoch().unwrap(), epoch_before);

    init.particles.push(ParticleGpu {
        pos_radius: [4.0, 4.0, 0.0, 1.0],
        vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
        force_pot: [0.0; 4],
        meta: [0, initial_count as u32, u32::MAX, 0],
    });
    init.aux.push(AuxParticleGpu {
        unwrapped_local: [4.0, 4.0, 0.0, 0.0],
    });

    // Post-spawn frames: original particles continue displacing (dx = 4, 5, 6 -> MSD = 16, 25, 36).
    for (offset, (step, time)) in [(40u64, 0.4), (50, 0.5), (60, 0.6)].into_iter().enumerate() {
        for aux in &mut init.aux[..initial_count] {
            aux.unwrapped_local[0] += 1.0;
        }
        push_frame(
            &mut ctrl,
            &mut state,
            &backend,
            step,
            time,
            &init.particles,
            &init.aux,
            4 + offset,
        );
    }

    let msd_values: Vec<f32> = ctrl
        .cache
        .msd_tracker
        .history()
        .iter()
        .map(|p| p.msd)
        .collect();
    assert_eq!(msd_values.len(), 6);
    for (actual, expected) in msd_values.iter().zip([1.0f32, 4.0, 9.0, 16.0, 25.0, 36.0]) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "expected continuous MSD {expected}, got {actual} (series: {msd_values:?})"
        );
    }
    assert_eq!(ctrl.cache.msd_tracker.origin_time(), 0.0);
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let fit = ctrl
        .cache
        .diffusion_fit(is_3d, 0.0)
        .expect("diffusion fit should remain valid across spawn reallocation");
    assert!(
        fit.d > 0.0,
        "diffusion coefficient must stay positive across spawn reallocation"
    );
}

#[test]
fn spawn_reallocation_keeps_inflight_materials_job_alive_while_reset_discards_it() {
    use std::sync::mpsc;

    use crate::analytics_worker::execute_job;

    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 24, 5);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = std::sync::Mutex::new(release_rx);
    ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
        let _ = started_tx.send(());
        let _ = release_rx.lock().unwrap().recv();
        execute_job(job)
    }));
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    // 1. Start ComputeMaterials and wait until it is in-flight on the worker thread.
    ctrl.cache.materials = None;
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    let pending_epoch = ctrl
        .cache
        .materials_pending
        .expect("materials_pending should be set");
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker started first materials job");

    // 2. Simulate spawn reallocation while the job is in flight.
    let buf_gen_before = backend.current_buffer_generation();
    let buf_gen_after = backend.simulate_spawn_reallocation();
    assert_ne!(buf_gen_after, buf_gen_before);
    assert_eq!(backend.sim_epoch().unwrap(), pending_epoch);

    // Polling must NOT prematurely clear materials_pending.
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert_eq!(
        ctrl.cache.materials_pending,
        Some(pending_epoch),
        "spawn reallocation must not cancel in-flight ComputeMaterials"
    );

    // Release the worker and verify the result arrives cleanly.
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(
        ctrl.cache.materials.is_some(),
        "ComputeMaterials result must populate cache after spawn reallocation"
    );

    // 3. Now start another ComputeMaterials job and perform a real simulation reset
    // (reload_config) while it is in flight: pending must clear and stale result must drop.
    ctrl.cache.materials = None;
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    assert!(ctrl.cache.materials_pending.is_some());
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("worker started second materials job");

    let _ = backend
        .reload_config(
            state.sim.effective_config(),
            &hive_core::RuntimeOverrides::default(),
            2,
        )
        .expect("reload");
    assert_ne!(backend.sim_epoch().unwrap(), pending_epoch);

    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert!(
        ctrl.cache.materials_pending.is_none(),
        "simulation reset must clear stale materials_pending"
    );

    release_tx.send(()).unwrap();
    while ctrl.worker.as_ref().unwrap().is_busy() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert!(
        ctrl.cache.materials.is_none(),
        "stale ComputeMaterials result from prior sim_epoch must be discarded"
    );
}

#[test]
fn selection_counts_visible_only_legend_range_and_telemetry() {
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
    let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).expect("state");
    state.visuals.color_mode = ColorModeChoice::Speed;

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
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());

    // 1. Unfiltered: visible=3, selected=3, total=3, legend=[1, 20], telemetry.visible_count=None.
    let counts = ctrl.selection_counts(&state);
    assert_eq!(
        counts,
        SelectionCounts {
            visible: 3,
            brushed: 0,
            selected: 3,
            total: 3,
        }
    );
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 20.0));
    let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
    assert_eq!(tel.visible_count, None);

    // 2. Species filter hiding B -> visible=2, selected=2, legend=[1, 3], telemetry shows 2.
    state.filters.toggle_species(1);
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 2);
    assert_eq!(counts.selected, 2);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 3.0));
    let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
    assert_eq!(tel.visible_count, Some(2));
    state.filters.reset_species_visibility();

    // 3. Slab slice x in [0, 20] -> visible=2, selected=2, legend=[1, 3].
    state.filters.slab_enabled[0] = true;
    state.filters.slab_min[0] = 0.0;
    state.filters.slab_max[0] = 20.0;
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 2);
    assert_eq!(counts.selected, 2);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 3.0));
    state.filters.reset_slab([40.0, 40.0, 40.0]);

    // 4. ScalarFilterMode::Dim keeps dimmed outlier visible (visible=3, legend=[1, 20]),
    //    but excludes it from active selection (selected=2).
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Dim;
    state.filters.scalar_filter_metric = ColorModeChoice::Speed;
    state.filters.scalar_filter_min = 0.0;
    state.filters.scalar_filter_max = 5.0;
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 3);
    assert_eq!(counts.selected, 2);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 20.0));
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Off;

    // 5. Plot brush Velocity [0, 5] -> visible=3, brushed=2, selected=2.
    state.analytics_sim.active_brush =
        Some(crate::app_state::ActivePlotBrush::Velocity { min: 0.0, max: 5.0 });
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 3);
    assert_eq!(counts.brushed, 2);
    assert_eq!(counts.selected, 2);
    let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
    assert_eq!(tel.visible_count, Some(3));
    state.analytics_sim.active_brush = None;

    // 6. Zero visible particles -> safe [0.0, 1.0] legend fallback.
    state.filters.species_visibility_mask = 0;
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 0);
    assert_eq!(counts.selected, 0);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(0.0, 1.0));
}
