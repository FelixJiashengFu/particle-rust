use std::sync::{mpsc, Mutex};
use std::time::{Duration, Instant};

use super::*;
use crate::analytics_worker::{execute_job, AnalyticsJob};
use crate::studio::input::step_once;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::UiLang;
use hive_core::{builtin_presets, init_particles};
use hive_gpu::{build_particle_snapshot, RawSnapshotReadback};

#[test]
fn inflight_full_snapshot_after_step_once_preserves_thermo_history_and_cached_snapshot() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let init = init_particles(state.sim.effective_config(), 11);
    let snap0 = build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        state.sim.effective_config(),
        0,
        0.0,
    );
    let backend = MockSimBackend::new(snap0.clone());
    let mut ctrl = AnalyticsController::new(&state, snap0, GpuStatsOut::default());

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
        if let AnalyticsJob::FullSnapshot { step: 5, .. } = &job {
            let _ = started_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        }
        execute_job(job)
    }));
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    // Advance via a normal async FullSnapshot to step 3 first so ThermoHistory has multiple points.
    backend.enqueue_async_snapshot(RawSnapshotReadback {
        buffer_generation: backend.current_buffer_generation(),
        step: 3,
        sim_time: 0.006,
        box_size: state.sim.effective_config().simulation.size,
        stats: GpuStatsOut::default(),
        particles: init.particles.clone(),
        aux: init.aux.clone(),
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cache.thermo_history.len() < 2 && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(ctrl.cache.thermo_history.len(), 2);

    // Enqueue an async FullSnapshot at step S = 5 and wait until it is in flight on the worker.
    backend.enqueue_async_snapshot(RawSnapshotReadback {
        buffer_generation: backend.current_buffer_generation(),
        step: 5,
        sim_time: 0.010,
        box_size: state.sim.effective_config().simulation.size,
        stats: GpuStatsOut::default(),
        particles: init.particles.clone(),
        aux: init.aux.clone(),
    });
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("step 5 FullSnapshot started");

    // Advance the simulation to step S + 1 = 6 via paused step_once while step 5 is still in flight.
    backend.step(5).expect("advance to step 5");
    step_once(&mut state, &backend, &mut ctrl);
    assert_eq!(ctrl.cached_snapshot.as_ref().map(|s| s.step), Some(6));
    let thermo_steps_before: Vec<u64> = ctrl
        .cache
        .thermo_history
        .points()
        .iter()
        .map(|p| p.step)
        .collect();
    assert_eq!(thermo_steps_before, vec![0, 3, 6]);

    // Release the stale step 5 FullSnapshot and drain worker results.
    release_tx.send(()).unwrap();
    while ctrl.worker.as_ref().unwrap().is_busy() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);

    assert_eq!(
        ctrl.cached_snapshot.as_ref().map(|s| s.step),
        Some(6),
        "stale step 5 FullSnapshot must not rewind cached_snapshot from step 6"
    );
    let thermo_steps_after: Vec<u64> = ctrl
        .cache
        .thermo_history
        .points()
        .iter()
        .map(|p| p.step)
        .collect();
    assert_eq!(
        thermo_steps_after,
        vec![0, 3, 6],
        "stale step 5 FullSnapshot must not wipe or alter ThermoHistory"
    );

    // Also verify a raw GPU readback with step <= last_committed_step (6) is discarded before
    // overwriting last_stats or submitting a FullSnapshot.
    let stats_before = ctrl.last_stats;
    backend.enqueue_async_snapshot(RawSnapshotReadback {
        buffer_generation: backend.current_buffer_generation(),
        step: 6,
        sim_time: 0.012,
        box_size: state.sim.effective_config().simulation.size,
        stats: GpuStatsOut {
            sum_v2: 999.0,
            sum_ke: 888.0,
            sum_pe: -777.0,
            sum_virial: 666.0,
        },
        particles: init.particles,
        aux: init.aux,
    });
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert_eq!(ctrl.last_stats.sum_v2, stats_before.sum_v2);
    assert_eq!(ctrl.last_stats.sum_ke, stats_before.sum_ke);
    assert_eq!(ctrl.last_stats.sum_pe, stats_before.sum_pe);
    assert_eq!(ctrl.last_stats.sum_virial, stats_before.sum_virial);
}

#[test]
fn reset_msd_discards_inflight_pre_reset_msd_point_and_records_post_reset_samples() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let mut init = init_particles(state.sim.effective_config(), 13);
    let snap0 = build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        state.sim.effective_config(),
        0,
        0.0,
    );
    let backend = MockSimBackend::new(snap0.clone());
    let mut ctrl = AnalyticsController::new(&state, snap0, GpuStatsOut::default());

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
        if let AnalyticsJob::FullSnapshot { step: 10, .. } = &job {
            let _ = started_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        }
        execute_job(job)
    }));
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    // Start a pre-reset FullSnapshot at step 10 (t = 0.10) with dx = 1.0 (MSD = 1.0).
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 1.0;
    }
    backend.enqueue_async_snapshot(RawSnapshotReadback {
        buffer_generation: backend.current_buffer_generation(),
        step: 10,
        sim_time: 0.10,
        box_size: state.sim.effective_config().simulation.size,
        stats: GpuStatsOut::default(),
        particles: init.particles.clone(),
        aux: init.aux.clone(),
    });
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("step 10 FullSnapshot started");

    // Click ResetMsd while step 10 is in flight.
    let epoch_before = backend.sim_epoch().expect("epoch");
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ResetMsd);
    assert_eq!(backend.sim_epoch().expect("epoch"), epoch_before);
    assert!(ctrl.cache.msd_tracker.history().is_empty());

    // Release the pre-reset step 10 job: its snapshot/thermo may commit, but its stale
    // pre-reset MsdPoint must be discarded.
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cached_snapshot.as_ref().map(|s| s.step) != Some(10) && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(ctrl.cached_snapshot.as_ref().map(|s| s.step), Some(10));
    assert!(
        ctrl.cache.msd_tracker.history().is_empty(),
        "pre-reset MsdPoint from in-flight job must be discarded after ResetMsd"
    );

    // Submit a post-reset FullSnapshot at step 20 (t = 0.20) with another +1.0 displacement.
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 1.0;
    }
    backend.enqueue_async_snapshot(RawSnapshotReadback {
        buffer_generation: backend.current_buffer_generation(),
        step: 20,
        sim_time: 0.20,
        box_size: state.sim.effective_config().simulation.size,
        stats: GpuStatsOut::default(),
        particles: init.particles,
        aux: init.aux,
    });
    while ctrl.cache.msd_tracker.history().is_empty() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    let msd_hist = ctrl.cache.msd_tracker.history();
    assert_eq!(msd_hist.len(), 1);
    assert!((msd_hist[0].time - 0.20).abs() < 1e-9);
    // Origin was snap0 (dx = 0) at ResetMsd, so at step 20 total dx = 2.0 -> MSD = 4.0.
    assert!(
        (msd_hist[0].msd - 4.0).abs() < 1e-4,
        "expected post-reset MSD 4.0, got {}",
        msd_hist[0].msd
    );
}

#[test]
fn compute_materials_remains_pending_and_completes_across_reset_msd_on_same_epoch() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 24, 5);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
        let _ = started_tx.send(());
        let _ = release_rx.lock().unwrap().recv();
        execute_job(job)
    }));
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    ctrl.cache.materials = None;
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    let pending_epoch = ctrl
        .cache
        .materials_pending
        .expect("materials_pending should be set");
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("materials job started");

    // ResetMsd on the same sim_epoch must not cancel or clear materials_pending.
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ResetMsd);
    assert_eq!(backend.sim_epoch().expect("epoch"), pending_epoch);
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert_eq!(
        ctrl.cache.materials_pending,
        Some(pending_epoch),
        "ResetMsd must keep ComputeMaterials pending on the same sim_epoch"
    );

    // Release the worker and verify ComputeMaterials finishes cleanly.
    release_tx.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(
        ctrl.cache.materials.is_some(),
        "ComputeMaterials must complete normally across ResetMsd"
    );
}
