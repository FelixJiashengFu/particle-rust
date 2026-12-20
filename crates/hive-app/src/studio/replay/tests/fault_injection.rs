use super::*;

fn seed_history_with_analytics(
    state: &StudioState,
    sim: &MockSimBackend,
    analytics: &mut AnalyticsController,
    count: u64,
) {
    let cfg = state.sim.effective_config().clone();
    analytics.history.clear();
    analytics.cache.order_history.clear();
    for i in 0..count {
        let mut snap = MockSimBackend::snapshot_for_config(&cfg, 12, i * 50);
        snap.sim_time = i as f64;
        let snap = Arc::new(snap);
        analytics.history.push(Arc::clone(&snap));
        let ord = hive_analytics::OrderMetrics {
            psi6_global: 0.2 + 0.1 * i as f32,
            per_particle_psi6: vec![0.2 + 0.1 * i as f32; snap.len()],
            ..Default::default()
        };
        analytics.cache.set_order_precomputed(
            ord,
            snap.orig_ids.clone(),
            snap.sim_time,
            snap.is_3d,
            true,
        );
    }
    sim.step(((count - 1) * 50) as u32).unwrap();
}

#[test]
fn return_to_live_telemetry_lock_error_preserves_history_caches_and_replay_mode() {
    let (mut state, sim, mut analytics) = setup();
    seed_history_with_analytics(&state, &sim, &mut analytics, 5);
    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    let thermo_len = analytics.cache.thermo_history.len();
    let order_len = analytics.cache.order_history.len();

    sim.set_poisoned(true);
    return_to_live(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert!(state.sim.paused);
    assert_eq!(analytics.history.len(), 5, "future frames must stay intact");
    assert_eq!(analytics.history.cursor(), 2);
    assert_eq!(analytics.cache.thermo_history.len(), thermo_len);
    assert_eq!(analytics.cache.order_history.len(), order_len);
    assert!(state.runtime.has_gpu_fault());
}

#[test]
fn return_to_live_upload_failure_preserves_history_caches_and_replay_mode() {
    let (mut state, sim, mut analytics) = setup();
    seed_history_with_analytics(&state, &sim, &mut analytics, 5);
    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    // Advance GPU past the cursor frame so return_to_live must re-upload.
    sim.step(10).unwrap();
    let order_len = analytics.cache.order_history.len();

    sim.set_upload_fails(true);
    return_to_live(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert!(state.sim.paused);
    assert_eq!(analytics.history.len(), 5, "future frames must stay intact");
    assert_eq!(analytics.history.cursor(), 2);
    assert_eq!(analytics.cache.order_history.len(), order_len);
    assert!(state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));
}

#[test]
fn return_to_live_sim_epoch_lock_error_stays_in_replay_with_history_intact() {
    // Case 1: GPU already holds the cursor frame, then sim_epoch fails.
    let (mut state, sim, mut analytics) = setup();
    seed_history_with_analytics(&state, &sim, &mut analytics, 5);
    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    let order_len = analytics.cache.order_history.len();

    sim.set_sim_epoch_fails(true);
    return_to_live(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert!(state.sim.paused);
    assert_eq!(analytics.history.len(), 5);
    assert_eq!(analytics.history.cursor(), 2);
    assert_eq!(analytics.cache.order_history.len(), order_len);
    assert!(state.runtime.has_gpu_fault());

    // Case 2: GPU is out of sync, upload succeeds, then sim_epoch fails.
    let (mut state, sim, mut analytics) = setup();
    seed_history_with_analytics(&state, &sim, &mut analytics, 5);
    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    sim.step(10).unwrap();
    let order_len = analytics.cache.order_history.len();

    sim.set_sim_epoch_fails(true);
    return_to_live(&mut state, &sim, &mut analytics);

    assert_eq!(sim.step_count().unwrap(), 100, "GPU holds cursor frame");
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert!(state.sim.paused);
    assert_eq!(analytics.history.len(), 5);
    assert_eq!(analytics.history.cursor(), 2);
    assert_eq!(analytics.cache.order_history.len(), order_len);
    assert!(state.runtime.has_gpu_fault());
}

#[test]
fn step_back_upload_failure_preserves_cursor_and_playback_mode() {
    let (mut state, sim, mut analytics) = setup();
    push_frames(&state, &sim, &mut analytics, 4);
    let cached_step = analytics.cached_snapshot.as_ref().unwrap().step;

    // From Live mode: failed upload keeps Live mode and cursor at tip.
    sim.set_upload_fails(true);
    step_back(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
    assert_eq!(analytics.history.cursor(), 3);
    assert_eq!(
        analytics.cached_snapshot.as_ref().unwrap().step,
        cached_step
    );
    assert!(state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));

    // From Replay mode: failed upload keeps Replay mode and current cursor.
    sim.set_upload_fails(false);
    step_back(&mut state, &sim, &mut analytics);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert_eq!(analytics.history.cursor(), 2);

    sim.set_upload_fails(true);
    step_back(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert_eq!(analytics.history.cursor(), 2);
    assert_eq!(analytics.cached_snapshot.as_ref().unwrap().step, 100);
}

#[test]
fn step_forward_upload_failure_preserves_cursor_and_cached_snapshot() {
    let (mut state, sim, mut analytics) = setup();
    push_frames(&state, &sim, &mut analytics, 4);
    seek_to_frame(&mut state, &sim, &mut analytics, 1);

    sim.set_upload_fails(true);
    step_forward(&mut state, &sim, &mut analytics);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert_eq!(analytics.history.cursor(), 1);
    assert_eq!(analytics.cached_snapshot.as_ref().unwrap().step, 50);
    assert!(state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));
}

#[test]
fn seek_to_frame_upload_failure_preserves_cursor_and_playback_mode() {
    let (mut state, sim, mut analytics) = setup();
    push_frames(&state, &sim, &mut analytics, 4);

    // From Live mode: failed upload keeps Live mode and cursor at tip.
    sim.set_upload_fails(true);
    seek_to_frame(&mut state, &sim, &mut analytics, 1);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
    assert_eq!(analytics.history.cursor(), 3);

    // From Replay mode: failed upload keeps Replay mode and previous cursor.
    sim.set_upload_fails(false);
    seek_to_frame(&mut state, &sim, &mut analytics, 1);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert_eq!(analytics.history.cursor(), 1);

    sim.set_upload_fails(true);
    seek_to_frame(&mut state, &sim, &mut analytics, 3);

    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
    assert_eq!(analytics.history.cursor(), 1);
    assert_eq!(analytics.cached_snapshot.as_ref().unwrap().step, 50);
}

#[test]
fn tick_replay_upload_failure_pauses_and_preserves_cursor() {
    let (mut state, sim, mut analytics) = setup();
    push_frames(&state, &sim, &mut analytics, 3);
    seek_to_frame(&mut state, &sim, &mut analytics, 0);
    state.sim.paused = false;

    // Failure on normal forward advance pauses replay and preserves cursor 0.
    sim.set_upload_fails(true);
    analytics.last_replay_tick = Instant::now() - REPLAY_TICK;
    tick_replay(&mut state, &sim, &mut analytics);

    assert_eq!(analytics.history.cursor(), 0);
    assert!(state.sim.paused, "upload failure must pause replay");
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);

    // Failure on loop wrap to frame 0 pauses replay and preserves final cursor.
    sim.set_upload_fails(false);
    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    state.sim.paused = false;
    state.sim.replay_loop = true;

    sim.set_upload_fails(true);
    analytics.last_replay_tick = Instant::now() - REPLAY_TICK;
    tick_replay(&mut state, &sim, &mut analytics);

    assert_eq!(analytics.history.cursor(), 2);
    assert!(state.sim.paused, "loop upload failure must pause replay");
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
}

#[test]
fn toggle_play_keeps_replay_paused_when_restart_upload_fails() {
    let (mut state, sim, mut analytics) = setup();
    push_frames(&state, &sim, &mut analytics, 3);
    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    assert!(state.sim.paused);

    sim.set_upload_fails(true);
    toggle_play(&mut state, &sim, &mut analytics);

    assert!(
        state.sim.paused,
        "failed restart upload must keep replay paused"
    );
    assert_eq!(analytics.history.cursor(), 2);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
}
