use super::*;
use hive_analytics::config_from_trajectory_frame;
use hive_core::BoundaryMode;

fn make_snap(step: u64, n: usize) -> ParticleSnapshot {
    ParticleSnapshot {
        positions: vec![[step as f32, 0.0, 0.0]; n],
        velocities: vec![[0.0; 3]; n],
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        unwrapped_positions: vec![[step as f32, 0.0, 0.0]; n],
        types: vec![0; n],
        orig_ids: (0..n as u32).collect(),
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step,
        sim_time: step as f64 * 0.01,
        box_size: [50.0, 50.0, 50.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![1.5].into(),
    }
}

#[test]
fn ring_buffer_evicts_oldest_frames_when_exceeding_budget() {
    let single_bytes = estimate_snapshot_bytes(&make_snap(0, 100));
    // Allow roughly 3 frames in budget
    let budget = single_bytes * 3 + 64;
    let mut hist = SnapshotHistory::new(budget, 10);

    for s in 0..6 {
        hist.push(Arc::new(make_snap(s * 10, 100)));
    }

    assert!(hist.len() <= 3);
    assert!(hist.bytes_used() <= budget);
    assert_eq!(hist.current().unwrap().step, 50);
}

#[test]
fn stride_and_branch_truncation_work_cleanly() {
    let mut hist = SnapshotHistory::new(DEFAULT_HISTORY_MAX_BYTES, 20);
    assert!(hist.should_capture(0));
    hist.push(Arc::new(make_snap(0, 10)));
    assert!(!hist.should_capture(10));
    assert!(hist.should_capture(20));
    hist.push(Arc::new(make_snap(20, 10)));
    hist.push(Arc::new(make_snap(40, 10)));
    hist.push(Arc::new(make_snap(60, 10)));

    assert_eq!(hist.len(), 4);
    assert_eq!(hist.cursor(), 3);

    // Step back twice to step 20
    assert_eq!(hist.step_back().unwrap().step, 40);
    assert_eq!(hist.step_back().unwrap().step, 20);
    assert!(hist.can_step_back());
    assert!(hist.can_step_forward());

    // Branch from step 20
    hist.truncate_after_cursor();
    assert_eq!(hist.len(), 2);
    assert_eq!(hist.cursor(), 1);
    assert_eq!(hist.current().unwrap().step, 20);
    assert!(!hist.can_step_forward());

    // Zero stride disables live capture
    hist.set_stride(0);
    assert!(!hist.should_capture(1000));
}

#[test]
fn load_trajectory_starts_at_frame_zero_and_builds_valid_config() {
    let mut hist = SnapshotHistory::default();
    hist.load_trajectory(vec![
        Arc::new(make_snap(0, 5)),
        Arc::new(make_snap(10, 5)),
        Arc::new(make_snap(20, 5)),
    ]);
    assert_eq!(hist.len(), 3);
    assert_eq!(hist.cursor(), 0);
    assert!(hist.is_loaded_from_file());
    assert_eq!(hist.current().unwrap().step, 0);
    assert_eq!(hist.step_forward().unwrap().step, 10);

    let cur = hist.current().unwrap();
    let cfg = config_from_trajectory_frame(&cur, "test.xyz".into());
    assert_eq!(cfg.simulation.count, 5);
    assert!(cfg.simulation.three_dimensions);
    assert_eq!(cfg.particles.len(), 1);
}

#[test]
fn nearest_frame_for_time_picks_closest_buffered_frame() {
    let mut hist = SnapshotHistory::default();
    assert_eq!(hist.nearest_frame_for_time(0.5), None);

    // sim_time values: 0.0, 0.1, 0.25, 0.6
    for step in [0, 10, 25, 60] {
        hist.push(Arc::new(make_snap(step, 4)));
    }

    assert_eq!(hist.nearest_frame_for_time(f64::NAN), None);
    assert_eq!(hist.nearest_frame_for_time(f64::INFINITY), None);
    assert_eq!(hist.nearest_frame_for_time(-1.0), Some(0));
    assert_eq!(hist.nearest_frame_for_time(0.0), Some(0));
    assert_eq!(hist.nearest_frame_for_time(0.09), Some(1));
    assert_eq!(hist.nearest_frame_for_time(0.18), Some(2));
    assert_eq!(hist.nearest_frame_for_time(0.45), Some(3));
    assert_eq!(hist.nearest_frame_for_time(99.0), Some(3));
}

#[test]
fn set_max_bytes_immediately_evicts_excess_frames() {
    let single_bytes = estimate_snapshot_bytes(&make_snap(0, 100));
    let mut hist = SnapshotHistory::new(single_bytes * 6, 10);
    for s in 0..5 {
        hist.push(Arc::new(make_snap(s * 10, 100)));
    }
    assert_eq!(hist.len(), 5);

    let smaller = single_bytes * 2 + 64;
    hist.set_max_bytes(smaller);
    assert!(hist.len() <= 2);
    assert!(hist.bytes_used() <= smaller);
    assert_eq!(hist.max_bytes(), smaller);
}

#[test]
fn load_trajectory_enforces_max_bytes_budget() {
    let single_bytes = estimate_snapshot_bytes(&make_snap(0, 100));
    let budget = single_bytes * 2 + 64;
    let mut hist = SnapshotHistory::new(budget, 10);

    let frames = (0..6).map(|s| Arc::new(make_snap(s * 10, 100)));
    hist.load_trajectory(frames);

    assert_eq!(hist.len(), 2);
    assert!(hist.bytes_used() <= hist.max_bytes());
    assert_eq!(hist.cursor(), 0);
    assert_eq!(hist.current().unwrap().step, 0);

    // Even a single frame larger than max_bytes must not exceed the budget.
    let mut tiny_hist = SnapshotHistory::new(1024, 10);
    tiny_hist.load_trajectory([Arc::new(make_snap(0, 100))]);
    assert_eq!(tiny_hist.len(), 0);
    assert!(tiny_hist.bytes_used() <= tiny_hist.max_bytes());
}

#[test]
fn read_accessors_and_frames_vec_share_arc_pointers() {
    let mut hist = SnapshotHistory::default();
    let f0 = Arc::new(make_snap(0, 16));
    let f1 = Arc::new(make_snap(50, 16));
    let f2 = Arc::new(make_snap(100, 16));
    hist.push(Arc::clone(&f0));
    hist.push(Arc::clone(&f1));
    hist.push(Arc::clone(&f2));

    assert!(Arc::ptr_eq(&hist.current().unwrap(), &f2));
    assert_eq!(hist.cursor(), 2);
    assert!(Arc::ptr_eq(&hist.frame_at(0).unwrap(), &f0));
    assert!(Arc::ptr_eq(&hist.frame_at(1).unwrap(), &f1));
    assert!(Arc::ptr_eq(&hist.frame_at(2).unwrap(), &f2));
    assert!(hist.frame_at(3).is_none());
    assert_eq!(hist.cursor(), 2, "frame_at must not mutate cursor");
    assert!(Arc::ptr_eq(&hist.step_back().unwrap(), &f1));
    assert!(Arc::ptr_eq(&hist.step_back().unwrap(), &f0));
    assert!(Arc::ptr_eq(&hist.step_forward().unwrap(), &f1));
    assert!(Arc::ptr_eq(&hist.set_cursor(2).unwrap(), &f2));
    assert!(Arc::ptr_eq(&hist.set_cursor(0).unwrap(), &f0));

    let exported = hist.frames_vec();
    assert_eq!(exported.len(), 3);
    assert!(Arc::ptr_eq(&exported[0], &f0));
    assert!(Arc::ptr_eq(&exported[1], &f1));
    assert!(Arc::ptr_eq(&exported[2], &f2));
}

#[test]
#[ignore = "manual release benchmark for SnapshotHistory on 100k particles and 40 frames"]
fn bench_snapshot_history_replay_and_export() {
    use std::hint::black_box;
    use std::time::Instant;

    const N_PARTICLES: usize = 100_000;
    const N_FRAMES: usize = 40;
    const REPLAY_STEPS: usize = 30;

    let mut hist = SnapshotHistory::default();
    for i in 0..N_FRAMES as u64 {
        hist.push(Arc::new(make_snap(i * 50, N_PARTICLES)));
    }
    assert_eq!(hist.len(), N_FRAMES);
    assert!(hist.set_cursor(0).is_some());

    let t_replay = Instant::now();
    for _ in 0..REPLAY_STEPS {
        let snap = hist.step_forward().unwrap();
        black_box(snap);
    }
    let replay_elapsed = t_replay.elapsed();

    let t_export = Instant::now();
    let exported = hist.frames_vec();
    black_box(&exported);
    let export_elapsed = t_export.elapsed();

    eprintln!(
        "[BENCH] particles={N_PARTICLES} frames={N_FRAMES} | \
         30 replay steps: {:?} ({:.3} us/step) | \
         frames_vec({}): {:?}",
        replay_elapsed,
        replay_elapsed.as_secs_f64() * 1e6 / REPLAY_STEPS as f64,
        exported.len(),
        export_elapsed
    );
}
