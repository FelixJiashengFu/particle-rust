//! Replay trail ring-buffer packing and caching from [`SnapshotHistory`].

use std::sync::Arc;

use hive_gpu::{
    TrailMetaGpu, TrailReplaySeed, TrailSeedKey, MAX_TRAIL_PARTICLES, TRAIL_RING_SLOTS,
};

use crate::app_state::StudioState;
use crate::history::SnapshotHistory;

/// Packs the trailing replay window `[cursor + 1 - trail_len ..= cursor]` from `history`
/// into GPU trail ring-buffer layout (`TrailMetaGpu` + `TRAIL_RING_SLOTS` positions per `orig_id`).
///
/// Returns `None` when the history is empty or the active replay frame has 0 or more than
/// [`MAX_TRAIL_PARTICLES`] particles.
pub fn build_replay_trail_seed(
    history: &SnapshotHistory,
    trail_length: u32,
) -> Option<TrailReplaySeed> {
    let cur = history.current()?;
    let cur_n = cur.positions.len();
    if cur_n == 0 || cur_n > MAX_TRAIL_PARTICLES as usize {
        return None;
    }

    let trail_len = trail_length.clamp(2, TRAIL_RING_SLOTS);
    let mut needed_cap = cur_n as u32;
    for snap in history.trail_window(trail_len as usize) {
        needed_cap = needed_cap.max(snap.positions.len() as u32);
        if let Some(&max_oid) = snap.orig_ids.iter().max() {
            needed_cap = needed_cap.max(max_oid.saturating_add(1));
        }
    }
    let capacity = needed_cap.clamp(1, MAX_TRAIL_PARTICLES);
    let cap_usize = capacity as usize;
    let ring = TRAIL_RING_SLOTS as usize;

    let mut meta = vec![TrailMetaGpu::default(); cap_usize];
    let mut positions = vec![[0.0f32; 4]; cap_usize * ring];

    for snap in history.trail_window(trail_len as usize) {
        for (i, &pos) in snap.positions.iter().enumerate() {
            let oid = snap.orig_ids.get(i).copied().unwrap_or(i as u32);
            if oid >= capacity {
                continue;
            }
            let base = (oid as usize) * ring;
            let m = &mut meta[oid as usize];
            if m.count > 0 {
                let last_slot = ((m.head + TRAIL_RING_SLOTS - 1) % TRAIL_RING_SLOTS) as usize;
                let last = positions[base + last_slot];
                if [last[0], last[1], last[2]] == pos {
                    continue;
                }
            }
            let write_slot = (m.head % TRAIL_RING_SLOTS) as usize;
            positions[base + write_slot] = [pos[0], pos[1], pos[2], 1.0];
            m.head = ((write_slot as u32) + 1) % TRAIL_RING_SLOTS;
            m.count = (m.count + 1).min(TRAIL_RING_SLOTS);
        }
    }

    Some(TrailReplaySeed {
        key: TrailSeedKey {
            history_revision: history.revision(),
            cursor: history.cursor(),
            trail_length: trail_len,
        },
        capacity,
        meta,
        positions,
    })
}

/// Caches the packed replay [`TrailReplaySeed`] keyed by `(history_revision, cursor, trail_length)`
/// so static camera orbits never re-pack or re-upload trail buffers.
#[derive(Default)]
pub struct ReplayTrailSeedCache {
    cached: Option<Arc<TrailReplaySeed>>,
}

impl ReplayTrailSeedCache {
    pub fn resolve(
        &mut self,
        state: &StudioState,
        history: &SnapshotHistory,
    ) -> Option<Arc<TrailReplaySeed>> {
        if !state.sim.is_replaying() || !state.visuals.show_trails {
            self.cached = None;
            return None;
        }
        let trail_len = state.visuals.trail_length.clamp(2, TRAIL_RING_SLOTS);
        let key = TrailSeedKey {
            history_revision: history.revision(),
            cursor: history.cursor(),
            trail_length: trail_len,
        };
        if let Some(cached) = &self.cached {
            if cached.key == key {
                return Some(Arc::clone(cached));
            }
        }
        let built = build_replay_trail_seed(history, trail_len).map(Arc::new);
        self.cached = built.clone();
        built
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::analytics_controller::AnalyticsController;
    use crate::studio::replay::{seek_to_frame, step_back, step_forward};
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::studio::sim_backend::SimulationBackend;
    use crate::ui::i18n::UiLang;
    use hive_core::{BoundaryMode, ParticleSnapshot};
    use hive_gpu::{Camera3D, GpuSimulation, SceneBackground, SceneRenderer, VisualOptions};

    fn make_moving_snap(step: u64, x: f32) -> ParticleSnapshot {
        ParticleSnapshot {
            positions: vec![[x, 20.0, 0.0]],
            velocities: vec![[4.0, 0.0, 0.0]],
            forces: vec![[0.0; 3]],
            potential_energies: vec![0.0],
            unwrapped_positions: vec![[x, 20.0, 0.0]],
            types: vec![0],
            orig_ids: vec![0],
            local_counts: vec![0.0],
            cluster_ids: None,
            step,
            sim_time: step as f64 * 0.1,
            box_size: [40.0, 40.0, 40.0],
            is_3d: false,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["A".into()].into(),
            species_masses: vec![1.0].into(),
            species_radii: vec![0.25].into(),
        }
    }

    fn replay_test_yaml() -> &'static str {
        r#"
simulation:
  count: 1
  minGridSize: 10.0
  dT: 0.1
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "ff3333", radius: 0.25, distribution: 1 }
"#
    }

    #[test]
    fn replay_step_back_forward_and_scrub_seed_trails_from_history() {
        let mut state =
            StudioState::from_yaml(replay_test_yaml(), None, None, 1, UiLang::En).unwrap();
        let snap0 = make_moving_snap(0, 4.0);
        let sim = MockSimBackend::new(snap0.clone());
        let mut analytics = AnalyticsController::new(&state, snap0, Default::default());
        for i in 1..6u64 {
            analytics
                .history
                .push(Arc::new(make_moving_snap(i * 10, 4.0 + i as f32 * 4.0)));
        }
        sim.step(50).unwrap();
        state.visuals.show_trails = true;
        state.visuals.trail_length = 4;

        let mut cache = ReplayTrailSeedCache::default();
        assert!(cache.resolve(&state, &analytics.history).is_none());

        // Step back from cursor 5 -> cursor 4: window is frames [1, 2, 3, 4] (x = 8, 12, 16, 20).
        step_back(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 4);
        let seed_back = cache
            .resolve(&state, &analytics.history)
            .expect("seed after step_back");
        assert_eq!(seed_back.meta[0].count, 4);
        assert_eq!(seed_back.meta[0].head, 4);
        let xs: Vec<f32> = (0..4).map(|s| seed_back.positions[s][0]).collect();
        assert_eq!(xs, vec![8.0, 12.0, 16.0, 20.0]);

        // Re-resolving with unchanged key returns the same Arc without rebuilding.
        let seed_cached = cache.resolve(&state, &analytics.history).unwrap();
        assert!(Arc::ptr_eq(&seed_back, &seed_cached));

        // Step forward to cursor 5: window is frames [2, 3, 4, 5] (x = 12, 16, 20, 24).
        step_forward(&mut state, &sim, &mut analytics);
        assert_eq!(analytics.history.cursor(), 5);
        let seed_fwd = cache
            .resolve(&state, &analytics.history)
            .expect("seed after step_forward");
        assert!(!Arc::ptr_eq(&seed_back, &seed_fwd));
        let xs_fwd: Vec<f32> = (0..4).map(|s| seed_fwd.positions[s][0]).collect();
        assert_eq!(xs_fwd, vec![12.0, 16.0, 20.0, 24.0]);

        // Scrub to cursor 2: window is frames [0, 1, 2] (x = 4, 8, 12).
        seek_to_frame(&mut state, &sim, &mut analytics, 2);
        let seed_scrub = cache
            .resolve(&state, &analytics.history)
            .expect("seed after seek_to_frame");
        assert_eq!(seed_scrub.meta[0].count, 3);
        let xs_scrub: Vec<f32> = (0..3).map(|s| seed_scrub.positions[s][0]).collect();
        assert_eq!(xs_scrub, vec![4.0, 8.0, 12.0]);

        // Changing trail_length invalidates cache key.
        state.visuals.trail_length = 2;
        let seed_short = cache
            .resolve(&state, &analytics.history)
            .expect("seed after trail_length change");
        assert_eq!(seed_short.meta[0].count, 2);
        let xs_short: Vec<f32> = (0..2).map(|s| seed_short.positions[s][0]).collect();
        assert_eq!(xs_short, vec![8.0, 12.0]);
    }

    #[test]
    fn replay_gpu_integration_renders_seeded_trails_on_first_frame() {
        let cfg = hive_core::ValidatedConfig::try_from(
            hive_core::parse_yaml_config(replay_test_yaml()).expect("yaml"),
        )
        .expect("validated");
        let Ok(mut gpu) = GpuSimulation::new_headless(&cfg, 42) else {
            eprintln!("Skipping replay GPU trail integration test: no wgpu adapter available");
            return;
        };
        let device = gpu.device().clone();
        let mut renderer = SceneRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let mut ref_renderer = SceneRenderer::new(&device, wgpu::TextureFormat::Rgba8Unorm);
        let camera = Camera3D::for_box([40.0, 40.0, 0.0], false);
        let visual = VisualOptions {
            show_trails: true,
            trail_length: 16,
            show_box: false,
            show_grid: false,
            background: SceneBackground::Solid,
            background_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        };
        let no_trails = VisualOptions {
            show_trails: false,
            ..visual
        };

        let mut history = SnapshotHistory::default();
        for i in 0..6u64 {
            history.push(Arc::new(make_moving_snap(i * 10, 5.0 + i as f32 * 4.0)));
        }

        // Scrub to frame 4, upload snapshot, and seed trails -> first frame shows multi-segment trail.
        let snap = history.set_cursor(4).expect("cursor 4");
        gpu.upload_snapshot(&snap).expect("upload_snapshot");
        let seed = build_replay_trail_seed(&history, visual.trail_length).expect("seed");
        let with_trails = renderer
            .render_to_rgba_with_trail_seed(&mut gpu, &camera, &visual, 256, 256, Some(&seed))
            .expect("first replay render");
        let without_trails = ref_renderer
            .render_to_rgba(&mut gpu, &camera, &no_trails, 256, 256)
            .expect("ref render");
        let diff_pixels = with_trails
            .as_chunks::<4>()
            .0
            .iter()
            .zip(without_trails.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            diff_pixels > 20,
            "expected > 20 replay trail pixels on first frame, got {diff_pixels}"
        );
        assert_eq!(renderer.frame_stats().trail_seed_upload_count, 1);

        // Step backward to frame 3 and verify trails still render immediately on the first frame.
        let snap_prev = history.step_back().expect("step_back");
        gpu.upload_snapshot(&snap_prev).expect("upload prev");
        let seed_prev = build_replay_trail_seed(&history, visual.trail_length).expect("seed prev");
        let prev_with = renderer
            .render_to_rgba_with_trail_seed(&mut gpu, &camera, &visual, 256, 256, Some(&seed_prev))
            .expect("step_back render");
        let prev_ref = ref_renderer
            .render_to_rgba(&mut gpu, &camera, &no_trails, 256, 256)
            .expect("step_back ref");
        let prev_diff = prev_with
            .as_chunks::<4>()
            .0
            .iter()
            .zip(prev_ref.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            prev_diff > 15,
            "expected > 15 trail pixels after step_back, got {prev_diff}"
        );
        assert_eq!(renderer.frame_stats().trail_seed_upload_count, 2);
    }
}
