//! Bounded in-memory snapshot ring buffer and trajectory playback helpers.

use std::collections::VecDeque;
use std::sync::Arc;

use hive_core::{
    BoxSize, ParticleDef, ParticleSnapshot, SimSettings, SimulationConfig, SpeciesSpec,
    ThermostatMode,
};

/// Default memory budget for the snapshot ring buffer (256 MB).
pub const DEFAULT_HISTORY_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Default live capture stride (capture one snapshot every N simulation steps).
pub const DEFAULT_CAPTURE_STRIDE: u64 = 50;

/// Active timeline mode of the Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlaybackMode {
    /// Simulation is advancing (or paused) at the live tip.
    #[default]
    Live,
    /// User is scrubbing a historical frame or replaying a loaded `.xyz` trajectory.
    Replay,
}

/// Estimates the heap + struct memory footprint (in bytes) of a `ParticleSnapshot`.
pub fn estimate_snapshot_bytes(snap: &ParticleSnapshot) -> usize {
    let n = snap.positions.len();
    let per_particle = std::mem::size_of::<[f32; 3]>() * 4 // positions, velocities, forces, unwrapped
        + std::mem::size_of::<f32>() * 2 // potential_energies, local_counts
        + std::mem::size_of::<u32>() * 2; // types, orig_ids
    let cluster_bytes = snap
        .cluster_ids
        .as_ref()
        .map_or(0, |c| c.len() * std::mem::size_of::<u32>());
    let species_bytes: usize = snap
        .species_names
        .iter()
        .map(|s| s.capacity())
        .sum::<usize>()
        + snap.species_masses.len() * std::mem::size_of::<f32>()
        + snap.species_radii.len() * std::mem::size_of::<f32>();
    std::mem::size_of::<ParticleSnapshot>() + n * per_particle + cluster_bytes + species_bytes
}

/// Bounded in-memory ring buffer of `ParticleSnapshot` frames for live rewind and trajectory replay.
pub struct SnapshotHistory {
    frames: VecDeque<Arc<ParticleSnapshot>>,
    frame_bytes: VecDeque<usize>,
    cursor: usize,
    max_bytes: usize,
    current_bytes: usize,
    stride: u64,
    last_captured_step: Option<u64>,
    loaded_from_file: bool,
}

impl Default for SnapshotHistory {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY_MAX_BYTES, DEFAULT_CAPTURE_STRIDE)
    }
}

impl SnapshotHistory {
    pub fn new(max_bytes: usize, stride: u64) -> Self {
        Self {
            frames: VecDeque::new(),
            frame_bytes: VecDeque::new(),
            cursor: 0,
            max_bytes: max_bytes.max(1024),
            current_bytes: 0,
            stride,
            last_captured_step: None,
            loaded_from_file: false,
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn bytes_used(&self) -> usize {
        self.current_bytes
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn stride(&self) -> u64 {
        self.stride
    }

    pub fn set_stride(&mut self, stride: u64) {
        self.stride = stride;
    }

    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes.max(1024);
        self.evict_to_budget();
    }

    #[allow(dead_code)]
    pub fn is_loaded_from_file(&self) -> bool {
        self.loaded_from_file
    }

    pub fn current(&self) -> Option<Arc<ParticleSnapshot>> {
        self.frames.get(self.cursor).map(Arc::clone)
    }

    pub fn last_step(&self) -> Option<u64> {
        self.frames.back().map(|f| f.step)
    }

    pub fn frames_vec(&self) -> Vec<Arc<ParticleSnapshot>> {
        self.frames.iter().map(Arc::clone).collect()
    }

    /// Returns `true` when live capture is enabled (`stride > 0`) and `step` has advanced
    /// by at least `stride` steps since the last captured frame.
    pub fn should_capture(&self, step: u64) -> bool {
        if self.stride == 0 {
            return false;
        }
        match self.last_captured_step {
            None => true,
            Some(prev) => step >= prev.saturating_add(self.stride),
        }
    }

    /// Appends a live snapshot to the ring buffer, evicting oldest frames if `max_bytes` is exceeded.
    pub fn push(&mut self, snap: Arc<ParticleSnapshot>) {
        let bytes = estimate_snapshot_bytes(&snap);
        let step = snap.step;
        self.frames.push_back(snap);
        self.frame_bytes.push_back(bytes);
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.last_captured_step = Some(step);
        self.evict_to_budget();
        self.cursor = self.frames.len().saturating_sub(1);
    }

    fn evict_to_budget(&mut self) {
        while self.frames.len() > 1 && self.current_bytes > self.max_bytes {
            self.frames.pop_front();
            if let Some(b) = self.frame_bytes.pop_front() {
                self.current_bytes = self.current_bytes.saturating_sub(b);
            }
            self.cursor = self.cursor.saturating_sub(1);
        }
    }

    /// Replaces the buffer with frames parsed from an external trajectory file and positions the cursor at frame 0.
    pub fn load_trajectory(&mut self, frames: impl IntoIterator<Item = Arc<ParticleSnapshot>>) {
        self.clear();
        self.loaded_from_file = true;
        for snap in frames {
            let bytes = estimate_snapshot_bytes(&snap);
            self.frames.push_back(snap);
            self.frame_bytes.push_back(bytes);
            self.current_bytes = self.current_bytes.saturating_add(bytes);
        }
        self.cursor = 0;
        self.last_captured_step = self.frames.back().map(|f| f.step);
    }

    /// Clears all buffered snapshots and resets the cursor.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.frame_bytes.clear();
        self.cursor = 0;
        self.current_bytes = 0;
        self.last_captured_step = None;
        self.loaded_from_file = false;
    }

    /// Discards all frames strictly after `self.cursor` (used when branching live from a historical frame).
    pub fn truncate_after_cursor(&mut self) {
        if self.frames.is_empty() {
            return;
        }
        let keep = (self.cursor + 1).min(self.frames.len());
        while self.frames.len() > keep {
            self.frames.pop_back();
            if let Some(b) = self.frame_bytes.pop_back() {
                self.current_bytes = self.current_bytes.saturating_sub(b);
            }
        }
        self.cursor = self.frames.len().saturating_sub(1);
        self.last_captured_step = self.frames.back().map(|f| f.step);
        self.loaded_from_file = false;
    }

    pub fn can_step_back(&self) -> bool {
        self.cursor > 0 && !self.frames.is_empty()
    }

    pub fn can_step_forward(&self) -> bool {
        !self.frames.is_empty() && self.cursor + 1 < self.frames.len()
    }

    pub fn set_cursor(&mut self, idx: usize) -> Option<Arc<ParticleSnapshot>> {
        if self.frames.is_empty() {
            return None;
        }
        self.cursor = idx.min(self.frames.len() - 1);
        self.frames.get(self.cursor).map(Arc::clone)
    }

    pub fn step_back(&mut self) -> Option<Arc<ParticleSnapshot>> {
        if self.can_step_back() {
            self.cursor -= 1;
            self.frames.get(self.cursor).map(Arc::clone)
        } else {
            None
        }
    }

    pub fn step_forward(&mut self) -> Option<Arc<ParticleSnapshot>> {
        if self.can_step_forward() {
            self.cursor += 1;
            self.frames.get(self.cursor).map(Arc::clone)
        } else {
            None
        }
    }

    /// Returns the index of the buffered frame whose `sim_time` is closest to `target_time`.
    pub fn nearest_frame_for_time(&self, target_time: f64) -> Option<usize> {
        if self.frames.is_empty() || !target_time.is_finite() {
            return None;
        }
        let mut best: Option<(usize, f64)> = None;
        for (idx, frame) in self.frames.iter().enumerate() {
            if !frame.sim_time.is_finite() {
                continue;
            }
            let dist = (frame.sim_time - target_time).abs();
            if best.is_none_or(|(_, best_dist)| dist < best_dist) {
                best = Some((idx, dist));
            }
        }
        best.map(|(idx, _)| idx)
    }
}

const TRAJECTORY_SPECIES_PALETTE: &[&str] = &[
    "4da6ff", "ff6b6b", "51cf66", "ffd43b", "cc5de8", "22b8cf", "ff922b", "94d82d",
];

/// Builds a safe, renderable `SimulationConfig` from the first frame of an Extended XYZ trajectory.
pub fn config_from_trajectory_frame(frame: &ParticleSnapshot, name: String) -> SimulationConfig {
    let is_3d = frame.is_3d;
    let width = frame.box_size[0].max(1.0);
    let height = frame.box_size[1].max(1.0);
    let depth = if is_3d {
        frame.box_size[2].max(1.0)
    } else {
        1.0
    };

    // Choose a grid size that keeps cell count well within MAX_GRID_CELLS for any box scale.
    let max_dim = if is_3d {
        width.max(height).max(depth)
    } else {
        width.max(height)
    };
    let min_grid_size = (max_dim / 32.0).max(2.0);

    let species_names: Vec<String> = if frame.species_names.is_empty() {
        vec!["A".to_string()]
    } else {
        frame.species_names.clone()
    };

    let particles: Vec<SpeciesSpec> = species_names
        .iter()
        .enumerate()
        .map(|(i, sp)| {
            let color =
                TRAJECTORY_SPECIES_PALETTE[i % TRAJECTORY_SPECIES_PALETTE.len()].to_string();
            let radius = frame.species_radii.get(i).copied().unwrap_or(1.5).max(0.2);
            let mass = frame
                .species_masses
                .get(i)
                .copied()
                .unwrap_or(1.0)
                .max(1e-3);
            SpeciesSpec {
                name: sp.clone(),
                def: ParticleDef {
                    color,
                    radius,
                    distribution: 1.0,
                    mass,
                    charge: 0.0,
                    convert_to: None,
                },
            }
        })
        .collect();

    SimulationConfig {
        name,
        description: "Loaded Extended XYZ trajectory".to_string(),
        simulation: SimSettings {
            count: frame.len() as u32,
            min_grid_size,
            three_dimensions: is_3d,
            size: BoxSize {
                width,
                height,
                depth,
            },
            boundary: frame.boundary,
            thermostat: ThermostatMode::None,
            ..SimSettings::default()
        },
        particles,
        ..SimulationConfig::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            species_names: vec!["A".into()],
            species_masses: vec![1.0],
            species_radii: vec![1.5],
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
    fn read_accessors_and_frames_vec_share_arc_pointers() {
        let mut hist = SnapshotHistory::default();
        let f0 = Arc::new(make_snap(0, 16));
        let f1 = Arc::new(make_snap(50, 16));
        let f2 = Arc::new(make_snap(100, 16));
        hist.push(Arc::clone(&f0));
        hist.push(Arc::clone(&f1));
        hist.push(Arc::clone(&f2));

        assert!(Arc::ptr_eq(&hist.current().unwrap(), &f2));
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
}
