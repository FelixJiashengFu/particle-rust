//! Bounded in-memory snapshot ring buffer and trajectory playback helpers.

use std::collections::VecDeque;
use std::sync::Arc;

use hive_core::ParticleSnapshot;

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
    initial_frame: Option<Arc<ParticleSnapshot>>,
    cursor: usize,
    max_bytes: usize,
    current_bytes: usize,
    stride: u64,
    last_captured_step: Option<u64>,
    loaded_from_file: bool,
    revision: u64,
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
            initial_frame: None,
            cursor: 0,
            max_bytes: max_bytes.max(1024),
            current_bytes: 0,
            stride,
            last_captured_step: None,
            loaded_from_file: false,
            revision: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Returns the trailing frame window `[cursor + 1 - trail_len ..= cursor]` chronologically.
    pub fn trail_window(
        &self,
        trail_len: usize,
    ) -> std::collections::vec_deque::Iter<'_, Arc<ParticleSnapshot>> {
        let end = (self.cursor + 1).min(self.frames.len());
        let start = if trail_len == 0 {
            end
        } else {
            end.saturating_sub(trail_len)
        };
        self.frames.range(start..end)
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

    pub fn initial_frame(&self) -> Option<Arc<ParticleSnapshot>> {
        self.initial_frame.as_ref().map(Arc::clone)
    }

    fn pin_initial_frame(&mut self, snap: &Arc<ParticleSnapshot>, bytes: usize) {
        if snap.len() <= hive_analytics::local::MAX_LAB_PARTICLES && bytes <= self.max_bytes {
            self.initial_frame = Some(Arc::clone(snap));
        }
    }

    pub fn last_step(&self) -> Option<u64> {
        self.frames.back().map(|f| f.step)
    }

    pub fn frames_vec(&self) -> Vec<Arc<ParticleSnapshot>> {
        self.frames.iter().map(Arc::clone).collect()
    }

    /// True when capture is enabled (`stride > 0`) and `step` advanced `stride`+ steps since the last frame.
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
        if self.initial_frame.is_none() && self.frames.is_empty() {
            self.pin_initial_frame(&snap, bytes);
        }
        self.frames.push_back(snap);
        self.frame_bytes.push_back(bytes);
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.last_captured_step = Some(step);
        self.evict_to_budget();
        self.cursor = self.frames.len().saturating_sub(1);
        self.revision = self.revision.wrapping_add(1);
    }

    fn evict_to_budget(&mut self) {
        let before = self.frames.len();
        while self.frames.len() > 1 && self.current_bytes > self.max_bytes {
            self.frames.pop_front();
            if let Some(b) = self.frame_bytes.pop_front() {
                self.current_bytes = self.current_bytes.saturating_sub(b);
            }
            self.cursor = self.cursor.saturating_sub(1);
        }
        if self.frames.len() != before {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Replaces the buffer with frames parsed from an external trajectory file and positions the cursor at frame 0.
    /// Stops adding frames once `self.max_bytes` would be exceeded so `bytes_used()` never exceeds `max_bytes()`.
    pub fn load_trajectory(&mut self, frames: impl IntoIterator<Item = Arc<ParticleSnapshot>>) {
        self.clear();
        self.loaded_from_file = true;
        for snap in frames {
            let bytes = estimate_snapshot_bytes(&snap);
            if self.current_bytes.saturating_add(bytes) > self.max_bytes {
                break;
            }
            if self.initial_frame.is_none() && self.frames.is_empty() {
                self.pin_initial_frame(&snap, bytes);
            }
            self.frames.push_back(snap);
            self.frame_bytes.push_back(bytes);
            self.current_bytes = self.current_bytes.saturating_add(bytes);
        }
        self.cursor = 0;
        self.last_captured_step = self.frames.back().map(|f| f.step);
        self.revision = self.revision.wrapping_add(1);
    }

    /// Clears all buffered snapshots and resets the cursor.
    pub fn clear(&mut self) {
        self.frames.clear();
        self.frame_bytes.clear();
        self.initial_frame = None;
        self.cursor = 0;
        self.current_bytes = 0;
        self.last_captured_step = None;
        self.loaded_from_file = false;
        self.revision = self.revision.wrapping_add(1);
    }

    /// Discards all frames strictly after `self.cursor` (used when branching live from a historical frame).
    pub fn truncate_after_cursor(&mut self) {
        if self.frames.is_empty() {
            return;
        }
        let before = self.frames.len();
        let keep = (self.cursor + 1).min(before);
        while self.frames.len() > keep {
            self.frames.pop_back();
            if let Some(b) = self.frame_bytes.pop_back() {
                self.current_bytes = self.current_bytes.saturating_sub(b);
            }
        }
        self.cursor = self.frames.len().saturating_sub(1);
        self.last_captured_step = self.frames.back().map(|f| f.step);
        self.loaded_from_file = false;
        if self.frames.len() != before {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    pub fn can_step_back(&self) -> bool {
        self.cursor > 0 && !self.frames.is_empty()
    }

    pub fn can_step_forward(&self) -> bool {
        !self.frames.is_empty() && self.cursor + 1 < self.frames.len()
    }

    pub fn frame_at(&self, idx: usize) -> Option<Arc<ParticleSnapshot>> {
        self.frames.get(idx).map(Arc::clone)
    }

    pub fn set_cursor(&mut self, idx: usize) -> Option<Arc<ParticleSnapshot>> {
        if self.frames.is_empty() {
            return None;
        }
        self.cursor = idx.min(self.frames.len() - 1);
        self.frames.get(self.cursor).map(Arc::clone)
    }

    #[cfg(test)]
    pub fn step_back(&mut self) -> Option<Arc<ParticleSnapshot>> {
        if self.can_step_back() {
            self.cursor -= 1;
            self.frames.get(self.cursor).map(Arc::clone)
        } else {
            None
        }
    }

    #[cfg(test)]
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

#[cfg(test)]
mod tests;
