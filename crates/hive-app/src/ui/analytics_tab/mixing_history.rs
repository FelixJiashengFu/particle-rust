use hive_analytics::mixing::MixingFrame;

use super::cache::AnalyticsCache;

/// Maximum number of mixing time-series samples retained in Studio.
pub const MIXING_HISTORY_CAPACITY: usize = 1024;

/// Compact per-sample contact mixing point stored in [`AnalyticsCache::mixing_history`].
#[derive(Debug, Clone)]
pub struct MixingHistoryPoint {
    pub step: u64,
    pub time: f64,
    pub cutoff: f32,
    pub particles: usize,
    pub contacts: u64,
    pub unlike: u64,
    pub unlike_fraction: Option<f64>,
    pub random_unlike: Option<f64>,
    pub mixing_ratio: Option<f64>,
    pub domains: usize,
    pub largest_domain: usize,
}

impl MixingHistoryPoint {
    pub fn from_frame(frame: &MixingFrame, cutoff: f32) -> Self {
        Self {
            step: frame.step,
            time: frame.time,
            cutoff,
            particles: frame.species_counts.iter().sum(),
            contacts: frame.contacts,
            unlike: frame.unlike,
            unlike_fraction: frame.unlike_fraction,
            random_unlike: frame.random_unlike,
            mixing_ratio: frame.mixing_ratio,
            domains: frame.domains,
            largest_domain: frame.largest_domain,
        }
    }

    pub fn to_summary_frame(&self) -> MixingFrame {
        MixingFrame {
            step: self.step,
            time: self.time,
            contacts: self.contacts,
            unlike: self.unlike,
            unlike_fraction: self.unlike_fraction,
            random_unlike: self.random_unlike,
            mixing_ratio: self.mixing_ratio,
            domains: self.domains,
            largest_domain: self.largest_domain,
            species_counts: vec![self.particles],
            largest_by_species: Vec::new(),
            pairs: Vec::new(),
        }
    }
}

impl AnalyticsCache {
    /// Records a mixing sample into the bounded history buffer.
    /// Clears stale history if the cutoff changed or simulation time/step moved backwards.
    pub fn record_mixing_sample(&mut self, frame: &MixingFrame, cutoff: f32) {
        if !frame.time.is_finite() || !cutoff.is_finite() || cutoff <= 0.0 {
            return;
        }
        let cutoff_changed = self
            .mixing_history
            .last()
            .is_some_and(|p| (p.cutoff - cutoff).abs() > 1e-6);
        let went_back = self
            .mixing_history
            .last()
            .is_some_and(|p| frame.step < p.step || frame.time < p.time - 1e-12);
        if cutoff_changed || went_back {
            self.mixing_history.clear();
        }
        let point = MixingHistoryPoint::from_frame(frame, cutoff);
        match self.mixing_history.last_mut() {
            Some(last) if last.step == point.step && (last.time - point.time).abs() <= 1e-12 => {
                *last = point;
            }
            Some(last) if point.time <= last.time + 1e-12 && point.step <= last.step => return,
            _ => {
                self.mixing_history.push(point);
                if self.mixing_history.len() > MIXING_HISTORY_CAPACITY {
                    let excess = self.mixing_history.len() - MIXING_HISTORY_CAPACITY;
                    self.mixing_history.drain(0..excess);
                }
            }
        }
        self.mixing_gen = self.mixing_gen.wrapping_add(1);
    }

    /// Clears `mixing_history` if its recorded cutoff differs from `cutoff`.
    pub fn clear_mixing_if_cutoff_changed(&mut self, cutoff: f32) {
        if self
            .mixing_history
            .last()
            .is_some_and(|p| (p.cutoff - cutoff).abs() > 1e-6)
        {
            self.clear_mixing_history();
        }
    }

    /// Clears the mixing history buffer and bumps `mixing_gen`.
    pub fn clear_mixing_history(&mut self) {
        if !self.mixing_history.is_empty() {
            self.mixing_history.clear();
            self.mixing_gen = self.mixing_gen.wrapping_add(1);
        }
    }

    /// Drops mixing-history samples strictly after `max_step` (when branching live from replay).
    pub fn truncate_mixing_after_step(&mut self, max_step: u64) {
        let before = self.mixing_history.len();
        self.mixing_history.retain(|p| p.step <= max_step);
        if self.mixing_history.len() != before {
            self.mixing_gen = self.mixing_gen.wrapping_add(1);
        }
    }

    /// Replaces `mixing_history` from a hydrated trajectory.
    pub(super) fn replace_mixing_history(&mut self, frames: &[MixingFrame], cutoff: Option<f32>) {
        self.mixing_history.clear();
        if let Some(c) = cutoff.filter(|v| v.is_finite() && *v > 0.0) {
            let start = frames.len().saturating_sub(MIXING_HISTORY_CAPACITY);
            self.mixing_history.extend(
                frames[start..]
                    .iter()
                    .map(|f| MixingHistoryPoint::from_frame(f, c)),
            );
        }
        self.mixing_gen = self.mixing_gen.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_analytics::mixing::MixingFrame;
    use hive_analytics::{
        hydrate_trajectory, read_extended_xyz_frames_with_budget, TrajectoryHydrationOptions,
    };

    fn sample_frame(step: u64, time: f64, unlike_fraction: f64, mixing_ratio: f64) -> MixingFrame {
        MixingFrame {
            step,
            time,
            contacts: 10,
            unlike: 5,
            unlike_fraction: Some(unlike_fraction),
            random_unlike: Some(0.5),
            mixing_ratio: Some(mixing_ratio),
            domains: 2,
            largest_domain: 4,
            species_counts: vec![4, 4],
            largest_by_species: vec![4, 4],
            pairs: Vec::new(),
        }
    }

    #[test]
    fn mixing_history_records_bounds_clears_on_cutoff_and_truncates() {
        let mut cache = AnalyticsCache::new();
        assert_eq!(cache.mixing_gen, 0);

        for i in 0..(MIXING_HISTORY_CAPACITY + 10) {
            cache.record_mixing_sample(&sample_frame(i as u64, i as f64 * 0.1, 0.5, 1.0), 2.5);
        }
        assert_eq!(cache.mixing_history.len(), MIXING_HISTORY_CAPACITY);
        assert_eq!(cache.mixing_history.first().unwrap().step, 10);
        let gen_after_fill = cache.mixing_gen;

        cache.truncate_mixing_after_step(500);
        assert!(cache.mixing_history.last().unwrap().step <= 500);
        assert_ne!(cache.mixing_gen, gen_after_fill);

        cache.clear_mixing_if_cutoff_changed(3.0);
        assert!(cache.mixing_history.is_empty());

        cache.record_mixing_sample(&sample_frame(1, 0.1, 0.4, 0.8), 3.0);
        assert_eq!(cache.mixing_history.len(), 1);
        cache.clear_all();
        assert!(cache.mixing_history.is_empty());
    }

    #[test]
    fn apply_hydrated_trajectory_populates_mixing_history_and_respects_guard() {
        let xyz = "\
4
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1 Step=0 Time=0.0
A 0 0 0 1
B 1 0 0 2
A 5 0 0 3
B 6 0 0 4
4
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1 Step=10 Time=1.0
A 0 0 0 1
A 1 0 0 2
B 5 0 0 3
B 6 0 0 4
";
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("mix.xyz");
        std::fs::write(&path, xyz).unwrap();

        let frames = read_extended_xyz_frames_with_budget(&path, 1024 * 1024).unwrap();
        let hydrated = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                mixing_cutoff: Some(2.0),
                mixing_history_capacity: Some(16),
                ..Default::default()
            },
        )
        .unwrap();
        let mut cache = AnalyticsCache::new();
        cache.apply_hydrated_trajectory(hydrated);
        assert_eq!(cache.mixing_history.len(), 2);
        assert_eq!(cache.mixing_history[0].step, 0);
        assert_eq!(cache.mixing_history[1].step, 10);

        let unhydrated = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                mixing_cutoff: Some(2.0),
                mixing_history_capacity: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        cache.apply_hydrated_trajectory(unhydrated);
        assert!(cache.mixing_history.is_empty());
    }
}
