use std::time::Instant;

use hive_core::MAX_PASSES_PER_FRAME;

use crate::app_state::sim_config::SimConfigState;

/// Frame timing, FPS smoothing, and adaptive passes-per-frame calibration.
#[derive(Debug, Clone)]
pub struct TimingState {
    pub fps_calibration: bool,
    pub target_fps: f32,
    fps_smoothed: f32,
    sims_per_sec: f32,
    frame_count: u64,
    last_frame_time: Option<Instant>,
}

impl Default for TimingState {
    fn default() -> Self {
        Self {
            fps_calibration: false,
            target_fps: 60.0,
            fps_smoothed: 60.0,
            sims_per_sec: 0.0,
            frame_count: 0,
            last_frame_time: None,
        }
    }
}

impl TimingState {
    pub fn fps_smoothed(&self) -> f32 {
        self.fps_smoothed
    }

    pub fn sims_per_sec(&self) -> f32 {
        self.sims_per_sec
    }

    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }

    pub fn reset_sims_per_sec(&mut self) {
        self.sims_per_sec = 0.0;
    }

    pub fn bump_frame_count(&mut self) {
        self.frame_count = self.frame_count.saturating_add(1);
    }

    pub fn reset_frame_timer(&mut self) {
        self.last_frame_time = None;
    }

    /// Updates smoothed FPS, sims/sec, and optional FPS calibration on `passes_per_frame`.
    pub fn record_frame(&mut self, passes_executed: u32, sim: &mut SimConfigState) -> bool {
        self.record_frame_at(Instant::now(), passes_executed, sim)
    }

    pub(crate) fn record_frame_at(
        &mut self,
        now: Instant,
        passes_executed: u32,
        sim: &mut SimConfigState,
    ) -> bool {
        let mut passes_changed = false;
        if let Some(prev) = self.last_frame_time {
            let dt = (now.saturating_duration_since(prev))
                .as_secs_f32()
                .clamp(1e-4, 1.0);
            let inst_fps = 1.0 / dt;
            self.fps_smoothed = if self.frame_count <= 2 {
                inst_fps
            } else {
                self.fps_smoothed * 0.90 + inst_fps * 0.10
            };
            self.sims_per_sec = passes_executed as f32 * self.fps_smoothed;

            // Replaying a recorded frame costs no simulation passes, so FPS says nothing about
            // the pass budget: calibrate only while the live run is advancing.
            if self.fps_calibration && !sim.paused && sim.is_live() && self.frame_count > 10 {
                let current = sim.effective_config().simulation.passes_per_frame;
                if self.fps_smoothed < self.target_fps * 0.85 && current > 1 {
                    let next = (current.saturating_sub(1))
                        .max((current as f32 * 0.92) as u32)
                        .max(1);
                    if next != current {
                        let mut candidate = sim.overrides().clone();
                        candidate.edit_sim(|sim| sim.passes_per_frame = Some(next));
                        passes_changed = sim.try_commit_overrides(candidate).is_ok();
                    }
                } else if self.fps_smoothed > self.target_fps * 1.12
                    && current < MAX_PASSES_PER_FRAME
                {
                    let next = (current + 1).min(MAX_PASSES_PER_FRAME);
                    if next != current {
                        let mut candidate = sim.overrides().clone();
                        candidate.edit_sim(|sim| sim.passes_per_frame = Some(next));
                        passes_changed = sim.try_commit_overrides(candidate).is_ok();
                    }
                }
            }
        }
        self.last_frame_time = Some(now);
        self.frame_count = self.frame_count.saturating_add(1);
        passes_changed
    }

    #[cfg(test)]
    pub fn set_frame_count_for_test(&mut self, count: u64) {
        self.frame_count = count;
    }

    #[cfg(test)]
    pub fn set_last_frame_time_for_test(&mut self, t: Option<Instant>) {
        self.last_frame_time = t;
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use hive_core::{builtin_presets, parse_yaml_config};

    #[test]
    fn timing_state_calibrates_only_while_live_and_unpaused() {
        let preset = &builtin_presets()[0];
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        let mut sim = SimConfigState::from_config(cfg, None, None, 5).unwrap();
        let mut timing = TimingState {
            fps_calibration: true,
            target_fps: 1.0,
            ..TimingState::default()
        };
        sim.enter_replay();
        let mut now = Instant::now();
        for _ in 0..40 {
            now += Duration::from_millis(5);
            assert!(!timing.record_frame_at(now, 0, &mut sim));
        }
        assert!(sim.overrides().sim.passes_per_frame.is_none());
        assert_eq!(timing.frame_count(), 40);

        sim.enter_live();
        let mut changed = false;
        for _ in 0..4 {
            now += Duration::from_millis(5);
            changed |= timing.record_frame_at(now, 4, &mut sim);
        }
        assert!(changed);
        assert!(timing.sims_per_sec() > 0.0);
    }
}
