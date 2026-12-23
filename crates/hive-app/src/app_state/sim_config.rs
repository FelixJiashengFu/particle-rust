use std::path::PathBuf;

use hive_core::barostat::updated_live_config;
use hive_core::{
    AnnealStage, BoxSize, RuntimeOverrides, SimSettingsOverrides, SimulationConfig,
    MAX_PARTICLE_COUNT, MAX_PASSES_PER_FRAME, MAX_SPECIES_COUNT,
};

use crate::app_state::chrome::UiChromeState;
use crate::history::PlaybackMode;
use crate::ui::i18n::Msg;

/// Simulation configuration, runtime overrides, and annealing controls.
#[derive(Clone)]
pub struct SimConfigState {
    pub paused: bool,
    /// Whether the viewport shows the live GPU run or a buffered/loaded history frame.
    playback_mode: PlaybackMode,
    /// Replay speed multiplier (1.0 = default ~30 fps tick).
    pub replay_speed: f32,
    /// Whether replay wraps from the last buffered frame back to frame 0 without pausing.
    pub replay_loop: bool,
    pub active_preset_id: Option<String>,
    pub active_file_path: Option<PathBuf>,
    /// True when the active config was synthesized as a force-free trajectory fallback.
    pub used_fallback_config: bool,
    base_config: SimulationConfig,
    effective_config: SimulationConfig,
    overrides: RuntimeOverrides,
    accepted_overrides: RuntimeOverrides,
    pub seed: u64,
    pub annealing_enabled: bool,
    pub annealing_stages_dirty: bool,
}

impl SimConfigState {
    /// Builds per-simulation configuration state from a validated `SimulationConfig`.
    pub fn from_config(
        cfg: SimulationConfig,
        preset_id: Option<String>,
        file_path: Option<PathBuf>,
        seed: u64,
    ) -> anyhow::Result<Self> {
        if cfg.simulation.count > MAX_PARTICLE_COUNT {
            anyhow::bail!(
                "`simulation.count` ({}) exceeds the maximum allowed particle count ({MAX_PARTICLE_COUNT}).",
                cfg.simulation.count
            );
        }
        if cfg.particles.len() > MAX_SPECIES_COUNT {
            anyhow::bail!(
                "`particles` defines {} species, exceeding the maximum allowed species count ({MAX_SPECIES_COUNT}).",
                cfg.particles.len()
            );
        }
        let annealing_enabled = !cfg.annealing.is_empty();
        let mut effective_config = cfg.clone();
        effective_config.simulation.passes_per_frame = effective_config
            .simulation
            .passes_per_frame
            .clamp(1, MAX_PASSES_PER_FRAME);
        Ok(Self {
            paused: false,
            playback_mode: PlaybackMode::Live,
            replay_speed: 1.0,
            replay_loop: false,
            active_preset_id: preset_id,
            active_file_path: file_path,
            used_fallback_config: false,
            effective_config,
            base_config: cfg,
            overrides: RuntimeOverrides::default(),
            accepted_overrides: RuntimeOverrides::default(),
            seed,
            annealing_enabled,
            annealing_stages_dirty: false,
        })
    }

    pub fn base_config(&self) -> &SimulationConfig {
        &self.base_config
    }

    pub fn effective_config(&self) -> &SimulationConfig {
        &self.effective_config
    }

    /// True when the active configuration defines no pairwise, three-body, or individual forces.
    pub fn is_force_free_config(&self) -> bool {
        self.effective_config.pairwise.is_empty()
            && self.effective_config.three_body.is_empty()
            && self.effective_config.individual.is_empty()
    }

    #[cfg(test)]
    pub fn set_three_dimensions_for_test(&mut self, is_3d: bool) {
        self.effective_config.simulation.three_dimensions = is_3d;
    }

    pub fn overrides(&self) -> &RuntimeOverrides {
        &self.overrides
    }

    #[cfg(test)]
    pub fn accepted_overrides(&self) -> &RuntimeOverrides {
        &self.accepted_overrides
    }

    pub fn playback_mode(&self) -> PlaybackMode {
        self.playback_mode
    }

    pub fn is_live(&self) -> bool {
        self.playback_mode == PlaybackMode::Live
    }

    pub fn is_replaying(&self) -> bool {
        self.playback_mode == PlaybackMode::Replay
    }

    pub fn enter_replay(&mut self) {
        self.playback_mode = PlaybackMode::Replay;
    }

    pub fn enter_live(&mut self) {
        self.playback_mode = PlaybackMode::Live;
    }

    /// Pauses the simulation and switches to replay mode (e.g., when opening a trajectory).
    pub fn start_paused_replay(&mut self) {
        self.paused = true;
        self.playback_mode = PlaybackMode::Replay;
    }

    pub fn pause(&mut self) {
        self.paused = true;
    }

    pub fn resume(&mut self) {
        self.paused = false;
    }

    pub fn toggle_paused(&mut self) {
        self.paused = !self.paused;
    }

    pub fn set_replay_speed(&mut self, speed: f32) {
        if speed.is_finite() && speed > 0.0 {
            self.replay_speed = speed.clamp(0.1, 16.0);
        }
    }

    pub fn toggle_replay_loop(&mut self) {
        self.replay_loop = !self.replay_loop;
    }

    /// Records that the GPU engine accepted the current `overrides` snapshot.
    pub fn accept_overrides(&mut self) {
        self.accepted_overrides = self.overrides.clone();
    }

    /// Recomputes `effective_config` from `base_config` + `overrides`, in the live box.
    pub fn recompute_effective(&mut self) {
        let current = self.overrides.clone();
        self.replace_overrides(current);
    }

    /// Switches to `next`. The box keeps its live size unless `next` asks for another one.
    fn replace_overrides(&mut self, next: RuntimeOverrides) {
        self.effective_config = self.config_with(&next);
        self.overrides = next;
    }

    fn config_with(&self, next: &RuntimeOverrides) -> SimulationConfig {
        let live = self.effective_config.simulation.size;
        updated_live_config(&self.base_config, &self.overrides, next, live)
    }

    /// The effective configuration in the box of an earlier readback.
    pub fn config_in_box(&self, size: BoxSize) -> SimulationConfig {
        let mut config = self.effective_config.clone();
        config.simulation.size = size;
        config
    }

    /// Follows the box of the engine, which moves at constant pressure and with replayed frames.
    pub fn follow_live_box(&mut self, size: BoxSize) {
        self.effective_config.simulation.size = size;
    }

    /// Resets all runtime parameter overrides back to YAML defaults.
    pub fn reset_all_overrides(&mut self) {
        // Keep the accepted snapshot until the engine confirms this reset.
        self.replace_overrides(RuntimeOverrides::default());
    }

    /// Rolls `overrides` and `effective_config` back to the last engine-accepted snapshot.
    pub fn rollback_overrides(&mut self) {
        self.replace_overrides(self.accepted_overrides.clone());
    }

    /// Checks whether a given `!param` or force path currently has an override.
    pub fn has_param_override(&self, path: &str) -> bool {
        self.overrides.params.contains_key(path)
    }

    /// Reads the current live value of a parameter path (from `effective_config`).
    pub fn current_param_value(&self, path: &str, fallback: f32) -> f32 {
        self.overrides
            .params
            .get(path)
            .copied()
            .or_else(|| self.effective_config.get_param_by_path(path))
            .unwrap_or(fallback)
    }

    /// Validates `next` against `base_config` via `hive_core::ensure_valid_config`, updating
    /// `overrides` and `effective_config` only on success.
    pub fn try_commit_overrides(&mut self, next: RuntimeOverrides) -> Result<(), String> {
        let effective = self.config_with(&next);
        if let Err(error) = hive_core::ensure_valid_config(&effective) {
            log::warn!("Invalid live parameter change: {error}");
            return Err(error.to_string());
        }
        if let Some((path, &value)) = next.params.iter().find(|(_, v)| !v.is_finite()) {
            let msg = format!("`{path}` must be a finite number (got {value}).");
            log::warn!("Invalid live parameter change: {msg}");
            return Err(msg);
        }
        self.overrides = next;
        self.effective_config = effective;
        Ok(())
    }

    /// Validates and commits `next`, surfacing any validation error via a localized toast.
    pub fn commit_overrides_or_report(
        &mut self,
        next: RuntimeOverrides,
        chrome: &mut UiChromeState,
    ) -> bool {
        match self.try_commit_overrides(next) {
            Ok(()) => true,
            Err(error) => {
                chrome.report_override_error(Msg::InvalidLiveParameter, &error);
                false
            }
        }
    }

    /// Sets or updates a live parameter override, returning true if changed.
    pub fn set_param_override(
        &mut self,
        path: &str,
        value: f32,
        chrome: &mut UiChromeState,
    ) -> bool {
        let prev = self.current_param_value(path, value);
        if (prev - value).abs() <= f32::EPSILON {
            return false;
        }
        let mut next = self.overrides.clone();
        next.set_param(path, value);
        self.commit_overrides_or_report(next, chrome)
    }

    /// Clears a single parameter override back to its base YAML value.
    pub fn clear_param_override(&mut self, path: &str, chrome: &mut UiChromeState) -> bool {
        let mut next = self.overrides.clone();
        next.params.remove(path).is_some() && self.commit_overrides_or_report(next, chrome)
    }

    /// Applies a mutation to `overrides.sim`, validates it, and commits on success.
    /// On validation failure, leaves state unchanged, shows a localized error toast, and returns false.
    pub fn update_sim_overrides(
        &mut self,
        edit: impl FnOnce(&mut SimSettingsOverrides),
        chrome: &mut UiChromeState,
    ) -> bool {
        let mut next = self.overrides.clone();
        next.edit_sim(edit);
        if next == self.overrides {
            return false;
        }
        self.commit_overrides_or_report(next, chrome)
    }

    /// Mutates the annealing stages in `base_config` and recomputes `effective_config` if changed.
    pub fn edit_annealing_stages(
        &mut self,
        edit: impl FnOnce(&mut Vec<AnnealStage>) -> bool,
    ) -> bool {
        let changed = edit(&mut self.base_config.annealing);
        if changed {
            self.recompute_effective();
        }
        changed
    }

    /// Appends a new annealing stage, enables annealing, and recomputes `effective_config`.
    pub fn add_annealing_stage(&mut self, stage: AnnealStage) {
        self.base_config.annealing.push(stage);
        self.annealing_enabled = true;
        self.recompute_effective();
    }

    /// Builds the effective `RuntimeOverrides` payload to send to the GPU at `step`.
    pub fn effective_overrides_for_gpu(&self, step: u64) -> RuntimeOverrides {
        let mut ov = self.overrides.clone();
        if !self.annealing_enabled {
            if ov.sim.target_velocity.is_none() {
                ov.sim.target_velocity = Some(self.base_config.simulation.target_velocity);
            }
            if ov.sim.target_velocity_strength.is_none() {
                ov.sim.target_velocity_strength =
                    Some(self.base_config.simulation.target_velocity_strength);
            }
        } else if self.annealing_stages_dirty {
            if let Some((v2, strength, _, _)) = self.effective_config.anneal_target_at_step(step) {
                if ov.sim.target_velocity.is_none() {
                    ov.sim.target_velocity = Some(v2);
                }
                if ov.sim.target_velocity_strength.is_none() {
                    ov.sim.target_velocity_strength = Some(strength);
                }
            }
        }
        ov
    }

    #[cfg(test)]
    pub fn base_config_mut_for_test(&mut self) -> &mut SimulationConfig {
        &mut self.base_config
    }

    #[cfg(test)]
    pub fn insert_param_override_for_test(&mut self, path: impl Into<String>, value: f32) {
        let mut next = self.overrides.clone();
        next.params.insert(path.into(), value);
        self.replace_overrides(next);
    }

    #[cfg(test)]
    pub fn effective_config_mut_for_test(&mut self) -> &mut SimulationConfig {
        &mut self.effective_config
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::i18n::UiLang;
    use hive_core::{builtin_presets, parse_yaml_config};

    #[test]
    fn sim_config_from_config_clamps_passes_and_tracks_playback_mode() {
        let yaml = r#"
simulation:
  count: 10
  passesPerFrame: 999999
particles:
  A:
    mass: 1.0
"#;
        let cfg = parse_yaml_config(yaml).unwrap();
        let mut sim = SimConfigState::from_config(cfg, None, None, 7).unwrap();
        assert_eq!(
            sim.effective_config().simulation.passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        assert!(sim.is_live());
        assert!(!sim.is_replaying());

        sim.start_paused_replay();
        assert!(sim.paused);
        assert!(sim.is_replaying());

        sim.enter_live();
        assert!(sim.is_live());
    }

    #[test]
    fn accept_and_rollback_overrides_preserve_engine_invariant() {
        let preset = &builtin_presets()[0];
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        let mut sim = SimConfigState::from_config(cfg, None, None, 1).unwrap();
        let mut chrome = UiChromeState::new(UiLang::En);

        assert!(sim.update_sim_overrides(|s| s.dt = Some(0.005), &mut chrome));
        sim.accept_overrides();
        assert_eq!(sim.accepted_overrides(), sim.overrides());

        assert!(sim.update_sim_overrides(|s| s.dt = Some(0.009), &mut chrome));
        assert!((sim.effective_config().simulation.dt - 0.009).abs() < 1e-6);
        sim.rollback_overrides();
        assert_eq!(sim.overrides(), sim.accepted_overrides());
        assert!((sim.effective_config().simulation.dt - 0.005).abs() < 1e-6);
    }

    #[test]
    fn the_live_box_outlasts_every_change_except_a_new_size() {
        let cfg = parse_yaml_config(builtin_presets()[0].yaml).unwrap();
        let configured = cfg.simulation.size;
        let live = configured.scaled(0.93, cfg.simulation.three_dimensions);
        let mut sim = SimConfigState::from_config(cfg, None, None, 1).unwrap();
        let mut chrome = UiChromeState::new(UiLang::En);
        let size = |sim: &SimConfigState| sim.effective_config().simulation.size;
        sim.follow_live_box(live);
        assert!(sim.update_sim_overrides(|s| s.dt = Some(0.003), &mut chrome));
        assert_eq!(size(&sim), live);
        sim.recompute_effective();
        sim.rollback_overrides();
        assert_eq!(size(&sim), live);
        assert_eq!(sim.base_config().simulation.size, configured);

        let wider = configured.width * 1.1;
        assert!(sim.set_param_override("simulation.size.width", wider, &mut chrome));
        assert_eq!(
            (size(&sim).width, size(&sim).height),
            (wider, configured.height)
        );
        sim.reset_all_overrides();
        assert_eq!(size(&sim), configured);
    }

    #[test]
    fn annealing_stage_mutations_recompute_effective_config() {
        let preset = &builtin_presets()[0];
        let cfg = parse_yaml_config(preset.yaml).unwrap();
        let mut sim = SimConfigState::from_config(cfg, None, None, 1).unwrap();
        let before = sim.effective_config().annealing.len();
        sim.add_annealing_stage(AnnealStage {
            name: "Test".into(),
            duration_steps: 200,
            start_target_v2: 2.0,
            end_target_v2: 1.0,
            strength: 2.5,
            enabled: true,
        });
        assert!(sim.annealing_enabled);
        assert_eq!(sim.effective_config().annealing.len(), before + 1);
        assert!(sim.edit_annealing_stages(|stages| {
            stages.pop();
            true
        }));
        assert_eq!(sim.effective_config().annealing.len(), before);
    }
}
