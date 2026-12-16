pub mod analytics;
pub mod chrome;
pub mod prefs;
pub mod runtime;
pub mod sim_config;
pub mod timing;
pub mod tool;
pub mod visuals;
pub mod yaml;

use std::path::PathBuf;

use hive_core::{parse_yaml_config, SimulationConfig};
#[cfg(test)]
use hive_core::{SimSettingsOverrides, MAX_PARTICLE_COUNT, MAX_SPECIES_COUNT};

use crate::ui::i18n::{Msg, UiLang};
use crate::ui::themes::AppearanceState;
use crate::ui::toasts::ToastKind;

pub use analytics::{ActivePlotBrush, AnalyticsSimState, AnalyticsUiState};
pub use chrome::{LeftTab, RightTab, SingleKeyShortcutMode, UiChromeState};
pub use prefs::UiPrefs;
pub use runtime::{RecordingState, RuntimeStatusState};
pub use sim_config::SimConfigState;
pub use timing::TimingState;
pub use tool::{InteractiveTool, ToolState};
pub use visuals::{sample_colormap_rgb, ExportScope, VisualFilterState, VisualSettingsState};
pub use yaml::YamlEditorState;

/// Pure UI/simulation controller state independent of `wgpu` handles.
///
/// Partitioned into:
/// - **Persistent interface group** (`chrome`, `visuals`, `analytics`, `appearance`, `timing`):
///   carried structurally across YAML reloads by [`StudioState::carry_interface_to`].
/// - **Per-simulation group** (`sim`, `tool`, `yaml`, `filters`, `analytics_sim`, `runtime`):
///   re-initialized from each loaded YAML configuration or trajectory.
pub struct StudioState {
    // Persistent interface state
    pub timing: TimingState,
    pub chrome: UiChromeState,
    pub visuals: VisualSettingsState,
    pub analytics: AnalyticsUiState,
    /// Theme, accent and backdrop.
    pub appearance: AppearanceState,

    // Per-simulation state
    pub sim: SimConfigState,
    pub tool: ToolState,
    pub yaml: YamlEditorState,
    pub filters: VisualFilterState,
    pub analytics_sim: AnalyticsSimState,
    pub runtime: RuntimeStatusState,
}

impl StudioState {
    /// Whether any species filter, cluster filter, scalar filter, slab slice, or linked plot brush
    /// is currently active.
    pub fn has_any_selection_filter(&self) -> bool {
        let is_3d = self.sim.effective_config().simulation.three_dimensions;
        let n_species = self.sim.effective_config().particles.len();
        self.filters.has_any_selection_filter(
            is_3d,
            n_species,
            self.analytics_sim.active_brush.is_some(),
        )
    }

    /// Whether Studio exports should filter snapshots to the active selection.
    /// When no filter, slab slice, or plot brush is active, exports default to full snapshots.
    pub fn export_uses_active_selection(&self) -> bool {
        let is_3d = self.sim.effective_config().simulation.three_dimensions;
        let n_species = self.sim.effective_config().particles.len();
        self.filters.export_uses_active_selection(
            is_3d,
            n_species,
            self.analytics_sim.active_brush.is_some(),
        )
    }

    pub fn from_yaml(
        yaml: &str,
        preset_id: Option<String>,
        file_path: Option<PathBuf>,
        seed: u64,
        lang: UiLang,
    ) -> anyhow::Result<Self> {
        let cfg = parse_yaml_config(yaml)?;
        Self::from_parsed_config(cfg, yaml.to_string(), preset_id, file_path, seed, lang)
    }

    /// Builds a studio state straight from a config (an opened Extended XYZ trajectory
    /// rebuilds one from its frame header): paused and in replay mode, since there is no live
    /// run yet. The YAML editor shows the config's serialised form.
    pub fn from_config(
        cfg: SimulationConfig,
        file_path: Option<PathBuf>,
        seed: u64,
        lang: UiLang,
    ) -> anyhow::Result<Self> {
        let yaml_text = hive_core::serialize_yaml_config(&cfg).unwrap_or_default();
        let mut state = Self::from_parsed_config(cfg, yaml_text, None, file_path, seed, lang)?;
        state.sim.start_paused_replay();
        Ok(state)
    }

    fn from_parsed_config(
        cfg: SimulationConfig,
        yaml_text: String,
        preset_id: Option<String>,
        file_path: Option<PathBuf>,
        seed: u64,
        lang: UiLang,
    ) -> anyhow::Result<Self> {
        let default_params = hive_analytics::AnalyticsParams::for_config(&cfg);
        let yaml = YamlEditorState::new(yaml_text, &cfg);
        let visuals = VisualSettingsState::for_config(!cfg.bond_rules.is_empty());
        let tool = ToolState::for_config(&cfg);
        let filters = VisualFilterState::for_config(&cfg);
        let sim = SimConfigState::from_config(cfg, preset_id, file_path, seed)?;

        Ok(Self {
            timing: TimingState::default(),
            chrome: UiChromeState::new(lang),
            visuals,
            analytics: AnalyticsUiState::from_params(&default_params),
            appearance: AppearanceState::default(),
            sim,
            tool,
            yaml,
            filters,
            analytics_sim: AnalyticsSimState::from_params(&default_params),
            runtime: RuntimeStatusState::default(),
        })
    }

    /// Recomputes `effective_config` from `base_config` + `overrides`.
    #[cfg(test)]
    pub fn recompute_effective(&mut self) {
        self.sim.recompute_effective();
    }

    /// Resets all runtime parameter overrides back to YAML defaults.
    #[cfg(test)]
    pub fn reset_all_overrides(&mut self) {
        self.sim.reset_all_overrides();
    }

    /// Rolls `sim.overrides` and `sim.effective_config` back to the last engine-accepted snapshot.
    pub fn rollback_overrides(&mut self) {
        self.sim.rollback_overrides();
    }

    /// Checks whether a given `!param` or force path currently has an override.
    #[cfg(test)]
    pub fn has_param_override(&self, path: &str) -> bool {
        self.sim.has_param_override(path)
    }

    /// Reads the current live value of a parameter path (from `effective_config`).
    #[cfg(test)]
    pub fn current_param_value(&self, path: &str, fallback: f32) -> f32 {
        self.sim.current_param_value(path, fallback)
    }

    /// Sets or updates a live parameter override, returning true if changed.
    #[cfg(test)]
    pub fn set_param_override(&mut self, path: &str, value: f32) -> bool {
        self.sim.set_param_override(path, value, &mut self.chrome)
    }

    /// Clears a single parameter override back to its base YAML value.
    #[cfg(test)]
    pub fn clear_param_override(&mut self, path: &str) -> bool {
        self.sim.clear_param_override(path, &mut self.chrome)
    }

    /// Applies a mutation to `overrides.sim`, validates it, and commits on success.
    /// On validation failure, leaves state unchanged, shows a localized error toast, and returns false.
    #[cfg(test)]
    pub fn update_sim_overrides(&mut self, edit: impl FnOnce(&mut SimSettingsOverrides)) -> bool {
        self.sim.update_sim_overrides(edit, &mut self.chrome)
    }

    /// Reports a localized override rejection toast, coalescing consecutive errors with the
    /// same prefix so continuous slider drags do not flood the toast queue.
    pub fn report_override_error(&mut self, prefix_msg: Msg, detail: &str) {
        self.chrome.report_override_error(prefix_msg, detail);
    }

    /// Re-runs live YAML parsing + `validate_config` as the user edits the YAML buffer.
    #[cfg(test)]
    pub fn revalidate_yaml_buffer(&mut self) {
        self.yaml.revalidate();
    }

    /// Returns true if the YAML editor buffer has zero parse errors and zero `ValidationLevel::Error`.
    pub fn yaml_can_apply(&self) -> bool {
        self.yaml.can_apply()
    }

    /// Shows a brief notice (a glass toast); errors stay on screen longer.
    pub fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.chrome.set_status(msg, is_error);
    }

    pub fn notify(&mut self, msg: impl Into<String>, kind: ToastKind) {
        self.chrome.notify(msg, kind);
    }

    /// Carries the persistent interface state (not per-simulation state) over to a state
    /// built from new YAML.
    pub fn carry_interface_to(&self, next: &mut StudioState) {
        next.sim.replay_speed = self.sim.replay_speed;
        next.sim.replay_loop = self.sim.replay_loop;
        next.chrome = self.chrome.clone();
        next.appearance = self.appearance.clone();
        next.timing = self.timing.clone();
        next.timing.reset_sims_per_sec();
        let show_bonds = next.visuals.show_bonds;
        next.visuals = self.visuals.clone();
        // Bonds follow the new configuration: on when it defines bond rules.
        next.visuals.show_bonds = show_bonds;
        next.analytics = self.analytics.clone();
    }

    /// Updates smoothed FPS, sims/sec, and optional FPS calibration on `passes_per_frame`.
    pub fn record_frame_timing(&mut self, passes_executed: u32) -> bool {
        self.timing.record_frame(passes_executed, &mut self.sim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::PlaybackMode;
    use hive_core::{builtin_presets, MAX_PASSES_PER_FRAME};

    #[test]
    fn studio_state_initializes_from_all_presets() {
        for preset in builtin_presets() {
            let state = StudioState::from_yaml(
                preset.yaml,
                Some(preset.id.to_string()),
                None,
                42,
                UiLang::En,
            )
            .unwrap_or_else(|e| panic!("failed to init StudioState for {}: {e}", preset.id));
            assert_eq!(state.sim.active_preset_id.as_deref(), Some(preset.id));
            assert!(state.yaml_can_apply());
        }
    }

    #[test]
    fn from_config_starts_paused_in_replay_and_matches_from_yaml_defaults() {
        let preset = &builtin_presets()[0];
        let live = StudioState::from_yaml(preset.yaml, None, None, 5, UiLang::En).unwrap();
        assert!(!live.sim.paused);
        assert_eq!(live.sim.playback_mode(), PlaybackMode::Live);

        let cfg = live.sim.base_config().clone();
        let path = PathBuf::from("traj.xyz");
        let replay = StudioState::from_config(cfg, Some(path.clone()), 5, UiLang::En).unwrap();
        assert!(replay.sim.paused);
        assert_eq!(replay.sim.playback_mode(), PlaybackMode::Replay);
        assert_eq!(replay.sim.active_file_path, Some(path));
        assert!(replay.sim.active_preset_id.is_none());
        assert!(replay.yaml_can_apply());
        // The analytics defaults come from the same code path as a YAML load.
        assert_eq!(replay.analytics.rdf_bins, live.analytics.rdf_bins);
        assert_eq!(replay.filters.slab_max, live.filters.slab_max);
    }

    #[test]
    fn fps_calibration_leaves_the_pass_budget_alone_while_replaying() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 5, UiLang::En).unwrap();
        state.timing.fps_calibration = true;
        state.timing.target_fps = 1.0; // far below the real frame rate: would raise the passes
        state.sim.enter_replay();
        for _ in 0..40 {
            state.timing.set_last_frame_time_for_test(Some(
                std::time::Instant::now() - std::time::Duration::from_millis(5),
            ));
            assert!(!state.record_frame_timing(0));
        }
        assert!(state.sim.overrides().sim.passes_per_frame.is_none());

        state.sim.enter_live();
        let mut changed = false;
        for _ in 0..4 {
            state.timing.set_last_frame_time_for_test(Some(
                std::time::Instant::now() - std::time::Duration::from_millis(5),
            ));
            changed |= state.record_frame_timing(4);
        }
        assert!(changed, "the live run still calibrates");
    }

    #[test]
    fn reject_invalid_cutoff_override_without_discarding_previous_value() {
        let yaml = include_str!("../../../../tools/examples/shifted-lj.yml");
        let mut state = StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap();
        let path = "interactions.lennardJones.A-A.shiftedForceCutoff";
        assert!(state.set_param_override(path, 2.1));
        assert!(!state.set_param_override(path, 3.0));
        assert_eq!(state.current_param_value(path, 0.0), 2.1);
        assert_eq!(state.chrome.toasts.len(), 1);
        assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
        assert!(state.chrome.toasts[0]
            .text
            .starts_with(UiLang::En.tr(Msg::InvalidLiveParameter)));
        assert!(state.clear_param_override(path));
        assert_eq!(state.current_param_value(path, 0.0), 2.5);
    }

    #[test]
    fn reject_periodic_boundary_when_shifted_lj_cutoff_exceeds_half_box() {
        let yaml = r#"
simulation:
  count: 8
  minGridSize: 5.0
  dT: 0.002
  boundary: soft_wall
  threeDimensions: true
  size: { width: 6.0, height: 6.0, depth: 6.0 }
particles:
  A: { color: "38bdf8", radius: 0.5, mass: 1.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 3.5 }
"#;
        let mut state = StudioState::from_yaml(yaml, None, None, 7, UiLang::En).unwrap();
        assert_eq!(
            state.sim.effective_config().simulation.boundary,
            hive_core::BoundaryMode::SoftWall
        );

        let accepted = state.update_sim_overrides(|sim| {
            sim.boundary = Some(hive_core::BoundaryMode::Periodic);
        });
        assert!(
            !accepted,
            "periodic boundary with rc >= 0.5 * L must be rejected"
        );
        assert!(state.sim.overrides().sim.boundary.is_none());
        assert_eq!(
            state.sim.effective_config().simulation.boundary,
            hive_core::BoundaryMode::SoftWall
        );
        assert_eq!(state.chrome.toasts.len(), 1);
        assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
        assert!(state.chrome.toasts[0]
            .text
            .starts_with(UiLang::En.tr(Msg::InvalidLiveParameter)));

        // Subsequent valid edit continues to apply normally.
        assert!(state.update_sim_overrides(|sim| sim.dt = Some(0.004)));
        assert!((state.sim.effective_config().simulation.dt - 0.004).abs() < 1e-6);
    }

    #[test]
    fn reject_non_finite_unclamped_sim_overrides_and_coalesce_drag_toasts() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
        let orig_v2 = state.sim.effective_config().simulation.target_velocity;
        let orig_strength = state
            .sim
            .effective_config()
            .simulation
            .target_velocity_strength;
        let orig_gamma = state.sim.effective_config().simulation.langevin_gamma;

        assert!(!state.update_sim_overrides(|sim| sim.target_velocity = Some(f32::NAN)));
        assert!(
            !state.update_sim_overrides(|sim| sim.target_velocity_strength = Some(f32::INFINITY))
        );
        assert!(!state.update_sim_overrides(|sim| sim.langevin_gamma = Some(f32::NEG_INFINITY)));
        assert!(!state.set_param_override("simulation.targetVelocity", f32::NAN));

        assert!(state.sim.overrides().is_empty());
        assert_eq!(
            state.sim.effective_config().simulation.target_velocity,
            orig_v2
        );
        assert_eq!(
            state
                .sim
                .effective_config()
                .simulation
                .target_velocity_strength,
            orig_strength
        );
        assert_eq!(
            state.sim.effective_config().simulation.langevin_gamma,
            orig_gamma
        );
        // Repeated invalid edits coalesce into a single error toast rather than flooding.
        assert_eq!(state.chrome.toasts.len(), 1);
        assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
    }

    #[test]
    fn override_and_reset_roundtrip() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::Zh,
        )
        .expect("preset load");
        assert!(!state.sim.base_config().live_params.is_empty());
        let first_path = state.sim.base_config().live_params[0].path.clone();
        let default_val = state.sim.base_config().live_params[0].default;

        assert!(!state.has_param_override(&first_path));
        let changed = state.set_param_override(&first_path, default_val + 1.25);
        assert!(changed);
        assert!(state.has_param_override(&first_path));
        assert!((state.current_param_value(&first_path, 0.0) - (default_val + 1.25)).abs() < 1e-4);

        assert!(state.clear_param_override(&first_path));
        assert!(!state.has_param_override(&first_path));
        assert!((state.current_param_value(&first_path, 0.0) - default_val).abs() < 1e-4);

        assert!(state.update_sim_overrides(|sim| sim.dt = Some(0.009)));
        assert!((state.sim.effective_config().simulation.dt - 0.009).abs() < 1e-6);
        state.reset_all_overrides();
        assert!(state.sim.overrides().is_empty());
        assert!(
            (state.sim.effective_config().simulation.dt - state.sim.base_config().simulation.dt)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn carrying_the_interface_keeps_widths_and_toasts_but_not_bonds() {
        let a = hive_core::find_preset("07_ionic_nacl_crystal").unwrap();
        let b = hive_core::find_preset("10_benchmark_100k").unwrap();
        let mut old = StudioState::from_yaml(a.yaml, None, None, 1, UiLang::En).unwrap();
        assert!(old.visuals.show_bonds);
        old.chrome.panels.workbench.width = 300.0;
        old.appearance.theme_id = "linen".into();
        old.chrome.single_key_shortcuts = SingleKeyShortcutMode::Disabled;
        old.runtime.start_recording(RecordingState {
            dir: PathBuf::from("/tmp/rec"),
            every: 2,
            frames_written: 12,
            frame_counter: 24,
            max_frames: 600,
        });
        old.runtime.follow_selected = true;
        old.filters.range_lock = true;
        old.filters.species_visibility_mask = 1;
        old.filters.hide_cluster_noise = true;
        old.filters.isolate_cluster_id = Some(2);
        old.filters.slab_enabled = [true, false, false];
        old.analytics_sim.active_brush = Some(ActivePlotBrush::Velocity { min: 0.1, max: 2.0 });
        old.analytics_sim.brush_drag_anchor = Some((0, 1.0));
        old.set_status("hello", false);
        old.chrome.toast_prefs.timeout_scale = 5.0;
        let mut next = StudioState::from_yaml(b.yaml, None, None, 1, UiLang::En).unwrap();
        let expected_slab_max = next.filters.slab_max;
        old.carry_interface_to(&mut next);
        assert_eq!(next.chrome.panels.workbench.width, 300.0);
        assert_eq!(next.appearance.theme_id, "linen");
        assert_eq!(
            next.chrome.single_key_shortcuts,
            SingleKeyShortcutMode::Disabled
        );
        assert_eq!(next.chrome.toasts.len(), 1);
        assert_eq!(next.chrome.toast_prefs.timeout_scale, 5.0);
        assert!(
            !next.runtime.is_recording(),
            "active recording must not be carried across YAML reloads"
        );
        assert!(!next.runtime.follow_selected);
        assert!(!next.filters.range_lock);
        assert_eq!(next.filters.species_visibility_mask, u64::MAX);
        assert!(!next.filters.hide_cluster_noise);
        assert_eq!(next.filters.isolate_cluster_id, None);
        assert_eq!(next.filters.slab_enabled, [false; 3]);
        assert_eq!(next.filters.slab_max, expected_slab_max);
        assert_eq!(next.analytics_sim.active_brush, None);
        assert_eq!(next.analytics_sim.brush_drag_anchor, None);
        assert!(!next.visuals.show_bonds, "no bond rules in the new YAML");
    }

    #[test]
    fn studio_state_from_yaml_enforces_particle_and_species_limits() {
        let at_limit = format!(
            "simulation:\n  count: {MAX_PARTICLE_COUNT}\nparticles:\n  A:\n    mass: 1.0\n"
        );
        assert!(StudioState::from_yaml(&at_limit, None, None, 42, UiLang::En).is_ok());

        let over_particles = format!(
            "simulation:\n  count: {}\nparticles:\n  A:\n    mass: 1.0\n",
            MAX_PARTICLE_COUNT + 1
        );
        let err = StudioState::from_yaml(&over_particles, None, None, 42, UiLang::En)
            .err()
            .expect("StudioState::from_yaml must reject particle count above limit");
        assert!(err.to_string().contains(&MAX_PARTICLE_COUNT.to_string()));

        let mut over_species = String::from("simulation:\n  count: 10\nparticles:\n");
        for i in 0..=MAX_SPECIES_COUNT {
            over_species.push_str(&format!("  S{i}:\n    mass: 1.0\n"));
        }
        let err = StudioState::from_yaml(&over_species, None, None, 42, UiLang::En)
            .err()
            .expect("StudioState::from_yaml must reject species count above limit");
        assert!(err.to_string().contains(&MAX_SPECIES_COUNT.to_string()));
    }

    #[test]
    fn from_yaml_and_overrides_clamp_out_of_range_passes_per_frame() {
        let huge_yaml = r#"
simulation:
  count: 10
  passesPerFrame: 4294967295
particles:
  A:
    mass: 1.0
"#;
        let mut huge_state =
            StudioState::from_yaml(huge_yaml, None, None, 1, UiLang::En).expect("parse huge yaml");
        assert!(!huge_state.yaml_can_apply());
        assert_eq!(
            huge_state
                .sim
                .effective_config()
                .simulation
                .passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        huge_state.recompute_effective();
        assert_eq!(
            huge_state
                .sim
                .effective_config()
                .simulation
                .passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        huge_state.reset_all_overrides();
        assert_eq!(
            huge_state
                .sim
                .effective_config()
                .simulation
                .passes_per_frame,
            MAX_PASSES_PER_FRAME
        );

        let zero_yaml = r#"
simulation:
  count: 10
  passesPerFrame: 0
particles:
  A:
    mass: 1.0
"#;
        let mut zero_state =
            StudioState::from_yaml(zero_yaml, None, None, 1, UiLang::En).expect("parse zero yaml");
        assert!(!zero_state.yaml_can_apply());
        assert_eq!(
            zero_state
                .sim
                .effective_config()
                .simulation
                .passes_per_frame,
            1
        );

        zero_state.set_param_override("simulation.passesPerFrame", 1e9);
        assert_eq!(
            zero_state
                .sim
                .effective_config()
                .simulation
                .passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        zero_state.set_param_override("simulation.passesPerFrame", 0.0);
        assert_eq!(
            zero_state
                .sim
                .effective_config()
                .simulation
                .passes_per_frame,
            1
        );
    }
}
