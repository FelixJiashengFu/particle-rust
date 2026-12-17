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
mod tests;
