use std::path::PathBuf;
use std::time::{Duration, Instant};

use clap::ValueEnum;
use hive_core::{
    parse_yaml_config, validate_config, RuntimeOverrides, SimSettingsOverrides, SimulationConfig,
    ValidationLevel, ValidationMessage, MAX_PARTICLE_COUNT, MAX_PASSES_PER_FRAME,
    MAX_SPECIES_COUNT,
};
use serde::{Deserialize, Serialize};

use crate::choices::{ColorModeChoice, ColormapChoice};
use crate::history::PlaybackMode;
use crate::ui::glass::GlassPrefs;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::panels::PanelPrefs;
use crate::ui::themes::{AppearanceState, ThemeGroup};
use crate::ui::toasts::{push_toast, Toast, ToastKind, ToastPrefs};

/// Controls how the 18 single-character global shortcuts behave (WCAG 2.2 SC 2.1.4 / G217).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SingleKeyShortcutMode {
    /// Single-character shortcuts work without modifier keys (default).
    #[default]
    Enabled,
    /// Single-character shortcuts require holding `Alt`.
    RequireAlt,
    /// Single-character shortcuts are turned off; modifier/function commands stay active.
    Disabled,
}

impl SingleKeyShortcutMode {
    pub const ALL: [Self; 3] = [Self::Enabled, Self::RequireAlt, Self::Disabled];

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Enabled => lang.tr(Msg::Enabled),
            Self::RequireAlt => lang.tr(Msg::RequireAlt),
            Self::Disabled => lang.tr(Msg::Disabled),
        }
    }

    pub fn cycle(self) -> Self {
        match self {
            Self::Enabled => Self::RequireAlt,
            Self::RequireAlt => Self::Disabled,
            Self::Disabled => Self::Enabled,
        }
    }

    /// Formats a single-character shortcut hint for badges and shortcut sheets.
    /// Returns an empty string when single-key shortcuts are disabled.
    pub fn format_hint(self, key: &str) -> String {
        match self {
            Self::Enabled => key.to_string(),
            Self::RequireAlt => format!("Alt+{key}"),
            Self::Disabled => String::new(),
        }
    }

    /// Formats a pair/range of single-character shortcuts (e.g. `1` – `8` or `[`   `]`).
    pub fn format_pair_hint(self, first: &str, second: &str, sep: &str) -> String {
        match self {
            Self::Enabled => format!("{first}{sep}{second}"),
            Self::RequireAlt => format!("Alt+{first}{sep}Alt+{second}"),
            Self::Disabled => String::new(),
        }
    }

    /// Appends a formatted single-key hint to a tooltip label, or omits it when disabled.
    pub fn format_tooltip(self, label: &str, key: &str) -> String {
        let hint = self.format_hint(key);
        if hint.is_empty() {
            label.to_string()
        } else {
            format!("{label} ({hint})")
        }
    }
}

/// Active tab in the left studio sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftTab {
    Presets,
    LiveParams,
    Annealing,
    YamlEditor,
}

/// Active tab in the right studio sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Visuals,
    Analytics,
    Appearance,
}

/// Interactive viewport tool mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractiveTool {
    Orbit,
    Inspect,
    Attract,
    Repel,
    Vortex,
    Heat,
    Freeze,
    Spawn,
}

impl InteractiveTool {
    pub const ALL: [Self; 8] = [
        Self::Orbit,
        Self::Inspect,
        Self::Attract,
        Self::Repel,
        Self::Vortex,
        Self::Heat,
        Self::Freeze,
        Self::Spawn,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::Inspect => "Inspect",
            Self::Attract => "Attract",
            Self::Repel => "Repel",
            Self::Vortex => "Vortex",
            Self::Heat => "Heat",
            Self::Freeze => "Freeze",
            Self::Spawn => "Spawn",
        }
    }

    pub fn shortcut(self) -> &'static str {
        match self {
            Self::Orbit => "1",
            Self::Inspect => "2",
            Self::Attract => "3",
            Self::Repel => "4",
            Self::Vortex => "5",
            Self::Heat => "6",
            Self::Freeze => "7",
            Self::Spawn => "8",
        }
    }

    pub fn is_brush(self) -> bool {
        matches!(
            self,
            Self::Attract | Self::Repel | Self::Vortex | Self::Heat | Self::Freeze | Self::Spawn
        )
    }
}

/// Persistent visual rendering preferences mirrored to `hive_gpu::VisualOptions`.
/// Carried across YAML reloads (except `show_bonds`, which follows the new config's bond rules).
#[derive(Debug, Clone)]
pub struct VisualSettingsState {
    pub color_mode: ColorModeChoice,
    pub colormap: ColormapChoice,
    pub sphere_scale: f32,
    pub ambient: f32,
    pub fog_strength: f32,
    pub show_bonds: bool,
    pub bond_radius_scale: f32,
    pub show_hidden_sites: bool,
    pub show_trails: bool,
    pub trail_length: u32,
    pub show_box: bool,
    pub show_grid: bool,
    /// Orthographic projection toggle mirrored to `Camera3D.orthographic`.
    pub orthographic: bool,
}

impl Default for VisualSettingsState {
    fn default() -> Self {
        Self {
            color_mode: ColorModeChoice::Type,
            colormap: ColormapChoice::Inferno,
            sphere_scale: 1.0,
            ambient: 0.25,
            fog_strength: 0.14,
            show_bonds: true,
            bond_radius_scale: 1.0,
            show_hidden_sites: false,
            show_trails: false,
            trail_length: 24,
            show_box: true,
            show_grid: false,
            orthographic: false,
        }
    }
}

/// Per-simulation visual filters (scalar range lock, species visibility, cluster filter, slab).
/// Reset whenever a new YAML configuration or trajectory is loaded.
/// Which particles Studio snapshot, trajectory, JSON, and bundle exports include.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportScope {
    /// Export the entire system regardless of active filters or brushes.
    #[default]
    AllParticles,
    /// Export only particles matching the active filters, slab slices, and plot brush.
    ActiveSelection,
}

#[derive(Debug, Clone)]
pub struct VisualFilterState {
    /// Lock the colormap to `[range_min, range_max]` instead of the live data range.
    pub range_lock: bool,
    pub range_min: f32,
    pub range_max: f32,
    /// 64-bit species visibility bitmask (bit `i` = 1 means species `i` is visible).
    pub species_visibility_mask: u64,
    /// How particles outside `[scalar_filter_min, scalar_filter_max]` are filtered (`Off`, `Hide`, `Dim`).
    pub scalar_filter_mode: hive_gpu::ScalarFilterMode,
    /// Scalar metric evaluated by the independent scalar filter.
    pub scalar_filter_metric: ColorModeChoice,
    pub scalar_filter_min: f32,
    pub scalar_filter_max: f32,
    /// Hide DBSCAN noise particles (`cluster_id == u32::MAX`) in any color mode.
    pub hide_cluster_noise: bool,
    /// Optional single cluster ID to isolate in any color mode.
    pub isolate_cluster_id: Option<u32>,
    /// Per-axis slab slice enable flags `[X, Y, Z]`.
    pub slab_enabled: [bool; 3],
    /// Per-axis slab slice minimum bounds `[X, Y, Z]`.
    pub slab_min: [f32; 3],
    /// Per-axis slab slice maximum bounds `[X, Y, Z]`.
    pub slab_max: [f32; 3],
    /// Whether Studio exports include all particles or only the active selection.
    pub export_scope: ExportScope,
}

impl VisualFilterState {
    pub fn is_species_visible(&self, idx: usize) -> bool {
        if idx >= 64 {
            true
        } else {
            ((self.species_visibility_mask >> idx) & 1) != 0
        }
    }

    pub fn toggle_species(&mut self, idx: usize) {
        if idx < 64 {
            self.species_visibility_mask ^= 1u64 << idx;
        }
    }

    /// Alt-click isolation: isolates `idx` (or restores all if `idx` is already the only visible species).
    pub fn isolate_species(&mut self, idx: usize, num_species: usize) {
        if idx >= 64 {
            return;
        }
        let all_mask = if num_species >= 64 {
            u64::MAX
        } else {
            (1u64 << num_species).saturating_sub(1)
        };
        let target = 1u64 << idx;
        if (self.species_visibility_mask & all_mask) == target {
            self.species_visibility_mask = u64::MAX;
        } else {
            self.species_visibility_mask = target;
        }
    }

    pub fn any_species_hidden(&self, num_species: usize) -> bool {
        let count = num_species.min(64);
        if count == 0 {
            return false;
        }
        let all_mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        (self.species_visibility_mask & all_mask) != all_mask
    }

    pub fn reset_species_visibility(&mut self) {
        self.species_visibility_mask = u64::MAX;
    }

    pub fn slab_axis_mask(&self, is_3d: bool) -> u32 {
        u32::from(self.slab_enabled[0])
            | (u32::from(self.slab_enabled[1]) << 1)
            | (u32::from(is_3d && self.slab_enabled[2]) << 2)
    }

    pub fn reset_slab(&mut self, box_size: [f32; 3]) {
        self.slab_enabled = [false; 3];
        self.slab_min = [0.0; 3];
        self.slab_max = box_size;
    }
}

impl Default for VisualFilterState {
    fn default() -> Self {
        Self {
            range_lock: false,
            range_min: 0.0,
            range_max: 1.0,
            species_visibility_mask: u64::MAX,
            scalar_filter_mode: hive_gpu::ScalarFilterMode::Off,
            scalar_filter_metric: ColorModeChoice::Speed,
            scalar_filter_min: 0.0,
            scalar_filter_max: 1.0,
            hide_cluster_noise: false,
            isolate_cluster_id: None,
            slab_enabled: [false; 3],
            slab_min: [0.0; 3],
            slab_max: [100.0; 3],
            export_scope: ExportScope::AllParticles,
        }
    }
}

/// Active 2D-to-3D linked plot brush selection driven from the Analytics tab.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ActivePlotBrush {
    Velocity { min: f32, max: f32 },
    ClusterSize { min_size: f32, max_size: f32 },
    Density { axis: usize, min: f32, max: f32 },
}

/// A PNG frame sequence being written while the simulation runs.
#[derive(Debug, Clone)]
pub struct RecordingState {
    pub dir: PathBuf,
    /// Write one frame every `every` rendered frames.
    pub every: u32,
    pub frames_written: u32,
    pub frame_counter: u32,
    /// Stop after this many frames (0 = until stopped).
    pub max_frames: u32,
}

/// Persistent analytics panel display preferences carried across YAML reloads.
#[derive(Debug, Clone)]
pub struct AnalyticsUiState {
    pub show_ke: bool,
    pub show_pe: bool,
    pub show_tot: bool,
    pub show_temp: bool,
    pub show_msqv: bool,
    pub show_pressure: bool,
    pub velocity_bins: usize,
    pub rdf_bins: usize,
    pub auto_order: bool,
    /// Thermo plot y-axis ignores start-up spikes.
    pub robust_y: bool,
    /// Share of the history treated as equilibration and left out of the statistics.
    pub stats_discard: f32,
    /// Share of the MSD's time span skipped (ballistic regime) before fitting D.
    pub msd_fit_skip: f32,
    pub density_bins: usize,
}

impl Default for AnalyticsUiState {
    fn default() -> Self {
        Self {
            show_ke: true,
            show_pe: true,
            show_tot: true,
            show_temp: true,
            show_msqv: false,
            show_pressure: false,
            velocity_bins: 32,
            rdf_bins: 80,
            auto_order: true,
            robust_y: true,
            stats_discard: 0.2,
            msd_fit_skip: 0.3,
            density_bins: 40,
        }
    }
}

/// Per-simulation analytics parameters, section scroll target, and active 2D-to-3D plot brush.
/// Reset whenever a new YAML configuration or trajectory is loaded.
#[derive(Debug, Clone)]
pub struct AnalyticsSimState {
    pub rdf_r_max: f32,
    pub rdf_show_pairs: bool,
    pub dbscan_species: Option<usize>,
    pub dbscan_radius: f32,
    pub dbscan_min_points: usize,
    pub dbscan_auto: bool,
    pub materials: hive_analytics::MaterialsOptions,
    /// Density profile axis (0 = x, 1 = y, 2 = z).
    pub density_axis: usize,
    /// A section to scroll to (the quick-jump chips); consumed when reached.
    pub jump_to: Option<u8>,
    /// Active 2D analytics plot brush driving 3D particle highlighting.
    pub active_brush: Option<ActivePlotBrush>,
    /// Transient `(plot_id, start_x)` anchor while dragging a horizontal brush range.
    pub brush_drag_anchor: Option<(u8, f64)>,
    /// Per-plot draft `(min, max)` bounds for the inline numeric brush controls.
    pub velocity_brush_draft: (f64, f64),
    pub cluster_brush_draft: (f64, f64),
    pub density_brush_draft: (f64, f64),
    pub materials_brush_draft: (f64, f64),
}

impl Default for AnalyticsSimState {
    fn default() -> Self {
        Self {
            rdf_r_max: 16.0,
            rdf_show_pairs: true,
            dbscan_species: None,
            dbscan_radius: 3.6,
            dbscan_min_points: 3,
            dbscan_auto: false,
            materials: hive_analytics::MaterialsOptions::default(),
            density_axis: 0,
            jump_to: None,
            active_brush: None,
            brush_drag_anchor: None,
            velocity_brush_draft: (0.0, 1.0),
            cluster_brush_draft: (1.0, 2.0),
            density_brush_draft: (0.0, 10.0),
            materials_brush_draft: (0.0, 10.0),
        }
    }
}

/// Simulation configuration, runtime overrides, and annealing controls.
pub struct SimConfigState {
    pub paused: bool,
    /// Whether the viewport shows the live GPU run or a buffered/loaded history frame.
    pub playback_mode: PlaybackMode,
    /// Replay speed multiplier (1.0 = default ~30 fps tick).
    pub replay_speed: f32,
    /// Whether replay wraps from the last buffered frame back to frame 0 without pausing.
    pub replay_loop: bool,
    pub active_preset_id: Option<String>,
    pub active_file_path: Option<PathBuf>,
    pub base_config: SimulationConfig,
    pub effective_config: SimulationConfig,
    pub overrides: RuntimeOverrides,
    pub accepted_overrides: RuntimeOverrides,
    pub seed: u64,
    pub annealing_enabled: bool,
    pub annealing_stages_dirty: bool,
}

/// Interactive viewport tool, brush parameters, and particle selection.
pub struct ToolState {
    pub active_tool: InteractiveTool,
    pub brush_radius: f32,
    pub brush_strength: f32,
    pub spawn_species_idx: usize,
    pub selected_orig_id: Option<u32>,
    /// Normalized viewport coordinates `[u, v]` in `[0, 1]^2` for the steerable brush reticle.
    pub brush_cursor_uv: [f32; 2],
    /// Whether a force brush is continuously latched on at the reticle.
    pub brush_latched: bool,
    /// Remaining frames for a single-trigger brush pulse (or `1` pending spawn trigger).
    pub brush_pulse_frames: u8,
}

impl ToolState {
    /// Stops any active keyboard/button brush actuation (latched hold or timed pulse).
    pub fn clear_brush_actuation(&mut self) {
        self.brush_latched = false;
        self.brush_pulse_frames = 0;
    }
}

/// Live YAML editor buffer and validation diagnostics.
pub struct YamlEditorState {
    pub text: String,
    pub dirty: bool,
    pub parse_error: Option<String>,
    pub validation: Vec<ValidationMessage>,
}

/// Frame timing, FPS smoothing, and adaptive passes-per-frame calibration.
#[derive(Debug, Clone)]
pub struct TimingState {
    pub fps_calibration: bool,
    pub target_fps: f32,
    pub fps_smoothed: f32,
    pub sims_per_sec: f32,
    pub frame_count: u64,
    pub last_frame_time: Option<Instant>,
}

/// Persistent Studio chrome: language, dockable panels, tabs, glass, turntable, shortcuts, and toasts.
#[derive(Debug, Clone)]
pub struct UiChromeState {
    pub lang: UiLang,
    /// Where the two panels and the tool rail are, and whether they are open.
    pub panels: PanelPrefs,
    pub left_tab: LeftTab,
    pub right_tab: RightTab,
    /// The group the theme picker shows (`None` = all).
    pub theme_filter: Option<ThemeGroup>,
    /// Turntable: the camera turns about the box at `auto_rotate_speed` degrees per second.
    pub auto_rotate: bool,
    pub auto_rotate_speed: f32,
    pub single_key_shortcuts: SingleKeyShortcutMode,
    pub glass: GlassPrefs,
    pub toasts: Vec<Toast>,
    pub next_toast_id: u64,
    pub toast_prefs: ToastPrefs,
}

/// Per-simulation / transient runtime flags reset on YAML reload.
#[derive(Debug, Clone, Default)]
pub struct RuntimeStatusState {
    /// Keep the camera centred on the selected particle.
    pub follow_selected: bool,
    pub help_open: bool,
    pub lab_open: bool,
    pub zao_open: bool,
    pub recording: Option<RecordingState>,
    /// The GPU simulation lock was poisoned (a panic mid-update): stepping is paused until
    /// "Reset simulation" clears the poison and reinitialises the engine.
    pub gpu_fault: bool,
}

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
        let is_3d = self.sim.effective_config.simulation.three_dimensions;
        let n_species = self.sim.effective_config.particles.len();
        self.filters.any_species_hidden(n_species)
            || self.filters.hide_cluster_noise
            || self.filters.isolate_cluster_id.is_some()
            || self.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            || self.filters.slab_axis_mask(is_3d) != 0
            || self.analytics_sim.active_brush.is_some()
    }

    /// Whether Studio exports should filter snapshots to the active selection.
    /// When no filter, slab slice, or plot brush is active, exports default to full snapshots.
    pub fn export_uses_active_selection(&self) -> bool {
        self.filters.export_scope == ExportScope::ActiveSelection && self.has_any_selection_filter()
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
        state.sim.paused = true;
        state.sim.playback_mode = PlaybackMode::Replay;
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
        let validation = validate_config(&cfg);
        let has_bonds = !cfg.bond_rules.is_empty();
        let annealing_enabled = !cfg.annealing.is_empty();
        let raw_box_min = if cfg.simulation.three_dimensions {
            cfg.simulation
                .size
                .width
                .min(cfg.simulation.size.height)
                .min(cfg.simulation.size.depth)
        } else {
            cfg.simulation.size.width.min(cfg.simulation.size.height)
        };
        let box_min = if raw_box_min.is_finite() {
            raw_box_min
        } else {
            16.0
        };

        let box_arr = cfg
            .simulation
            .size
            .as_array(cfg.simulation.three_dimensions);
        let visuals = VisualSettingsState {
            show_bonds: has_bonds,
            ..Default::default()
        };
        let filters = VisualFilterState {
            slab_min: [0.0; 3],
            slab_max: [
                box_arr[0].max(1.0),
                box_arr[1].max(1.0),
                box_arr[2].max(1.0),
            ],
            ..Default::default()
        };

        let default_params = hive_analytics::AnalyticsParams::for_config(&cfg);
        let analytics = AnalyticsUiState {
            velocity_bins: default_params.velocity_bins,
            rdf_bins: default_params.rdf_bins,
            stats_discard: default_params.stats_discard as f32,
            msd_fit_skip: default_params.msd_fit_skip as f32,
            density_bins: default_params.density_bins,
            ..Default::default()
        };
        let analytics_sim = AnalyticsSimState {
            rdf_r_max: default_params.rdf_r_max,
            dbscan_species: default_params
                .dbscan_species_filter
                .as_ref()
                .and_then(|v| v.first().copied().map(|id| id as usize)),
            dbscan_radius: default_params.dbscan_radius,
            dbscan_min_points: default_params.dbscan_min_points,
            materials: default_params.materials.unwrap_or_default(),
            density_axis: default_params.density_axis,
            ..Default::default()
        };

        let mut effective_config = cfg.clone();
        effective_config.simulation.passes_per_frame = effective_config
            .simulation
            .passes_per_frame
            .clamp(1, MAX_PASSES_PER_FRAME);

        Ok(Self {
            timing: TimingState {
                fps_calibration: false,
                target_fps: 60.0,
                fps_smoothed: 60.0,
                sims_per_sec: 0.0,
                frame_count: 0,
                last_frame_time: None,
            },
            chrome: UiChromeState {
                lang,
                panels: PanelPrefs::default(),
                left_tab: LeftTab::Presets,
                right_tab: RightTab::Visuals,
                theme_filter: None,
                auto_rotate: false,
                auto_rotate_speed: 12.0,
                single_key_shortcuts: SingleKeyShortcutMode::default(),
                glass: GlassPrefs::default(),
                toasts: Vec::new(),
                next_toast_id: 0,
                toast_prefs: ToastPrefs::default(),
            },
            visuals,
            analytics,
            appearance: AppearanceState::default(),
            sim: SimConfigState {
                paused: false,
                playback_mode: PlaybackMode::Live,
                replay_speed: 1.0,
                replay_loop: false,
                active_preset_id: preset_id,
                active_file_path: file_path,
                effective_config,
                base_config: cfg,
                overrides: RuntimeOverrides::default(),
                accepted_overrides: RuntimeOverrides::default(),
                seed,
                annealing_enabled,
                annealing_stages_dirty: false,
            },
            tool: ToolState {
                active_tool: InteractiveTool::Orbit,
                brush_radius: (box_min * 0.14).clamp(4.0, 40.0),
                brush_strength: 25.0,
                spawn_species_idx: 0,
                selected_orig_id: None,
                brush_cursor_uv: [0.5, 0.5],
                brush_latched: false,
                brush_pulse_frames: 0,
            },
            yaml: YamlEditorState {
                text: yaml_text,
                dirty: false,
                parse_error: None,
                validation,
            },
            filters,
            analytics_sim,
            runtime: RuntimeStatusState::default(),
        })
    }

    /// Recomputes `effective_config` from `base_config` + `overrides`.
    pub fn recompute_effective(&mut self) {
        self.sim.effective_config = self.sim.base_config.apply_overrides(&self.sim.overrides);
    }

    /// Resets all runtime parameter overrides back to YAML defaults.
    pub fn reset_all_overrides(&mut self) {
        self.sim.overrides.clear();
        // Keep the accepted snapshot until the engine confirms this reset.
        self.recompute_effective();
    }

    /// Rolls `sim.overrides` and `sim.effective_config` back to the last engine-accepted snapshot.
    pub fn rollback_overrides(&mut self) {
        self.sim.overrides = self.sim.accepted_overrides.clone();
        self.recompute_effective();
    }

    /// Checks whether a given `!param` or force path currently has an override.
    pub fn has_param_override(&self, path: &str) -> bool {
        self.sim.overrides.params.contains_key(path)
    }

    /// Reads the current live value of a parameter path (from `effective_config`).
    pub fn current_param_value(&self, path: &str, fallback: f32) -> f32 {
        self.sim
            .overrides
            .params
            .get(path)
            .copied()
            .or_else(|| self.sim.effective_config.get_param_by_path(path))
            .unwrap_or(fallback)
    }

    /// Sets or updates a live parameter override, returning true if changed.
    pub fn set_param_override(&mut self, path: &str, value: f32) -> bool {
        let prev = self.current_param_value(path, value);
        if (prev - value).abs() <= f32::EPSILON {
            return false;
        }
        let mut next = self.sim.overrides.clone();
        next.params.insert(path.to_string(), value);
        self.commit_overrides_or_report(next)
    }

    /// Clears a single parameter override back to its base YAML value.
    pub fn clear_param_override(&mut self, path: &str) -> bool {
        let mut next = self.sim.overrides.clone();
        next.params.remove(path).is_some() && self.commit_overrides_or_report(next)
    }

    /// Applies a mutation to `overrides.sim`, validates it, and commits on success.
    /// On validation failure, leaves state unchanged, shows a localized error toast, and returns false.
    pub fn update_sim_overrides(&mut self, edit: impl FnOnce(&mut SimSettingsOverrides)) -> bool {
        let mut next = self.sim.overrides.clone();
        edit(&mut next.sim);
        if next == self.sim.overrides {
            return false;
        }
        self.commit_overrides_or_report(next)
    }

    /// Validates `next` against `base_config` via `hive_core::ensure_valid_config`, updating
    /// `sim.overrides` and `sim.effective_config` only on success.
    pub fn try_commit_overrides(&mut self, next: RuntimeOverrides) -> Result<(), String> {
        let effective = self.sim.base_config.apply_overrides(&next);
        if let Err(error) = hive_core::ensure_valid_config(&effective) {
            log::warn!("Invalid live parameter change: {error}");
            return Err(error.to_string());
        }
        if let Some((path, &value)) = next.params.iter().find(|(_, v)| !v.is_finite()) {
            let msg = format!("`{path}` must be a finite number (got {value}).");
            log::warn!("Invalid live parameter change: {msg}");
            return Err(msg);
        }
        self.sim.overrides = next;
        self.sim.effective_config = effective;
        Ok(())
    }

    /// Validates and commits `next`, surfacing any validation error via a localized toast.
    pub fn commit_overrides_or_report(&mut self, next: RuntimeOverrides) -> bool {
        match self.try_commit_overrides(next) {
            Ok(()) => true,
            Err(error) => {
                self.report_override_error(Msg::InvalidLiveParameter, &error);
                false
            }
        }
    }

    /// Reports a localized override rejection toast, coalescing consecutive errors with the
    /// same prefix so continuous slider drags do not flood the toast queue.
    pub fn report_override_error(&mut self, prefix_msg: Msg, detail: &str) {
        let prefix = self.chrome.lang.tr(prefix_msg);
        let text = format!("{prefix}: {detail}");
        if let Some(last) = self.chrome.toasts.last_mut() {
            if last.kind == ToastKind::Error && last.text.starts_with(prefix) {
                last.text = text;
                last.elapsed = Duration::ZERO;
                last.dismissed = false;
                return;
            }
        }
        self.set_status(text, true);
    }

    /// Re-runs live YAML parsing + `validate_config` as the user edits the YAML buffer.
    pub fn revalidate_yaml_buffer(&mut self) {
        self.yaml.dirty = true;
        match parse_yaml_config(&self.yaml.text) {
            Ok(cfg) => {
                self.yaml.validation = validate_config(&cfg);
                self.yaml.parse_error = None;
            }
            Err(err) => {
                self.yaml.parse_error = Some(err.to_string());
                self.yaml.validation.clear();
            }
        }
    }

    /// Returns true if the YAML editor buffer has zero parse errors and zero `ValidationLevel::Error`.
    pub fn yaml_can_apply(&self) -> bool {
        self.yaml.parse_error.is_none()
            && !self
                .yaml
                .validation
                .iter()
                .any(|m| m.level == ValidationLevel::Error)
    }

    /// Shows a brief notice (a glass toast); errors stay on screen longer.
    pub fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        let kind = if is_error {
            ToastKind::Error
        } else {
            ToastKind::Info
        };
        self.notify(msg, kind);
    }

    pub fn notify(&mut self, msg: impl Into<String>, kind: ToastKind) {
        push_toast(
            &mut self.chrome.toasts,
            &mut self.chrome.next_toast_id,
            msg.into(),
            kind,
        );
    }

    /// Carries the persistent interface state (not per-simulation state) over to a state
    /// built from new YAML.
    pub fn carry_interface_to(&self, next: &mut StudioState) {
        next.sim.replay_speed = self.sim.replay_speed;
        next.sim.replay_loop = self.sim.replay_loop;
        next.chrome = self.chrome.clone();
        next.appearance = self.appearance.clone();
        next.timing = self.timing.clone();
        next.timing.sims_per_sec = 0.0;
        let show_bonds = next.visuals.show_bonds;
        next.visuals = self.visuals.clone();
        // Bonds follow the new configuration: on when it defines bond rules.
        next.visuals.show_bonds = show_bonds;
        next.analytics = self.analytics.clone();
    }

    /// Updates smoothed FPS, sims/sec, and optional FPS calibration on `passes_per_frame`.
    pub fn record_frame_timing(&mut self, passes_executed: u32) -> bool {
        let now = Instant::now();
        let mut passes_changed = false;
        if let Some(prev) = self.timing.last_frame_time {
            let dt = (now - prev).as_secs_f32().clamp(1e-4, 1.0);
            let inst_fps = 1.0 / dt;
            self.timing.fps_smoothed = if self.timing.frame_count <= 2 {
                inst_fps
            } else {
                self.timing.fps_smoothed * 0.90 + inst_fps * 0.10
            };
            self.timing.sims_per_sec = passes_executed as f32 * self.timing.fps_smoothed;

            // Replaying a recorded frame costs no simulation passes, so FPS says nothing about
            // the pass budget: calibrate only while the live run is advancing.
            if self.timing.fps_calibration
                && !self.sim.paused
                && self.sim.playback_mode == PlaybackMode::Live
                && self.timing.frame_count > 10
            {
                let current = self.sim.effective_config.simulation.passes_per_frame;
                if self.timing.fps_smoothed < self.timing.target_fps * 0.85 && current > 1 {
                    let next = (current.saturating_sub(1))
                        .max((current as f32 * 0.92) as u32)
                        .max(1);
                    if next != current {
                        let mut candidate = self.sim.overrides.clone();
                        candidate.sim.passes_per_frame = Some(next);
                        passes_changed = self.try_commit_overrides(candidate).is_ok();
                    }
                } else if self.timing.fps_smoothed > self.timing.target_fps * 1.12
                    && current < MAX_PASSES_PER_FRAME
                {
                    let next = (current + 1).min(MAX_PASSES_PER_FRAME);
                    if next != current {
                        let mut candidate = self.sim.overrides.clone();
                        candidate.sim.passes_per_frame = Some(next);
                        passes_changed = self.try_commit_overrides(candidate).is_ok();
                    }
                }
            }
        }
        self.timing.last_frame_time = Some(now);
        self.timing.frame_count = self.timing.frame_count.saturating_add(1);
        passes_changed
    }
}

/// Interface preferences kept between sessions (eframe storage). Never the simulation itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPrefs {
    pub panels: PanelPrefs,
    pub appearance: AppearanceState,
    pub left_tab: u8,
    pub right_tab: u8,
    pub glass: GlassPrefs,
    pub toast_prefs: ToastPrefs,
    pub color_mode: String,
    pub colormap: String,
    pub sphere_scale: f32,
    pub ambient: f32,
    pub fog_strength: f32,
    pub auto_rotate_speed: f32,
    pub fps_calibration: bool,
    pub target_fps: f32,
    pub single_key_shortcuts: SingleKeyShortcutMode,
}

impl Default for UiPrefs {
    fn default() -> Self {
        let v = VisualSettingsState::default();
        Self {
            panels: PanelPrefs::default(),
            appearance: AppearanceState::default(),
            left_tab: 0,
            right_tab: 0,
            glass: GlassPrefs::default(),
            toast_prefs: ToastPrefs::default(),
            color_mode: "type".into(),
            colormap: "inferno".into(),
            sphere_scale: v.sphere_scale,
            ambient: v.ambient,
            fog_strength: v.fog_strength,
            auto_rotate_speed: 12.0,
            fps_calibration: false,
            target_fps: 60.0,
            single_key_shortcuts: SingleKeyShortcutMode::default(),
        }
    }
}

fn value_name<T: ValueEnum>(v: &T) -> String {
    v.to_possible_value()
        .map(|p| p.get_name().to_string())
        .unwrap_or_default()
}

impl UiPrefs {
    pub const STORAGE_KEY: &'static str = "hive_ui_prefs";

    pub fn from_state(state: &StudioState) -> Self {
        Self {
            panels: state.chrome.panels,
            appearance: state.appearance.clone(),
            left_tab: match state.chrome.left_tab {
                LeftTab::Presets => 0,
                LeftTab::LiveParams => 1,
                LeftTab::Annealing => 2,
                LeftTab::YamlEditor => 3,
            },
            right_tab: match state.chrome.right_tab {
                RightTab::Visuals => 0,
                RightTab::Analytics => 1,
                RightTab::Appearance => 2,
            },
            glass: state.chrome.glass,
            toast_prefs: state.chrome.toast_prefs,
            color_mode: value_name(&state.visuals.color_mode),
            colormap: value_name(&state.visuals.colormap),
            sphere_scale: state.visuals.sphere_scale,
            ambient: state.visuals.ambient,
            fog_strength: state.visuals.fog_strength,
            auto_rotate_speed: state.chrome.auto_rotate_speed,
            fps_calibration: state.timing.fps_calibration,
            target_fps: state.timing.target_fps,
            single_key_shortcuts: state.chrome.single_key_shortcuts,
        }
    }

    /// Applies the preferences, clamping anything out of range a hand-edited file might hold.
    pub fn apply_to(&self, state: &mut StudioState) {
        let finite =
            |v: f32, lo: f32, hi: f32, d: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        state.chrome.panels = self.panels.sanitized();
        state.appearance = self.appearance.clone().sanitized();
        state.chrome.left_tab = match self.left_tab {
            1 => LeftTab::LiveParams,
            2 => LeftTab::Annealing,
            3 => LeftTab::YamlEditor,
            _ => LeftTab::Presets,
        };
        state.chrome.right_tab = match self.right_tab {
            1 => RightTab::Analytics,
            2 => RightTab::Appearance,
            _ => RightTab::Visuals,
        };
        state.chrome.glass = self.glass.sanitized();
        state.chrome.toast_prefs = self.toast_prefs.sanitized();
        if let Ok(mode) = ColorModeChoice::from_str(&self.color_mode, true) {
            state.visuals.color_mode = mode;
        }
        if let Ok(map) = ColormapChoice::from_str(&self.colormap, true) {
            state.visuals.colormap = map;
        }
        state.visuals.sphere_scale = finite(self.sphere_scale, 0.2, 3.0, 1.0);
        state.visuals.ambient = finite(self.ambient, 0.0, 1.0, 0.25);
        state.visuals.fog_strength = finite(self.fog_strength, 0.0, 1.0, 0.14);
        state.chrome.auto_rotate_speed = finite(self.auto_rotate_speed, -120.0, 120.0, 12.0);
        state.timing.fps_calibration = self.fps_calibration;
        state.timing.target_fps = finite(self.target_fps, 24.0, 144.0, 60.0);
        state.chrome.single_key_shortcuts = self.single_key_shortcuts;
    }
}

/// Evaluates a scientific colormap at `t in [0, 1]` returning sRGB `[r, g, b]` in `[0, 1]`.
pub fn sample_colormap_rgb(map: ColormapChoice, t: f32) -> [f32; 3] {
    map.to_gpu().sample_rgb(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::builtin_presets;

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
        assert_eq!(live.sim.playback_mode, PlaybackMode::Live);

        let cfg = live.sim.base_config.clone();
        let path = PathBuf::from("traj.xyz");
        let replay = StudioState::from_config(cfg, Some(path.clone()), 5, UiLang::En).unwrap();
        assert!(replay.sim.paused);
        assert_eq!(replay.sim.playback_mode, PlaybackMode::Replay);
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
        state.sim.playback_mode = PlaybackMode::Replay;
        for _ in 0..40 {
            state.timing.last_frame_time =
                Some(std::time::Instant::now() - std::time::Duration::from_millis(5));
            assert!(!state.record_frame_timing(0));
        }
        assert!(state.sim.overrides.sim.passes_per_frame.is_none());

        state.sim.playback_mode = PlaybackMode::Live;
        let mut changed = false;
        for _ in 0..4 {
            state.timing.last_frame_time =
                Some(std::time::Instant::now() - std::time::Duration::from_millis(5));
            changed |= state.record_frame_timing(4);
        }
        assert!(changed, "the live run still calibrates");
    }

    #[test]
    fn reject_invalid_cutoff_override_without_discarding_previous_value() {
        let yaml = include_str!("../../../tools/examples/shifted-lj.yml");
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
            state.sim.effective_config.simulation.boundary,
            hive_core::BoundaryMode::SoftWall
        );

        let accepted = state.update_sim_overrides(|sim| {
            sim.boundary = Some(hive_core::BoundaryMode::Periodic);
        });
        assert!(
            !accepted,
            "periodic boundary with rc >= 0.5 * L must be rejected"
        );
        assert!(state.sim.overrides.sim.boundary.is_none());
        assert_eq!(
            state.sim.effective_config.simulation.boundary,
            hive_core::BoundaryMode::SoftWall
        );
        assert_eq!(state.chrome.toasts.len(), 1);
        assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
        assert!(state.chrome.toasts[0]
            .text
            .starts_with(UiLang::En.tr(Msg::InvalidLiveParameter)));

        // Subsequent valid edit continues to apply normally.
        assert!(state.update_sim_overrides(|sim| sim.dt = Some(0.004)));
        assert!((state.sim.effective_config.simulation.dt - 0.004).abs() < 1e-6);
    }

    #[test]
    fn reject_non_finite_unclamped_sim_overrides_and_coalesce_drag_toasts() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
        let orig_v2 = state.sim.effective_config.simulation.target_velocity;
        let orig_strength = state
            .sim
            .effective_config
            .simulation
            .target_velocity_strength;
        let orig_gamma = state.sim.effective_config.simulation.langevin_gamma;

        assert!(!state.update_sim_overrides(|sim| sim.target_velocity = Some(f32::NAN)));
        assert!(
            !state.update_sim_overrides(|sim| sim.target_velocity_strength = Some(f32::INFINITY))
        );
        assert!(!state.update_sim_overrides(|sim| sim.langevin_gamma = Some(f32::NEG_INFINITY)));
        assert!(!state.set_param_override("simulation.targetVelocity", f32::NAN));

        assert!(state.sim.overrides.is_empty());
        assert_eq!(
            state.sim.effective_config.simulation.target_velocity,
            orig_v2
        );
        assert_eq!(
            state
                .sim
                .effective_config
                .simulation
                .target_velocity_strength,
            orig_strength
        );
        assert_eq!(
            state.sim.effective_config.simulation.langevin_gamma,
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
        assert!(!state.sim.base_config.live_params.is_empty());
        let first_path = state.sim.base_config.live_params[0].path.clone();
        let default_val = state.sim.base_config.live_params[0].default;

        assert!(!state.has_param_override(&first_path));
        let changed = state.set_param_override(&first_path, default_val + 1.25);
        assert!(changed);
        assert!(state.has_param_override(&first_path));
        assert!((state.current_param_value(&first_path, 0.0) - (default_val + 1.25)).abs() < 1e-4);

        assert!(state.clear_param_override(&first_path));
        assert!(!state.has_param_override(&first_path));
        assert!((state.current_param_value(&first_path, 0.0) - default_val).abs() < 1e-4);

        state.sim.overrides.sim.dt = Some(0.009);
        state.recompute_effective();
        assert!((state.sim.effective_config.simulation.dt - 0.009).abs() < 1e-6);
        state.reset_all_overrides();
        assert!(state.sim.overrides.is_empty());
        assert!(
            (state.sim.effective_config.simulation.dt - state.sim.base_config.simulation.dt).abs()
                < 1e-6
        );
    }

    #[test]
    fn ui_prefs_roundtrip_through_json_and_clamp_garbage() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::Zh).expect("preset");
        state.chrome.panels.workbench.width = 420.0;
        state.chrome.panels.inspector.side = crate::ui::panels::DockSide::Bottom;
        state.appearance.theme_id = "rice_paper".into();
        state.appearance.interface_font = crate::ui::themes::InterfaceFont::NotoSerif;
        state.chrome.right_tab = RightTab::Appearance;
        state.visuals.colormap = ColormapChoice::Turbo;
        state.chrome.glass.frost = 0.5;
        state.chrome.single_key_shortcuts = SingleKeyShortcutMode::RequireAlt;
        state.chrome.toast_prefs = ToastPrefs {
            auto_dismiss: false,
            persist_errors: false,
            timeout_scale: 4.5,
        };
        let prefs = UiPrefs::from_state(&state);
        let json = serde_json::to_string(&prefs).unwrap();
        let back: UiPrefs = serde_json::from_str(&json).unwrap();
        assert_eq!(back, prefs);
        assert!(serde_json::to_value(&back).unwrap().get("lang").is_none());
        assert_eq!(back.single_key_shortcuts, SingleKeyShortcutMode::RequireAlt);

        let mut fresh = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
        // Pre-0.12 preferences can still restore the layout without overriding the session language.
        let mut legacy = serde_json::to_value(&back).unwrap();
        legacy["lang"] = "zh".into();
        let legacy: UiPrefs = serde_json::from_value(legacy).unwrap();
        legacy.apply_to(&mut fresh);
        assert_eq!(fresh.chrome.lang, UiLang::En);
        fresh.chrome.lang = UiLang::Fr;
        legacy.apply_to(&mut fresh);
        assert_eq!(fresh.chrome.lang, UiLang::Fr);
        assert_eq!(fresh.chrome.panels.workbench.width, 420.0);
        assert_eq!(
            fresh.chrome.panels.inspector.side,
            crate::ui::panels::DockSide::Bottom
        );
        assert_eq!(fresh.appearance.theme_id, "rice_paper");
        assert_eq!(
            fresh.appearance.interface_font,
            crate::ui::themes::InterfaceFont::NotoSerif
        );
        assert!(!fresh.appearance.is_dark());
        assert_eq!(fresh.chrome.right_tab, RightTab::Appearance);
        assert_eq!(fresh.visuals.colormap, ColormapChoice::Turbo);
        assert_eq!(
            fresh.chrome.single_key_shortcuts,
            SingleKeyShortcutMode::RequireAlt
        );
        assert_eq!(fresh.chrome.toast_prefs, state.chrome.toast_prefs);

        // Disabled mode also round-trips cleanly.
        state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Disabled;
        let disabled_json = serde_json::to_string(&UiPrefs::from_state(&state)).unwrap();
        let disabled_back: UiPrefs = serde_json::from_str(&disabled_json).unwrap();
        assert_eq!(
            disabled_back.single_key_shortcuts,
            SingleKeyShortcutMode::Disabled
        );

        // Missing fields fall back to defaults; nonsense is clamped.
        let partial: UiPrefs =
            serde_json::from_str(r#"{"panels": {"workbench": {"width": 1e9}}, "appearance": {"theme_id": "no-such-theme"}, "sphere_scale": -4}"#).unwrap();
        partial.apply_to(&mut fresh);
        assert_eq!(
            fresh.chrome.panels.workbench.width,
            crate::ui::panels::MAX_WIDTH
        );
        assert_eq!(
            fresh.chrome.panels.inspector.side,
            crate::ui::panels::DockSide::Right,
            "missing = default"
        );
        assert_eq!(fresh.appearance.theme_id, "studio_navy");
        assert_eq!(
            fresh.appearance.interface_font,
            crate::ui::themes::InterfaceFont::WenKai
        );
        assert_eq!(fresh.visuals.sphere_scale, 0.2);
        assert_eq!(
            fresh.chrome.single_key_shortcuts,
            SingleKeyShortcutMode::Enabled,
            "legacy JSON without single_key_shortcuts defaults to Enabled"
        );
        assert_eq!(fresh.chrome.toast_prefs, ToastPrefs::default());

        // Out-of-range and NaN toast_prefs values are sanitized.
        let mut garbage = UiPrefs::default();
        garbage.toast_prefs.timeout_scale = f32::NAN;
        garbage.apply_to(&mut fresh);
        assert_eq!(fresh.chrome.toast_prefs.timeout_scale, 1.0);
        garbage.toast_prefs.timeout_scale = 999.0;
        garbage.apply_to(&mut fresh);
        assert_eq!(fresh.chrome.toast_prefs.timeout_scale, 10.0);
        garbage.toast_prefs.timeout_scale = 0.1;
        garbage.apply_to(&mut fresh);
        assert_eq!(fresh.chrome.toast_prefs.timeout_scale, 1.0);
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
        old.runtime.recording = Some(RecordingState {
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
            next.runtime.recording.is_none(),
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
    fn single_key_shortcut_mode_formatting_and_cycle() {
        assert_eq!(
            SingleKeyShortcutMode::Enabled.cycle(),
            SingleKeyShortcutMode::RequireAlt
        );
        assert_eq!(
            SingleKeyShortcutMode::RequireAlt.cycle(),
            SingleKeyShortcutMode::Disabled
        );
        assert_eq!(
            SingleKeyShortcutMode::Disabled.cycle(),
            SingleKeyShortcutMode::Enabled
        );

        assert_eq!(SingleKeyShortcutMode::Enabled.format_hint("R"), "R");
        assert_eq!(SingleKeyShortcutMode::RequireAlt.format_hint("R"), "Alt+R");
        assert_eq!(SingleKeyShortcutMode::Disabled.format_hint("R"), "");

        assert_eq!(
            SingleKeyShortcutMode::Enabled.format_pair_hint("1", "8", " – "),
            "1 – 8"
        );
        assert_eq!(
            SingleKeyShortcutMode::RequireAlt.format_pair_hint("1", "8", " – "),
            "Alt+1 – Alt+8"
        );
        assert_eq!(
            SingleKeyShortcutMode::Disabled.format_pair_hint("1", "8", " – "),
            ""
        );

        assert_eq!(
            SingleKeyShortcutMode::Enabled.format_tooltip("Reset simulation", "R"),
            "Reset simulation (R)"
        );
        assert_eq!(
            SingleKeyShortcutMode::RequireAlt.format_tooltip("Reset simulation", "R"),
            "Reset simulation (Alt+R)"
        );
        assert_eq!(
            SingleKeyShortcutMode::Disabled.format_tooltip("Reset simulation", "R"),
            "Reset simulation"
        );
    }

    #[test]
    fn colormap_sampling_bounded_and_distinct() {
        for map in ColormapChoice::ALL {
            let c0 = sample_colormap_rgb(map, 0.0);
            let c1 = sample_colormap_rgb(map, 1.0);
            for c in c0.iter().chain(c1.iter()) {
                assert!((0.0..=1.0).contains(c));
            }
            let diff = (c0[0] - c1[0]).abs() + (c0[1] - c1[1]).abs() + (c0[2] - c1[2]).abs();
            assert!(diff > 0.1, "colormap {map:?} endpoints too similar");
        }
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
            huge_state.sim.effective_config.simulation.passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        huge_state.recompute_effective();
        assert_eq!(
            huge_state.sim.effective_config.simulation.passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        huge_state.reset_all_overrides();
        assert_eq!(
            huge_state.sim.effective_config.simulation.passes_per_frame,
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
            zero_state.sim.effective_config.simulation.passes_per_frame,
            1
        );

        zero_state.set_param_override("simulation.passesPerFrame", 1e9);
        assert_eq!(
            zero_state.sim.effective_config.simulation.passes_per_frame,
            MAX_PASSES_PER_FRAME
        );
        zero_state.set_param_override("simulation.passesPerFrame", 0.0);
        assert_eq!(
            zero_state.sim.effective_config.simulation.passes_per_frame,
            1
        );
    }
}
