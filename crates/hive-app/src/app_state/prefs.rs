use clap::ValueEnum;
use serde::{Deserialize, Serialize};

use crate::app_state::chrome::{LeftTab, RightTab, SingleKeyShortcutMode};
use crate::app_state::visuals::VisualSettingsState;
use crate::app_state::StudioState;
use crate::choices::{ColorModeChoice, ColormapChoice};
use crate::ui::glass::GlassPrefs;
use crate::ui::panels::PanelPrefs;
use crate::ui::themes::AppearanceState;
use crate::ui::toasts::ToastPrefs;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::i18n::UiLang;
    use hive_core::builtin_presets;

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
        let partial: UiPrefs = serde_json::from_str(
            r#"{"panels": {"workbench": {"width": 1e9}}, "appearance": {"theme_id": "no-such-theme"}, "sphere_scale": -4}"#,
        )
        .unwrap();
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
}
