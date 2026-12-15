use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::ui::glass::GlassPrefs;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::panels::PanelPrefs;
use crate::ui::themes::ThemeGroup;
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

impl UiChromeState {
    pub fn new(lang: UiLang) -> Self {
        Self {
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
        }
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
        push_toast(&mut self.toasts, &mut self.next_toast_id, msg.into(), kind);
    }

    /// Reports a localized override rejection toast, coalescing consecutive errors with the
    /// same prefix so continuous slider drags do not flood the toast queue.
    pub fn report_override_error(&mut self, prefix_msg: Msg, detail: &str) {
        let prefix = self.lang.tr(prefix_msg);
        let text = format!("{prefix}: {detail}");
        if let Some(last) = self.toasts.last_mut() {
            if last.kind == ToastKind::Error && last.text.starts_with(prefix) {
                last.text = text;
                last.elapsed = Duration::ZERO;
                last.dismissed = false;
                return;
            }
        }
        self.set_status(text, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
