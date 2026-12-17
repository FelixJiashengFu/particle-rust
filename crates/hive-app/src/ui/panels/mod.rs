//! Dockable glass panels: the Workbench (presets, parameters, annealing, YAML) and the Inspector
//! (visuals, analytics, appearance) can each dock to any edge of the window or float, share an
//! edge with a draggable divider, be resized from the edge that faces the scene, be flicked off
//! the screen and pulled back from a peek tab.

mod chrome;
mod edges;
mod layout;
mod state;
#[cfg(test)]
mod tests;
mod widgets;

/// Minimum pointer target dimension in logical pixels (WCAG 2.2 SC 2.5.8).
pub const MIN_TARGET_SIZE: f32 = 24.0;
pub(super) const CHROME_EDGE_HALF: f32 = MIN_TARGET_SIZE * 0.5;

#[cfg(test)]
pub use chrome::{chrome, chrome_grip_rect, chrome_resize_zones};
pub use chrome::{chrome_grip, chrome_resize_handles, ChromeEvents};
pub use edges::{drop_target, flick_edge, resize_rect, Edges};
pub use layout::{clamp_onto, float_rect, DockLayout};
pub use state::{
    panel_action_label, panel_reset_label, DockSide, LayoutPreset, PanelId, PanelPlacement,
    PanelPrefs, RailSide, MAX_HEIGHT, MAX_WIDTH, MIN_HEIGHT, MIN_WIDTH,
};
#[cfg(test)]
pub use state::{MIN_FLOAT, SIZE_STEP, SPLIT_STEP};
#[cfg(test)]
pub use widgets::divider_hit_rect;
pub use widgets::{divider, paint_drop_preview, peek_tab};
