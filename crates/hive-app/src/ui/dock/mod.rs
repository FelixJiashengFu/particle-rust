//! The floating glass chrome around the viewport: the three capsules of the top bar, the tool
//! rail with its travelling lens, the brush popover, the camera capsule and the status bar.
//! Everything floats over a full-window scene, so the glass always has particles to bend.

mod camera_pill;
mod layout_menu;
mod status_bar;
#[cfg(test)]
mod tests;
mod tool_rail;
mod top_bar;

use egui::{Align2, Id, Pos2, RichText, Ui};

use crate::ui::glass::{self, GlassKind};
use crate::ui::icons::{self, Icon};
use crate::ui::panels::DockLayout;

pub use camera_pill::{camera_pill_rect, show_camera_pill};
pub use status_bar::{show_status_bar, Telemetry, TimelineInfo};
pub use tool_rail::{brush_popover_rect, show_tool_rail};
pub use top_bar::show_top_bar;

pub const MARGIN: f32 = 12.0;
pub const BAR_HEIGHT: f32 = 44.0;
pub const GAP: f32 = 10.0;
const SINGLE_ROW_WIDTH: f32 = 1380.0;

fn top_bar_uses_two_rows(screen_width: f32) -> bool {
    screen_width < SINGLE_ROW_WIDTH
}

pub(crate) fn top_bar_height(screen_width: f32) -> f32 {
    if top_bar_uses_two_rows(screen_width) {
        BAR_HEIGHT * 2.0 + GAP
    } else {
        BAR_HEIGHT
    }
}
pub(super) const RAIL_CELL: f32 = 38.0;

/// Where everything goes this frame: the dockable panels' geometry.
pub type StudioLayout = DockLayout;

pub(super) fn bar_pill<R>(
    ctx: &egui::Context,
    id: &str,
    pivot: Align2,
    pos: Pos2,
    add: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    glass::floating(
        ctx,
        Id::unique(id),
        pivot,
        pos,
        GlassKind::Dock,
        None,
        egui::Margin::symmetric(8, 6),
        1.0,
        |ui| {
            ui.horizontal(|ui| {
                ui.set_height(BAR_HEIGHT - 12.0);
                ui.spacing_mut().item_spacing.x = 4.0;
                add(ui)
            })
            .inner
        },
    )
}

pub(super) fn icon(ui: &mut Ui, which: Icon, active: bool, tip: &str) -> bool {
    glass::icon_button_labeled(ui, 32.0, active, tip, |p, r, c| {
        icons::paint(p, which, r, c)
    })
    .clicked()
}

pub(super) fn text_button(ui: &mut Ui, text: &str, tip: &str) -> bool {
    let resp = ui.add(egui::Button::new(RichText::new(text).size(12.5)).corner_radius(14));
    glass::accessible_popover_text(ui, &resp, tip);
    resp.clicked()
}

#[cfg(test)]
mod accesskit_tests;
