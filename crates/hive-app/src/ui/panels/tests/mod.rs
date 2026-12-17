mod a11y_and_hit_targets;
mod grip_menu;
mod layout_and_docking;

use egui::{Pos2, Rect, Vec2};

pub(super) fn screen() -> Rect {
    Rect::from_min_size(Pos2::ZERO, Vec2::new(1480.0, 920.0))
}

pub(super) fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}
