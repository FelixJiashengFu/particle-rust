//! Keyboard and pointer camera controls for the ZAO molecule canvas.
use super::{Scene, KEY_ROTATE_FINE_STEP, KEY_ROTATE_STEP};
use egui::{Key, Modifiers, PointerButton, Ui};
use glam::Quat;

impl Scene {
    /// Clamps the inspected atom and, while the canvas has focus, keeps arrow keys for it.
    pub(super) fn handle_focused_keys(
        &mut self,
        ui: &Ui,
        response: &egui::Response,
        atom_count: usize,
    ) {
        if self.inspected.is_some_and(|i| i >= atom_count) {
            self.inspected = None;
        }
        if response.has_focus() {
            ui.ctx().memory_mut(|m| {
                m.set_focus_lock_filter(
                    response.id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        vertical_arrows: true,
                        ..Default::default()
                    },
                );
            });
            self.handle_keyboard(ui.ctx(), atom_count);
        }
    }

    pub(super) fn handle_keyboard(&mut self, ctx: &egui::Context, atom_count: usize) {
        let mut dyaw = 0.0_f32;
        let mut dpitch = 0.0_f32;
        let mut reset = false;
        let mut prev_atom = false;
        let mut next_atom = false;
        ctx.input_mut(|i| {
            if i.consume_key(Modifiers::SHIFT, Key::ArrowLeft) {
                dyaw -= KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
                dyaw -= KEY_ROTATE_STEP;
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowRight) {
                dyaw += KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
                dyaw += KEY_ROTATE_STEP;
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowUp) {
                dpitch -= KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                dpitch -= KEY_ROTATE_STEP;
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowDown) {
                dpitch += KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                dpitch += KEY_ROTATE_STEP;
            }
            reset =
                i.consume_key(Modifiers::NONE, Key::R) || i.consume_key(Modifiers::NONE, Key::Home);
            prev_atom = i.consume_key(Modifiers::NONE, Key::OpenBracket);
            next_atom = i.consume_key(Modifiers::NONE, Key::CloseBracket);
        });
        if reset {
            self.reset();
            return;
        }
        if dyaw != 0.0 || dpitch != 0.0 {
            self.rotation =
                (Quat::from_rotation_y(dyaw) * Quat::from_rotation_x(dpitch) * self.rotation)
                    .normalize();
        }
        if atom_count > 0 {
            if next_atom {
                self.inspected = Some(match self.inspected {
                    Some(idx) => (idx + 1) % atom_count,
                    None => 0,
                });
            } else if prev_atom {
                self.inspected = Some(match self.inspected {
                    Some(idx) => (idx + atom_count - 1) % atom_count,
                    None => atom_count - 1,
                });
            }
        }
    }

    pub(super) fn handle_camera_input(&mut self, ui: &Ui, response: &egui::Response) {
        if response.dragged_by(PointerButton::Primary) {
            let d = response.drag_delta();
            self.rotation = (Quat::from_rotation_y(d.x * 0.01)
                * Quat::from_rotation_x(d.y * 0.01)
                * self.rotation)
                .normalize();
        }
        if response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Middle)
        {
            self.pan += response.drag_delta();
        }
        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.01 {
                let factor = (1.0 + scroll_y * 0.002).clamp(0.5, 2.0);
                self.zoom = (self.zoom * factor).clamp(0.25, 6.0);
            }
        }
    }
}
