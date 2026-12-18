//! Focusable, labelled plot canvases with keyboard focus locks and live status text.
use super::*;

pub(super) fn accessible_plot_canvas(
    ui: &mut Ui,
    id_salt: &str,
    height: f32,
    label: &str,
    paint: impl FnOnce(&egui::Response, &egui::Painter) -> Option<String>,
) -> egui::Response {
    accessible_plot_canvas_with_ui(ui, id_salt, height, label, Sense::click(), |_, r, p| {
        paint(r, p)
    })
}

/// Focusable, labelled plot canvas whose painter also receives the `Ui`, for plots that read
/// scroll and drag input (pan/zoom) in addition to keyboard focus.
pub(super) fn accessible_plot_canvas_with_ui(
    ui: &mut Ui,
    id_salt: &str,
    height: f32,
    label: &str,
    sense: Sense,
    paint: impl FnOnce(&Ui, &egui::Response, &egui::Painter) -> Option<String>,
) -> egui::Response {
    let (_, rect) = ui.allocate_space(vec2(ui.available_width(), height));
    let resp = ui.interact(rect, ui.make_persistent_id(id_salt), sense);
    if resp.has_focus() {
        if resp.gained_focus() {
            ui.ctx().request_repaint();
        }
        ui.memory_mut(|m| {
            m.set_focus_lock_filter(
                resp.id,
                EventFilter {
                    tab: false,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: true,
                },
            );
        });
    }
    glass::a11y_label(&resp, Role::Canvas, label);
    let painter = ui.painter_at(rect);
    let live_message = paint(ui, &resp, &painter);
    let ring_painter = ui.painter_at(rect.expand(4.0));
    glass::paint_focus_ring_rect(&ring_painter, &resp, rect, 10.0);
    glass::a11y_live_status(
        ui,
        resp.id.with("live_status"),
        live_message.as_deref().unwrap_or(""),
    );
    resp
}
