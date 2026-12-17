use egui::{Key, Modifiers, Pos2, Rect, Role, Sense, Ui};

use super::widgets::{a11y_label, paint_focus_ring_rect};

#[derive(Clone, Default)]
struct AccessiblePopoverState {
    open: bool,
    dismissed: bool,
    was_focused: bool,
    popup_rect: Option<Rect>,
}

fn rect_bridge(a: Rect, b: Rect) -> Rect {
    let expand = 4.0;
    if b.top() >= a.bottom() {
        Rect::from_min_max(
            Pos2::new(a.left().min(b.left()) - expand, a.bottom() - expand),
            Pos2::new(a.right().max(b.right()) + expand, b.top() + expand),
        )
    } else if a.top() >= b.bottom() {
        Rect::from_min_max(
            Pos2::new(a.left().min(b.left()) - expand, b.bottom() - expand),
            Pos2::new(a.right().max(b.right()) + expand, a.top() + expand),
        )
    } else if b.left() >= a.right() {
        Rect::from_min_max(
            Pos2::new(a.right() - expand, a.top().min(b.top()) - expand),
            Pos2::new(b.left() + expand, a.bottom().max(b.bottom()) + expand),
        )
    } else {
        Rect::from_min_max(
            Pos2::new(b.right() - expand, a.top().min(b.top()) - expand),
            Pos2::new(a.left() + expand, a.bottom().max(b.bottom()) + expand),
        )
    }
}

/// Attaches a WCAG 2.2 SC 1.4.13 accessible popover to `trigger_resp`:
/// - optionally paints a high-contrast focus ring when `trigger_resp.has_focus()`,
/// - opens on pointer hover or keyboard focus (unless a menu popup on `trigger_resp` is open),
/// - stays open when the pointer moves onto the popover or crosses the gap (SCR39 / F95),
/// - dismisses on `Escape` (consuming the key before parent modals) without moving focus.
///
/// Returns the popover's screen rect while open.
pub fn accessible_popover_with_ring(
    ui: &mut Ui,
    trigger_resp: &egui::Response,
    paint_focus_ring: bool,
    add_contents: impl FnOnce(&mut Ui),
) -> Option<Rect> {
    if paint_focus_ring {
        paint_focus_ring_rect(
            ui.painter(),
            trigger_resp,
            trigger_resp.rect.expand(2.0),
            4.0,
        );
    }

    let ctx = ui.ctx();
    let popup_id = trigger_resp.id.with("accessible_popover");
    let state_id = popup_id.with("state");
    let mut state = ctx
        .data(|d| d.get_temp::<AccessiblePopoverState>(state_id))
        .unwrap_or_default();

    let menu_open = egui::Popup::is_id_open(ctx, egui::Popup::default_response_id(trigger_resp));
    let pointer_pos = ctx.pointer_hover_pos();
    let trigger_hovered = trigger_resp.hovered() || trigger_resp.contains_pointer();
    let mut trigger_focused = trigger_resp.has_focus();
    let pointer_in_popup = state.open
        && state.popup_rect.is_some_and(|popup_rect| {
            pointer_pos.is_some_and(|pos| {
                popup_rect.expand(4.0).contains(pos)
                    || rect_bridge(trigger_resp.rect, popup_rect).contains(pos)
            })
        });

    let esc_pass_id = egui::Id::unique("accessible_popover_escape_pass");
    let current_pass = ctx.cumulative_pass_nr();
    let trigger_just_lost_focus =
        !trigger_focused && ctx.memory(|m| m.had_focus_last_frame(trigger_resp.id));
    let active_for_escape =
        trigger_hovered || trigger_focused || pointer_in_popup || trigger_just_lost_focus;
    let escape_this_pass = state.open
        && active_for_escape
        && (ctx.data(|d| d.get_temp::<u64>(esc_pass_id)) == Some(current_pass) || {
            let consumed = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
            if consumed {
                ctx.data_mut(|d| d.insert_temp(esc_pass_id, current_pass));
            }
            consumed
        });

    // Check Escape first because egui's begin_pass may surrender widget focus on Escape.
    // Consume Escape once per frame so parent modals do not close, dismiss all open popovers,
    // and keep focus on whichever trigger was focused (WCAG 1.4.13).
    if escape_this_pass {
        state.open = false;
        state.dismissed = true;
        state.popup_rect = None;
        if state.was_focused && (trigger_just_lost_focus || trigger_focused) {
            trigger_resp.request_focus();
            trigger_focused = true;
        }
    } else if menu_open || trigger_resp.clicked() {
        state.open = false;
        state.dismissed = true;
        state.popup_rect = None;
    } else {
        let active = trigger_hovered || trigger_focused || pointer_in_popup;
        if !active {
            state.open = false;
            state.dismissed = false;
            state.popup_rect = None;
        } else if !state.dismissed {
            state.open = true;
        }
    }
    state.was_focused = trigger_focused;

    let shown_rect = if state.open {
        let inner = egui::Popup::from_response(trigger_resp)
            .id(popup_id)
            .kind(egui::PopupKind::Tooltip)
            .open(true)
            .gap(4.0)
            .interactable(true)
            .sense(Sense::hover())
            .close_behavior(egui::PopupCloseBehavior::IgnoreClicks)
            .show(|ui| {
                ui.set_max_width(340.0);
                add_contents(ui);
            });
        let rect = inner.map(|r| r.response.rect);
        state.popup_rect = rect;
        rect
    } else {
        None
    };

    ctx.data_mut(|d| d.insert_temp(state_id, state));
    shown_rect
}

/// Attaches a WCAG 2.2 SC 1.4.13 accessible popover to `trigger_resp` and paints a focus ring
/// when focused.
pub fn accessible_popover(
    ui: &mut Ui,
    trigger_resp: &egui::Response,
    add_contents: impl FnOnce(&mut Ui),
) -> Option<Rect> {
    accessible_popover_with_ring(ui, trigger_resp, true, add_contents)
}

/// Convenience wrapper around [`accessible_popover`] for plain text explanations.
/// Also records `text` as the trigger's AccessKit description for screen readers.
pub fn accessible_popover_text(
    ui: &mut Ui,
    trigger_resp: &egui::Response,
    text: &str,
) -> Option<Rect> {
    trigger_resp
        .ctx
        .accesskit_node_builder(trigger_resp.id, |node| {
            node.set_description(text);
        });
    accessible_popover_with_ring(ui, trigger_resp, true, |ui| {
        ui.label(text);
    })
}

/// Like [`accessible_popover_text`], but skips painting a focus ring for controls that already
/// paint a custom focus ring (e.g. `icon_button`, `lens_tabs`, `lens_rail`, `swatch_card`).
pub fn accessible_popover_text_no_ring(
    ui: &mut Ui,
    trigger_resp: &egui::Response,
    text: &str,
) -> Option<Rect> {
    trigger_resp
        .ctx
        .accesskit_node_builder(trigger_resp.id, |node| {
            node.set_description(text);
        });
    accessible_popover_with_ring(ui, trigger_resp, false, |ui| {
        ui.label(text);
    })
}

/// Renders a keyboard-focusable text readout with an AccessKit `Role::Label`, focus ring, and
/// accessible popover (WCAG 2.2 SC 1.4.13 / 2.1.1 / 2.4.7).
pub fn focusable_label_popover(
    ui: &mut Ui,
    text: impl Into<egui::WidgetText>,
    a11y_text: &str,
    popover_text: &str,
) -> egui::Response {
    let resp = ui.add(egui::Label::new(text).sense(Sense::focusable_noninteractive()));
    a11y_label(&resp, Role::Label, a11y_text);
    let _ = accessible_popover_text(ui, &resp, popover_text);
    resp
}

/// Like [`focusable_label_popover`], but truncates the label to fit its container and uses the
/// full `label` text for both AccessKit and the accessible popover.
pub fn focusable_truncated_label_popover(
    ui: &mut Ui,
    text: impl Into<egui::WidgetText>,
    label: &str,
) -> egui::Response {
    let resp = ui.add(
        egui::Label::new(text)
            .truncate()
            .sense(Sense::focusable_noninteractive()),
    );
    a11y_label(&resp, Role::Label, label);
    let _ = accessible_popover_text(ui, &resp, label);
    resp
}

/// Renders a wrapped horizontal group as a single keyboard-focusable readout with a focus ring,
/// AccessKit label, and accessible popover (WCAG 2.2 SC 1.4.13 / 2.1.1 / 2.4.7).
pub fn focusable_popover_group(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    add_trigger: impl FnOnce(&mut Ui),
    add_popover: impl FnOnce(&mut Ui),
) -> egui::Response {
    let inner = ui.horizontal_wrapped(add_trigger);
    let resp = ui.interact(
        inner.response.rect,
        ui.make_persistent_id(id_salt),
        Sense::focusable_noninteractive(),
    );
    a11y_label(&resp, Role::Label, label);
    let _ = accessible_popover(ui, &resp, add_popover);
    resp
}
