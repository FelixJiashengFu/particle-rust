use std::time::Duration;

use egui::{
    Align2, Color32, CornerRadius, FontId, Id, Key, Modifiers, Pos2, Rect, Role, Sense, Stroke,
    StrokeKind, Ui, Vec2, WidgetInfo,
};

use crate::ui::theme::{accent, strong, text_primary, text_secondary, wash};
use crate::ui::themes::pal;

use super::spring::{press_light, spring, SPRING_SLIDE, SPRING_STRETCH};
use super::{push, push_lit, GlassKind};

/// Default debounce window (250 ms) for search/filter live status announcements so rapid typing
/// does not flood screen readers.
pub const LIVE_STATUS_DEBOUNCE_SECS: f64 = 0.25;

/// Registers AccessKit metadata for a labeled interactive control (WCAG 2.2 SC 4.1.2 / G10).
pub fn a11y_label(resp: &egui::Response, role: Role, label: impl Into<String>) {
    let label = label.into();
    let enabled = resp.enabled();
    resp.widget_info(move || WidgetInfo::labeled(role, enabled, &label));
}

/// Registers AccessKit metadata for a selectable or toggleable control (WCAG 2.2 SC 4.1.2 / G10).
pub fn a11y_selected(resp: &egui::Response, role: Role, selected: bool, label: impl Into<String>) {
    let label = label.into();
    let enabled = resp.enabled();
    resp.widget_info(move || WidgetInfo::selected(role, enabled, selected, &label));
}

/// Attaches an accessible name to `resp` via AccessKit without overwriting its native widget
/// role, value, or numeric bounds (WCAG 2.2 SC 4.1.2 / G10 / G135 / ARIA14).
pub fn a11y_name(resp: &egui::Response, name: impl Into<String>) {
    let name = name.into();
    resp.ctx.accesskit_node_builder(resp.id, |node| {
        node.set_label(name);
    });
}

/// Attaches AccessKit live-region metadata to `resp` without moving keyboard focus
/// (WCAG 2.2 SC 4.1.3 / ARIA19 / ARIA22).
///
/// When `assertive` is `true`, emits `Role::Alert` with `Live::Assertive`; otherwise emits
/// `Role::Status` with `Live::Polite`. Marks the node `live_atomic` and caches the last
/// announced summary in `egui` temporary data keyed by `resp.id`. Returns `true` when the
/// summary string changed since the previous frame.
pub fn a11y_live_region(resp: &egui::Response, assertive: bool, summary: &str) -> bool {
    let cache_id = resp.id.with("a11y_live_last_summary");
    let (cached_label, changed) = resp.ctx.data_mut(|d| {
        let entry = d.get_temp_mut_or_default::<String>(cache_id);
        let changed = entry.as_str() != summary;
        if changed {
            entry.clear();
            entry.push_str(summary);
        }
        (entry.clone(), changed)
    });
    resp.ctx.accesskit_node_builder(resp.id, |node| {
        if assertive {
            node.set_role(Role::Alert);
            node.set_live(egui::accesskit::Live::Assertive);
        } else {
            node.set_role(Role::Status);
            node.set_live(egui::accesskit::Live::Polite);
        }
        node.set_live_atomic();
        node.set_label(cached_label);
    });
    changed
}

fn normalize_live_text(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[derive(Clone, Default)]
struct LiveStatusState {
    pending: String,
    pending_since: f64,
    has_pending: bool,
    announced: String,
}

/// Mounts a persistent polite AccessKit `Role::Status` (`Live::Polite`, `live_atomic`) node
/// keyed by `id` without moving keyboard focus or occupying visual layout space
/// (WCAG 2.2 SC 4.1.3 / ARIA22).
pub fn a11y_live_status(ui: &mut Ui, id: Id, message: &str) -> bool {
    a11y_live_status_debounced(ui, id, message, 0.0)
}

/// Like [`a11y_live_status`], but debounces updates by `debounce_secs` so rapid typing does
/// not flood assistive technology. Always mounts the persistent node before text changes so
/// UIA, NSAccessibility, and AT-SPI observe subsequent updates. Returns `true` only on frames
/// when the announced label actually changes.
pub fn a11y_live_status_debounced(ui: &mut Ui, id: Id, message: &str, debounce_secs: f64) -> bool {
    let rect = Rect::from_min_size(ui.next_widget_position(), Vec2::splat(1.0));
    let resp = ui.interact(rect, id, Sense::empty());
    let normalized = normalize_live_text(message);
    let now = ui.ctx().input(|i| i.time);
    let state_id = resp.id.with("a11y_live_status_state");
    let debounce = debounce_secs.max(0.0);

    let (announced, changed, repaint_after) = ui.ctx().data_mut(|d| {
        let state = d.get_temp_mut_or_default::<LiveStatusState>(state_id);
        if debounce <= 0.0 {
            let changed = state.announced != normalized;
            if changed {
                state.announced = normalized;
            }
            state.has_pending = false;
            return (state.announced.clone(), changed, None);
        }

        if normalized == state.announced {
            state.has_pending = false;
            state.pending.clear();
            return (state.announced.clone(), false, None);
        }

        if !state.has_pending || state.pending != normalized {
            state.pending = normalized;
            state.pending_since = now;
            state.has_pending = true;
            return (state.announced.clone(), false, Some(debounce));
        }

        let elapsed = (now - state.pending_since).max(0.0);
        if elapsed >= debounce {
            state.announced = state.pending.clone();
            state.has_pending = false;
            (state.announced.clone(), true, None)
        } else {
            (
                state.announced.clone(),
                false,
                Some((debounce - elapsed).max(0.01)),
            )
        }
    });

    if let Some(secs) = repaint_after {
        ui.ctx()
            .request_repaint_after(Duration::from_secs_f64(secs));
    }

    ui.ctx().accesskit_node_builder(resp.id, |node| {
        node.set_role(Role::Status);
        node.set_live(egui::accesskit::Live::Polite);
        node.set_live_atomic();
        node.set_label(announced);
    });

    changed
}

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
/// - paints a high-contrast focus ring when `trigger_resp.has_focus()`,
/// - opens on pointer hover or keyboard focus,
/// - stays open when the pointer moves onto the popover or crosses the gap (SCR39 / F95),
/// - dismisses on `Escape` (consuming the key before parent modals) without moving focus.
///
/// Returns the popover's screen rect while open.
pub fn accessible_popover(
    ui: &mut Ui,
    trigger_resp: &egui::Response,
    add_contents: impl FnOnce(&mut Ui),
) -> Option<Rect> {
    paint_focus_ring_rect(
        ui.painter(),
        trigger_resp,
        trigger_resp.rect.expand(2.0),
        4.0,
    );

    let ctx = ui.ctx();
    let popup_id = egui::Popup::default_response_id(trigger_resp);
    let state_id = popup_id.with("accessible_popover_state");
    let mut state = ctx
        .data(|d| d.get_temp::<AccessiblePopoverState>(state_id))
        .unwrap_or_default();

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

    // Check Escape first because egui's begin_pass may surrender widget focus on Escape.
    // Consume Escape so parent modals do not close, and keep focus on the trigger (WCAG 1.4.13).
    if state.open && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
        state.open = false;
        state.dismissed = true;
        state.popup_rect = None;
        if state.was_focused {
            trigger_resp.request_focus();
            trigger_focused = true;
        }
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

/// Convenience wrapper around [`accessible_popover`] for plain text explanations.
pub fn accessible_popover_text(
    ui: &mut Ui,
    trigger_resp: &egui::Response,
    text: &str,
) -> Option<Rect> {
    accessible_popover(ui, trigger_resp, |ui| {
        ui.label(text);
    })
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

/// Returns `(core, halo)` colors for a high-contrast keyboard focus ring that stays legible on
/// both dark and light liquid-glass themes as well as over accent borders and gradient swatches.
pub fn focus_ring_colors() -> (Color32, Color32) {
    if pal().dark {
        (
            Color32::from_rgb(245, 249, 255),
            Color32::from_rgba_unmultiplied(10, 14, 22, 220),
        )
    } else {
        (
            Color32::from_rgb(16, 20, 28),
            Color32::from_rgba_unmultiplied(255, 255, 255, 235),
        )
    }
}

/// Paints a theme-aware keyboard focus ring around a rounded rectangle when `resp.has_focus()`
/// is true (WCAG 2.2 SC 2.4.7 / G195).
pub fn paint_focus_ring_rect(
    painter: &egui::Painter,
    resp: &egui::Response,
    rect: Rect,
    radius: f32,
) {
    if !resp.has_focus() {
        return;
    }
    let (core, halo) = focus_ring_colors();
    let rounding = CornerRadius::same(radius.clamp(0.0, 255.0).round() as u8);
    painter.rect_stroke(rect, rounding, Stroke::new(3.5, halo), StrokeKind::Middle);
    painter.rect_stroke(rect, rounding, Stroke::new(1.75, core), StrokeKind::Middle);
}

/// Paints a theme-aware keyboard focus ring around a circle when `resp.has_focus()` is true
/// (WCAG 2.2 SC 2.4.7 / G195).
pub fn paint_focus_ring_circle(
    painter: &egui::Painter,
    resp: &egui::Response,
    center: Pos2,
    radius: f32,
) {
    if !resp.has_focus() {
        return;
    }
    let (core, halo) = focus_ring_colors();
    painter.circle_stroke(center, radius, Stroke::new(3.5, halo));
    painter.circle_stroke(center, radius, Stroke::new(1.75, core));
}

/// A segmented control whose selection is a glass lens that travels on a spring.
/// Returns `true` when the selection changed.
pub fn lens_tabs(ui: &mut Ui, id: Id, labels: &[&str], selected: &mut usize) -> bool {
    let n = labels.len().max(1);
    let height = 30.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect.expand(4.0));
    painter.rect_filled(rect, CornerRadius::same((height * 0.5) as u8), wash(10));
    let font = FontId::proportional(13.0);
    let seg_w = rect.width() / n as f32;
    let mut changed = false;
    let mut pressed_at = None;
    let mut resps = Vec::with_capacity(labels.len());
    for i in 0..labels.len() {
        let seg = Rect::from_min_size(
            Pos2::new(rect.left() + seg_w * i as f32, rect.top()),
            Vec2::new(seg_w, height),
        );
        let resp = ui
            .interact(seg, id.with(("tab", i)), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        if resp.clicked() {
            pressed_at = resp.interact_pointer_pos();
            if *selected != i {
                *selected = i;
                changed = true;
            }
        }
        resps.push((seg, resp));
    }
    *selected = (*selected).min(n - 1);
    let target_x = rect.left() + seg_w * *selected as f32;
    let ctx = ui.ctx().clone();
    let x = spring(&ctx, id.with("lens_x"), target_x, SPRING_SLIDE);
    let travel = (x - target_x).abs();
    let w = spring(
        &ctx,
        id.with("lens_w"),
        seg_w + (travel * 0.35).min(seg_w * 0.6),
        SPRING_STRETCH,
    );
    let lens = Rect::from_min_size(
        Pos2::new(x + (seg_w - w) * 0.5, rect.top()),
        Vec2::new(w, height),
    )
    .shrink(2.0)
    .intersect(rect);
    let light = press_light(&ctx, id, pressed_at.is_some());
    let light_at = pressed_at.unwrap_or(lens.center());
    push_lit(
        &ctx,
        lens,
        lens.height() * 0.5,
        GlassKind::Lens,
        1.0,
        Some((light_at, light)),
    );
    for (i, label) in labels.iter().enumerate() {
        let center = Pos2::new(rect.left() + seg_w * (i as f32 + 0.5), rect.center().y);
        let near_lens = 1.0 - ((center.x - lens.center().x).abs() / seg_w).clamp(0.0, 1.0);
        let col = lerp_color(text_secondary(), strong(), near_lens);
        let mut job = egui::text::LayoutJob::single_section(
            (*label).to_string(),
            egui::TextFormat::simple(font.clone(), col),
        );
        job.wrap = egui::text::TextWrapping {
            max_rows: 1,
            break_anywhere: true,
            overflow_character: Some('…'),
            max_width: (seg_w - 8.0).max(12.0),
        };
        let galley = ui.fonts_mut(|f| f.layout_job(job));
        let truncated = galley.text().ends_with('…');
        painter.galley(center - galley.size() * 0.5, galley, col);
        if let Some((seg, resp)) = resps.get(i) {
            if truncated {
                let _ = resp.clone().on_hover_text(*label);
            }
            a11y_selected(resp, Role::Tab, *selected == i, *label);
            paint_focus_ring_rect(
                &painter,
                resp,
                seg.shrink(1.0),
                (height * 0.5 - 1.0).max(2.0),
            );
        }
    }
    changed
}

/// A vertical rail of icon buttons with the same travelling lens. Returns the clicked index.
pub fn lens_rail(
    ui: &mut Ui,
    id: Id,
    count: usize,
    selected: usize,
    cell: f32,
    mut paint_item: impl FnMut(&egui::Painter, usize, Rect, Color32),
    mut hover_text: impl FnMut(usize) -> String,
) -> Option<usize> {
    let count = count.max(1);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(cell, cell * count as f32), Sense::hover());
    let painter = ui.painter_at(rect.expand(4.0));
    let mut clicked = None;
    let mut pressed_at = None;
    let mut hovered = None;
    let mut resps = Vec::with_capacity(count);
    for i in 0..count {
        let r = Rect::from_min_size(
            Pos2::new(rect.left(), rect.top() + cell * i as f32),
            Vec2::splat(cell),
        );
        let label = hover_text(i);
        let resp = ui
            .interact(r, id.with(("rail", i)), Sense::click())
            .on_hover_text(&label);
        if resp.hovered() {
            hovered = Some(i);
        }
        if resp.clicked() {
            clicked = Some(i);
            pressed_at = resp.interact_pointer_pos();
        }
        resps.push((r, resp, label));
    }
    let sel = clicked.unwrap_or(selected).min(count - 1);
    let ctx = ui.ctx().clone();
    let target_y = rect.top() + cell * sel as f32;
    let y = spring(&ctx, id.with("rail_y"), target_y, SPRING_SLIDE);
    let travel = (y - target_y).abs();
    let h = spring(
        &ctx,
        id.with("rail_h"),
        cell + (travel * 0.35).min(cell * 0.6),
        SPRING_STRETCH,
    );
    let lens = Rect::from_min_size(
        Pos2::new(rect.left(), y + (cell - h) * 0.5),
        Vec2::new(cell, h),
    )
    .shrink(3.0)
    .intersect(rect);
    let light = press_light(&ctx, id, pressed_at.is_some());
    push_lit(
        &ctx,
        lens,
        lens.width().min(lens.height()) * 0.5,
        GlassKind::Lens,
        1.0,
        Some((pressed_at.unwrap_or(lens.center()), light)),
    );
    for (i, (r, resp, label)) in resps.iter().enumerate() {
        let near = 1.0 - ((r.center().y - lens.center().y).abs() / cell).clamp(0.0, 1.0);
        let mut col = lerp_color(text_secondary(), strong(), near);
        if hovered == Some(i) && near < 0.5 {
            col = text_primary();
        }
        paint_item(&painter, i, r.shrink(cell * 0.27), col);
        a11y_selected(resp, Role::RadioButton, sel == i, label.as_str());
        paint_focus_ring_rect(&painter, resp, r.shrink(1.5), (cell * 0.5 - 1.5).max(2.0));
    }
    clicked
}

/// A floating glass card: records its glass and runs `add_contents` inside it.
/// The card is an [`egui::Area`] above the viewport, so it takes the pointer from the scene.
#[allow(clippy::too_many_arguments)]
pub fn card<R>(
    ctx: &egui::Context,
    id: Id,
    order: egui::Order,
    rect: Rect,
    radius: f32,
    kind: GlassKind,
    opacity: f32,
    padding: egui::Margin,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    push(ctx, rect, radius, kind, opacity);
    egui::Area::new(id)
        .order(order)
        .fixed_pos(rect.min)
        .constrain(false)
        .show(ctx, |ui| {
            ui.set_opacity(opacity.clamp(0.0, 1.0));
            let _ = ui.allocate_rect(rect, Sense::hover());
            let inner = rect - padding;
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(inner)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            child.set_clip_rect(rect.shrink(1.0));
            add_contents(&mut child)
        })
}

/// A floating glass surface sized by its contents and placed by `pivot` at `pos`; its glass is
/// recorded once its size is known. `radius = None` makes a capsule.
#[allow(clippy::too_many_arguments)]
pub fn floating<R>(
    ctx: &egui::Context,
    id: Id,
    pivot: Align2,
    pos: Pos2,
    kind: GlassKind,
    radius: Option<f32>,
    margin: egui::Margin,
    opacity: f32,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<R> {
    let inner = egui::Area::new(id)
        .order(egui::Order::Middle)
        .pivot(pivot)
        .fixed_pos(pos)
        .constrain(false)
        .show(ctx, |ui| {
            ui.set_opacity(opacity.clamp(0.0, 1.0));
            egui::Frame::NONE
                .inner_margin(margin)
                .show(ui, add_contents)
                .inner
        });
    let rect = inner.response.rect;
    let r = radius
        .unwrap_or(rect.height() * 0.5)
        .min(rect.height() * 0.5);
    push(ctx, rect, r, kind, opacity);
    inner
}

/// A small icon button for glass toolbars: no fill at rest, a faint white wash on hover, the
/// accent when `active`. Requires a non-empty accessible `label` for screen readers.
pub fn icon_button(
    ui: &mut Ui,
    size: f32,
    active: bool,
    label: &str,
    paint: impl FnOnce(&egui::Painter, Rect, Color32),
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click());
    a11y_selected(&resp, Role::Button, active, label);
    let painter = ui.painter_at(rect.expand(4.0));
    let wash = if resp.is_pointer_button_down_on() {
        wash(34)
    } else if resp.hovered() {
        wash(20)
    } else if active {
        wash(14)
    } else {
        Color32::TRANSPARENT
    };
    if wash != Color32::TRANSPARENT {
        painter.rect_filled(rect, CornerRadius::same((size * 0.5) as u8), wash);
    }
    let col = if active {
        accent()
    } else if resp.hovered() {
        strong()
    } else {
        text_primary()
    };
    paint(&painter, rect.shrink(size * 0.26), col);
    paint_focus_ring_circle(&painter, &resp, rect.center(), size * 0.5 + 1.0);
    resp
}

/// Like [`icon_button`], with a hover tooltip matching the accessible label.
pub fn icon_button_labeled(
    ui: &mut Ui,
    size: f32,
    active: bool,
    label: &str,
    paint: impl FnOnce(&egui::Painter, Rect, Color32),
) -> egui::Response {
    icon_button(ui, size, active, label, paint).on_hover_text(label)
}

/// A hairline separator for glass toolbars.
pub fn hairline_v(ui: &mut Ui, height: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(9.0, height), Sense::hover());
    ui.painter().line_segment(
        [
            Pos2::new(rect.center().x, rect.top() + height * 0.2),
            Pos2::new(rect.center().x, rect.bottom() - height * 0.2),
        ],
        Stroke::new(1.0, wash(28)),
    );
}

pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(
        l(a.r(), b.r()),
        l(a.g(), b.g()),
        l(a.b(), b.b()),
        l(a.a(), b.a()),
    )
}
