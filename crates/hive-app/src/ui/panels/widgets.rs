use egui::{Pos2, Rect, Vec2};

use crate::ui::glass::{self, GlassKind, SPRING_SLIDE};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, border, text_secondary};

use super::state::{DockSide, PanelId};
use super::MIN_TARGET_SIZE;

/// The 24 px thick hit rectangle for the divider between two panels sharing an edge, centered on
/// `GAP`.
pub fn divider_hit_rect(side: DockSide, rect: Rect) -> Rect {
    let vertical_stack = side.is_vertical_edge();
    if vertical_stack {
        let pad = ((MIN_TARGET_SIZE - rect.height()) * 0.5).max(0.0);
        rect.expand2(Vec2::new(0.0, pad))
    } else {
        let pad = ((MIN_TARGET_SIZE - rect.width()) * 0.5).max(0.0);
        rect.expand2(Vec2::new(pad, 0.0))
    }
}

/// The divider between two panels sharing an edge. Returns the drag along the edge.
pub fn divider(ctx: &egui::Context, side: DockSide, rect: Rect, lang: UiLang) -> Option<f32> {
    let vertical_stack = side.is_vertical_edge();
    let hit = divider_hit_rect(side, rect);
    let label = lang.tr(Msg::ResizePanelSplitDivider);
    let mut out = None;
    egui::Area::new(egui::Id::unique("panel_divider"))
        .order(egui::Order::Middle)
        .fixed_pos(hit.min)
        .constrain(false)
        .show(ctx, |ui| {
            let r = ui
                .allocate_rect(hit, egui::Sense::drag())
                .on_hover_cursor(if vertical_stack {
                    egui::CursorIcon::ResizeRow
                } else {
                    egui::CursorIcon::ResizeColumn
                });
            glass::a11y_label(&r, egui::Role::Splitter, label);
            let active = r.hovered() || r.dragged() || r.has_focus();
            let c = hit.center();
            let bar = if vertical_stack {
                Rect::from_center_size(c, Vec2::new(if active { 52.0 } else { 36.0 }, 4.0))
            } else {
                Rect::from_center_size(c, Vec2::new(4.0, if active { 52.0 } else { 36.0 }))
            };
            ui.painter()
                .rect_filled(bar, 2.0, if active { accent() } else { border() });
            glass::paint_focus_ring_rect(ui.painter(), &r, bar.expand(2.0), 4.0);
            if r.dragged() {
                let d = r.drag_delta();
                out = Some(if vertical_stack { d.y } else { d.x });
            }
        });
    out
}

/// A peek tab for a hidden panel. Returns `true` when it is clicked or pulled inward.
pub fn peek_tab(
    ctx: &egui::Context,
    id: PanelId,
    rect: Rect,
    side: DockSide,
    lang: UiLang,
) -> bool {
    let key = egui::Id::unique(("peek_tab", id.index()));
    let hovered_before = ctx.data(|d| d.get_temp::<bool>(key.with("hot")).unwrap_or(false));
    let grow = glass::spring(
        ctx,
        key.with("grow"),
        if hovered_before { 1.0 } else { 0.0 },
        SPRING_SLIDE,
    )
    .clamp(0.0, 1.5);
    let inward = -side.outward();
    let extra = 10.0 * grow;
    let r = match side {
        DockSide::Left => Rect::from_min_max(rect.min, rect.max + Vec2::new(extra, 0.0)),
        DockSide::Right => Rect::from_min_max(rect.min - Vec2::new(extra, 0.0), rect.max),
        DockSide::Top => Rect::from_min_max(rect.min, rect.max + Vec2::new(0.0, extra)),
        _ => Rect::from_min_max(rect.min - Vec2::new(0.0, extra), rect.max),
    };
    glass::push(
        ctx,
        r,
        r.width().min(r.height()) * 0.5,
        GlassKind::Dock,
        1.0,
    );
    let mut open = false;
    egui::Area::new(key)
        .order(egui::Order::Middle)
        .fixed_pos(r.min)
        .constrain(false)
        .show(ctx, |ui| {
            let label = match id {
                PanelId::Workbench => lang.tr(Msg::ShowTheWorkbenchClickOrPull),
                PanelId::Inspector => lang.tr(Msg::ShowTheInspectorClickOrPull),
            };
            let resp = ui
                .allocate_rect(r, egui::Sense::click_and_drag())
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            glass::accessible_popover_text(ui, &resp, label);
            glass::a11y_label(&resp, egui::Role::Button, label);
            let hot = resp.hovered() || resp.dragged() || resp.has_focus();
            ui.ctx().data_mut(|d| d.insert_temp(key.with("hot"), hot));
            if resp.clicked() {
                open = true;
            }
            if resp.dragged() {
                let pulled: f32 = ui
                    .ctx()
                    .data(|d| d.get_temp(key.with("pull")).unwrap_or(0.0));
                let pulled = pulled + resp.drag_delta().dot(inward);
                ui.ctx()
                    .data_mut(|d| d.insert_temp(key.with("pull"), pulled));
                if pulled > 22.0 {
                    open = true;
                }
            } else {
                ui.ctx()
                    .data_mut(|d| d.insert_temp(key.with("pull"), 0.0_f32));
            }
            let c = r.center();
            let n = Vec2::new(-inward.y, inward.x);
            let col = if resp.hovered() || resp.has_focus() {
                accent()
            } else {
                text_secondary()
            };
            ui.painter().add(egui::Shape::line(
                vec![
                    c - inward * 2.0 + n * 4.0,
                    c + inward * 2.0,
                    c - inward * 2.0 - n * 4.0,
                ],
                egui::Stroke::new(1.6, col),
            ));
            glass::paint_focus_ring_rect(
                ui.painter(),
                &resp,
                r.shrink(1.0),
                (r.width().min(r.height()) * 0.5 - 1.0).max(2.0),
            );
        });
    if open {
        ctx.data_mut(|d| d.insert_temp(key.with("hot"), false));
    }
    open
}

/// While a panel is dragged: where it would land, and magnets on the window's edges.
pub fn paint_drop_preview(
    ctx: &egui::Context,
    screen: Rect,
    area: Rect,
    target: DockSide,
    preview: Option<Rect>,
) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("dock_preview"),
    ));
    let a = accent();
    if let Some(r) = preview {
        painter.rect_filled(
            r,
            22.0,
            egui::Color32::from_rgba_unmultiplied(a.r(), a.g(), a.b(), 40),
        );
        painter.rect_stroke(r, 22.0, egui::Stroke::new(1.5, a), egui::StrokeKind::Inside);
    }
    let magnets = [
        (
            DockSide::Left,
            Rect::from_center_size(
                Pos2::new(screen.left() + 8.0, area.center().y),
                Vec2::new(5.0, 64.0),
            ),
        ),
        (
            DockSide::Right,
            Rect::from_center_size(
                Pos2::new(screen.right() - 8.0, area.center().y),
                Vec2::new(5.0, 64.0),
            ),
        ),
        (
            DockSide::Top,
            Rect::from_center_size(
                Pos2::new(area.center().x, area.top() + 4.0),
                Vec2::new(64.0, 5.0),
            ),
        ),
        (
            DockSide::Bottom,
            Rect::from_center_size(
                Pos2::new(area.center().x, screen.bottom() - 8.0),
                Vec2::new(64.0, 5.0),
            ),
        ),
    ];
    for (side, r) in magnets {
        let on = side == target;
        painter.rect_filled(
            r.expand(if on { 2.0 } else { 0.0 }),
            3.0,
            if on { a } else { border() },
        );
    }
}
