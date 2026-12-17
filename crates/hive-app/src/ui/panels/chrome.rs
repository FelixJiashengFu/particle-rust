use egui::{CursorIcon, Id, Pos2, Rect, Role, Sense, Stroke, Ui, Vec2};

use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, border, labeled_compact_button};

use super::edges::Edges;
use super::state::{panel_action_label, panel_reset_label, DockSide, PanelId};
use super::{CHROME_EDGE_HALF, MIN_TARGET_SIZE};

/// What happened on a panel's chrome this frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChromeEvents {
    pub drag_started: Option<Pos2>,
    pub dragging: Option<Pos2>,
    pub drag_stopped: Option<Pos2>,
    pub double_clicked: bool,
    /// A dock side chosen from the grip's menu; `None` inside means "hide".
    pub menu: Option<Option<DockSide>>,
    /// Edges dragged to resize, and by how much this frame.
    pub resize: Option<(Edges, Vec2)>,
    /// Discrete `(width_steps, height_steps)` requested from the grip context menu.
    pub resize_step: Option<(i8, i8)>,
    /// Whether "reset size" was clicked in the grip context menu.
    pub reset_size: bool,
    /// Discrete split ratio step requested from the grip context menu.
    pub split_step: Option<i8>,
    /// Whether "reset split" was clicked in the grip context menu.
    pub reset_split: bool,
}

/// The top drag-grip rectangle for a panel card: 24 px tall (`rect.top() + 1..25`), sitting
/// cleanly inside the 26 px top inner margin above the panel's tab bar.
pub fn chrome_grip_rect(rect: Rect) -> Rect {
    let inset = MIN_TARGET_SIZE.min(rect.width() * 0.25);
    Rect::from_min_max(
        Pos2::new(rect.left() + inset, rect.top() + 1.0),
        Pos2::new(rect.right() - inset, rect.top() + 1.0 + MIN_TARGET_SIZE),
    )
}

fn push_floating_corner_zones(rect: Rect, c: f32, zones: &mut Vec<(Rect, Edges, CursorIcon)>) {
    let corner = |x: f32, y: f32| Rect::from_center_size(Pos2::new(x, y), Vec2::splat(c));
    let specs = [
        (
            rect.right() - c * 0.5,
            rect.bottom() - c * 0.5,
            (false, true, false, true),
            CursorIcon::ResizeNwSe,
        ),
        (
            rect.left() + c * 0.5,
            rect.bottom() - c * 0.5,
            (true, false, false, true),
            CursorIcon::ResizeNeSw,
        ),
        (
            rect.right() - c * 0.5,
            rect.top() + c * 0.5,
            (false, true, true, false),
            CursorIcon::ResizeNeSw,
        ),
        (
            rect.left() + c * 0.5,
            rect.top() + c * 0.5,
            (true, false, true, false),
            CursorIcon::ResizeNwSe,
        ),
    ];
    for (x, y, (left, right, top, bottom), cursor) in specs {
        zones.push((
            corner(x, y),
            Edges {
                left,
                right,
                top,
                bottom,
            },
            cursor,
        ));
    }
}

/// Resize handles for a panel card: 24×24 corner squares for floating cards and 24 px edge strips
/// centered on each active panel border (12 px inside the panel margin, 12 px outward into the gap).
pub fn chrome_resize_zones(rect: Rect, side: DockSide) -> Vec<(Rect, Edges, CursorIcon)> {
    let edges = Edges::for_side(side);
    let half = CHROME_EDGE_HALF;
    let c = MIN_TARGET_SIZE;
    let mut zones: Vec<(Rect, Edges, CursorIcon)> = Vec::new();
    if side == DockSide::Float {
        push_floating_corner_zones(rect, c, &mut zones);
    }
    if edges.right {
        zones.push((
            Rect::from_min_max(
                Pos2::new(rect.right() - half, rect.top() + c),
                Pos2::new(rect.right() + half, rect.bottom() - c),
            ),
            Edges {
                right: true,
                ..Edges::default()
            },
            CursorIcon::ResizeHorizontal,
        ));
    }
    if edges.left {
        zones.push((
            Rect::from_min_max(
                Pos2::new(rect.left() - half, rect.top() + c),
                Pos2::new(rect.left() + half, rect.bottom() - c),
            ),
            Edges {
                left: true,
                ..Edges::default()
            },
            CursorIcon::ResizeHorizontal,
        ));
    }
    if edges.bottom {
        zones.push((
            Rect::from_min_max(
                Pos2::new(rect.left() + c, rect.bottom() - half),
                Pos2::new(rect.right() - c, rect.bottom() + half),
            ),
            Edges {
                bottom: true,
                ..Edges::default()
            },
            CursorIcon::ResizeVertical,
        ));
    }
    if edges.top {
        zones.push((
            Rect::from_min_max(
                Pos2::new(rect.left() + c, rect.top() - half),
                Pos2::new(rect.right() - c, rect.top() + half),
            ),
            Edges {
                top: true,
                ..Edges::default()
            },
            CursorIcon::ResizeVertical,
        ));
    }
    zones
}

/// The grip at the top of a panel (drag to move, double-click to float or dock, click /
/// right-click / Enter / Space for a menu) and the resize edges. Call inside the panel's card.
#[cfg(test)]
pub fn chrome(
    ui: &mut Ui,
    id: PanelId,
    rect: Rect,
    side: DockSide,
    shares_edge: bool,
    lang: UiLang,
) -> ChromeEvents {
    let mut ev = chrome_grip(ui, id, rect, side, shares_edge, lang);
    chrome_resize_handles(ui, id, rect, side, lang, &mut ev);
    ev
}

/// The top drag grip and keyboard-accessible panel options menu. Call inside the panel's card
/// before interior controls so Tab order matches the top-to-bottom visual layout.
pub fn chrome_grip(
    ui: &mut Ui,
    id: PanelId,
    rect: Rect,
    side: DockSide,
    shares_edge: bool,
    lang: UiLang,
) -> ChromeEvents {
    let mut ev = ChromeEvents::default();
    let base = Id::unique(("panel_chrome", id.index()));
    let grip = chrome_grip_rect(rect);
    let grip_label = match lang {
        UiLang::Uk => format!(
            "Ручка перетягування та меню параметрів панелі «{}»",
            id.label(lang)
        ),
        UiLang::Zh => format!("{}面板拖动把手与选项菜单", id.label(lang)),
        UiLang::Fr => format!(
            "Poignée et menu d’options du panneau « {} »",
            id.label(lang)
        ),
        UiLang::De => format!("Griff und Optionen für den Bereich „{}“", id.label(lang)),
        UiLang::En => format!("{} panel grip and options menu", id.label(lang)),
    };
    let resp = ui
        .interact(grip, base.with("grip"), Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::Grab);
    glass::accessible_popover_text_no_ring(
        ui,
        &resp,
        lang.tr(Msg::DragToDockToAnyEdgeDoubleClickToFloat),
    );
    glass::a11y_label(&resp, Role::Button, grip_label);
    let active = resp.hovered() || resp.dragged() || resp.has_focus();
    let bar = Rect::from_center_size(
        Pos2::new(rect.center().x, grip.center().y),
        Vec2::new(if active { 46.0 } else { 34.0 }, 4.0),
    );
    ui.painter()
        .rect_filled(bar, 2.0, if active { accent() } else { border() });
    glass::paint_focus_ring_rect(ui.painter(), &resp, grip, 6.0);
    if resp.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
    }
    let pointer = ui.ctx().pointer_interact_pos();
    if resp.drag_started() {
        ev.drag_started = pointer;
    }
    if resp.dragged() {
        ev.dragging = pointer;
    }
    if resp.drag_stopped() {
        ev.drag_stopped = pointer.or(ui.ctx().input(|i| i.pointer.latest_pos()));
    }
    if resp.double_clicked() {
        ev.double_clicked = true;
    }
    let popup_cmd = if resp.drag_started() || resp.double_clicked() {
        Some(egui::SetOpenCommand::Bool(false))
    } else if resp.clicked() || resp.secondary_clicked() {
        Some(egui::SetOpenCommand::Toggle)
    } else {
        None
    };
    egui::Popup::menu(&resp)
        .open_memory(popup_cmd)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| chrome_context_menu(ui, id, side, shares_edge, lang, &mut ev));
    ev
}

fn chrome_context_menu(
    ui: &mut Ui,
    id: PanelId,
    side: DockSide,
    shares_edge: bool,
    lang: UiLang,
    ev: &mut ChromeEvents,
) {
    for s in [
        DockSide::Left,
        DockSide::Right,
        DockSide::Top,
        DockSide::Bottom,
        DockSide::Float,
    ] {
        if ui
            .add_enabled(s != side, egui::Button::new(s.label(lang)))
            .clicked()
        {
            ev.menu = Some(Some(s));
            ui.close();
        }
    }
    ui.separator();
    chrome_menu_size_controls(ui, id, side, lang, ev);
    if shares_edge {
        chrome_menu_split_controls(ui, lang, ev);
    }
    ui.separator();
    if ui.button(lang.tr(Msg::HidePanel)).clicked() {
        ev.menu = Some(None);
        ui.close();
    }
}

fn chrome_menu_size_controls(
    ui: &mut Ui,
    id: PanelId,
    side: DockSide,
    lang: UiLang,
    ev: &mut ChromeEvents,
) {
    let width_step = |ui: &mut Ui, label: &str, ev: &mut ChromeEvents| {
        ui.label(label);
        if labeled_compact_button(
            ui,
            "−",
            &panel_action_label(id, lang, Msg::NarrowerAltPlusLeft),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.resize_step = Some((-1, 0));
        }
        if labeled_compact_button(
            ui,
            "+",
            &panel_action_label(id, lang, Msg::WiderAltPlusRight),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.resize_step = Some((1, 0));
        }
    };
    let height_step = |ui: &mut Ui, label: &str, ev: &mut ChromeEvents| {
        ui.label(label);
        if labeled_compact_button(
            ui,
            "−",
            &panel_action_label(id, lang, Msg::ShorterAltPlusDown),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.resize_step = Some((0, -1));
        }
        if labeled_compact_button(
            ui,
            "+",
            &panel_action_label(id, lang, Msg::TallerAltPlusUp),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.resize_step = Some((0, 1));
        }
    };
    ui.horizontal(|ui| {
        match side {
            DockSide::Left | DockSide::Right => width_step(ui, lang.tr(Msg::Width), ev),
            DockSide::Top | DockSide::Bottom => height_step(ui, lang.tr(Msg::Height), ev),
            DockSide::Float => {
                width_step(ui, lang.tr(Msg::W), ev);
                height_step(ui, lang.tr(Msg::H), ev);
            }
        }
        if labeled_compact_button(
            ui,
            lang.tr(Msg::Reset),
            &panel_reset_label(id, lang, side),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.reset_size = true;
        }
    });
}

fn chrome_menu_split_controls(ui: &mut Ui, lang: UiLang, ev: &mut ChromeEvents) {
    ui.horizontal(|ui| {
        ui.label(lang.tr(Msg::Split));
        if labeled_compact_button(
            ui,
            "−",
            lang.tr(Msg::DecreaseWorkbenchShareAltPlus),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.split_step = Some(-1);
        }
        if labeled_compact_button(
            ui,
            "+",
            lang.tr(Msg::IncreaseWorkbenchShareAltPlus),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.split_step = Some(1);
        }
        if labeled_compact_button(
            ui,
            lang.tr(Msg::Reset),
            lang.tr(Msg::ResetSplitRatioTo50),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            ev.reset_split = true;
        }
    });
}

/// The edge and corner resize handles for a panel card. Call after interior controls.
pub fn chrome_resize_handles(
    ui: &mut Ui,
    id: PanelId,
    rect: Rect,
    side: DockSide,
    lang: UiLang,
    ev: &mut ChromeEvents,
) {
    let base = Id::unique(("panel_chrome", id.index()));
    let zones = chrome_resize_zones(rect, side);
    let layer_order = ui.layer_id().order;
    for (k, (zone, e, cursor)) in zones.into_iter().enumerate() {
        let mut hovered_or_dragged = false;
        let mut drag_delta = Vec2::ZERO;
        egui::Area::new(base.with(("edge_area", k)))
            .order(layer_order)
            .fixed_pos(zone.min)
            .constrain(false)
            .show(ui.ctx(), |edge_ui| {
                let r = edge_ui
                    .allocate_rect(zone, Sense::drag())
                    .on_hover_cursor(cursor);
                glass::a11y_label(&r, Role::Splitter, resize_edge_label(id, e, lang));
                hovered_or_dragged = r.hovered() || r.dragged() || r.has_focus();
                let edge_painter = edge_ui.painter_at(zone.expand(4.0));
                glass::paint_focus_ring_rect(&edge_painter, &r, zone, 3.0);
                if r.dragged() {
                    edge_ui.ctx().set_cursor_icon(cursor);
                    drag_delta = r.drag_delta();
                }
            });
        if hovered_or_dragged {
            let p = ui.painter();
            let line = |a: Pos2, b: Pos2| p.line_segment([a, b], Stroke::new(2.0, accent()));
            if e.right && !e.top && !e.bottom {
                line(
                    Pos2::new(rect.right() - 2.0, rect.center().y - 22.0),
                    Pos2::new(rect.right() - 2.0, rect.center().y + 22.0),
                );
            } else if e.left && !e.top && !e.bottom {
                line(
                    Pos2::new(rect.left() + 2.0, rect.center().y - 22.0),
                    Pos2::new(rect.left() + 2.0, rect.center().y + 22.0),
                );
            } else if e.bottom && !e.left && !e.right {
                line(
                    Pos2::new(rect.center().x - 22.0, rect.bottom() - 2.0),
                    Pos2::new(rect.center().x + 22.0, rect.bottom() - 2.0),
                );
            } else if e.top && !e.left && !e.right {
                line(
                    Pos2::new(rect.center().x - 22.0, rect.top() + 2.0),
                    Pos2::new(rect.center().x + 22.0, rect.top() + 2.0),
                );
            }
        }
        if drag_delta != Vec2::ZERO {
            ev.resize = Some((e, drag_delta));
        }
    }
}

fn resize_edge_label(id: PanelId, e: Edges, lang: UiLang) -> String {
    let panel = id.label(lang);
    let edge = match (e.left, e.right, e.top, e.bottom) {
        (false, true, false, true) => lang.tr(Msg::BottomRightCorner),
        (true, false, false, true) => lang.tr(Msg::BottomLeftCorner),
        (false, true, true, false) => lang.tr(Msg::TopRightCorner),
        (true, false, true, false) => lang.tr(Msg::TopLeftCorner),
        (false, true, false, false) => lang.tr(Msg::RightEdge),
        (true, false, false, false) => lang.tr(Msg::LeftEdge),
        (false, false, false, true) => lang.tr(Msg::BottomEdge),
        (false, false, true, false) => lang.tr(Msg::TopEdge),
        (_, _, _, _) => lang.tr(Msg::Edge),
    };
    match lang {
        UiLang::Zh => format!("调整{panel}面板{edge}大小"),
        UiLang::En => format!("Resize {panel} panel {edge}"),
        UiLang::Fr => format!("Redimensionner le panneau « {panel} » ({edge})"),
        UiLang::De => format!("Größe des Bereichs „{panel}“ ändern ({edge})"),
        UiLang::Uk => format!("Змінити розмір панелі «{panel}» ({edge})"),
    }
}
