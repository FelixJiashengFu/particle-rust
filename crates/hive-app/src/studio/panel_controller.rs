mod chrome;
mod contents;
mod overlays;

use egui::{Pos2, Rect};
use hive_core::PresetInfo;

use crate::app_state::{RightTab, StudioState, UiChromeState};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::SelectionCounts;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::dock::StudioLayout;
use crate::ui::glass::{self, GlassKind};
use crate::ui::panels::{self, DockSide, PanelId};
use crate::ui::visuals_tab::LegendRange;

/// Panels glide into place on this spring when docked, undocked or dropped.
const SPRING_DOCK: (f32, f32) = (19.0, 0.86);

/// A panel held by its grip.
#[derive(Debug, Clone, Copy)]
struct PanelDrag {
    id: PanelId,
    /// Where the pointer holds the ghost: x as a share of its width, y in points from its top.
    grab: egui::Vec2,
    size: egui::Vec2,
    start: Pos2,
    ghost: Rect,
}

/// Per-frame layout, telemetry counters, timing, and legend metadata passed into panel rendering.
#[derive(Clone, Copy)]
pub struct PanelFrame<'a> {
    pub layout: &'a StudioLayout,
    pub counters: (u64, f64, usize),
    pub dt: f32,
    pub legend: LegendRange,
    pub selection: SelectionCounts,
}

/// Parameters for drawing a single panel card during a frame.
#[derive(Clone, Copy)]
struct PanelDraw<'a> {
    id: PanelId,
    frame: PanelFrame<'a>,
    snap: bool,
}

/// Deferred actions produced by panel contents during a frame.
pub struct PanelEvents {
    pub load_preset: Option<&'static PresetInfo>,
    pub sync_overrides: bool,
    pub hot_reload_yaml: bool,
    pub open_yaml_dialog: bool,
    pub save_yaml_dialog: bool,
    pub open_lab: bool,
    pub open_zao: bool,
    pub analytics_action: AnalyticsAction,
    pub analytics_became_visible: bool,
    pub color_mode_changed: bool,
    pub filter_needs_clusters: bool,
    pub filter_needs_order: bool,
}

impl Default for PanelEvents {
    fn default() -> Self {
        Self {
            load_preset: None,
            sync_overrides: false,
            hot_reload_yaml: false,
            open_yaml_dialog: false,
            save_yaml_dialog: false,
            open_lab: false,
            open_zao: false,
            analytics_action: AnalyticsAction::None,
            analytics_became_visible: false,
            color_mode_changed: false,
            filter_needs_clusters: false,
            filter_needs_order: false,
        }
    }
}

/// Owns dockable panel drag state, z-order, layout computation, and panel chrome.
pub struct PanelController {
    panel_drag: Option<PanelDrag>,
    /// The panel drawn on top: the last one touched.
    pub front_panel: PanelId,
    pub layout: Option<StudioLayout>,
}

impl Default for PanelController {
    fn default() -> Self {
        Self {
            panel_drag: None,
            front_panel: PanelId::Inspector,
            layout: None,
        }
    }
}

impl PanelController {
    pub fn is_dragging(&self) -> bool {
        self.panel_drag.is_some()
    }

    pub fn clear_drag(&mut self) {
        self.panel_drag = None;
    }

    pub fn compute_layout(
        &mut self,
        ctx: &egui::Context,
        chrome: &UiChromeState,
        screen: Rect,
    ) -> StudioLayout {
        let shown = PanelId::ALL.map(|id| self.panel_shown(ctx, chrome, id));
        let layout = StudioLayout::compute(
            screen,
            &chrome.panels,
            shown,
            self.panel_drag.map(|d| (d.id, d.ghost)),
        );
        self.layout = Some(layout);
        layout
    }

    /// Both panels, the divider between them, peek tabs for hidden ones and, while one is
    /// dragged, where it would land.
    pub fn show_panels(
        &mut self,
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &mut AnalyticsController,
        frame: PanelFrame<'_>,
    ) -> PanelEvents {
        let layout = frame.layout;
        let screen = layout.screen;
        let snap = ctx.data_mut(|d| {
            let key = egui::Id::unique("panels_last_screen");
            let last: Option<Rect> = d.get_temp(key);
            d.insert_temp(key, screen);
            last.is_some_and(|l| l.size() != screen.size())
        });
        let mut events = PanelEvents::default();
        // The front panel's glass and widgets go last, so they sit on top.
        let front = self.panel_drag.map(|d| d.id).unwrap_or(self.front_panel);
        for id in [front.other(), front] {
            self.show_panel(
                ctx,
                state,
                analytics,
                PanelDraw { id, frame, snap },
                &mut events,
            );
        }
        let chrome = &mut state.chrome;
        let lang = chrome.lang;
        if let Some((side, r)) = layout.divider {
            if let Some(d) = panels::divider(ctx, side, r, lang) {
                let a = layout.frame(PanelId::Workbench).home;
                let b = layout.frame(PanelId::Inspector).home;
                let len = if side.is_vertical_edge() {
                    a.height() + b.height()
                } else {
                    a.width() + b.width()
                };
                // The workbench is first along the edge.
                let first_is_workbench = if side.is_vertical_edge() {
                    a.top() <= b.top()
                } else {
                    a.left() <= b.left()
                };
                let sign = if first_is_workbench { 1.0 } else { -1.0 };
                chrome.panels.split =
                    (chrome.panels.split + sign * d / len.max(1.0)).clamp(0.2, 0.8);
            }
        }
        for (id, r, side) in layout.peek_tabs(&chrome.panels) {
            if panels::peek_tab(ctx, id, r, side, lang) {
                chrome.panels.get_mut(id).open = true;
                self.front_panel = id;
                if id == PanelId::Inspector && chrome.right_tab == RightTab::Analytics {
                    events.analytics_became_visible = true;
                }
            }
        }
        if let Some(drag) = self.panel_drag {
            // A drag that ended outside the grip (the pointer left the window) still ends.
            if !ctx.input(|i| i.pointer.any_down()) {
                self.panel_drag = None;
                return events;
            }
            let pointer = ctx
                .input(|i| i.pointer.latest_pos())
                .unwrap_or(drag.ghost.center());
            let target = panels::drop_target(screen, pointer);
            let preview = (target != DockSide::Float).then(|| {
                let mut hyp = chrome.panels;
                hyp.dock(drag.id, target, None);
                let shown = [
                    if hyp.workbench.open { 1.0 } else { 0.0 },
                    if hyp.inspector.open { 1.0 } else { 0.0 },
                ];
                StudioLayout::compute(screen, &hyp, shown, None)
                    .frame(drag.id)
                    .home
            });
            panels::paint_drop_preview(ctx, screen, layout.area, target, preview);
        }
        events
    }

    /// Docks a panel from a menu or the palette, floating it where it would look natural.
    pub fn dock_panel(
        &mut self,
        chrome: &mut UiChromeState,
        id: PanelId,
        side: DockSide,
        layout: &StudioLayout,
    ) {
        if side == DockSide::Float {
            let place = *chrome.panels.get(id);
            let r = if place.side == DockSide::Float {
                layout.frame(id).home
            } else {
                panels::float_rect(layout.screen, &place, id)
            };
            chrome.panels.dock(id, side, Some(r));
        } else {
            chrome.panels.dock(id, side, None);
        }
    }

    /// How far a panel is shown (springs to 1 when open, 0 when hidden).
    fn panel_shown(&self, ctx: &egui::Context, chrome: &UiChromeState, id: PanelId) -> f32 {
        let open = chrome.panels.get(id).open || self.panel_drag.is_some_and(|d| d.id == id);
        glass::spring(
            ctx,
            egui::Id::unique(("panel_shown", id.index())),
            if open { 1.0 } else { 0.0 },
            glass::SPRING_PANEL,
        )
        .clamp(0.0, 1.0)
    }

    /// A panel's rect on a spring, so docking, undocking and dropping glide into place.
    /// `snap` jumps instead (while dragging or resizing, and when the window resizes).
    fn animated_rect(ctx: &egui::Context, id: PanelId, target: Rect, snap: bool) -> Rect {
        let key = egui::Id::unique(("panel_rect", id.index()));
        let goal = [target.min.x, target.min.y, target.width(), target.height()];
        let mut v = [0.0_f32; 4];
        for (k, g) in goal.into_iter().enumerate() {
            let kid = key.with(k);
            if snap {
                glass::spring_kick(ctx, kid, g);
            }
            v[k] = glass::spring(ctx, kid, g, SPRING_DOCK);
        }
        Rect::from_min_size(
            Pos2::new(v[0], v[1]),
            egui::vec2(v[2].max(1.0), v[3].max(1.0)),
        )
    }

    /// Draws one panel and handles its chrome: dragging, docking, resizing and its menu.
    fn show_panel(
        &mut self,
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &mut AnalyticsController,
        draw: PanelDraw<'_>,
        out: &mut PanelEvents,
    ) {
        let PanelDraw { id, frame, snap } = draw;
        let layout = frame.layout;
        let cur_step = frame.counters.0;
        let legend = frame.legend;
        let panel_frame = *layout.frame(id);
        let shares_edge = state.chrome.panels.shares_edge();
        if panel_frame.shown <= 0.003 {
            return;
        }
        let dragging_me = self.panel_drag.is_some_and(|d| d.id == id);
        let resizing = ctx.data(|d| {
            d.get_temp::<bool>(egui::Id::unique(("panel_resizing", id.index())))
                .unwrap_or(false)
        });
        let home = Self::animated_rect(ctx, id, panel_frame.home, snap || dragging_me || resizing);
        let rect = home.translate(panel_frame.rect.min - panel_frame.home.min);
        let lang = state.chrome.lang;
        let area_id = egui::Id::unique(("panel_card", id.index()));
        if self.front_panel == id {
            ctx.move_to_top(egui::LayerId::new(egui::Order::Middle, area_id));
        }
        let events = glass::card(
            ctx,
            area_id,
            egui::Order::Middle,
            rect,
            24.0,
            GlassKind::Panel,
            panel_frame.shown,
            egui::Margin {
                left: 14,
                right: 14,
                top: 26,
                bottom: 12,
            },
            |ui| {
                let mut ev = panels::chrome_grip(ui, id, rect, panel_frame.side, shares_edge, lang);
                match id {
                    PanelId::Workbench => Self::workbench_contents(ui, state, cur_step, out),
                    PanelId::Inspector => {
                        Self::inspector_contents(
                            ui,
                            state,
                            analytics,
                            legend,
                            frame.selection,
                            out,
                        );
                    }
                }
                panels::chrome_resize_handles(ui, id, rect, panel_frame.side, lang, &mut ev);
                ev
            },
        )
        .inner;
        // Touching a panel brings it to the front.
        let pressed_here = ctx.input(|i| {
            i.pointer.primary_pressed()
                && i.pointer.interact_pos().is_some_and(|p| rect.contains(p))
        });
        if pressed_here {
            self.front_panel = id;
        }
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::unique(("panel_resizing", id.index())),
                events.resize.is_some(),
            )
        });
        self.handle_chrome(ctx, &mut state.chrome, id, layout, rect, events);
    }
}

#[cfg(test)]
mod tests;
