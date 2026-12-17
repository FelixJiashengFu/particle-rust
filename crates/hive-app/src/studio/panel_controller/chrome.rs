use egui::Rect;

use crate::app_state::UiChromeState;
use crate::ui::dock::StudioLayout;
use crate::ui::i18n::Msg;
use crate::ui::panels::{self, DockSide, PanelId};
use crate::ui::toasts::ToastKind;

use super::{PanelController, PanelDrag};

impl PanelController {
    pub(super) fn handle_chrome(
        &mut self,
        ctx: &egui::Context,
        chrome: &mut UiChromeState,
        id: PanelId,
        layout: &StudioLayout,
        rect: Rect,
        ev: panels::ChromeEvents,
    ) {
        let screen = layout.screen;
        if let Some((dw, dh)) = ev.resize_step {
            chrome.panels.resize_step(id, dw, dh);
        }
        if ev.reset_size {
            chrome.panels.reset_panel_size(id);
        }
        if let Some(ds) = ev.split_step {
            chrome.panels.adjust_split(ds);
        }
        if ev.reset_split {
            chrome.panels.reset_split();
        }
        self.handle_panel_drag(ctx, chrome, id, screen, rect, &ev);
        if ev.double_clicked {
            let place = *chrome.panels.get(id);
            if place.side == DockSide::Float {
                chrome.panels.dock(id, place.last_edge, None);
            } else {
                // Float where it is now, at its floating size.
                let size = panels::float_rect(screen, &place, id).size();
                let r = panels::clamp_onto(
                    screen,
                    Rect::from_min_size(rect.min + egui::vec2(24.0, 24.0), size),
                );
                chrome.panels.dock(id, DockSide::Float, Some(r));
            }
        }
        match ev.menu {
            None => {}
            Some(None) => chrome.panels.get_mut(id).open = false,
            Some(Some(side)) => self.dock_panel(chrome, id, side, layout),
        }
        if let Some((edges, d)) = ev.resize {
            Self::handle_panel_resize(chrome, id, layout, edges, d);
        }
    }

    fn handle_panel_drag(
        &mut self,
        ctx: &egui::Context,
        chrome: &mut UiChromeState,
        id: PanelId,
        screen: Rect,
        rect: Rect,
        ev: &panels::ChromeEvents,
    ) {
        let lang = chrome.lang;
        if let Some(p) = ev.drag_started {
            let place = *chrome.panels.get(id);
            let size = panels::float_rect(screen, &place, id).size();
            let grab = egui::vec2(
                ((p.x - rect.left()) / rect.width().max(1.0)).clamp(0.05, 0.95),
                (p.y - rect.top()).clamp(2.0, 20.0),
            );
            let ghost = Rect::from_min_size(p - egui::vec2(grab.x * size.x, grab.y), size);
            self.panel_drag = Some(PanelDrag {
                id,
                grab,
                size,
                start: p,
                ghost: panels::clamp_onto(screen, ghost),
            });
            self.front_panel = id;
        }
        if let (Some(p), Some(drag)) = (ev.dragging, self.panel_drag.as_mut()) {
            if drag.id == id {
                let ghost = Rect::from_min_size(
                    p - egui::vec2(drag.grab.x * drag.size.x, drag.grab.y),
                    drag.size,
                );
                drag.ghost = panels::clamp_onto(screen, ghost);
            }
        }
        if let Some(p) = ev.drag_stopped {
            if let Some(drag) = self.panel_drag.take().filter(|d| d.id == id) {
                let velocity = ctx.input(|i| i.pointer.velocity());
                if let Some(edge) = panels::flick_edge(velocity, p - drag.start) {
                    chrome.panels.dock(id, edge, None);
                    chrome.panels.get_mut(id).open = false;
                    chrome.notify(
                        format!(
                            "{}{}",
                            id.label(lang),
                            lang.tr(Msg::PutAwayPullItBackFromTheEdgeTab)
                        ),
                        ToastKind::Info,
                    );
                } else {
                    let side = panels::drop_target(screen, p);
                    chrome.panels.dock(id, side, Some(drag.ghost));
                }
            }
        }
    }

    fn handle_panel_resize(
        chrome: &mut UiChromeState,
        id: PanelId,
        layout: &StudioLayout,
        edges: panels::Edges,
        d: egui::Vec2,
    ) {
        let screen = layout.screen;
        let both_here = chrome.panels.get(id.other()).side == chrome.panels.get(id).side;
        let place = *chrome.panels.get(id);
        let clampw = |w: f32| w.clamp(panels::MIN_WIDTH, panels::MAX_WIDTH);
        let clamph = |h: f32| h.clamp(panels::MIN_HEIGHT, panels::MAX_HEIGHT);
        match place.side {
            DockSide::Left | DockSide::Right => {
                let sign = if place.side == DockSide::Left {
                    1.0
                } else {
                    -1.0
                };
                let w = clampw(place.width + sign * d.x);
                chrome.panels.get_mut(id).width = w;
                if both_here {
                    chrome.panels.get_mut(id.other()).width = w;
                }
            }
            DockSide::Top | DockSide::Bottom => {
                let sign = if place.side == DockSide::Top {
                    1.0
                } else {
                    -1.0
                };
                let h = clamph(place.height + sign * d.y);
                chrome.panels.get_mut(id).height = h;
                if both_here {
                    chrome.panels.get_mut(id.other()).height = h;
                }
            }
            DockSide::Float => {
                let home = layout.frame(id).home;
                let r = panels::resize_rect(home, edges, d);
                let p = chrome.panels.get_mut(id);
                p.float_pos = [r.left() - screen.left(), r.top() - screen.top()];
                p.float_size = [r.width(), r.height()];
            }
        }
    }
}
