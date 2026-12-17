use egui::{Key, Pos2, Rect};

use crate::actions::StudioAction;
use crate::app_state::StudioState;
use crate::studio::analytics_controller::AnalyticsController;
use crate::ui::dock::{self, StudioLayout, GAP};
use crate::ui::inspect_overlay::{show_inspector, InspectAction};
use crate::ui::palette::{show_help, show_palette, ModalFocusState, PaletteState};
use crate::ui::panels;
use crate::ui::toasts::show_toasts;

use super::{PanelController, PanelFrame};

impl PanelController {
    /// Renders the floating top bar, tool rail, camera pill, status bar, inspector card,
    /// toasts, command palette, and shortcut help sheet.
    pub fn show_dock_and_overlays(
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &AnalyticsController,
        palette: &mut PaletteState,
        help_focus: &mut ModalFocusState,
        frame: PanelFrame<'_>,
        action: StudioAction,
    ) -> StudioAction {
        let (action, rail_rect, status_rect) = show_dock_bars(ctx, state, analytics, frame, action);
        let action = show_inspector_card(
            ctx,
            state,
            analytics,
            frame.layout,
            rail_rect,
            status_rect,
            action,
        );
        show_overlay_modals(ctx, state, palette, help_focus, frame, status_rect, action)
    }
}

fn show_dock_bars(
    ctx: &egui::Context,
    state: &mut StudioState,
    analytics: &AnalyticsController,
    frame: PanelFrame<'_>,
    mut action: StudioAction,
) -> (StudioAction, Rect, Rect) {
    let layout = frame.layout;
    let counters = frame.counters;
    action = action.or(dock::show_top_bar(
        ctx,
        &mut state.sim,
        &mut state.chrome,
        &state.runtime,
        &mut state.filters,
        &state.analytics_sim,
        layout,
        frame.selection,
    ));
    let (rail_action, rail_rect) =
        dock::show_tool_rail(ctx, &mut state.tool, &state.chrome, &state.sim, layout);
    action = action.or(rail_action);
    let has_selection = state.tool.selected_orig_id.is_some();
    action = action.or(dock::show_camera_pill(ctx, state, layout, has_selection));
    let telemetry = analytics.telemetry(state, counters.0, counters.1, counters.2, frame.selection);
    let (status_action, status_rect) = dock::show_status_bar(ctx, state, layout, telemetry);
    action = action.or(status_action);
    (action, rail_rect, status_rect)
}

fn show_inspector_card(
    ctx: &egui::Context,
    state: &mut StudioState,
    analytics: &AnalyticsController,
    layout: &StudioLayout,
    rail_rect: Rect,
    status_rect: Rect,
    mut action: StudioAction,
) -> StudioAction {
    let (anchor, max_width) = inspector_anchor(
        layout,
        rail_rect,
        dock::camera_pill_rect(ctx),
        dock::brush_popover_rect(ctx),
        status_rect,
    );
    match show_inspector(
        ctx,
        anchor,
        max_width,
        state,
        analytics.inspected_particle.as_ref(),
        analytics.cached_snapshot.as_deref(),
        analytics.cache.order.as_ref(),
        &analytics.cache.order_orig_ids,
        analytics.cache.clusters.as_ref(),
    ) {
        InspectAction::None => {}
        InspectAction::Close => {
            let StudioState { tool, runtime, .. } = state;
            tool.selected_orig_id = None;
            runtime.follow_selected = false;
        }
        InspectAction::ToggleFollow => action = action.or(StudioAction::ToggleFollow),
        InspectAction::PrevParticle => action = action.or(StudioAction::CycleParticle(-1)),
        InspectAction::NextParticle => action = action.or(StudioAction::CycleParticle(1)),
        InspectAction::IsolateCluster(cid) => {
            let filters = &mut state.filters;
            if filters.isolate_cluster_id == Some(cid) {
                filters.isolate_cluster_id = None;
            } else {
                filters.isolate_cluster_id = Some(cid);
            }
        }
    }
    action
}

fn show_overlay_modals(
    ctx: &egui::Context,
    state: &mut StudioState,
    palette: &mut PaletteState,
    help_focus: &mut ModalFocusState,
    frame: PanelFrame<'_>,
    status_rect: Rect,
    mut action: StudioAction,
) -> StudioAction {
    show_toasts(
        ctx,
        &mut state.chrome.toasts,
        Pos2::new(status_rect.center().x, status_rect.top() - 10.0),
        frame.dt,
        state.chrome.lang,
        state.chrome.toast_prefs,
    );
    // Esc closes an open overlay first, then active toasts, then clears the selection.
    let overlay_open = palette.open || state.runtime.help_open;
    let escape = ctx.input(|i| i.key_pressed(Key::Escape));
    action = action.or(show_palette(ctx, frame.layout.screen, palette, state));
    let lang = state.chrome.lang;
    show_help(
        ctx,
        frame.layout.screen,
        &mut state.runtime.help_open,
        &mut state.chrome.single_key_shortcuts,
        help_focus,
        lang,
    );
    if escape && !overlay_open {
        let StudioState {
            tool,
            chrome,
            runtime,
            ..
        } = state;
        if tool.brush_latched {
            tool.clear_brush_actuation();
        } else if !chrome.toasts.is_empty() {
            chrome.toasts.clear();
        } else {
            tool.selected_orig_id = None;
            runtime.follow_selected = false;
        }
    }
    action
}

/// Places the particle inspector card inside the free viewport without colliding with
/// the camera pill, active brush popover, or bottom status bar.
fn inspector_anchor(
    layout: &StudioLayout,
    rail_rect: Rect,
    camera_rect: Option<Rect>,
    brush_rect: Option<Rect>,
    status_rect: Rect,
) -> (Pos2, f32) {
    let free = layout.free;
    let on_right = layout.rail == panels::RailSide::Right;
    let x_min = if on_right {
        free.left()
    } else {
        (rail_rect.right() + GAP).min(free.right())
    };
    let x_max = if on_right {
        (rail_rect.left() - GAP).max(free.left())
    } else {
        free.right()
    };
    let avail_w = (x_max - x_min).max(180.0);
    let card_w = 292.0_f32.min(avail_w);
    let est_h = 220.0_f32;
    let max_y = (status_rect.top() - GAP - 120.0).max(free.top());

    let mut x = x_min;
    let mut y = free.top();

    if let Some(cam) = camera_rect {
        let cand = Rect::from_min_size(Pos2::new(x, y), egui::vec2(card_w, est_h));
        if cand.intersects(cam.expand(GAP * 0.5)) {
            y = (cam.bottom() + GAP).min(max_y);
        }
    }

    if let Some(brush) = brush_rect {
        let cand = Rect::from_min_size(Pos2::new(x, y), egui::vec2(card_w, est_h));
        if cand.intersects(brush.expand(GAP * 0.5)) {
            let shifted_x = if on_right {
                brush.left() - GAP - card_w
            } else {
                brush.right() + GAP
            };
            let shifted_cand =
                Rect::from_min_size(Pos2::new(shifted_x, y), egui::vec2(card_w, est_h));
            let fits_x = shifted_x >= x_min && shifted_x + card_w <= x_max;
            let clear_cam =
                camera_rect.is_none_or(|cam| !shifted_cand.intersects(cam.expand(GAP * 0.5)));
            if fits_x && clear_cam {
                x = shifted_x;
            } else {
                y = (brush.bottom() + GAP).min(max_y);
            }
        }
    }

    x = x.clamp(free.left(), (free.right() - card_w).max(free.left()));
    y = y.clamp(free.top(), max_y);
    (Pos2::new(x, y), card_w)
}
