use crate::ui::i18n::Msg;
use egui::{Key, Pos2, Rect};
use hive_core::{parse_yaml_config, serialize_yaml_config, PresetInfo};

use crate::actions::StudioAction;
use crate::app_state::{LeftTab, RightTab, StudioState};
use crate::cli::ColorModeChoice;
use crate::studio::analytics_controller::AnalyticsController;
use crate::ui::analytics_tab::{show_analytics_tab, AnalyticsAction};
use crate::ui::annealing_tab::show_annealing_tab;
use crate::ui::appearance_tab::show_appearance_tab;
use crate::ui::dock::{self, StudioLayout, GAP};
use crate::ui::glass::{self, GlassKind};
use crate::ui::inspect_overlay::{show_inspector, InspectAction};
use crate::ui::palette::{show_help, show_palette, ModalFocusState, PaletteState};
use crate::ui::panels::{self, DockSide, PanelId};
use crate::ui::params_tab::show_params_tab;
use crate::ui::presets_tab::show_presets_tab;
use crate::ui::toasts::{show_toasts, ToastKind};
use crate::ui::visuals_tab::{show_visuals_tab, LegendRange};
use crate::ui::yaml_tab::{show_yaml_tab, YamlAction};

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

/// Deferred actions produced by panel contents during a frame.
pub struct PanelEvents {
    pub load_preset: Option<&'static PresetInfo>,
    pub sync_overrides: bool,
    pub hot_reload_yaml: bool,
    pub open_yaml_dialog: bool,
    pub save_yaml_dialog: bool,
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
        state: &StudioState,
        screen: Rect,
    ) -> StudioLayout {
        let shown = PanelId::ALL.map(|id| self.panel_shown(ctx, state, id));
        let layout = StudioLayout::compute(
            screen,
            &state.chrome.panels,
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
        layout: &StudioLayout,
        cur_step: u64,
        legend: LegendRange,
    ) -> PanelEvents {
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
                id,
                layout,
                cur_step,
                snap,
                legend,
                &mut events,
            );
        }
        let lang = state.chrome.lang;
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
                state.chrome.panels.split =
                    (state.chrome.panels.split + sign * d / len.max(1.0)).clamp(0.2, 0.8);
            }
        }
        for (id, r, side) in layout.peek_tabs(&state.chrome.panels) {
            if panels::peek_tab(ctx, id, r, side, lang) {
                state.chrome.panels.get_mut(id).open = true;
                self.front_panel = id;
                if id == PanelId::Inspector && state.chrome.right_tab == RightTab::Analytics {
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
                let mut hyp = state.chrome.panels;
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

    /// Renders the floating top bar, tool rail, camera pill, status bar, inspector card,
    /// toasts, command palette, and shortcut help sheet.
    #[allow(clippy::too_many_arguments)]
    pub fn show_dock_and_overlays(
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &AnalyticsController,
        palette: &mut PaletteState,
        help_focus: &mut ModalFocusState,
        layout: &StudioLayout,
        counters: (u64, f64, usize),
        dt: f32,
        mut action: StudioAction,
    ) -> StudioAction {
        action = action.or(dock::show_top_bar(ctx, state, layout));
        let (rail_action, rail_rect) = dock::show_tool_rail(ctx, state, layout);
        action = action.or(rail_action);
        let has_selection = state.tool.selected_orig_id.is_some();
        action = action.or(dock::show_camera_pill(ctx, state, layout, has_selection));
        let telemetry = analytics.telemetry(state, counters.0, counters.1, counters.2);
        let (status_action, status_rect) = dock::show_status_bar(ctx, state, layout, telemetry);
        action = action.or(status_action);

        let anchor = if layout.rail == panels::RailSide::Right {
            Pos2::new(layout.free.left(), layout.free.top() + 48.0)
        } else {
            Pos2::new(rail_rect.right() + GAP, layout.free.top())
        };
        match show_inspector(
            ctx,
            anchor,
            state,
            analytics.inspected_particle.as_ref(),
            analytics.cached_snapshot.as_deref(),
            analytics.cache.order.as_ref(),
            &analytics.cache.order_orig_ids,
            analytics.cache.clusters.as_ref(),
        ) {
            InspectAction::None => {}
            InspectAction::Close => {
                state.tool.selected_orig_id = None;
                state.chrome.follow_selected = false;
            }
            InspectAction::ToggleFollow => action = action.or(StudioAction::ToggleFollow),
            InspectAction::PrevParticle => action = action.or(StudioAction::CycleParticle(-1)),
            InspectAction::NextParticle => action = action.or(StudioAction::CycleParticle(1)),
            InspectAction::IsolateCluster(cid) => {
                state.visuals.isolate_cluster_id = Some(cid);
            }
        }
        show_toasts(
            ctx,
            &mut state.chrome.toasts,
            Pos2::new(status_rect.center().x, status_rect.top() - 10.0),
            dt,
            state.chrome.lang,
            state.chrome.toast_prefs,
        );
        // Esc closes an open overlay first, then active toasts, then clears the selection.
        let overlay_open = palette.open || state.chrome.help_open;
        let escape = ctx.input(|i| i.key_pressed(Key::Escape));
        action = action.or(show_palette(ctx, layout.screen, palette, state));
        let lang = state.chrome.lang;
        show_help(
            ctx,
            layout.screen,
            &mut state.chrome.help_open,
            &mut state.chrome.single_key_shortcuts,
            help_focus,
            lang,
        );
        if escape && !overlay_open {
            if state.tool.brush_latched {
                state.tool.clear_brush_actuation();
            } else if !state.chrome.toasts.is_empty() {
                state.chrome.toasts.clear();
            } else {
                state.tool.selected_orig_id = None;
                state.chrome.follow_selected = false;
            }
        }
        action
    }

    /// Docks a panel from a menu or the palette, floating it where it would look natural.
    pub fn dock_panel(
        &mut self,
        state: &mut StudioState,
        id: PanelId,
        side: DockSide,
        layout: &StudioLayout,
    ) {
        if side == DockSide::Float {
            let place = *state.chrome.panels.get(id);
            let r = if place.side == DockSide::Float {
                layout.frame(id).home
            } else {
                panels::float_rect(layout.screen, &place, id)
            };
            state.chrome.panels.dock(id, side, Some(r));
        } else {
            state.chrome.panels.dock(id, side, None);
        }
    }

    /// How far a panel is shown (springs to 1 when open, 0 when hidden).
    fn panel_shown(&self, ctx: &egui::Context, state: &StudioState, id: PanelId) -> f32 {
        let open = state.chrome.panels.get(id).open || self.panel_drag.is_some_and(|d| d.id == id);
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
    #[allow(clippy::too_many_arguments)]
    fn show_panel(
        &mut self,
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &mut AnalyticsController,
        id: PanelId,
        layout: &StudioLayout,
        cur_step: u64,
        snap: bool,
        legend: LegendRange,
        out: &mut PanelEvents,
    ) {
        let frame = *layout.frame(id);
        let shares_edge = state.chrome.panels.shares_edge();
        if frame.shown <= 0.003 {
            return;
        }
        let dragging_me = self.panel_drag.is_some_and(|d| d.id == id);
        let resizing = ctx.data(|d| {
            d.get_temp::<bool>(egui::Id::unique(("panel_resizing", id.index())))
                .unwrap_or(false)
        });
        let home = Self::animated_rect(ctx, id, frame.home, snap || dragging_me || resizing);
        let rect = home.translate(frame.rect.min - frame.home.min);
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
            frame.shown,
            egui::Margin {
                left: 14,
                right: 14,
                top: 26,
                bottom: 12,
            },
            |ui| {
                let mut ev = panels::chrome_grip(ui, id, rect, frame.side, shares_edge, lang);
                match id {
                    PanelId::Workbench => Self::workbench_contents(ui, state, cur_step, out),
                    PanelId::Inspector => {
                        Self::inspector_contents(ui, state, analytics, legend, out);
                    }
                }
                panels::chrome_resize_handles(ui, id, rect, frame.side, lang, &mut ev);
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
        self.handle_chrome(ctx, state, id, layout, rect, events);
    }

    fn handle_chrome(
        &mut self,
        ctx: &egui::Context,
        state: &mut StudioState,
        id: PanelId,
        layout: &StudioLayout,
        rect: Rect,
        ev: panels::ChromeEvents,
    ) {
        let lang = state.chrome.lang;
        let screen = layout.screen;
        if let Some((dw, dh)) = ev.resize_step {
            state.chrome.panels.resize_step(id, dw, dh);
        }
        if ev.reset_size {
            state.chrome.panels.reset_panel_size(id);
        }
        if let Some(ds) = ev.split_step {
            state.chrome.panels.adjust_split(ds);
        }
        if ev.reset_split {
            state.chrome.panels.reset_split();
        }
        if let Some(p) = ev.drag_started {
            let place = *state.chrome.panels.get(id);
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
                    state.chrome.panels.dock(id, edge, None);
                    state.chrome.panels.get_mut(id).open = false;
                    state.notify(
                        format!(
                            "{}{}",
                            id.label(lang),
                            lang.tr(Msg::PutAwayPullItBackFromTheEdgeTab)
                        ),
                        ToastKind::Info,
                    );
                } else {
                    let side = panels::drop_target(screen, p);
                    state.chrome.panels.dock(id, side, Some(drag.ghost));
                }
            }
        }
        if ev.double_clicked {
            let place = *state.chrome.panels.get(id);
            if place.side == DockSide::Float {
                state.chrome.panels.dock(id, place.last_edge, None);
            } else {
                // Float where it is now, at its floating size.
                let size = panels::float_rect(screen, &place, id).size();
                let r = panels::clamp_onto(
                    screen,
                    Rect::from_min_size(rect.min + egui::vec2(24.0, 24.0), size),
                );
                state.chrome.panels.dock(id, DockSide::Float, Some(r));
            }
        }
        match ev.menu {
            None => {}
            Some(None) => state.chrome.panels.get_mut(id).open = false,
            Some(Some(side)) => self.dock_panel(state, id, side, layout),
        }
        if let Some((edges, d)) = ev.resize {
            let both_here =
                state.chrome.panels.get(id.other()).side == state.chrome.panels.get(id).side;
            let place = *state.chrome.panels.get(id);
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
                    state.chrome.panels.get_mut(id).width = w;
                    if both_here {
                        state.chrome.panels.get_mut(id.other()).width = w;
                    }
                }
                DockSide::Top | DockSide::Bottom => {
                    let sign = if place.side == DockSide::Top {
                        1.0
                    } else {
                        -1.0
                    };
                    let h = clamph(place.height + sign * d.y);
                    state.chrome.panels.get_mut(id).height = h;
                    if both_here {
                        state.chrome.panels.get_mut(id.other()).height = h;
                    }
                }
                DockSide::Float => {
                    let home = layout.frame(id).home;
                    let r = panels::resize_rect(home, edges, d);
                    let p = state.chrome.panels.get_mut(id);
                    p.float_pos = [r.left() - screen.left(), r.top() - screen.top()];
                    p.float_size = [r.width(), r.height()];
                }
            }
        }
    }

    /// The Workbench's contents: presets, live parameters, annealing and the YAML editor.
    fn workbench_contents(
        ui: &mut egui::Ui,
        state: &mut StudioState,
        cur_step: u64,
        out: &mut PanelEvents,
    ) {
        let lang = state.chrome.lang;
        let tabs = [
            (LeftTab::Presets, lang.tr(Msg::Presets)),
            (LeftTab::LiveParams, lang.tr(Msg::Params)),
            (LeftTab::Annealing, lang.tr(Msg::Anneal)),
            (LeftTab::YamlEditor, "YAML"),
        ];
        let mut selected = tabs
            .iter()
            .position(|(t, _)| *t == state.chrome.left_tab)
            .unwrap_or(0);
        let labels: Vec<&str> = tabs.iter().map(|(_, l)| *l).collect();
        if tab_bar(ui, "workbench_tabs", &labels, &mut selected) {
            state.chrome.left_tab = tabs[selected].0;
        }
        ui.add_space(6.0);
        match state.chrome.left_tab {
            LeftTab::Presets => {
                let key = if cfg!(target_os = "macos") {
                    "⌘ L"
                } else {
                    "Ctrl L"
                };
                let button = egui::Button::new(
                    egui::RichText::new(format!("{}     {key}", lang.tr(Msg::LabName)))
                        .size(13.)
                        .strong(),
                )
                .fill(crate::ui::theme::accent_dim())
                .corner_radius(9.);
                if ui.add_sized([ui.available_width(), 30.], button).clicked() {
                    state.chrome.lab_open = true;
                    ui.ctx().request_repaint();
                }
                if let Some(p) = show_presets_tab(ui, lang, state.sim.active_preset_id.as_deref()) {
                    out.load_preset = Some(p);
                }
            }
            LeftTab::LiveParams => {
                if show_params_tab(ui, state) {
                    out.sync_overrides = true;
                }
            }
            LeftTab::Annealing => {
                if show_annealing_tab(ui, state, cur_step) {
                    state.sim.annealing_stages_dirty = true;
                    out.sync_overrides = true;
                }
            }
            LeftTab::YamlEditor => match show_yaml_tab(ui, state) {
                YamlAction::None => {}
                YamlAction::ApplyHotReload => {
                    if parse_yaml_config(&state.yaml.text).is_ok() {
                        out.hot_reload_yaml = true;
                    }
                }
                YamlAction::OpenFileDialog => out.open_yaml_dialog = true,
                YamlAction::SaveFileDialog => out.save_yaml_dialog = true,
                YamlAction::RevertToActive => {
                    if let Ok(yaml) = serialize_yaml_config(&state.sim.base_config) {
                        state.yaml.text = yaml;
                        state.revalidate_yaml_buffer();
                        state.yaml.dirty = false;
                    }
                }
            },
        }
    }

    /// The Inspector's contents: visuals, analytics and appearance.
    fn inspector_contents(
        ui: &mut egui::Ui,
        state: &mut StudioState,
        analytics: &mut AnalyticsController,
        legend: LegendRange,
        out: &mut PanelEvents,
    ) {
        let lang = state.chrome.lang;
        let tabs = [
            (RightTab::Visuals, lang.tr(Msg::Visuals)),
            (RightTab::Analytics, lang.tr(Msg::Analytics)),
            (RightTab::Appearance, lang.tr(Msg::Appearance)),
        ];
        let mut selected = tabs
            .iter()
            .position(|(t, _)| *t == state.chrome.right_tab)
            .unwrap_or(0);
        let labels: Vec<&str> = tabs.iter().map(|(_, l)| *l).collect();
        if tab_bar(ui, "inspector_tabs", &labels, &mut selected) {
            let next_tab = tabs[selected].0;
            if next_tab != state.chrome.right_tab && next_tab == RightTab::Analytics {
                out.analytics_became_visible = true;
            }
            state.chrome.right_tab = next_tab;
        }
        ui.add_space(6.0);
        match state.chrome.right_tab {
            RightTab::Visuals => {
                let prev_mode = state.visuals.color_mode;
                let prev_cluster_filter =
                    state.visuals.hide_cluster_noise || state.visuals.isolate_cluster_id.is_some();
                let prev_order_filter = state.visuals.scalar_filter_mode
                    != hive_gpu::ScalarFilterMode::Off
                    && state.visuals.scalar_filter_metric == ColorModeChoice::Order;
                show_visuals_tab(ui, state, legend, analytics.cache.clusters.as_ref());
                out.color_mode_changed |= state.visuals.color_mode != prev_mode;
                let now_cluster_filter =
                    state.visuals.hide_cluster_noise || state.visuals.isolate_cluster_id.is_some();
                let now_order_filter = state.visuals.scalar_filter_mode
                    != hive_gpu::ScalarFilterMode::Off
                    && state.visuals.scalar_filter_metric == ColorModeChoice::Order;
                out.filter_needs_clusters |= now_cluster_filter && !prev_cluster_filter;
                out.filter_needs_order |= now_order_filter && !prev_order_filter;
            }
            RightTab::Analytics => {
                out.analytics_action = show_analytics_tab(ui, state, &mut analytics.cache);
            }
            RightTab::Appearance => show_appearance_tab(ui, state),
        }
    }
}

/// A panel's tab bar: the travelling lens, no wider than 520 points on a wide panel.
fn tab_bar(ui: &mut egui::Ui, salt: &str, labels: &[&str], selected: &mut usize) -> bool {
    let w = ui.available_width().min(520.0);
    ui.allocate_ui_with_layout(
        egui::vec2(w, 30.0),
        egui::Layout::top_down(egui::Align::Min),
        |ui| glass::lens_tabs(ui, egui::Id::unique(salt), labels, selected),
    )
    .inner
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::glass::GlassPrefs;
    use crate::ui::i18n::UiLang;
    use hive_core::builtin_presets;
    use hive_gpu::GpuStatsOut;

    #[test]
    fn panel_tab_order_visits_top_grip_before_interior_controls() {
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1480.0, 920.0));
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            1,
            UiLang::En,
        )
        .expect("state");
        // Show only Workbench so Tab enters its card directly.
        state.chrome.panels.workbench.open = true;
        state.chrome.panels.inspector.open = false;

        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 6, 0);
        let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let mut panels = PanelController::default();

        let run_frame = |events: Vec<egui::Event>,
                         panels: &mut PanelController,
                         state: &mut StudioState,
                         analytics: &mut AnalyticsController| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ui| {
                    glass::begin_frame(ui.ctx(), GlassPrefs::default());
                    let layout = panels.compute_layout(ui.ctx(), state, screen);
                    let _ = panels.show_panels(
                        ui.ctx(),
                        state,
                        analytics,
                        &layout,
                        0,
                        LegendRange::Unknown,
                    );
                },
            );
            out.textures_delta.clear();
        };

        // Warmup frames so panel spring settles open and widgets register.
        for _ in 0..3 {
            run_frame(vec![], &mut panels, &mut state, &mut analytics);
        }

        let tab_event = vec![egui::Event::Key {
            key: Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }];

        // First Tab focuses the top panel grip before any interior tab bar control.
        run_frame(tab_event.clone(), &mut panels, &mut state, &mut analytics);
        let grip_id = egui::Id::unique(("panel_chrome", PanelId::Workbench.index())).with("grip");
        assert_eq!(
            ctx.memory(|m| m.focused()),
            Some(grip_id),
            "first Tab inside panel must focus top grip before interior controls"
        );

        // Next Tab moves from the top grip to the first Workbench tab button.
        run_frame(tab_event, &mut panels, &mut state, &mut analytics);
        let first_tab_id = egui::Id::unique("workbench_tabs").with(("tab", 0usize));
        assert_eq!(
            ctx.memory(|m| m.focused()),
            Some(first_tab_id),
            "second Tab should move from top grip to the first Workbench tab"
        );
    }
}
