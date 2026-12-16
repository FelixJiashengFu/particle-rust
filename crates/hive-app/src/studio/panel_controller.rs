use crate::ui::i18n::Msg;
use egui::{Key, Pos2, Rect};
use hive_core::{parse_yaml_config, serialize_yaml_config, PresetInfo};

use crate::actions::StudioAction;
use crate::app_state::{LeftTab, RightTab, StudioState, UiChromeState};
use crate::choices::ColorModeChoice;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::SelectionCounts;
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
use crate::ui::visuals_tab::{show_visuals_tab, LegendRange, VisualsTabCtx};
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

    /// Renders the floating top bar, tool rail, camera pill, status bar, inspector card,
    /// toasts, command palette, and shortcut help sheet.
    pub fn show_dock_and_overlays(
        ctx: &egui::Context,
        state: &mut StudioState,
        analytics: &AnalyticsController,
        palette: &mut PaletteState,
        help_focus: &mut ModalFocusState,
        frame: PanelFrame<'_>,
        mut action: StudioAction,
    ) -> StudioAction {
        let layout = frame.layout;
        let counters = frame.counters;
        let dt = frame.dt;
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
        let telemetry =
            analytics.telemetry(state, counters.0, counters.1, counters.2, frame.selection);
        let (status_action, status_rect) = dock::show_status_bar(ctx, state, layout, telemetry);
        action = action.or(status_action);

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
        show_toasts(
            ctx,
            &mut state.chrome.toasts,
            Pos2::new(status_rect.center().x, status_rect.top() - 10.0),
            dt,
            state.chrome.lang,
            state.chrome.toast_prefs,
        );
        // Esc closes an open overlay first, then active toasts, then clears the selection.
        let overlay_open = palette.open || state.runtime.help_open;
        let escape = ctx.input(|i| i.key_pressed(Key::Escape));
        action = action.or(show_palette(ctx, layout.screen, palette, state));
        let lang = state.chrome.lang;
        show_help(
            ctx,
            layout.screen,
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

    fn handle_chrome(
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

    /// The Workbench's contents: presets, live parameters, annealing and the YAML editor.
    fn workbench_contents(
        ui: &mut egui::Ui,
        state: &mut StudioState,
        cur_step: u64,
        out: &mut PanelEvents,
    ) {
        let StudioState {
            chrome,
            runtime,
            sim,
            yaml,
            ..
        } = state;
        let lang = chrome.lang;
        let tabs = [
            (LeftTab::Presets, lang.tr(Msg::Presets)),
            (LeftTab::LiveParams, lang.tr(Msg::Params)),
            (LeftTab::Annealing, lang.tr(Msg::Anneal)),
            (LeftTab::YamlEditor, "YAML"),
        ];
        let mut selected = tabs
            .iter()
            .position(|(t, _)| *t == chrome.left_tab)
            .unwrap_or(0);
        let labels: Vec<&str> = tabs.iter().map(|(_, l)| *l).collect();
        if tab_bar(ui, "workbench_tabs", &labels, &mut selected) {
            chrome.left_tab = tabs[selected].0;
        }
        ui.add_space(6.0);
        match chrome.left_tab {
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
                    runtime.lab_open = true;
                    ui.ctx().request_repaint();
                }
                if ui
                    .add_sized(
                        [ui.available_width(), 30.],
                        egui::Button::new(lang.tr(Msg::ZaoOpen)).corner_radius(9.),
                    )
                    .clicked()
                {
                    runtime.zao_open = true;
                    ui.ctx().request_repaint();
                }
                if let Some(p) = show_presets_tab(ui, lang, sim.active_preset_id.as_deref()) {
                    out.load_preset = Some(p);
                }
            }
            LeftTab::LiveParams => {
                if show_params_tab(ui, sim, chrome) {
                    out.sync_overrides = true;
                }
            }
            LeftTab::Annealing => {
                if show_annealing_tab(ui, sim, lang, cur_step) {
                    sim.annealing_stages_dirty = true;
                    out.sync_overrides = true;
                }
            }
            LeftTab::YamlEditor => match show_yaml_tab(ui, yaml, sim, chrome) {
                YamlAction::None => {}
                YamlAction::ApplyHotReload => {
                    if parse_yaml_config(&yaml.text).is_ok() {
                        out.hot_reload_yaml = true;
                    }
                }
                YamlAction::OpenFileDialog => out.open_yaml_dialog = true,
                YamlAction::SaveFileDialog => out.save_yaml_dialog = true,
                YamlAction::RevertToActive => {
                    if let Ok(text) = serialize_yaml_config(sim.base_config()) {
                        yaml.reset_to_text(text, sim.base_config());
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
        selection: SelectionCounts,
        out: &mut PanelEvents,
    ) {
        let StudioState {
            chrome,
            visuals,
            filters,
            timing,
            sim,
            analytics: analytics_ui,
            analytics_sim,
            appearance,
            ..
        } = state;
        let lang = chrome.lang;
        let tabs = [
            (RightTab::Visuals, lang.tr(Msg::Visuals)),
            (RightTab::Analytics, lang.tr(Msg::Analytics)),
            (RightTab::Appearance, lang.tr(Msg::Appearance)),
        ];
        let mut selected = tabs
            .iter()
            .position(|(t, _)| *t == chrome.right_tab)
            .unwrap_or(0);
        let labels: Vec<&str> = tabs.iter().map(|(_, l)| *l).collect();
        if tab_bar(ui, "inspector_tabs", &labels, &mut selected) {
            let next_tab = tabs[selected].0;
            if next_tab != chrome.right_tab && next_tab == RightTab::Analytics {
                out.analytics_became_visible = true;
            }
            chrome.right_tab = next_tab;
        }
        ui.add_space(6.0);
        match chrome.right_tab {
            RightTab::Visuals => {
                let prev_mode = visuals.color_mode;
                let prev_cluster_filter =
                    filters.hide_cluster_noise || filters.isolate_cluster_id.is_some();
                let prev_order_filter = filters.scalar_filter_mode
                    != hive_gpu::ScalarFilterMode::Off
                    && filters.scalar_filter_metric == ColorModeChoice::Order;
                show_visuals_tab(
                    ui,
                    visuals,
                    filters,
                    chrome,
                    timing,
                    VisualsTabCtx {
                        sim,
                        legend,
                        clusters: analytics.cache.clusters.as_ref(),
                        selection,
                    },
                );
                out.color_mode_changed |= visuals.color_mode != prev_mode;
                let now_cluster_filter =
                    filters.hide_cluster_noise || filters.isolate_cluster_id.is_some();
                let now_order_filter = filters.scalar_filter_mode
                    != hive_gpu::ScalarFilterMode::Off
                    && filters.scalar_filter_metric == ColorModeChoice::Order;
                out.filter_needs_clusters |= now_cluster_filter && !prev_cluster_filter;
                out.filter_needs_order |= now_order_filter && !prev_order_filter;
            }
            RightTab::Analytics => {
                out.analytics_action = show_analytics_tab(
                    ui,
                    analytics_ui,
                    analytics_sim,
                    sim,
                    chrome,
                    &mut analytics.cache,
                    selection,
                );
            }
            RightTab::Appearance => show_appearance_tab(ui, appearance, chrome),
        }
    }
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
    use crate::ui::panels::{ChromeEvents, Edges};
    use egui::{Event, Modifiers, PointerButton, RawInput};
    use hive_core::builtin_presets;
    use hive_gpu::GpuStatsOut;

    const SCREEN: Rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(1440.0, 900.0));

    fn make_state() -> StudioState {
        let preset = &builtin_presets()[0];
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 42, UiLang::En)
            .expect("built-in preset YAML should parse")
    }

    fn make_analytics(state: &StudioState) -> AnalyticsController {
        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 10, 0);
        AnalyticsController::new(state, snap, GpuStatsOut::default())
    }

    fn raw_input_at(time: f64, events: Vec<Event>) -> RawInput {
        RawInput {
            screen_rect: Some(SCREEN),
            time: Some(time),
            predicted_dt: 1.0 / 60.0,
            events,
            ..Default::default()
        }
    }

    fn run_ui_headless(ctx: &egui::Context, input: RawInput, run: impl FnMut(&mut egui::Ui)) {
        let mut out = ctx.run_ui(input, run);
        out.textures_delta.clear();
    }

    fn escape_event() -> Event {
        Event::Key {
            key: Key::Escape,
            physical_key: Some(Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }

    #[test]
    fn dock_panel_supports_edge_and_floating_targets() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let mut panels = PanelController::default();

        let layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        panels.dock_panel(
            &mut state.chrome,
            PanelId::Workbench,
            DockSide::Right,
            &layout,
        );
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Right);
        assert_eq!(place.last_edge, DockSide::Right);
        assert!(place.open);

        panels.dock_panel(
            &mut state.chrome,
            PanelId::Workbench,
            DockSide::Bottom,
            &layout,
        );
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Bottom);
        assert_eq!(place.last_edge, DockSide::Bottom);

        // Undock from edge to Float: uses panels::float_rect(screen, &place, id).
        let expected_float = panels::float_rect(SCREEN, place, PanelId::Workbench);
        panels.dock_panel(
            &mut state.chrome,
            PanelId::Workbench,
            DockSide::Float,
            &layout,
        );
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Float);
        assert_eq!(place.last_edge, DockSide::Bottom);
        assert!((place.float_pos[0] - expected_float.left()).abs() < 1e-3);
        assert!((place.float_pos[1] - expected_float.top()).abs() < 1e-3);
        assert!((place.float_size[0] - expected_float.width()).abs() < 1e-3);
        assert!((place.float_size[1] - expected_float.height()).abs() < 1e-3);

        // Calling dock_panel(..., Float) while already floating keeps its current home rect.
        let float_layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        let home = float_layout.frame(PanelId::Workbench).home;
        panels.dock_panel(
            &mut state.chrome,
            PanelId::Workbench,
            DockSide::Float,
            &float_layout,
        );
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Float);
        assert!((place.float_pos[0] - home.left()).abs() < 1e-3);
        assert!((place.float_pos[1] - home.top()).abs() < 1e-3);
    }

    #[test]
    fn handle_chrome_drag_clamps_ghost_and_docks_or_floats_on_drop() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let mut panels = PanelController::default();
        let layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        let rect = layout.frame(PanelId::Workbench).home;

        // Start drag: sets dragging state and brings panel to front.
        panels.front_panel = PanelId::Inspector;
        let start_pos = Pos2::new(rect.center().x, rect.top() + 10.0);
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                drag_started: Some(start_pos),
                ..Default::default()
            },
        );
        assert!(panels.is_dragging());
        assert_eq!(panels.front_panel, PanelId::Workbench);

        // Drag far off-screen: ghost rect stays clamped onto screen.
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                dragging: Some(Pos2::new(5000.0, -500.0)),
                ..Default::default()
            },
        );
        let ghost = panels.panel_drag.expect("still dragging").ghost;
        assert!(ghost.right() <= SCREEN.right());
        assert!(ghost.top() >= SCREEN.top());

        // Drop near the right edge: docks to Right.
        let drop_right = Pos2::new(SCREEN.right() - 12.0, SCREEN.center().y);
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                drag_stopped: Some(drop_right),
                ..Default::default()
            },
        );
        assert!(!panels.is_dragging());
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).side,
            DockSide::Right
        );

        // Drag again and drop in the center of the screen: floats at the ghost rect.
        let center = SCREEN.center();
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                drag_started: Some(start_pos),
                dragging: Some(center),
                drag_stopped: Some(center),
                ..Default::default()
            },
        );
        assert!(!panels.is_dragging());
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).side,
            DockSide::Float
        );
    }

    #[test]
    fn handle_chrome_flick_to_hide_docks_closes_and_notifies() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let mut panels = PanelController::default();
        let layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        let rect = layout.frame(PanelId::Workbench).home;

        // Drive timestamped pointer-move frames so egui's velocity tracker records > 1100 px/s.
        let p0 = Pos2::new(400.0, 200.0);
        let p1 = Pos2::new(250.0, 200.0);
        let p2 = Pos2::new(100.0, 200.0);
        run_ui_headless(
            &ctx,
            raw_input_at(
                1.00,
                vec![
                    Event::PointerMoved(p0),
                    Event::PointerButton {
                        pos: p0,
                        button: PointerButton::Primary,
                        pressed: true,
                        modifiers: Modifiers::NONE,
                    },
                ],
            ),
            |_| {},
        );
        run_ui_headless(
            &ctx,
            raw_input_at(1.01, vec![Event::PointerMoved(p1)]),
            |_| {},
        );
        run_ui_headless(
            &ctx,
            raw_input_at(1.02, vec![Event::PointerMoved(p2)]),
            |ui| {
                panels.handle_chrome(
                    ui.ctx(),
                    &mut state.chrome,
                    PanelId::Workbench,
                    &layout,
                    rect,
                    ChromeEvents {
                        drag_started: Some(p0),
                        dragging: Some(p2),
                        drag_stopped: Some(p2),
                        ..Default::default()
                    },
                );
            },
        );

        assert!(!panels.is_dragging());
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Left);
        assert!(!place.open);
        assert!(
            !state.chrome.toasts.is_empty(),
            "flick-to-hide should emit an info toast"
        );
    }

    #[test]
    fn handle_chrome_double_click_toggles_float_and_last_edge() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let mut panels = PanelController::default();
        state
            .chrome
            .panels
            .dock(PanelId::Workbench, DockSide::Left, None);
        let layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        let rect = layout.frame(PanelId::Workbench).home;

        // First double-click: Left -> Float, remembering last_edge = Left.
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                double_clicked: true,
                ..Default::default()
            },
        );
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Float);
        assert_eq!(place.last_edge, DockSide::Left);
        assert!(place.open);

        // Second double-click: Float -> last_edge (Left).
        let float_layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        let float_rect = float_layout.frame(PanelId::Workbench).home;
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &float_layout,
            float_rect,
            ChromeEvents {
                double_clicked: true,
                ..Default::default()
            },
        );
        let place = state.chrome.panels.get(PanelId::Workbench);
        assert_eq!(place.side, DockSide::Left);
        assert!(place.open);
    }

    #[test]
    fn handle_chrome_resize_clamps_docked_shared_edge_and_floating_panels() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let mut panels = PanelController::default();

        // Docked Left: positive delta clamps to MAX_WIDTH, negative delta clamps to MIN_WIDTH.
        state
            .chrome
            .panels
            .dock(PanelId::Workbench, DockSide::Left, None);
        state
            .chrome
            .panels
            .dock(PanelId::Inspector, DockSide::Right, None);
        let layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        let rect = layout.frame(PanelId::Workbench).home;

        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                resize: Some((Edges::for_side(DockSide::Left), egui::vec2(2000.0, 0.0))),
                ..Default::default()
            },
        );
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).width,
            panels::MAX_WIDTH
        );

        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &layout,
            rect,
            ChromeEvents {
                resize: Some((Edges::for_side(DockSide::Left), egui::vec2(-2000.0, 0.0))),
                ..Default::default()
            },
        );
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).width,
            panels::MIN_WIDTH
        );

        // Docked Right: negative delta grows width (clamped to MAX_WIDTH).
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Inspector,
            &layout,
            layout.frame(PanelId::Inspector).home,
            ChromeEvents {
                resize: Some((Edges::for_side(DockSide::Right), egui::vec2(-2000.0, 0.0))),
                ..Default::default()
            },
        );
        assert_eq!(
            state.chrome.panels.get(PanelId::Inspector).width,
            panels::MAX_WIDTH
        );

        // Shared edge (both on Left): resizing Workbench updates Inspector width too.
        state
            .chrome
            .panels
            .dock(PanelId::Inspector, DockSide::Left, None);
        let shared_layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &shared_layout,
            shared_layout.frame(PanelId::Workbench).home,
            ChromeEvents {
                resize: Some((Edges::for_side(DockSide::Left), egui::vec2(120.0, 0.0))),
                ..Default::default()
            },
        );
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).width,
            state.chrome.panels.get(PanelId::Inspector).width
        );

        // Docked Bottom: negative dy grows height (clamped to MAX_HEIGHT), positive shrinks to MIN_HEIGHT.
        state
            .chrome
            .panels
            .dock(PanelId::Workbench, DockSide::Bottom, None);
        let bottom_layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &bottom_layout,
            bottom_layout.frame(PanelId::Workbench).home,
            ChromeEvents {
                resize: Some((Edges::for_side(DockSide::Bottom), egui::vec2(0.0, -2000.0))),
                ..Default::default()
            },
        );
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).height,
            panels::MAX_HEIGHT
        );
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &bottom_layout,
            bottom_layout.frame(PanelId::Workbench).home,
            ChromeEvents {
                resize: Some((Edges::for_side(DockSide::Bottom), egui::vec2(0.0, 2000.0))),
                ..Default::default()
            },
        );
        assert_eq!(
            state.chrome.panels.get(PanelId::Workbench).height,
            panels::MIN_HEIGHT
        );

        // Floating: resize respects minimum float dimensions.
        let float_rect = Rect::from_min_size(Pos2::new(200.0, 120.0), egui::vec2(340.0, 320.0));
        state
            .chrome
            .panels
            .dock(PanelId::Workbench, DockSide::Float, Some(float_rect));
        let float_layout = panels.compute_layout(&ctx, &state.chrome, SCREEN);
        panels.handle_chrome(
            &ctx,
            &mut state.chrome,
            PanelId::Workbench,
            &float_layout,
            float_layout.frame(PanelId::Workbench).home,
            ChromeEvents {
                resize: Some((
                    Edges {
                        right: true,
                        bottom: true,
                        ..Edges::default()
                    },
                    egui::vec2(-1000.0, -1000.0),
                )),
                ..Default::default()
            },
        );
        let p = state.chrome.panels.get(PanelId::Workbench);
        assert!(p.float_size[0] >= panels::MIN_FLOAT.x.min(panels::MIN_WIDTH));
        assert!(p.float_size[1] >= panels::MIN_HEIGHT);
    }

    #[test]
    fn show_panels_divider_drag_clamps_split_between_bounds() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let mut analytics = make_analytics(&state);
        let mut panels = PanelController::default();

        // Dock both panels on the Left so a shared-edge divider is created.
        state
            .chrome
            .panels
            .dock(PanelId::Workbench, DockSide::Left, None);
        state
            .chrome
            .panels
            .dock(PanelId::Inspector, DockSide::Left, None);
        state.chrome.panels.split = 0.5;

        let run_frame = |panels: &mut PanelController,
                         state: &mut StudioState,
                         analytics: &mut AnalyticsController,
                         time: f64,
                         events: Vec<Event>|
         -> Option<Rect> {
            let mut div_rect = None;
            run_ui_headless(&ctx, raw_input_at(time, events), |ui| {
                let ctx = ui.ctx();
                let layout = panels.compute_layout(ctx, &state.chrome, SCREEN);
                div_rect = layout.divider.map(|(_, r)| r);
                let frame = PanelFrame {
                    layout: &layout,
                    counters: (0, 0.0, 0),
                    dt: 1.0 / 60.0,
                    legend: LegendRange::Unknown,
                    selection: SelectionCounts::default(),
                };
                let _ = panels.show_panels(ctx, state, analytics, frame);
            });
            div_rect
        };

        // Prime spring animations so both panels are visible and the divider rect exists.
        let mut div_rect = None;
        for i in 0..20 {
            div_rect = run_frame(
                &mut panels,
                &mut state,
                &mut analytics,
                i as f64 * 0.05,
                vec![],
            );
        }
        let div = div_rect.expect("shared-edge layout should expose a divider");
        let center = div.center();

        // Press on the divider and drag far downward -> split clamps to 0.8.
        let _ = run_frame(
            &mut panels,
            &mut state,
            &mut analytics,
            1.05,
            vec![
                Event::PointerMoved(center),
                Event::PointerButton {
                    pos: center,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        let _ = run_frame(
            &mut panels,
            &mut state,
            &mut analytics,
            1.10,
            vec![Event::PointerMoved(Pos2::new(center.x, 890.0))],
        );
        assert!(
            (state.chrome.panels.split - 0.8).abs() < 1e-4,
            "expected split to clamp at 0.8, got {}",
            state.chrome.panels.split
        );

        // Drag far upward while still held -> split clamps to 0.2.
        let _ = run_frame(
            &mut panels,
            &mut state,
            &mut analytics,
            1.15,
            vec![Event::PointerMoved(Pos2::new(center.x, 10.0))],
        );
        assert!(
            (state.chrome.panels.split - 0.2).abs() < 1e-4,
            "expected split to clamp at 0.2, got {}",
            state.chrome.panels.split
        );

        let _ = run_frame(
            &mut panels,
            &mut state,
            &mut analytics,
            1.20,
            vec![Event::PointerButton {
                pos: Pos2::new(center.x, 10.0),
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );
    }

    #[test]
    fn show_dock_and_overlays_escape_precedence_closes_modals_then_toasts_then_selection() {
        let ctx = egui::Context::default();
        let mut state = make_state();
        let analytics = make_analytics(&state);
        let mut panels = PanelController::default();
        let mut palette = PaletteState::default();
        let mut help_focus = ModalFocusState::default();

        palette.open = true;
        state.runtime.help_open = false;
        state.notify("active toast", ToastKind::Info);
        state.tool.selected_orig_id = Some(42);
        state.runtime.follow_selected = true;

        let run_escape = |panels: &mut PanelController,
                          state: &mut StudioState,
                          palette: &mut PaletteState,
                          help_focus: &mut ModalFocusState,
                          time: f64| {
            run_ui_headless(&ctx, raw_input_at(time, vec![escape_event()]), |ui| {
                let ctx = ui.ctx();
                let layout = panels.compute_layout(ctx, &state.chrome, SCREEN);
                let frame = PanelFrame {
                    layout: &layout,
                    counters: (0, 0.0, 0),
                    dt: 1.0 / 60.0,
                    legend: LegendRange::Unknown,
                    selection: SelectionCounts::default(),
                };
                let _ = PanelController::show_dock_and_overlays(
                    ctx,
                    state,
                    &analytics,
                    palette,
                    help_focus,
                    frame,
                    StudioAction::None,
                );
            });
        };

        // 1. Escape with palette open closes only the palette.
        run_escape(&mut panels, &mut state, &mut palette, &mut help_focus, 0.1);
        assert!(!palette.open);
        assert!(!state.chrome.toasts.is_empty());
        assert_eq!(state.tool.selected_orig_id, Some(42));
        assert!(state.runtime.follow_selected);

        // 2. Escape with help sheet open closes only the help sheet.
        state.runtime.help_open = true;
        run_escape(&mut panels, &mut state, &mut palette, &mut help_focus, 0.2);
        assert!(!state.runtime.help_open);
        assert!(!state.chrome.toasts.is_empty());
        assert_eq!(state.tool.selected_orig_id, Some(42));
        assert!(state.runtime.follow_selected);

        // 3. Escape with no modal open clears active toasts, preserving selection.
        run_escape(&mut panels, &mut state, &mut palette, &mut help_focus, 0.3);
        assert!(state.chrome.toasts.is_empty());
        assert_eq!(state.tool.selected_orig_id, Some(42));
        assert!(state.runtime.follow_selected);

        // 4. Escape with no modal and no toasts clears selection and follow mode.
        run_escape(&mut panels, &mut state, &mut palette, &mut help_focus, 0.4);
        assert_eq!(state.tool.selected_orig_id, None);
        assert!(!state.runtime.follow_selected);
    }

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

        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 6, 0);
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
                    let layout = panels.compute_layout(ui.ctx(), &state.chrome, screen);
                    let _ = panels.show_panels(
                        ui.ctx(),
                        state,
                        analytics,
                        PanelFrame {
                            layout: &layout,
                            counters: (0, 0.0, 0),
                            dt: 0.01,
                            legend: LegendRange::Unknown,
                            selection: SelectionCounts::default(),
                        },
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
