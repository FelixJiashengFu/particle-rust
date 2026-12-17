use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect};
use hive_core::builtin_presets;
use hive_gpu::GpuStatsOut;

use super::super::*;
use super::{escape_event, make_analytics, make_state, raw_input_at, run_ui_headless, SCREEN};
use crate::actions::StudioAction;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::SelectionCounts;
use crate::ui::glass::GlassPrefs;
use crate::ui::i18n::UiLang;
use crate::ui::palette::{ModalFocusState, PaletteState};
use crate::ui::panels::{DockSide, PanelId};
use crate::ui::toasts::ToastKind;
use crate::ui::visuals_tab::LegendRange;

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
