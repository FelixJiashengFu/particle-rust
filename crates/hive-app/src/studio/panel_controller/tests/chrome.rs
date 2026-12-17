use egui::{Event, Modifiers, PointerButton, Pos2, Rect};

use super::super::*;
use super::{make_state, raw_input_at, run_ui_headless, SCREEN};
use crate::ui::panels::{self, ChromeEvents, DockSide, Edges, PanelId};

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
