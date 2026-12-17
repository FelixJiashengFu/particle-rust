use egui::{Pos2, Rect, Vec2};

use super::super::*;
use super::{approx, screen};
use crate::ui::dock::{BAR_HEIGHT, GAP, MARGIN};

#[test]
fn classic_layout_leaves_free_space_between_open_cards() {
    let p = PanelPrefs::default();
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    let (wb, ins) = (
        l.frame(PanelId::Workbench).rect,
        l.frame(PanelId::Inspector).rect,
    );
    assert!(approx(wb.left(), MARGIN));
    assert!(approx(ins.right(), 1480.0 - MARGIN));
    assert!(approx(l.free.left(), wb.right() + GAP));
    assert!(approx(l.free.right(), ins.left() - GAP));
    assert!(l.free.top() > BAR_HEIGHT);
    assert!(l.divider.is_none());
    let (c, s) = l.free_region_normalized();
    assert!(c[0] > 0.0 && c[0] < 1.0 && s[0] < 1.0);
}

#[test]
fn hidden_panels_slide_off_screen_and_free_the_scene() {
    let mut p = PanelPrefs::default();
    p.apply_preset(LayoutPreset::Focus);
    let l = DockLayout::compute(screen(), &p, [0.0, 0.0], None);
    assert!(l.frame(PanelId::Workbench).rect.right() < 0.0);
    assert!(l.frame(PanelId::Inspector).rect.left() > 1480.0);
    assert!(approx(l.free.left(), MARGIN));
    assert!(approx(l.free.right(), 1480.0 - MARGIN));
    let tabs = l.peek_tabs(&p);
    assert_eq!(tabs.len(), 2);
    assert!(tabs.iter().any(|(id, r, side)| *id == PanelId::Workbench
        && *side == DockSide::Left
        && r.left() < 10.0));
    assert!(tabs
        .iter()
        .any(|(_, r, side)| *side == DockSide::Right && r.right() > 1470.0));
}

#[test]
fn narrow_windows_squeeze_the_panels_but_keep_a_scene() {
    let narrow = Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 700.0));
    let mut p = PanelPrefs::default();
    p.workbench.width = 500.0;
    p.inspector.width = 500.0;
    let l = DockLayout::compute(narrow, &p, [1.0, 1.0], None);
    assert!(l.free.width() >= 279.0, "free {}", l.free.width());
    assert!(l.frame(PanelId::Workbench).rect.width() < 500.0);
}

#[test]
fn bottom_drawer_runs_between_the_columns_and_lifts_the_scene() {
    let mut p = PanelPrefs::default();
    p.apply_preset(LayoutPreset::BottomDrawer);
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    let wb = l.frame(PanelId::Workbench).rect;
    let ins = l.frame(PanelId::Inspector).rect;
    assert_eq!(l.frame(PanelId::Inspector).side, DockSide::Bottom);
    assert!(approx(ins.bottom(), 920.0 - MARGIN));
    assert!(
        approx(ins.left(), wb.right() + GAP),
        "drawer starts after the column"
    );
    assert!(approx(ins.right(), 1480.0 - MARGIN));
    assert!(approx(l.free.bottom(), ins.top() - GAP));
    assert!(
        approx(wb.bottom(), 920.0 - MARGIN),
        "the column keeps the full height"
    );
}

#[test]
fn panels_sharing_an_edge_split_it_with_a_divider() {
    let mut p = PanelPrefs::default();
    p.apply_preset(LayoutPreset::StackedRight);
    p.split = 0.3;
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    let wb = l.frame(PanelId::Workbench).rect;
    let ins = l.frame(PanelId::Inspector).rect;
    assert!(approx(wb.left(), ins.left()) && approx(wb.width(), ins.width()));
    assert!(approx(ins.top(), wb.bottom() + GAP));
    let total = wb.height() + ins.height();
    assert!((wb.height() / total - 0.3).abs() < 1e-3);
    let (side, div) = l.divider.expect("a divider");
    assert_eq!(side, DockSide::Right);
    assert!(approx(div.top(), wb.bottom()) && approx(div.bottom(), ins.top()));
    assert!(
        approx(l.free.left(), MARGIN),
        "the scene keeps the left edge"
    );
    let l = DockLayout::compute(screen(), &p, [1.0, 0.0], None);
    let wb = l.frame(PanelId::Workbench).rect;
    assert!(approx(wb.height(), l.area.height()));
    assert!(l.divider.is_none());
}

#[test]
fn a_dragged_panel_floats_and_covers_nothing() {
    let p = PanelPrefs::default();
    let ghost = Rect::from_min_size(Pos2::new(600.0, 300.0), Vec2::new(360.0, 500.0));
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], Some((PanelId::Workbench, ghost)));
    assert_eq!(l.frame(PanelId::Workbench).rect, ghost);
    assert!(approx(l.free.left(), MARGIN));
}

#[test]
fn floating_panels_stay_on_the_window() {
    let mut p = PanelPrefs::default();
    p.apply_preset(LayoutPreset::Floating);
    p.workbench.float_pos = [5000.0, -300.0];
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    for id in PanelId::ALL {
        let r = l.frame(id).rect;
        assert!(screen().contains_rect(r), "{id:?} {r:?}");
        assert!(r.top() >= MARGIN + BAR_HEIGHT);
    }
    assert!(l.frame(PanelId::Inspector).rect.center().x > 740.0);
    assert!(approx(l.free.width(), l.area.width()));
}

#[test]
fn drop_zones_and_flicks() {
    let s = screen();
    assert_eq!(drop_target(s, Pos2::new(20.0, 400.0)), DockSide::Left);
    assert_eq!(drop_target(s, Pos2::new(1460.0, 400.0)), DockSide::Right);
    assert_eq!(drop_target(s, Pos2::new(700.0, 900.0)), DockSide::Bottom);
    assert_eq!(drop_target(s, Pos2::new(700.0, 90.0)), DockSide::Top);
    assert_eq!(drop_target(s, Pos2::new(700.0, 450.0)), DockSide::Float);
    assert_eq!(
        flick_edge(Vec2::new(-2400.0, 100.0), Vec2::new(-120.0, 0.0)),
        Some(DockSide::Left)
    );
    assert_eq!(
        flick_edge(Vec2::new(0.0, 2000.0), Vec2::new(0.0, 80.0)),
        Some(DockSide::Bottom)
    );
    assert_eq!(
        flick_edge(Vec2::new(-300.0, 0.0), Vec2::new(-120.0, 0.0)),
        None,
        "too slow"
    );
    assert_eq!(
        flick_edge(Vec2::new(-2400.0, 0.0), Vec2::new(60.0, 0.0)),
        None,
        "moved the other way"
    );
}

#[test]
fn joining_an_edge_shares_its_thickness_and_resizing_respects_minimums() {
    let mut p = PanelPrefs::default();
    p.inspector.width = 420.0;
    p.dock(PanelId::Workbench, DockSide::Right, None);
    assert_eq!(p.workbench.width, 420.0);
    assert_eq!(p.workbench.last_edge, DockSide::Right);
    let ghost = Rect::from_min_size(Pos2::new(10.0, 10.0), Vec2::new(100.0, 90.0));
    p.dock(PanelId::Workbench, DockSide::Float, Some(ghost));
    assert_eq!(p.workbench.float_size, [MIN_FLOAT.x, MIN_FLOAT.y]);
    assert_eq!(p.workbench.last_edge, DockSide::Right);

    let r = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 400.0));
    let small = resize_rect(
        r,
        Edges::for_side(DockSide::Float),
        Vec2::new(-900.0, -900.0),
    );
    assert!(small.width() >= 249.0 && small.height() >= MIN_HEIGHT);
    let wider = resize_rect(r, Edges::for_side(DockSide::Left), Vec2::new(50.0, 0.0));
    assert_eq!(wider.width(), 450.0);
    assert_eq!(wider.height(), 400.0);

    let garbage = PanelPrefs {
        split: f32::NAN,
        workbench: PanelPlacement {
            width: -3.0,
            last_edge: DockSide::Float,
            ..Default::default()
        },
        ..Default::default()
    }
    .sanitized();
    assert_eq!(garbage.split, 0.5);
    assert_eq!(garbage.workbench.width, MIN_WIDTH);
    assert_eq!(garbage.workbench.last_edge, DockSide::Left);
}

#[test]
fn resize_step_clamps_docked_floating_and_shared_edge_panels() {
    let mut p = PanelPrefs::default();
    let initial_w = p.workbench.width;
    p.resize_step(PanelId::Workbench, 1, 0);
    assert!(approx(p.workbench.width, initial_w + SIZE_STEP));
    p.resize_step(PanelId::Workbench, 50, 0);
    assert!(approx(p.workbench.width, MAX_WIDTH));
    p.resize_step(PanelId::Workbench, -50, 0);
    assert!(approx(p.workbench.width, MIN_WIDTH));
    p.reset_panel_size(PanelId::Workbench);
    assert!(approx(p.workbench.width, initial_w));

    p.apply_preset(LayoutPreset::BottomDrawer);
    p.resize_step(PanelId::Inspector, 0, 50);
    assert!(approx(p.inspector.height, MAX_HEIGHT));
    p.resize_step(PanelId::Inspector, 0, -50);
    assert!(approx(p.inspector.height, MIN_HEIGHT));

    p.apply_preset(LayoutPreset::StackedRight);
    p.resize_step(PanelId::Workbench, 2, 0);
    assert!(approx(p.workbench.width, p.inspector.width));

    p.apply_preset(LayoutPreset::Floating);
    p.resize_step(PanelId::Workbench, -50, -50);
    assert!(approx(p.workbench.float_size[0], MIN_FLOAT.x));
    assert!(approx(p.workbench.float_size[1], MIN_FLOAT.y));
    p.resize_step(PanelId::Workbench, 50, 50);
    assert!(approx(p.workbench.float_size[0], MAX_WIDTH));
    assert!(approx(p.workbench.float_size[1], MAX_HEIGHT));
    p.reset_panel_size(PanelId::Workbench);
    assert_eq!(
        p.workbench.float_size,
        PanelPrefs::default().workbench.float_size
    );
}

#[test]
fn adjust_split_respects_shared_edge_and_clamps_bounds() {
    let mut p = PanelPrefs::default();
    assert!(!p.shares_edge());
    assert!(!p.adjust_split(1));
    assert!(approx(p.split, 0.5));

    p.apply_preset(LayoutPreset::StackedRight);
    assert!(p.shares_edge());
    let before = p.split;
    assert!(p.adjust_split(1));
    assert!(approx(p.split, before + SPLIT_STEP));

    assert!(p.adjust_split(50));
    assert!(approx(p.split, 0.8));
    assert!(p.adjust_split(-50));
    assert!(approx(p.split, 0.2));

    p.reset_split();
    assert!(approx(p.split, 0.5));
}
