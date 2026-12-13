use egui::{Pos2, Rect, Vec2};

use crate::ui::dock::{BAR_HEIGHT, GAP, MARGIN};
use crate::ui::i18n::UiLang;

use super::*;

fn screen() -> Rect {
    Rect::from_min_size(Pos2::ZERO, Vec2::new(1480.0, 920.0))
}

fn approx(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-3
}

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

#[test]
fn chrome_divider_and_peek_tab_emit_localized_accesskit_metadata() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let panel_rect = Rect::from_min_size(Pos2::new(12.0, 68.0), Vec2::new(340.0, 500.0));
    let div_rect = Rect::from_min_size(Pos2::new(12.0, 320.0), Vec2::new(340.0, 6.0));
    let peek_rect = Rect::from_min_size(Pos2::new(0.0, 200.0), Vec2::new(24.0, 64.0));

    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let input = || egui::RawInput {
        screen_rect: Some(screen),
        ..Default::default()
    };

    for lang in UiLang::ALL {
        let mut warmup = ctx.run_ui(input(), |ui| {
            let _ = chrome(
                ui,
                PanelId::Workbench,
                panel_rect,
                DockSide::Left,
                false,
                lang,
            );
            let _ = divider(ui.ctx(), DockSide::Left, div_rect, lang);
            let _ = peek_tab(
                ui.ctx(),
                PanelId::Workbench,
                peek_rect,
                DockSide::Left,
                lang,
            );
        });
        warmup.textures_delta.clear();
        let mut out = ctx.run_ui(input(), |ui| {
            let _ = chrome(
                ui,
                PanelId::Workbench,
                panel_rect,
                DockSide::Left,
                false,
                lang,
            );
            let _ = divider(ui.ctx(), DockSide::Left, div_rect, lang);
            let _ = peek_tab(
                ui.ctx(),
                PanelId::Workbench,
                peek_rect,
                DockSide::Left,
                lang,
            );
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let grip_expected = match lang {
            UiLang::Zh => "工作台面板拖动把手与选项菜单".to_string(),
            UiLang::En => "Workbench panel grip and options menu".to_string(),
            UiLang::Fr => format!(
                "Poignée et menu d’options du panneau « {} »",
                PanelId::Workbench.label(lang)
            ),
            UiLang::De => format!(
                "Griff und Optionen für den Bereich „{}“",
                PanelId::Workbench.label(lang)
            ),
            UiLang::Uk => format!(
                "Ручка перетягування та меню параметрів панелі «{}»",
                PanelId::Workbench.label(lang)
            ),
        };
        assert!(
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::Role::Button && n.label() == Some(grip_expected.as_str())
            }),
            "missing grip node `{grip_expected}`"
        );

        let edge_expected = match lang {
            UiLang::Zh => "调整工作台面板右边缘大小".to_string(),
            UiLang::En => "Resize Workbench panel right edge".to_string(),
            UiLang::Fr => format!(
                "Redimensionner le panneau « {} » ({})",
                PanelId::Workbench.label(lang),
                lang.tr(crate::ui::i18n::Msg::RightEdge)
            ),
            UiLang::De => format!(
                "Größe des Bereichs „{}“ ändern ({})",
                PanelId::Workbench.label(lang),
                lang.tr(crate::ui::i18n::Msg::RightEdge)
            ),
            UiLang::Uk => format!(
                "Змінити розмір панелі «{}» ({})",
                PanelId::Workbench.label(lang),
                lang.tr(crate::ui::i18n::Msg::RightEdge)
            ),
        };
        assert!(
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::Role::Splitter && n.label() == Some(edge_expected.as_str())
            }),
            "missing resize edge node `{edge_expected}`"
        );

        let div_expected = lang.tr(crate::ui::i18n::Msg::ResizePanelSplitDivider);
        assert!(
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::Role::Splitter && n.label() == Some(div_expected)
            }),
            "missing divider node `{div_expected}`"
        );

        let peek_expected = lang.tr(crate::ui::i18n::Msg::ShowTheWorkbenchClickOrPull);
        assert!(
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::Role::Button && n.label() == Some(peek_expected)
            }),
            "missing peek_tab node `{peek_expected}`"
        );
    }
}

#[test]
fn peek_tabs_meet_24px_minimum_at_rest_on_all_edges() {
    for side in DockSide::EDGES {
        let mut p = PanelPrefs::default();
        p.workbench.side = side;
        p.workbench.open = false;
        p.inspector.open = false;
        let l = DockLayout::compute(screen(), &p, [0.0, 0.0], None);
        let tabs = l.peek_tabs(&p);
        let (_, r, _) = tabs
            .into_iter()
            .find(|(id, _, _)| *id == PanelId::Workbench)
            .expect("hidden docked panel should have a peek tab");
        assert!(
            r.width() >= MIN_TARGET_SIZE && r.height() >= MIN_TARGET_SIZE,
            "peek tab on {side:?} too small: {r:?}"
        );
    }
}

#[test]
fn chrome_grip_and_resize_zones_meet_24px_minimum_without_tab_bar_overlap() {
    let p = PanelPrefs::default();
    let layout = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    let free_center = layout.free.center();

    for side in [
        DockSide::Left,
        DockSide::Right,
        DockSide::Top,
        DockSide::Bottom,
        DockSide::Float,
    ] {
        let rect = Rect::from_min_size(Pos2::new(12.0, 66.0), Vec2::new(340.0, 600.0));
        let tab_bar_top = rect.top() + 26.0;
        let tab_bar = Rect::from_min_max(
            Pos2::new(rect.left() + 14.0, tab_bar_top),
            Pos2::new(rect.right() - 14.0, tab_bar_top + 30.0),
        );

        let grip = chrome_grip_rect(rect);
        assert!(
            grip.width() >= MIN_TARGET_SIZE && grip.height() >= MIN_TARGET_SIZE,
            "grip too small: {grip:?}"
        );
        assert!(
            grip.bottom() <= tab_bar_top,
            "grip {grip:?} overlaps tab_bar top {tab_bar_top}"
        );
        assert!(!grip.intersects(tab_bar));

        let zones = chrome_resize_zones(rect, side);
        assert!(!zones.is_empty());
        let mut corner_count = 0;
        for (zone, edges, _) in zones {
            assert!(
                zone.width() >= MIN_TARGET_SIZE && zone.height() >= MIN_TARGET_SIZE,
                "resize zone on {side:?} ({edges:?}) too small: {zone:?}"
            );
            assert!(
                !zone.intersects(tab_bar),
                "resize zone {zone:?} on {side:?} overlaps tab bar {tab_bar:?}"
            );
            let is_corner = (edges.left || edges.right) && (edges.top || edges.bottom);
            if is_corner {
                corner_count += 1;
                assert!(approx(zone.width(), MIN_TARGET_SIZE));
                assert!(approx(zone.height(), MIN_TARGET_SIZE));
            }
        }
        if side == DockSide::Float {
            assert_eq!(corner_count, 4);
        } else {
            assert_eq!(corner_count, 0);
        }
    }

    for id in PanelId::ALL {
        let f = layout.frame(id);
        for (zone, _, _) in chrome_resize_zones(f.rect, f.side) {
            assert!(
                !zone.contains(free_center),
                "panel {id:?} resize zone {zone:?} steals free viewport center {free_center:?}"
            );
        }
    }
}

#[test]
fn divider_hit_rect_is_24px_centered_on_gap() {
    let mut p = PanelPrefs::default();
    p.apply_preset(LayoutPreset::StackedRight);
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    let (side, div) = l.divider.expect("stacked right divider");
    let hit = divider_hit_rect(side, div);
    assert!(approx(hit.height(), MIN_TARGET_SIZE));
    assert!(approx(hit.center().y, div.center().y));
    assert!(approx(hit.width(), div.width()));

    let mut p = PanelPrefs::default();
    p.workbench.side = DockSide::Bottom;
    p.inspector.side = DockSide::Bottom;
    let l = DockLayout::compute(screen(), &p, [1.0, 1.0], None);
    let (side, div) = l.divider.expect("stacked bottom divider");
    let hit = divider_hit_rect(side, div);
    assert!(approx(hit.width(), MIN_TARGET_SIZE));
    assert!(approx(hit.center().x, div.center().x));
    assert!(approx(hit.height(), div.height()));
}

#[test]
fn chrome_outward_edge_strip_accepts_drag_without_stealing_free_viewport() {
    use crate::ui::glass::{self, GlassKind, GlassPrefs};

    let ctx = egui::Context::default();
    let prefs = PanelPrefs::default();
    let layout = DockLayout::compute(screen(), &prefs, [1.0, 1.0], None);
    let wb = layout.frame(PanelId::Workbench);

    let run_frame = |events: Vec<egui::Event>| -> ChromeEvents {
        let mut ev = ChromeEvents::default();
        let input = egui::RawInput {
            screen_rect: Some(screen()),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            glass::begin_frame(ui.ctx(), GlassPrefs::default());
            ev = glass::card(
                ui.ctx(),
                egui::Id::unique(("test_panel_card", 0usize)),
                egui::Order::Middle,
                wb.rect,
                24.0,
                GlassKind::Panel,
                1.0,
                egui::Margin {
                    left: 14,
                    right: 14,
                    top: 26,
                    bottom: 12,
                },
                |ui| chrome(ui, PanelId::Workbench, wb.rect, wb.side, false, UiLang::En),
            )
            .inner;
        });
        out.textures_delta.clear();
        ev
    };

    let _ = run_frame(vec![]);
    let start = Pos2::new(wb.rect.right() + 6.0, wb.rect.center().y);
    let moved = Pos2::new(start.x + 15.0, start.y);
    let _ = run_frame(vec![egui::Event::PointerMoved(start)]);
    let _ = run_frame(vec![egui::Event::PointerButton {
        pos: start,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    }]);
    let ev = run_frame(vec![egui::Event::PointerMoved(moved)]);
    assert!(
        ev.resize.is_some_and(|(e, d)| e.right && d.x > 0.0),
        "expected outward right resize strip to capture drag, got {ev:?}"
    );
    let _ = run_frame(vec![egui::Event::PointerButton {
        pos: moved,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    }]);

    let free_start = layout.free.center();
    let free_moved = free_start + Vec2::new(30.0, 20.0);
    let _ = run_frame(vec![
        egui::Event::PointerMoved(free_start),
        egui::Event::PointerButton {
            pos: free_start,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        },
    ]);
    let ev_free = run_frame(vec![egui::Event::PointerMoved(free_moved)]);
    assert!(
        ev_free.resize.is_none() && ev_free.dragging.is_none(),
        "panel chrome must not steal central viewport drag, got {ev_free:?}"
    );
}

#[test]
fn chrome_grip_menu_opens_on_enter_space_click_and_right_click_without_breaking_drag_or_double_click(
) {
    use crate::ui::glass::{self, GlassKind, GlassPrefs};

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let prefs = PanelPrefs::default();
    let layout = DockLayout::compute(screen(), &prefs, [1.0, 1.0], None);
    let wb = layout.frame(PanelId::Workbench);
    let grip_rect = chrome_grip_rect(wb.rect);
    let grip_id = egui::Id::unique(("panel_chrome", PanelId::Workbench.index())).with("grip");

    let run_frame = |events: Vec<egui::Event>, time: f64| -> (ChromeEvents, egui::FullOutput) {
        let mut ev = ChromeEvents::default();
        let input = egui::RawInput {
            screen_rect: Some(screen()),
            time: Some(time),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            glass::begin_frame(ui.ctx(), GlassPrefs::default());
            ev = glass::card(
                ui.ctx(),
                egui::Id::unique(("test_grip_card", 0usize)),
                egui::Order::Middle,
                wb.rect,
                24.0,
                GlassKind::Panel,
                1.0,
                egui::Margin {
                    left: 14,
                    right: 14,
                    top: 26,
                    bottom: 12,
                },
                |ui| chrome_grip(ui, PanelId::Workbench, wb.rect, wb.side, false, UiLang::En),
            )
            .inner;
        });
        out.textures_delta.clear();
        (ev, out)
    };

    let has_hide_panel_button = |out: &egui::FullOutput| -> bool {
        out.platform_output
            .accesskit_update
            .as_ref()
            .is_some_and(|u| {
                u.nodes
                    .iter()
                    .any(|(_, n)| n.role() == egui::Role::Button && n.label() == Some("Hide panel"))
            })
    };

    let key = |k: egui::Key| {
        vec![egui::Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]
    };

    // Warmup frame.
    let (_, out0) = run_frame(vec![], 0.1);
    assert!(!has_hide_panel_button(&out0));

    // Focus grip and press Enter -> menu opens.
    ctx.memory_mut(|m| m.request_focus(grip_id));
    let _ = run_frame(key(egui::Key::Enter), 0.2);
    let (_, out_enter) = run_frame(vec![], 0.3);
    assert!(
        has_hide_panel_button(&out_enter),
        "Enter on focused grip should open panel options menu"
    );

    // Escape closes the menu.
    let _ = run_frame(key(egui::Key::Escape), 0.4);
    let (_, out_esc) = run_frame(vec![], 0.5);
    assert!(
        !has_hide_panel_button(&out_esc),
        "Escape should close panel options menu"
    );

    // Focus grip and press Space -> menu opens.
    ctx.memory_mut(|m| m.request_focus(grip_id));
    let _ = run_frame(key(egui::Key::Space), 0.6);
    let (_, out_space) = run_frame(vec![], 0.7);
    assert!(
        has_hide_panel_button(&out_space),
        "Space on focused grip should open panel options menu"
    );
    let _ = run_frame(key(egui::Key::Escape), 0.8);
    let _ = run_frame(vec![], 0.9);

    // Right-click on grip opens the menu.
    let c = grip_rect.center();
    let _ = run_frame(vec![egui::Event::PointerMoved(c)], 1.0);
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Secondary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        1.05,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Secondary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        1.1,
    );
    let (_, out_right) = run_frame(vec![], 1.15);
    assert!(
        has_hide_panel_button(&out_right),
        "Right-click on grip should open panel options menu"
    );
    let _ = run_frame(key(egui::Key::Escape), 1.2);
    let _ = run_frame(vec![], 1.25);

    // Left-click on grip opens the menu.
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        2.0,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        2.05,
    );
    let (_, out_left) = run_frame(vec![], 2.1);
    assert!(
        has_hide_panel_button(&out_left),
        "Left-click on grip should open panel options menu"
    );
    let _ = run_frame(key(egui::Key::Escape), 2.2);
    let _ = run_frame(vec![], 2.25);

    // Dragging the grip triggers drag_started/dragging without opening the menu.
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        3.0,
    );
    let (ev_drag, out_drag) = run_frame(
        vec![egui::Event::PointerMoved(c + Vec2::new(40.0, 20.0))],
        3.05,
    );
    assert!(
        ev_drag.drag_started.is_some() || ev_drag.dragging.is_some(),
        "dragging grip should still emit drag events"
    );
    assert!(
        !has_hide_panel_button(&out_drag),
        "dragging grip must not open panel options menu"
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c + Vec2::new(40.0, 20.0),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        3.1,
    );

    // Double-clicking the grip floats/docks without leaving the menu open.
    let _ = run_frame(vec![egui::Event::PointerMoved(c)], 4.0);
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        4.05,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        4.10,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        4.15,
    );
    let (ev_dbl, _) = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        4.20,
    );
    let (_, out_dbl) = run_frame(vec![], 4.25);
    assert!(
        ev_dbl.double_clicked,
        "double-clicking grip should still emit double_clicked"
    );
    assert!(
        !has_hide_panel_button(&out_dbl),
        "double-clicking grip must not leave panel options menu open"
    );
}

#[test]
fn chrome_context_menu_resize_and_split_buttons_emit_localized_accesskit_labels() {
    use crate::ui::glass::{self, GlassKind, GlassPrefs};
    use crate::ui::i18n::Msg;
    use crate::ui::theme;

    let cases = [
        (PanelId::Workbench, DockSide::Left, true),
        (PanelId::Inspector, DockSide::Top, false),
        (PanelId::Workbench, DockSide::Float, false),
    ];

    for lang in UiLang::ALL {
        let forbidden = ["−", "+", lang.tr(Msg::Reset)];
        for (panel_id, side, shares_edge) in cases {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
            let rect = Rect::from_min_size(Pos2::new(40.0, 80.0), Vec2::new(340.0, 500.0));
            let grip_center = chrome_grip_rect(rect).center();

            let run = |events: Vec<egui::Event>| {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen()),
                        events,
                        ..Default::default()
                    },
                    |ui| {
                        glass::begin_frame(ui.ctx(), GlassPrefs::default());
                        let _ = glass::card(
                            ui.ctx(),
                            egui::Id::unique(("test_chrome_ctx_card", panel_id.index())),
                            egui::Order::Middle,
                            rect,
                            24.0,
                            GlassKind::Panel,
                            1.0,
                            egui::Margin {
                                left: 14,
                                right: 14,
                                top: 26,
                                bottom: 12,
                            },
                            |ui| chrome(ui, panel_id, rect, side, shares_edge, lang),
                        );
                    },
                );
                let update = out.platform_output.accesskit_update.take();
                out.textures_delta.clear();
                update
            };

            // Warmup + hover + right-click on grip to open context menu + two settle frames.
            let _ = run(vec![]);
            let _ = run(vec![]);
            let _ = run(vec![egui::Event::PointerMoved(grip_center)]);
            for pressed in [true, false] {
                let _ = run(vec![
                    egui::Event::PointerMoved(grip_center),
                    egui::Event::PointerButton {
                        pos: grip_center,
                        button: egui::PointerButton::Secondary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ]);
            }
            let _ = run(vec![]);
            let update = run(vec![]).expect("context menu accesskit update");

            for (_, n) in &update.nodes {
                if n.role() == egui::Role::Button {
                    if let Some(label) = n.label() {
                        assert!(
                            !forbidden.contains(&label),
                            "{lang:?}/{panel_id:?}/{side:?}: bare button label {label:?}"
                        );
                    }
                }
            }

            let mut expected: Vec<String> = match side {
                DockSide::Left | DockSide::Right => vec![
                    panel_action_label(panel_id, lang, Msg::NarrowerAltPlusLeft),
                    panel_action_label(panel_id, lang, Msg::WiderAltPlusRight),
                ],
                DockSide::Top | DockSide::Bottom => vec![
                    panel_action_label(panel_id, lang, Msg::ShorterAltPlusDown),
                    panel_action_label(panel_id, lang, Msg::TallerAltPlusUp),
                ],
                DockSide::Float => vec![
                    panel_action_label(panel_id, lang, Msg::NarrowerAltPlusLeft),
                    panel_action_label(panel_id, lang, Msg::WiderAltPlusRight),
                    panel_action_label(panel_id, lang, Msg::ShorterAltPlusDown),
                    panel_action_label(panel_id, lang, Msg::TallerAltPlusUp),
                ],
            };
            let reset_label = panel_reset_label(panel_id, lang, side);
            assert!(
                reset_label.contains(lang.tr(Msg::Reset)),
                "{lang:?}: Label in Name violated for {reset_label:?}"
            );
            expected.push(reset_label);
            if shares_edge {
                expected.push(lang.tr(Msg::DecreaseWorkbenchShareAltPlus).to_owned());
                expected.push(lang.tr(Msg::IncreaseWorkbenchShareAltPlus).to_owned());
                let split_reset = lang.tr(Msg::ResetSplitRatioTo50).to_owned();
                assert!(split_reset.contains(lang.tr(Msg::Reset)));
                expected.push(split_reset);
            }

            for label in &expected {
                let matches: Vec<_> = update
                    .nodes
                    .iter()
                    .filter(|(_, n)| {
                        n.role() == egui::Role::Button && n.label() == Some(label.as_str())
                    })
                    .collect();
                assert_eq!(
                    matches.len(),
                    1,
                    "{lang:?}/{panel_id:?}/{side:?}: expected 1 button labeled {label:?}, found {}",
                    matches.len()
                );
                let b = matches[0].1.bounds().expect("menu button bounds");
                assert!(
                    b.x1 - b.x0 >= 24.0 && b.y1 - b.y0 >= 24.0,
                    "{lang:?}: menu button {label:?} too small: {b:?}"
                );
            }
        }
    }
}
