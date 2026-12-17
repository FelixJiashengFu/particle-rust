use egui::{Pos2, Rect, Vec2};

use super::super::*;
use super::{approx, screen};
use crate::ui::i18n::UiLang;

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
