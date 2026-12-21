use hive_analytics::ConfigMismatchPolicy;
use tempfile::TempDir;

use super::fixtures::build_sweep_bundle;
use crate::studio::bundle::{prepare_bundle_run, BundleLoadResult};
use crate::ui::analytics_tab::bundle_panel::show_bundle_summary;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::UiLang;

#[test]
fn bundle_panel_renders_in_all_locales_without_overflow() {
    for include_xyz in [true, false] {
        let tmp = TempDir::new().unwrap();
        build_sweep_bundle(tmp.path(), include_xyz, true, true);
        let bundle_ctx = match prepare_bundle_run(
            tmp.path(),
            None,
            64 * 1024 * 1024,
            2048,
            None,
            ConfigMismatchPolicy::FallbackToSynthesized,
        )
        .expect("load sweep bundle")
        {
            BundleLoadResult::Trajectory(p) => p.bundle.expect("bundle context"),
            BundleLoadResult::AnalyticsOnly(p) => p.bundle,
            _ => panic!("unexpected bundle load result"),
        };
        let egui_ctx = egui::Context::default();
        let panel_width = 300.0;
        for lang in [UiLang::En, UiLang::Zh, UiLang::Uk, UiLang::Fr, UiLang::De] {
            let mut action = AnalyticsAction::None;
            let mut out = egui_ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(panel_width, 600.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    show_bundle_summary(ui, lang, &bundle_ctx, &mut action);
                    assert!(
                        ui.min_rect().width() <= panel_width + 4.0,
                        "bundle panel overflowed {panel_width}px in {lang:?} (xyz={include_xyz}): {}",
                        ui.min_rect().width()
                    );
                },
            );
            out.textures_delta.clear();
            assert!(matches!(action, AnalyticsAction::None));
        }
    }
}

#[test]
fn sweep_summary_row_click_emits_select_bundle_run() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let BundleLoadResult::AnalyticsOnly(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load analytics-only bundle") else {
        panic!("expected AnalyticsOnly");
    };
    let bundle_ctx = prepared.bundle;
    let egui_ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(360.0, 600.0));

    let mut target_pos = None;
    let mut out1 = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            let mut action = AnalyticsAction::None;
            show_bundle_summary(ui, UiLang::En, &bundle_ctx, &mut action);
        },
    );
    for shape in &out1.shapes {
        if let egui::epaint::Shape::Text(t) = &shape.shape {
            if t.galley.text().contains("#1 ") {
                target_pos = Some(t.pos + egui::vec2(8.0, 6.0));
                break;
            }
        }
    }
    out1.textures_delta.clear();
    let click_pos = target_pos.expect("found condition #1 row label in sweep summary table");

    let mut emitted = AnalyticsAction::None;
    let mut out2 = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            events: vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |ui| {
            show_bundle_summary(ui, UiLang::En, &bundle_ctx, &mut emitted);
        },
    );
    out2.textures_delta.clear();
    assert!(
        matches!(
            emitted,
            AnalyticsAction::SelectBundleRun {
                condition_index: 1,
                run_index: 0
            }
        ),
        "expected SelectBundleRun for condition 1, got {emitted:?}"
    );
}
