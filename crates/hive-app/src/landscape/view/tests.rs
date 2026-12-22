use super::*;
use std::time::{Duration, Instant};

fn idle(page: &mut Page, ctx: &egui::Context) {
    let start = Instant::now();
    while page.jobs.is_some() {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(8));
        page.poll(ctx, true);
    }
    assert!(page.error.is_none(), "{:?}", page.error);
}

#[test]
fn surface_transitions_preserve_original_rows_export_and_reject_wrong_reference() {
    let ctx = egui::Context::default();
    let mut p = Page::default();
    p.poll(&ctx, true);
    idle(&mut p, &ctx);
    let tmp = tempfile::tempdir().unwrap();
    let path = p.profile().unwrap();
    let sha = crate::study_bundle::sha256_file(path).unwrap();
    let check = tmp.path().join("comparison.json");
    let json = serde_json::json!({"schema":"particle-landscape-benchmark/1","profile_sha256":sha,"passed":true});
    fs::write(&check, json.to_string()).unwrap();
    p.attach(&check);
    assert!(p.check.is_some());
    p.save(&ctx, tmp.path().to_owned());
    idle(&mut p, &ctx);
    assert!(p
        .saved
        .as_ref()
        .unwrap()
        .with_file_name("benchmark.json")
        .exists());
    let settings = p.draft.as_mut().unwrap();
    settings.first = 18;
    assert!(p.profile().is_none());
    p.analyze(&ctx);
    idle(&mut p, &ctx);
    assert!(p.check.is_none());
    assert_eq!(p.active.as_ref().unwrap().study.selection.first_frame, 18);
    p.attach(&check);
    assert!(p.error.is_some() && p.check.is_none());
}

#[test]
fn five_language_heatmaps_render_at_narrow_and_desktop_sizes() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut page = Page::default();
    page.poll(&ctx, true);
    idle(&mut page, &ctx);
    for l in UiLang::ALL {
        for width in [480., 1190., 1536.] {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 850.),
                )),
                ..Default::default()
            };
            let mut o = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    assert!(page.show(ui, l).is_none());
                });
            });
            o.textures_delta.clear();
            assert!(!o.shapes.is_empty());
            assert!(o.platform_output.accesskit_update.is_some());
        }
    }
}
