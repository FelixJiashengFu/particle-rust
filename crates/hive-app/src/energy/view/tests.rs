use super::*;
use std::time::Instant;

fn finish(panel: &mut Panel, ctx: &egui::Context, lang: UiLang) {
    let start = Instant::now();
    while panel.busy() {
        panel.poll(ctx, lang);
        assert!(
            start.elapsed() < Duration::from_secs(12),
            "Energy Lab worker did not finish"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn import_rerun_export_and_error_clear_previous_result() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new(Mode::Hydrogen, None, &ctx);
    finish(&mut panel, &ctx, UiLang::Zh);
    assert_eq!(panel.result.as_ref().unwrap()["synthetic"], true);
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("test.csv");
    std::fs::write(
        &file,
        "condition,run_id,time_s,current_a,stack_voltage_v\nA,a,0,1,2\nA,a,60,1,2\n",
    )
    .unwrap();
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Dialog::Load,
        path: file.clone(),
    });
    panel.poll(&ctx, UiLang::Zh);
    finish(&mut panel, &ctx, UiLang::Zh);
    let study = panel.result.as_ref().unwrap();
    assert_eq!(study["synthetic"], false);
    let initial = study["runs"][0]["ideal_h2_mmol"].as_f64().unwrap();
    panel.settings.cells = 3;
    assert_ne!(panel.settings, panel.applied);
    panel.run(&ctx);
    finish(&mut panel, &ctx, UiLang::Zh);
    let actual = panel.result.as_ref().unwrap()["runs"][0]["ideal_h2_mmol"]
        .as_f64()
        .unwrap();
    assert!((actual - 3. * initial).abs() < 1e-12);
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Dialog::Export,
        path: dir.path().to_path_buf(),
    });
    panel.poll(&ctx, UiLang::Zh);
    finish(&mut panel, &ctx, UiLang::Zh);
    assert!(panel.saved.as_ref().unwrap().is_file());
    std::fs::write(&file, "invalid").unwrap();
    panel.load(file, &ctx);
    finish(&mut panel, &ctx, UiLang::Zh);
    assert!(panel.error.is_some() && panel.result.is_none() && panel.saved.is_none());
}

#[test]
fn full_screen_workspace_draws_all_modes_and_languages() {
    for mode in Mode::ALL {
        let ctx = egui::Context::default();
        let mut panel = Panel::new(mode, None, &ctx);
        finish(&mut panel, &ctx, UiLang::En);
        assert!(panel.result.is_some());
        for mut lang in UiLang::ALL {
            let mut focus = ModalFocusState::default();
            for (w, h) in [(960., 620.), (1480., 920.)] {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(w, h),
                    )),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    assert!(!panel.show(ui, &mut lang, &mut focus));
                });
                output.textures_delta.clear();
                assert!(!output.shapes.is_empty());
            }
        }
    }
}
