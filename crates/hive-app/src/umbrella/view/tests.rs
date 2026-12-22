use super::*;
use crate::study_bundle::sha256_file;
use std::{fs, time::Instant};

#[test]
fn templates_use_real_windows_and_export_frozen_data_without_clobbering() {
    for source in [Source::Well, Source::Pair] {
        let data = Dataset::load(source).unwrap();
        let study = data
            .analyze(data.settings, &AtomicBool::new(false))
            .unwrap();
        assert_eq!(study.profile["source"]["generator"], "OpenMM");
        assert_eq!(study.profile["windows"].as_array().unwrap().len(), 13);
        let parent = tempfile::tempdir().unwrap();
        let mut checks = Checks::default();
        assert!(checks.attach(&study, &study.path, false).is_err());
        assert!(checks.attach(&study, &study.path, true).is_err());
        let first = study::save(parent.path(), &data, &study, &checks).unwrap();
        let next = study::save(parent.path(), &data, &study, &checks).unwrap();
        assert_ne!(first, next);
        let dir = first.parent().unwrap();
        let exported = dir.join("windows.csv");
        assert_eq!(study.profile["sha256"], sha256_file(&exported).unwrap());
        let snapshot = Dataset::load(Source::File(exported.clone())).unwrap();
        fs::write(&exported, "changed").unwrap();
        assert_eq!(sha256_file(&snapshot.csv).unwrap(), study.profile["sha256"]);
        assert!(dir.join("windows.csv.json").is_file());
        assert!(dir.join("SHA256SUMS.txt").is_file());
    }
}

#[test]
fn cancelled_wham_does_not_return_a_result() {
    let data = Dataset::load(Source::Well).unwrap();
    let result = data.analyze(data.settings, &AtomicBool::new(true));
    assert!(result.err().unwrap().to_string().contains("cancelled"));
}

fn idle(panel: &mut Panel, ctx: &egui::Context) {
    let start = Instant::now();
    while panel.busy() {
        assert!(start.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(8));
        panel.poll(ctx, UiLang::En);
    }
}

#[test]
fn interactive_change_invalidates_export_until_solver_reruns() {
    let ctx = egui::Context::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::Zh);
    idle(&mut panel, &ctx);
    assert!(panel.current(), "{:?}", panel.error);
    let original = panel.study.as_ref().unwrap().profile["sha256"].clone();
    panel.draft.bins = 40;
    assert!(!panel.current());
    let dir = tempfile::tempdir().unwrap();
    panel.export(&ctx, dir.path().into());
    assert!(!panel.busy());
    panel.analyze(&ctx);
    idle(&mut panel, &ctx);
    assert!(panel.current());
    assert_eq!(
        panel.study.as_ref().unwrap().profile["bins"]
            .as_array()
            .unwrap()
            .len(),
        40
    );
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Picker::Export,
        path: dir.path().to_owned(),
    });
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    assert!(panel.saved.as_ref().unwrap().is_file());
    let path = dir.path().join("file.csv");
    fs::write(&path, "window,step,cv,center,kappa\ninvalid").unwrap();
    panel.dialogs.inject_result(DialogResult::Selected {
        key: Picker::Import,
        path,
    });
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    assert!(panel.error.is_some());
    assert_eq!(panel.study.as_ref().unwrap().profile["sha256"], original);
}

#[test]
fn both_workspace_pages_render_in_all_languages() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut focus = ModalFocusState::default();
    let mut panel = Panel::new();
    panel.poll(&ctx, UiLang::En);
    idle(&mut panel, &ctx);
    for mut lang in UiLang::ALL {
        for (width, tools) in [(1100., false), (1100., true), (510., false), (510., true)] {
            panel.tab = if tools { Tab::Tools } else { Tab::Wham };
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 780.),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                assert!(!panel.show(ui, &mut lang, &mut focus));
            });
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            assert!(output.platform_output.accesskit_update.is_some());
        }
    }
}
