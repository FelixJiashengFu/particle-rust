use super::*;
use crate::app_state::StudioState;
use hive_core::builtin_presets;

#[test]
fn annealing_stage_checkbox_emits_localized_accesskit_label() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let preset = &builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    state.sim.edit_annealing_stages(|stages| {
        *stages = vec![
            AnnealStage {
                name: "Cool down".into(),
                duration_steps: 500,
                start_target_v2: 4.0,
                end_target_v2: 1.0,
                strength: 2.0,
                enabled: true,
            },
            AnnealStage {
                name: String::new(),
                duration_steps: 200,
                start_target_v2: 1.0,
                end_target_v2: 0.5,
                strength: 1.0,
                enabled: false,
            },
        ];
        true
    });

    let mut out = ctx.run_ui(Default::default(), |ui| {
        let _ = show_annealing_tab(ui, &mut state.sim, state.chrome.lang, 0);
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let (_, cb1) = update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::Role::CheckBox
                && n.label() == Some("Enable annealing stage #1: Cool down")
        })
        .expect("missing labeled checkbox for stage #1");
    assert_eq!(cb1.toggled(), Some(egui::accesskit::Toggled::True));

    let (_, cb2) = update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::Role::CheckBox && n.label() == Some("Enable annealing stage #2")
        })
        .expect("missing labeled checkbox for unnamed stage #2");
    assert_eq!(cb2.toggled(), Some(egui::accesskit::Toggled::False));

    // Verify Chinese localization as well.
    state.chrome.lang = UiLang::Zh;
    let mut zh_out = ctx.run_ui(Default::default(), |ui| {
        let _ = show_annealing_tab(ui, &mut state.sim, state.chrome.lang, 0);
    });
    zh_out.textures_delta.clear();
    let zh_update = zh_out
        .platform_output
        .accesskit_update
        .expect("zh accesskit update");
    assert!(zh_update.nodes.iter().any(|(_, n)| {
        n.role() == egui::Role::CheckBox
            && n.label() == Some("启用退火阶段 #1: Cool down")
            && n.toggled() == Some(egui::accesskit::Toggled::True)
    }));
}

#[test]
fn annealing_stage_fields_expose_localized_accesskit_names_in_all_locales() {
    for lang in UiLang::ALL {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap();
        state.sim.edit_annealing_stages(|stages| {
            *stages = vec![AnnealStage {
                name: "Equilibrate".into(),
                duration_steps: 500,
                start_target_v2: 4.0,
                end_target_v2: 1.0,
                strength: 2.0,
                enabled: true,
            }];
            true
        });

        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_annealing_tab(ui, &mut state.sim, state.chrome.lang, 0);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let text_inputs: Vec<Option<String>> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::TextInput)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
            .collect();
        let expected_name = annealing_stage_field_label(lang, 0, lang.tr(Msg::StageName));
        assert!(
            text_inputs.contains(&Some(expected_name.clone())),
            "{lang:?}: missing stage name TextEdit `{expected_name}` in {text_inputs:?}"
        );
        assert!(
            text_inputs.iter().all(|n| n.is_some()),
            "{lang:?}: unlabeled TextInput in annealing_tab: {text_inputs:?}"
        );

        let spin_nodes: Vec<&egui::accesskit::Node> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::SpinButton)
            .map(|(_, n)| n)
            .collect();
        assert_eq!(
            spin_nodes.len(),
            4,
            "{lang:?}: expected 4 grid DragValues in annealing stage, got {}",
            spin_nodes.len()
        );

        let spin_labels: Vec<&str> = spin_nodes.iter().filter_map(|n| n.label()).collect();
        let expected_spins = [
            annealing_stage_field_label(lang, 0, lang.tr(Msg::DurationSteps)),
            annealing_stage_field_label(
                lang,
                0,
                &format!(
                    "{} {}",
                    lang.tr(Msg::Start),
                    lang.tr(Msg::TargetMeanSquaredSpeed)
                ),
            ),
            annealing_stage_field_label(
                lang,
                0,
                &format!(
                    "{} {}",
                    lang.tr(Msg::End),
                    lang.tr(Msg::TargetMeanSquaredSpeed)
                ),
            ),
            annealing_stage_field_label(lang, 0, lang.tr(Msg::Strength)),
        ];
        for expected in &expected_spins {
            assert!(
                spin_labels.contains(&expected.as_str()),
                "{lang:?}: missing annealing DragValue label `{expected}` in {spin_labels:?}"
            );
        }
        for node in &spin_nodes {
            let resolved_labelled_by = node.labelled_by().iter().find_map(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, l)| l.value().or_else(|| l.label()))
                    .filter(|s| !s.trim().is_empty())
            });
            assert!(
                resolved_labelled_by.is_some(),
                "{lang:?}: annealing DragValue {:?} missing valid labelled_by target",
                node.label()
            );
        }
    }
}

#[test]
fn annealing_stage_delete_buttons_emit_localized_accesskit_labels() {
    let preset = &builtin_presets()[0];
    for lang in UiLang::ALL {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
        let mut state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap();
        state.sim.edit_annealing_stages(|stages| {
            *stages = vec![
                AnnealStage {
                    name: "Cool down".into(),
                    duration_steps: 500,
                    start_target_v2: 4.0,
                    end_target_v2: 1.0,
                    strength: 2.0,
                    enabled: true,
                },
                AnnealStage {
                    name: String::new(),
                    duration_steps: 200,
                    start_target_v2: 1.0,
                    end_target_v2: 0.5,
                    strength: 1.0,
                    enabled: false,
                },
            ];
            true
        });

        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_annealing_tab(ui, &mut state.sim, state.chrome.lang, 0);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let delete_word = lang.tr(Msg::Delete);
        for (_, n) in &update.nodes {
            if n.role() == egui::Role::Button {
                assert_ne!(
                    n.label(),
                    Some(delete_word),
                    "{lang:?}: bare Delete button found"
                );
            }
        }

        let expected = [
            annealing_stage_delete_label(lang, 0, "Cool down"),
            annealing_stage_delete_label(lang, 1, ""),
        ];
        for label in &expected {
            assert!(
                label.contains(delete_word),
                "{lang:?}: Label in Name violated for {label:?}"
            );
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
                "{lang:?}: expected exactly one Delete button labeled {label:?}, found {}",
                matches.len()
            );
            let b = matches[0].1.bounds().expect("delete button bounds");
            assert!(
                b.x1 - b.x0 >= 24.0 && b.y1 - b.y0 >= 24.0,
                "{lang:?}: Delete button {label:?} too small: {b:?}"
            );
        }
    }
}
