use egui::{DragValue, RichText, ScrollArea, Ui, Vec2};
use hive_core::AnnealStage;

use crate::app_state::SimConfigState;
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    accent, amber, amber_dim, card_frame, emerald, emerald_dim, labeled_compact_button, pill_badge,
    progress_bar, rose, section_header, text_muted, text_primary, text_secondary,
};

/// Renders the multi-stage Annealing schedule editor and live progress indicator.
/// Returns `true` if the annealing schedule or enable toggle was modified.
pub fn show_annealing_tab(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    lang: UiLang,
    current_step: u64,
) -> bool {
    section_header(ui, lang.tr(Msg::TemperatureAnnealingSchedule));

    let mut changed = annealing_toolbar(ui, sim, lang);
    let active_info = if sim.annealing_enabled {
        sim.effective_config().anneal_target_at_step(current_step)
    } else {
        None
    };

    annealing_status_banner(ui, sim, lang, current_step, active_info);
    ui.add_space(4.0);

    let active_idx = active_info.map(|(_, _, idx, _)| idx);

    let stages_changed = sim.edit_annealing_stages(|stages| {
        let mut stage_dirty = false;
        let mut remove_idx: Option<usize> = None;
        ScrollArea::vertical()
            .id_salt("annealing_scroll")
            .show(ui, |ui| {
                for (idx, stage) in stages.iter_mut().enumerate() {
                    let (card_changed, delete) =
                        annealing_stage_card(ui, lang, idx, stage, active_idx == Some(idx));
                    stage_dirty |= card_changed;
                    if delete {
                        remove_idx = Some(idx);
                    }
                    ui.add_space(4.0);
                }
            });
        if let Some(idx) = remove_idx {
            stages.remove(idx);
            stage_dirty = true;
        }
        stage_dirty
    });
    changed |= stages_changed;

    changed
}

fn annealing_toolbar(ui: &mut Ui, sim: &mut SimConfigState, lang: UiLang) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        if ui
            .checkbox(
                &mut sim.annealing_enabled,
                lang.tr(Msg::EnableAnnealingSchedule),
            )
            .changed()
        {
            changed = true;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(lang.tr(Msg::PlusAddStage)).clicked() {
                let idx = sim.base_config().annealing.len() + 1;
                let start_target_v2 = sim.effective_config().simulation.target_velocity.max(1.0);
                sim.add_annealing_stage(AnnealStage {
                    name: match lang {
                        UiLang::Zh => format!("阶段 {idx}"),
                        UiLang::En => format!("Stage {idx}"),
                        UiLang::Fr => format!("Étape {idx}"),
                        UiLang::De => format!("Stufe {idx}"),
                        UiLang::Uk => format!("Етап {idx}"),
                    },
                    duration_steps: 500,
                    start_target_v2,
                    end_target_v2: 1.5,
                    strength: 3.0,
                    enabled: true,
                });
                changed = true;
            }
        });
    });
    changed
}

fn annealing_status_banner(
    ui: &mut Ui,
    sim: &SimConfigState,
    lang: UiLang,
    current_step: u64,
    active_info: Option<(f32, f32, usize, f32)>,
) {
    card_frame(active_info.is_some()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some((target_v2, strength, stage_idx, frac)) = active_info {
            let stage_name = sim
                .effective_config()
                .annealing
                .get(stage_idx)
                .map(|s| s.name.as_str())
                .filter(|n| !n.is_empty())
                .unwrap_or(lang.tr(Msg::Stage));
            ui.horizontal(|ui| {
                pill_badge(ui, lang.tr(Msg::Active), emerald(), emerald_dim());
                ui.label(
                    RichText::new(format!("#{}: {stage_name}", stage_idx + 1))
                        .strong()
                        .color(text_primary()),
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(format!("{} {current_step}", lang.tr(Msg::Step)));
                ui.label(lang.tr(Msg::Target));
                formula_styled(ui, &format!("⟨v^2⟩ = {target_v2:.3}"), 13.5, accent());
                ui.label(format!("{} {strength:.2}", lang.tr(Msg::CouplingStrength)));
            });
            progress_bar(ui, frac);
        } else {
            ui.horizontal(|ui| {
                pill_badge(ui, lang.tr(Msg::Idle), amber(), amber_dim());
                ui.label(
                    RichText::new(if sim.base_config().annealing.is_empty() {
                        lang.tr(Msg::NoAnnealingStagesDefined)
                    } else {
                        lang.tr(Msg::SchedulePausedOrDisabled)
                    })
                    .size(11.5)
                    .color(text_secondary()),
                );
            });
        }
    });
}

fn annealing_stage_card(
    ui: &mut Ui,
    lang: UiLang,
    idx: usize,
    stage: &mut AnnealStage,
    is_curr: bool,
) -> (bool, bool) {
    let mut changed = false;
    let mut delete = false;
    card_frame(is_curr).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            let stage_label = annealing_stage_checkbox_label(lang, idx, &stage.name);
            let cb = ui.checkbox(&mut stage.enabled, "");
            glass::a11y_selected(&cb, egui::Role::CheckBox, stage.enabled, stage_label);
            changed |= cb.changed();
            ui.label(
                RichText::new(format!("#{}", idx + 1))
                    .monospace()
                    .color(text_muted()),
            );
            let name_resp = ui.add(
                egui::TextEdit::singleline(&mut stage.name)
                    .desired_width(140.0)
                    .hint_text(lang.tr(Msg::StageName)),
            );
            glass::a11y_name(
                &name_resp,
                annealing_stage_field_label(lang, idx, lang.tr(Msg::StageName)),
            );
            changed |= name_resp.changed();
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let delete_label = annealing_stage_delete_label(lang, idx, &stage.name);
                if labeled_compact_button(
                    ui,
                    RichText::new(lang.tr(Msg::Delete)).color(rose()),
                    &delete_label,
                    Vec2::splat(24.0),
                )
                .clicked()
                {
                    delete = true;
                }
            });
        });

        changed |= annealing_stage_grid(ui, lang, idx, stage);
    });
    (changed, delete)
}

fn annealing_stage_grid(ui: &mut Ui, lang: UiLang, idx: usize, stage: &mut AnnealStage) -> bool {
    let mut changed = false;
    egui::Grid::new(format!("anneal_grid_{idx}"))
        .num_columns(2)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            let dur_label = ui.label(lang.tr(Msg::DurationSteps));
            let dur_resp = ui
                .add(
                    DragValue::new(&mut stage.duration_steps)
                        .speed(10.0)
                        .range(1..=1_000_000),
                )
                .labelled_by(dur_label.id);
            glass::a11y_name(
                &dur_resp,
                annealing_stage_field_label(lang, idx, lang.tr(Msg::DurationSteps)),
            );
            changed |= dur_resp.changed();
            ui.end_row();

            let start_label = ui
                .horizontal(|ui| {
                    let resp = ui.label(lang.tr(Msg::Start));
                    formula(ui, "⟨v^2⟩");
                    resp
                })
                .inner;
            let start_resp = ui
                .add(
                    DragValue::new(&mut stage.start_target_v2)
                        .speed(0.05)
                        .range(0.0..=500.0),
                )
                .labelled_by(start_label.id);
            glass::a11y_name(
                &start_resp,
                annealing_stage_field_label(
                    lang,
                    idx,
                    &format!(
                        "{} {}",
                        lang.tr(Msg::Start),
                        lang.tr(Msg::TargetMeanSquaredSpeed)
                    ),
                ),
            );
            changed |= start_resp.changed();
            ui.end_row();

            let end_label = ui
                .horizontal(|ui| {
                    let resp = ui.label(lang.tr(Msg::End));
                    formula(ui, "⟨v^2⟩");
                    resp
                })
                .inner;
            let end_resp = ui
                .add(
                    DragValue::new(&mut stage.end_target_v2)
                        .speed(0.05)
                        .range(0.0..=500.0),
                )
                .labelled_by(end_label.id);
            glass::a11y_name(
                &end_resp,
                annealing_stage_field_label(
                    lang,
                    idx,
                    &format!(
                        "{} {}",
                        lang.tr(Msg::End),
                        lang.tr(Msg::TargetMeanSquaredSpeed)
                    ),
                ),
            );
            changed |= end_resp.changed();
            ui.end_row();

            let strength_label = ui.label(lang.tr(Msg::Strength));
            let strength_resp = ui
                .add(
                    DragValue::new(&mut stage.strength)
                        .speed(0.05)
                        .range(0.0..=50.0),
                )
                .labelled_by(strength_label.id);
            glass::a11y_name(
                &strength_resp,
                annealing_stage_field_label(lang, idx, lang.tr(Msg::Strength)),
            );
            changed |= strength_resp.changed();
            ui.end_row();
        });
    changed
}

fn annealing_stage_field_label(lang: UiLang, idx: usize, field: &str) -> String {
    let n = idx + 1;
    match lang {
        UiLang::Zh => format!("退火阶段 #{n}: {field}"),
        UiLang::En => format!("Stage #{n}: {field}"),
        UiLang::Fr => format!("Étape n° {n} : {field}"),
        UiLang::De => format!("Stufe {n}: {field}"),
        UiLang::Uk => format!("Етап відпалу №{n}: {field}"),
    }
}

fn named_stage(label: String, name: &str) -> String {
    match name.trim() {
        "" => label,
        name => format!("{label}: {name}"),
    }
}

fn annealing_stage_checkbox_label(lang: UiLang, idx: usize, name: &str) -> String {
    let n = idx + 1;
    let label = match lang {
        UiLang::Zh => format!("启用退火阶段 #{n}"),
        UiLang::En => format!("Enable annealing stage #{n}"),
        UiLang::Uk => format!("Увімкнути етап відпалу №{n}"),
        UiLang::Fr => format!("Activer l’étape de recuit n° {n}"),
        UiLang::De => format!("Temperstufe {n} aktivieren"),
    };
    named_stage(label, name)
}

fn annealing_stage_delete_label(lang: UiLang, idx: usize, name: &str) -> String {
    let n = idx + 1;
    let delete = lang.tr(Msg::Delete);
    let label = match lang {
        UiLang::Zh => format!("{delete}退火阶段 #{n}"),
        UiLang::En => format!("{delete} annealing stage #{n}"),
        UiLang::Uk => format!("{delete} етап відпалу №{n}"),
        UiLang::Fr => format!("{delete} l’étape de recuit n° {n}"),
        UiLang::De => format!("{delete}: Temperstufe {n}"),
    };
    named_stage(label, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::builtin_presets;

    #[test]
    fn annealing_stage_checkbox_emits_localized_accesskit_label() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let preset = &builtin_presets()[0];
        let mut state = crate::app_state::StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.into()),
            None,
            1,
            UiLang::En,
        )
        .unwrap();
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
            let mut state = crate::app_state::StudioState::from_yaml(
                preset.yaml,
                Some(preset.id.into()),
                None,
                1,
                lang,
            )
            .unwrap();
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
            let mut state = crate::app_state::StudioState::from_yaml(
                preset.yaml,
                Some(preset.id.into()),
                None,
                1,
                lang,
            )
            .unwrap();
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
}
