use egui::{DragValue, ProgressBar, RichText, ScrollArea, Ui, Vec2};
use hive_core::AnnealStage;

use crate::app_state::StudioState;
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    accent, amber, amber_dim, card_frame, emerald, emerald_dim, labeled_compact_button, pill_badge,
    rose, section_header, text_muted, text_primary, text_secondary,
};

/// Renders the multi-stage Annealing schedule editor and live progress indicator.
/// Returns `true` if the annealing schedule or enable toggle was modified.
pub fn show_annealing_tab(ui: &mut Ui, state: &mut StudioState, current_step: u64) -> bool {
    let lang = state.chrome.lang;
    section_header(ui, lang.tr(Msg::TemperatureAnnealingSchedule));

    let mut changed = annealing_toolbar(ui, state, lang);
    let active_info = if state.sim.annealing_enabled {
        state
            .sim
            .effective_config
            .anneal_target_at_step(current_step)
    } else {
        None
    };

    annealing_status_banner(ui, state, lang, current_step, active_info);
    ui.add_space(4.0);

    let mut remove_idx: Option<usize> = None;
    let active_idx = active_info.map(|(_, _, idx, _)| idx);

    ScrollArea::vertical()
        .id_salt("annealing_scroll")
        .show(ui, |ui| {
            for (idx, stage) in state.sim.base_config.annealing.iter_mut().enumerate() {
                let (stage_changed, delete) =
                    annealing_stage_card(ui, lang, idx, stage, active_idx == Some(idx));
                changed |= stage_changed;
                if delete {
                    remove_idx = Some(idx);
                }
                ui.add_space(4.0);
            }
        });

    if let Some(idx) = remove_idx {
        state.sim.base_config.annealing.remove(idx);
        changed = true;
    }

    if changed {
        state.recompute_effective();
    }
    changed
}

fn annealing_toolbar(ui: &mut Ui, state: &mut StudioState, lang: UiLang) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        if ui
            .checkbox(
                &mut state.sim.annealing_enabled,
                lang.tr(Msg::EnableAnnealingSchedule),
            )
            .changed()
        {
            changed = true;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(lang.tr(Msg::PlusAddStage)).clicked() {
                let idx = state.sim.base_config.annealing.len() + 1;
                state.sim.base_config.annealing.push(AnnealStage {
                    name: match lang {
                        UiLang::Zh => format!("阶段 {idx}"),
                        UiLang::En => format!("Stage {idx}"),
                        UiLang::Uk => format!("Етап {idx}"),
                    },
                    duration_steps: 500,
                    start_target_v2: state
                        .sim
                        .effective_config
                        .simulation
                        .target_velocity
                        .max(1.0),
                    end_target_v2: 1.5,
                    strength: 3.0,
                    enabled: true,
                });
                state.sim.annealing_enabled = true;
                changed = true;
            }
        });
    });
    changed
}

fn annealing_status_banner(
    ui: &mut Ui,
    state: &StudioState,
    lang: UiLang,
    current_step: u64,
    active_info: Option<(f32, f32, usize, f32)>,
) {
    card_frame(active_info.is_some()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some((target_v2, strength, stage_idx, frac)) = active_info {
            let stage_name = state
                .sim
                .effective_config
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
            ui.add(
                ProgressBar::new(frac.clamp(0.0, 1.0))
                    .text(format!("{:.0}%", frac.clamp(0.0, 1.0) * 100.0))
                    .fill(accent()),
            );
        } else {
            ui.horizontal(|ui| {
                pill_badge(ui, lang.tr(Msg::Idle), amber(), amber_dim());
                ui.label(
                    RichText::new(if state.sim.base_config.annealing.is_empty() {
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
            changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut stage.name)
                        .desired_width(140.0)
                        .hint_text(lang.tr(Msg::StageName)),
                )
                .changed();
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

        egui::Grid::new(format!("anneal_grid_{idx}"))
            .num_columns(2)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.label(lang.tr(Msg::DurationSteps));
                changed |= ui
                    .add(
                        DragValue::new(&mut stage.duration_steps)
                            .speed(10.0)
                            .range(1..=1_000_000),
                    )
                    .changed();
                ui.end_row();

                ui.horizontal(|ui| {
                    ui.label(lang.tr(Msg::Start));
                    formula(ui, "⟨v^2⟩");
                });
                changed |= ui
                    .add(
                        DragValue::new(&mut stage.start_target_v2)
                            .speed(0.05)
                            .range(0.0..=500.0),
                    )
                    .changed();
                ui.end_row();

                ui.horizontal(|ui| {
                    ui.label(lang.tr(Msg::End));
                    formula(ui, "⟨v^2⟩");
                });
                changed |= ui
                    .add(
                        DragValue::new(&mut stage.end_target_v2)
                            .speed(0.05)
                            .range(0.0..=500.0),
                    )
                    .changed();
                ui.end_row();

                ui.label(lang.tr(Msg::Strength));
                changed |= ui
                    .add(
                        DragValue::new(&mut stage.strength)
                            .speed(0.05)
                            .range(0.0..=50.0),
                    )
                    .changed();
                ui.end_row();
            });
    });
    (changed, delete)
}

fn annealing_stage_checkbox_label(lang: UiLang, idx: usize, name: &str) -> String {
    let n = idx + 1;
    let trimmed = name.trim();
    match lang {
        UiLang::Zh => {
            if trimmed.is_empty() {
                format!("启用退火阶段 #{n}")
            } else {
                format!("启用退火阶段 #{n}: {trimmed}")
            }
        }
        UiLang::En => {
            if trimmed.is_empty() {
                format!("Enable annealing stage #{n}")
            } else {
                format!("Enable annealing stage #{n}: {trimmed}")
            }
        }
        UiLang::Uk => {
            if trimmed.is_empty() {
                format!("Увімкнути етап відпалу №{n}")
            } else {
                format!("Увімкнути етап відпалу №{n}: {trimmed}")
            }
        }
    }
}

fn annealing_stage_delete_label(lang: UiLang, idx: usize, name: &str) -> String {
    let n = idx + 1;
    let trimmed = name.trim();
    let delete = lang.tr(Msg::Delete);
    match lang {
        UiLang::Zh => {
            if trimmed.is_empty() {
                format!("{delete}退火阶段 #{n}")
            } else {
                format!("{delete}退火阶段 #{n}: {trimmed}")
            }
        }
        UiLang::En => {
            if trimmed.is_empty() {
                format!("{delete} annealing stage #{n}")
            } else {
                format!("{delete} annealing stage #{n}: {trimmed}")
            }
        }
        UiLang::Uk => {
            if trimmed.is_empty() {
                format!("{delete} етап відпалу №{n}")
            } else {
                format!("{delete} етап відпалу №{n}: {trimmed}")
            }
        }
    }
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
        let mut state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En)
                .unwrap();
        state.sim.base_config.annealing = vec![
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
        state.recompute_effective();

        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_annealing_tab(ui, &mut state, 0);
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
            let _ = show_annealing_tab(ui, &mut state, 0);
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
    fn annealing_stage_delete_buttons_emit_localized_accesskit_labels() {
        let preset = &builtin_presets()[0];
        for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
            let mut state =
                StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap();
            state.sim.base_config.annealing = vec![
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
            state.recompute_effective();

            let mut out = ctx.run_ui(Default::default(), |ui| {
                let _ = show_annealing_tab(ui, &mut state, 0);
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
