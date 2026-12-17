use egui::{Key, Modifiers, RichText, ScrollArea, Sense, TextEdit, Ui};
use hive_core::{serialize_yaml_config, ValidationLevel};

use crate::app_state::{SimConfigState, UiChromeState, YamlEditorState};
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{
    accent, amber, amber_dim, card_frame, emerald, emerald_dim, pill_badge, rose, rose_dim,
    section_header, text_secondary,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YamlAction {
    None,
    ApplyHotReload,
    OpenFileDialog,
    SaveFileDialog,
    RevertToActive,
}

fn error_summary(lang: UiLang, count: usize) -> String {
    match lang {
        UiLang::Zh => format!("{count} 个错误"),
        UiLang::En => format!("{count} ERROR(S)"),
        UiLang::Uk => format!("Помилок: {count}"),
        UiLang::Fr => format!("Erreurs : {count}"),
        UiLang::De => format!("{count} Fehler"),
    }
}

fn warning_summary(lang: UiLang, count: usize) -> String {
    match lang {
        UiLang::Zh => format!("{count} 个警告"),
        UiLang::En => format!("{count} WARN"),
        UiLang::Uk => format!("Попереджень: {count}"),
        UiLang::Fr => format!("Avertissements : {count}"),
        UiLang::De => format!("Warnungen: {count}"),
    }
}

fn validation_status_summary(
    yaml: &YamlEditorState,
    lang: UiLang,
    err_count: usize,
    warn_count: usize,
) -> (String, bool) {
    let (separator, colon) = match lang {
        UiLang::Zh => ("，", "："),
        UiLang::Fr => (", ", " : "),
        _ => (", ", ": "),
    };
    if let Some(err) = yaml.parse_error() {
        let summary = format!("{}{colon}{err}", lang.tr(Msg::SyntaxError));
        return (summary, true);
    }
    if err_count > 0 {
        let first_err = yaml
            .validation()
            .iter()
            .find(|m| m.level == ValidationLevel::Error)
            .map(|m| m.message.as_str());
        let mut summary = error_summary(lang, err_count);
        if warn_count > 0 {
            summary.push_str(&format!("{separator}{}", warning_summary(lang, warn_count)));
        }
        if let Some(msg) = first_err {
            summary.push_str(&format!("{colon}{msg}"));
        }
        return (summary, true);
    }

    let mut summary = lang.tr(Msg::ValidYaml).to_string();
    if warn_count > 0 {
        summary.push_str(&format!("{separator}{}", warning_summary(lang, warn_count)));
    }
    if yaml.is_dirty() {
        summary.push_str(separator);
        summary.push_str(lang.tr(Msg::Modified));
    }
    (summary, false)
}

/// Renders the live YAML Editor tab with real-time validation banner and hot-reload.
pub fn show_yaml_tab(
    ui: &mut Ui,
    yaml: &mut YamlEditorState,
    sim: &SimConfigState,
    chrome: &mut UiChromeState,
) -> YamlAction {
    let lang = chrome.lang;
    section_header(ui, lang.tr(Msg::LiveYamlConfigurationEditor));

    let (mut action, focus_editor) = yaml_toolbar(ui, yaml, sim, chrome);

    if yaml.can_apply()
        && ui.input(|i| {
            i.modifiers.matches_logically(Modifiers::COMMAND) && i.key_pressed(Key::Enter)
        })
    {
        action = YamlAction::ApplyHotReload;
    }

    yaml_validation_banner(ui, yaml, lang);
    ui.add_space(4.0);

    ScrollArea::vertical()
        .id_salt("yaml_editor_scroll")
        .show(ui, |ui| {
            let resp = ui.add(
                TextEdit::multiline(&mut yaml.text)
                    .font(egui::TextStyle::Monospace)
                    .code_editor()
                    .desired_width(f32::INFINITY)
                    .desired_rows(26),
            );
            glass::a11y_name(&resp, lang.tr(Msg::LiveYamlConfigurationEditor));
            if focus_editor {
                resp.request_focus();
            }
            if resp.changed() {
                yaml.revalidate();
            }
        });

    action
}

fn yaml_toolbar(
    ui: &mut Ui,
    yaml: &mut YamlEditorState,
    sim: &SimConfigState,
    chrome: &mut UiChromeState,
) -> (YamlAction, bool) {
    let lang = chrome.lang;
    let mut action = YamlAction::None;
    let mut focus_editor = false;
    ui.horizontal_wrapped(|ui| {
        if ui.button(lang.tr(Msg::Open2)).clicked() {
            action = YamlAction::OpenFileDialog;
        }
        if ui.button(lang.tr(Msg::Save2)).clicked() {
            action = YamlAction::SaveFileDialog;
        }
        let sync_resp = ui.button(lang.tr(Msg::SyncUiYaml));
        crate::ui::glass::accessible_popover_text(
            ui,
            &sync_resp,
            lang.tr(Msg::SerializeCurrentEffectiveConfiguration),
        );
        if sync_resp.clicked() {
            match serialize_yaml_config(sim.effective_config()) {
                Ok(text) => {
                    yaml.text = text;
                    yaml.revalidate();
                }
                Err(e) => {
                    chrome.set_status(format!("{}: {e}", lang.tr(Msg::YamlSerializeFailed)), true);
                }
            }
        }
        let clear_resp = ui.add_enabled(
            !yaml.text.is_empty(),
            egui::Button::new(lang.tr(Msg::Clear)),
        );
        crate::ui::glass::accessible_popover_text(
            ui,
            &clear_resp,
            lang.tr(Msg::ClearTheYamlDraftInTheEditor),
        );
        if clear_resp.clicked() {
            yaml.text.clear();
            yaml.revalidate();
            focus_editor = true;
        }
        if ui
            .add_enabled(yaml.is_dirty(), egui::Button::new(lang.tr(Msg::Revert)))
            .clicked()
        {
            action = YamlAction::RevertToActive;
        }

        let apply_label = if cfg!(target_os = "macos") {
            lang.tr(Msg::ApplyCtrlPlusEnter).replace("Ctrl+", "⌘+")
        } else {
            lang.tr(Msg::ApplyCtrlPlusEnter).to_string()
        };
        if ui
            .add_enabled(
                yaml.can_apply(),
                egui::Button::new(RichText::new(apply_label).color(accent())),
            )
            .clicked()
        {
            action = YamlAction::ApplyHotReload;
        }
    });
    (action, focus_editor)
}

fn yaml_validation_banner(ui: &mut Ui, yaml: &YamlEditorState, lang: UiLang) {
    let has_parse_err = yaml.parse_error().is_some();
    let err_count = yaml
        .validation()
        .iter()
        .filter(|m| m.level == ValidationLevel::Error)
        .count();
    let warn_count = yaml
        .validation()
        .iter()
        .filter(|m| m.level == ValidationLevel::Warning)
        .count();
    let (status_summary, is_alert) = validation_status_summary(yaml, lang, err_count, warn_count);

    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some(err) = yaml.parse_error() {
            ui.horizontal(|ui| {
                pill_badge(ui, lang.tr(Msg::SyntaxError), rose(), rose_dim());
                if yaml.is_dirty() {
                    pill_badge(ui, lang.tr(Msg::Unapplied), amber(), amber_dim());
                }
            });
            ui.label(RichText::new(err).size(11.0).monospace().color(rose()));
        } else if err_count > 0 {
            ui.horizontal(|ui| {
                let err_txt = error_summary(lang, err_count);
                pill_badge(ui, &err_txt, rose(), rose_dim());
                if warn_count > 0 {
                    let w_txt = warning_summary(lang, warn_count);
                    pill_badge(ui, &w_txt, amber(), amber_dim());
                }
            });
        } else {
            ui.horizontal(|ui| {
                pill_badge(ui, lang.tr(Msg::ValidYaml), emerald(), emerald_dim());
                if warn_count > 0 {
                    let w_txt = warning_summary(lang, warn_count);
                    pill_badge(ui, &w_txt, amber(), amber_dim());
                }
                if yaml.is_dirty() {
                    pill_badge(ui, lang.tr(Msg::Modified), amber(), amber_dim());
                }
            });
        }

        if !has_parse_err && !yaml.validation().is_empty() {
            let mut ordered: Vec<_> = yaml.validation().iter().collect();
            ordered.sort_by_key(|m| match m.level {
                ValidationLevel::Error => 0u8,
                ValidationLevel::Warning => 1u8,
                ValidationLevel::Info => 2u8,
            });
            for msg in ordered.iter().take(4) {
                let col = match msg.level {
                    ValidationLevel::Error => rose(),
                    ValidationLevel::Warning => amber(),
                    ValidationLevel::Info => text_secondary(),
                };
                ui.label(
                    RichText::new(format!("• {}", msg.message))
                        .size(11.0)
                        .color(col),
                );
            }
            if ordered.len() > 4 {
                let hidden = ordered.len() - 4;
                let more = match lang {
                    UiLang::Zh => format!("另有 {hidden} 条提示"),
                    UiLang::Uk => format!("Ще {hidden} повідомлень"),
                    UiLang::En => format!("+{hidden} more diagnostic(s)"),
                    UiLang::Fr => format!("Autres messages : {hidden}"),
                    UiLang::De => format!("Weitere Meldungen: {hidden}"),
                };
                ui.label(RichText::new(more).size(10.5).color(text_secondary()));
            }
        }

        let status_id = ui.make_persistent_id("yaml_validation_status");
        let status_resp = ui.interact(ui.min_rect(), status_id, Sense::hover());
        glass::a11y_live_region(&status_resp, is_alert, &status_summary);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app_state::StudioState;
    use hive_core::{builtin_presets, ValidationMessage};

    #[test]
    fn clear_button_empties_only_the_draft_and_accepts_a_paste() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
        let active = serialize_yaml_config(state.sim.effective_config()).unwrap();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let frame = |yaml: &mut YamlEditorState,
                     sim: &SimConfigState,
                     chrome: &mut UiChromeState,
                     events| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                assert_eq!(show_yaml_tab(ui, yaml, sim, chrome), YamlAction::None);
            });
            output.textures_delta.clear();
            output
        };
        let tree = frame(&mut state.yaml, &state.sim, &mut state.chrome, vec![])
            .platform_output
            .accesskit_update
            .unwrap();
        let clear = tree
            .nodes
            .iter()
            .find(|(_, n)| n.label() == Some("Clear"))
            .unwrap();
        let bounds = clear.1.bounds().unwrap();
        let center = egui::pos2(
            ((bounds.x0 + bounds.x1) * 0.5) as f32,
            ((bounds.y0 + bounds.y1) * 0.5) as f32,
        );
        for pressed in [true, false] {
            frame(
                &mut state.yaml,
                &state.sim,
                &mut state.chrome,
                vec![
                    egui::Event::PointerMoved(center),
                    egui::Event::PointerButton {
                        pos: center,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert!(state.yaml.text.is_empty());
        assert!(state.yaml.is_dirty());
        assert!(!state.yaml_can_apply());
        assert_eq!(
            serialize_yaml_config(state.sim.effective_config()).unwrap(),
            active
        );

        frame(
            &mut state.yaml,
            &state.sim,
            &mut state.chrome,
            vec![egui::Event::Paste(preset.yaml.to_string())],
        );
        assert_eq!(state.yaml.text, preset.yaml);
        assert!(state.yaml_can_apply());
    }

    #[test]
    fn yaml_validation_banner_emits_accesskit_status_and_alert() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        // 1. Valid YAML -> Role::Status, Live::Polite
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_yaml_tab(ui, &mut state.yaml, &state.sim, &mut state.chrome);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        let (valid_id, valid_node) = update
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
            .expect("status live node");
        assert_eq!(valid_node.live(), Some(egui::accesskit::Live::Polite));
        assert!(valid_node.is_live_atomic());
        assert_eq!(valid_node.label(), Some("VALID YAML"));

        // 2. Parse error -> Role::Alert, Live::Assertive on the same stable node ID
        state.yaml.text = "simulation: [unclosed".into();
        state.revalidate_yaml_buffer();
        let mut out_err = ctx.run_ui(Default::default(), |ui| {
            let _ = show_yaml_tab(ui, &mut state.yaml, &state.sim, &mut state.chrome);
        });
        out_err.textures_delta.clear();
        let update_err = out_err
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        let (err_id, err_node) = update_err
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Alert)
            .expect("alert live node");
        assert_eq!(err_id, valid_id, "live region node ID must remain stable");
        assert_eq!(err_node.live(), Some(egui::accesskit::Live::Assertive));
        assert!(err_node.is_live_atomic());
        assert!(err_node
            .label()
            .unwrap_or_default()
            .starts_with("SYNTAX ERROR:"));

        // 3. Semantic validation error -> Role::Alert, Live::Assertive
        state.yaml.set_validation_for_test(
            None,
            vec![ValidationMessage {
                level: ValidationLevel::Error,
                message: "dt must be positive".into(),
            }],
        );
        let mut out_val = ctx.run_ui(Default::default(), |ui| {
            let _ = show_yaml_tab(ui, &mut state.yaml, &state.sim, &mut state.chrome);
        });
        out_val.textures_delta.clear();
        let update_val = out_val
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        let (val_id, val_node) = update_val
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Alert)
            .expect("validation alert node");
        assert_eq!(val_id, valid_id);
        assert_eq!(val_node.live(), Some(egui::accesskit::Live::Assertive));
        assert_eq!(val_node.label(), Some("1 ERROR(S): dt must be positive"));
    }

    #[test]
    fn yaml_code_editor_exposes_localized_accesskit_name_in_all_locales() {
        for lang in UiLang::ALL {
            let preset = &builtin_presets()[0];
            let mut state =
                StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
            let ctx = egui::Context::default();
            ctx.enable_accesskit();

            let mut out = ctx.run_ui(Default::default(), |ui| {
                let _ = show_yaml_tab(ui, &mut state.yaml, &state.sim, &mut state.chrome);
            });
            out.textures_delta.clear();
            let update = out
                .platform_output
                .accesskit_update
                .expect("accesskit update");

            let editors: Vec<Option<String>> = update
                .nodes
                .iter()
                .filter(|(_, n)| {
                    matches!(
                        n.role(),
                        egui::Role::MultilineTextInput | egui::Role::TextInput
                    )
                })
                .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
                .collect();
            let expected = lang.tr(Msg::LiveYamlConfigurationEditor);
            assert!(
                editors.contains(&Some(expected.to_string())),
                "{lang:?}: missing YAML editor AccessKit name `{expected}` in {editors:?}"
            );
            assert!(
                editors.iter().all(|n| n.is_some()),
                "{lang:?}: unlabeled text editor in yaml_tab: {editors:?}"
            );
        }
    }
}
