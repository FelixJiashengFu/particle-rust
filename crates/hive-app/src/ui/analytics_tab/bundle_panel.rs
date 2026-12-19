//! Compact study-bundle provenance, multi-run condition/seed selector, and
//! `diagnostics.json` summary rendered in the Analytics tab.

use std::collections::BTreeMap;

use egui::{ComboBox, RichText, Ui};

use crate::studio::bundle::{BundleConditionOption, BundleRunContext};
use crate::study_bundle::StudyKind;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, amber, emerald, text_muted, text_secondary, wash};

use super::AnalyticsAction;

fn format_params_compact(params: &BTreeMap<String, f64>) -> String {
    params
        .iter()
        .map(|(k, v)| {
            let short = k.rsplit('.').next().unwrap_or(k);
            format!("{short}={v:.4}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn condition_label(cond: &BundleConditionOption, lang: UiLang) -> String {
    if cond.params.is_empty() {
        format!(
            "{} #{}",
            lang.tr(Msg::BundleCondition),
            cond.condition_index
        )
    } else {
        format!(
            "#{} ({})",
            cond.condition_index,
            format_params_compact(&cond.params)
        )
    }
}

fn kind_label(kind: StudyKind, lang: UiLang) -> &'static str {
    match kind {
        StudyKind::Research => lang.tr(Msg::BundleKindResearch),
        StudyKind::Sweep => lang.tr(Msg::BundleKindSweep),
        StudyKind::Lab => lang.tr(Msg::LabName),
        StudyKind::Zao => lang.tr(Msg::ZaoOpen),
    }
}

/// Renders a compact study-bundle provenance card, condition/seed switcher, and
/// `diagnostics.json` summary when the active Studio session came from a `hive-study/2` bundle.
pub(crate) fn show_bundle_summary(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    action: &mut AnalyticsAction,
) {
    egui::Frame::new()
        .fill(wash(14))
        .stroke(egui::Stroke::new(1.0, wash(36)))
        .corner_radius(8)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            // Header row: study name, kind badge, backend, and saved-virial badge
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(lang.tr(Msg::BundleProvenance))
                        .size(10.5)
                        .strong()
                        .color(text_muted()),
                );
                ui.label(RichText::new(&bundle.study_name).size(11.5).strong());
                ui.label(
                    RichText::new(format!("· {}", kind_label(bundle.study_kind, lang)))
                        .size(10.5)
                        .color(accent()),
                );
                ui.label(
                    RichText::new(format!(
                        "· {}: {}",
                        lang.tr(Msg::BundleBackend),
                        bundle.backend
                    ))
                    .size(10.5)
                    .color(text_secondary()),
                );
                if bundle.used_saved_thermo {
                    ui.label(
                        RichText::new(format!("· {}", lang.tr(Msg::BundleVirialThermo)))
                            .size(10.5)
                            .color(emerald()),
                    );
                }
            });

            // Condition parameters & multi-run selector
            show_run_selector(ui, lang, bundle, action);

            // Convergence diagnostics from diagnostics.json
            show_diagnostics_row(ui, lang, bundle);
        });
    ui.add_space(4.0);
}

fn show_run_selector(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    action: &mut AnalyticsAction,
) {
    let active_runs = bundle.active_condition_runs();
    let multi_cond = bundle.conditions.len() > 1;
    let multi_seed = active_runs.len() > 1;

    ui.horizontal_wrapped(|ui| {
        if multi_cond {
            ui.label(
                RichText::new(format!("{}:", lang.tr(Msg::BundleCondition)))
                    .size(10.5)
                    .color(text_muted()),
            );
            let current_text = bundle
                .conditions
                .iter()
                .find(|c| c.condition_index == bundle.condition_index)
                .map(|c| condition_label(c, lang))
                .unwrap_or_else(|| format!("#{}", bundle.condition_index));
            ComboBox::from_id_salt("bundle_condition_selector")
                .selected_text(RichText::new(current_text).size(11.0))
                .width(180.0)
                .show_ui(ui, |ui| {
                    for cond in &bundle.conditions {
                        let selected = cond.condition_index == bundle.condition_index;
                        let label = condition_label(cond, lang);
                        if ui.selectable_label(selected, label).clicked() && !selected {
                            let next_run = cond.runs.first().map_or(0, |r| r.run_index);
                            *action = AnalyticsAction::SelectBundleRun {
                                condition_index: cond.condition_index,
                                run_index: next_run,
                            };
                        }
                    }
                });
        } else if !bundle.params.is_empty() {
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    lang.tr(Msg::BundleCondition),
                    format_params_compact(&bundle.params)
                ))
                .size(10.5)
                .color(text_secondary()),
            );
        }

        if multi_seed {
            ui.label(
                RichText::new(format!("{}:", lang.tr(Msg::BundleSeed)))
                    .size(10.5)
                    .color(text_muted()),
            );
            ComboBox::from_id_salt("bundle_seed_selector")
                .selected_text(RichText::new(bundle.seed.to_string()).size(11.0))
                .width(84.0)
                .show_ui(ui, |ui| {
                    for run in active_runs {
                        let selected = run.run_index == bundle.run_index;
                        if ui
                            .selectable_label(selected, format!("{}", run.seed))
                            .clicked()
                            && !selected
                        {
                            *action = AnalyticsAction::SelectBundleRun {
                                condition_index: bundle.condition_index,
                                run_index: run.run_index,
                            };
                        }
                    }
                });
        } else {
            ui.label(
                RichText::new(format!("{}: {}", lang.tr(Msg::BundleSeed), bundle.seed))
                    .size(10.5)
                    .color(text_secondary()),
            );
        }
    });
}

fn show_diagnostics_row(ui: &mut Ui, lang: UiLang, bundle: &BundleRunContext) {
    if bundle.run_diagnostics.is_none() && bundle.replica_diagnostics.is_none() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        let col = bundle
            .diagnostics_column
            .as_deref()
            .unwrap_or("potential_energy");
        ui.label(
            RichText::new(format!("{} ({col}):", lang.tr(Msg::BundleDiagnostics)))
                .size(10.5)
                .strong()
                .color(text_muted()),
        );
        if let Some(run) = &bundle.run_diagnostics {
            if let Some(ne) = run.n_eff {
                ui.label(RichText::new(format!("n_eff = {ne:.1}")).size(10.5));
            }
            if let Some(g) = run.g {
                ui.label(RichText::new(format!("g = {g:.2}")).size(10.5));
            }
        }
        if let Some(rep) = &bundle.replica_diagnostics {
            if let Some(rhat) = rep.rhat {
                ui.label(RichText::new(format!("R-hat = {rhat:.3}")).size(10.5));
            }
        }
    });

    let mut all_warnings: Vec<&str> = Vec::new();
    if let Some(run) = &bundle.run_diagnostics {
        all_warnings.extend(run.warnings.iter().map(String::as_str));
    }
    if let Some(rep) = &bundle.replica_diagnostics {
        all_warnings.extend(rep.warnings.iter().map(String::as_str));
    }
    if !all_warnings.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!(
                    "{}: {}",
                    lang.tr(Msg::BundleWarnings),
                    all_warnings.join(", ")
                ))
                .size(10.5)
                .color(amber()),
            );
        });
    }
}
