//! Compact study-bundle provenance, multi-run condition/seed selector, and
//! `diagnostics.json` summary rendered in the Analytics tab.

use std::collections::BTreeMap;

use egui::{ComboBox, RichText, ScrollArea, Ui};

use crate::studio::bundle::{BundleConditionOption, BundleRunContext, ObservableDiagnosticSummary};
use crate::study_bundle::StudyKind;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, amber, emerald, text_muted, text_secondary, wash};

use super::bundle_sweep::show_sweep_overview;
use super::AnalyticsAction;

pub(super) const RHAT_WARN_THRESHOLD: f64 = 1.05;
pub(super) const NEFF_WARN_THRESHOLD: f64 = 20.0;

pub(super) fn format_params_compact(params: &BTreeMap<String, f64>) -> String {
    params
        .iter()
        .map(|(k, v)| {
            let short = k.rsplit('.').next().unwrap_or(k);
            format!("{short}={}", format_param(*v))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) fn format_param(value: f64) -> String {
    format!("{value:.4}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

/// Fills an open combo box and draws only its visible entries, as a sweep can have thousands.
fn show_long_list(ui: &mut Ui, len: usize, mut entry: impl FnMut(&mut Ui, usize)) {
    let row_height = ui.spacing().interact_size.y;
    ScrollArea::vertical()
        .max_height(ui.spacing().combo_height)
        .show_rows(ui, row_height, len, |ui, visible| {
            for index in visible {
                entry(ui, index);
            }
        });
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
                if bundle.is_analytics_only {
                    ui.label(
                        RichText::new(format!("· {}", lang.tr(Msg::BundleAnalyticsOnly)))
                            .size(10.5)
                            .strong()
                            .color(amber()),
                    );
                }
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

            // Compact scrollable sweep summary table
            if !bundle.sweep_rows.is_empty()
                && (bundle.conditions.len() > 1 || bundle.sweep_summary.is_some())
            {
                ui.add_space(4.0);
                show_sweep_overview(ui, lang, bundle, action);
            }

            // Convergence diagnostics from diagnostics.json
            if !bundle.active_observables.is_empty() {
                ui.add_space(4.0);
                show_multi_observable_diagnostics(ui, lang, &bundle.active_observables);
            }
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
                    show_long_list(ui, bundle.conditions.len(), |ui, index| {
                        let cond = &bundle.conditions[index];
                        let selected = cond.condition_index == bundle.condition_index;
                        let label = condition_label(cond, lang);
                        if ui.selectable_label(selected, label).clicked() && !selected {
                            let next_run = cond.runs.first().map_or(0, |r| r.run_index);
                            *action = AnalyticsAction::SelectBundleRun {
                                condition_index: cond.condition_index,
                                run_index: next_run,
                            };
                        }
                    });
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
                    show_long_list(ui, active_runs.len(), |ui, index| {
                        let run = &active_runs[index];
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
                    });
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

pub(super) fn render_metric_cell(
    ui: &mut Ui,
    val: Option<f64>,
    prec: usize,
    warn: impl FnOnce(f64) -> bool,
) {
    match val.filter(|v| v.is_finite()) {
        Some(v) if warn(v) => {
            ui.label(
                RichText::new(format!("{v:.prec$}"))
                    .size(10.5)
                    .color(amber()),
            );
        }
        Some(v) => {
            ui.label(RichText::new(format!("{v:.prec$}")).size(10.5));
        }
        None => {
            ui.label(RichText::new("—").size(10.5).color(text_muted()));
        }
    }
}

fn show_multi_observable_diagnostics(
    ui: &mut Ui,
    lang: UiLang,
    observables: &[ObservableDiagnosticSummary],
) {
    ui.label(
        RichText::new(lang.tr(Msg::BundleDiagnostics))
            .size(10.5)
            .strong()
            .color(text_muted()),
    );
    ScrollArea::horizontal()
        .id_salt("bundle_multi_obs_diag_scroll")
        .auto_shrink([false, true])
        .show(ui, |ui| {
            egui::Grid::new("bundle_active_obs_diag_grid")
                .striped(true)
                .spacing([8.0, 2.0])
                .show(ui, |ui| {
                    for header in [
                        lang.tr(Msg::BundleObservable),
                        "n_eff",
                        "g",
                        "R-hat",
                        lang.tr(Msg::BundleWarnings),
                    ] {
                        ui.label(
                            RichText::new(header)
                                .size(10.0)
                                .strong()
                                .color(text_muted()),
                        );
                    }
                    ui.end_row();

                    for obs in observables {
                        ui.label(RichText::new(&obs.name).size(10.5));
                        let run_neff = obs.active_run.as_ref().and_then(|r| r.n_eff);
                        let run_g = obs.active_run.as_ref().and_then(|r| r.g);
                        render_metric_cell(ui, run_neff, 1, |v| v < NEFF_WARN_THRESHOLD);
                        render_metric_cell(ui, run_g, 2, |_| false);
                        render_metric_cell(ui, obs.rhat, 3, |v| v > RHAT_WARN_THRESHOLD);
                        if obs.warnings.is_empty() {
                            ui.label(RichText::new("—").size(10.5).color(text_muted()));
                        } else {
                            ui.label(
                                RichText::new(obs.warnings.join(", "))
                                    .size(10.5)
                                    .color(amber()),
                            );
                        }
                        ui.end_row();
                    }
                });
        });
}
