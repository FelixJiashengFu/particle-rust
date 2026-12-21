//! Compact study-bundle provenance, multi-run condition/seed selector, and
//! `diagnostics.json` summary rendered in the Analytics tab.

use std::collections::BTreeMap;

use egui::{ComboBox, RichText, ScrollArea, Ui};

use crate::studio::bundle::{
    BundleConditionOption, BundleRunContext, ObservableDiagnosticSummary, SweepConditionMetric,
    SweepConditionSummaryRow,
};
use crate::study_bundle::StudyKind;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, amber, emerald, text_muted, text_secondary, wash};

use super::AnalyticsAction;

const SWEEP_OBS_DATA_ID: &str = "bundle_sweep_selected_observable";
const SWEEP_TABLE_MAX_HEIGHT: f32 = 148.0;
const RHAT_WARN_THRESHOLD: f64 = 1.05;
const NEFF_WARN_THRESHOLD: f64 = 20.0;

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
                show_parameter_axes(ui, bundle);
                show_sweep_summary_table(ui, lang, bundle, action);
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

fn format_compact_val(v: f64) -> String {
    if v.abs() >= 1e4 || (v != 0.0 && v.abs() < 1e-3) {
        format!("{v:.2e}")
    } else {
        format!("{v:.3}")
    }
}

fn format_mean_sem(mean: Option<f64>, sem: Option<f64>) -> String {
    match (mean, sem) {
        (Some(m), Some(s)) if m.is_finite() && s.is_finite() => {
            format!("{} ± {}", format_compact_val(m), format_compact_val(s))
        }
        (Some(m), _) if m.is_finite() => format_compact_val(m),
        _ => "—".to_string(),
    }
}

fn resolve_selected_observable(ui: &mut Ui, bundle: &BundleRunContext) -> String {
    let data_id = ui.make_persistent_id(SWEEP_OBS_DATA_ID);
    let stored: Option<String> = ui.data(|d| d.get_temp(data_id));
    let default_obs = bundle
        .diagnostics_column
        .as_deref()
        .filter(|col| bundle.sweep_observable_names.iter().any(|n| n == col))
        .or_else(|| bundle.sweep_observable_names.first().map(String::as_str))
        .unwrap_or("potential_energy");
    match stored {
        Some(name) if bundle.sweep_observable_names.iter().any(|n| n == &name) => name,
        _ => default_obs.to_string(),
    }
}

fn show_parameter_axes(ui: &mut Ui, bundle: &BundleRunContext) {
    if bundle.parameter_axes.is_empty() {
        return;
    }
    let summary = bundle
        .parameter_axes
        .iter()
        .map(|axis| {
            let short = axis.path.rsplit('.').next().unwrap_or(&axis.path);
            let vals = axis
                .values
                .iter()
                .map(|v| {
                    format!("{v:.4}")
                        .trim_end_matches('0')
                        .trim_end_matches('.')
                        .to_string()
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{short}: [{vals}]")
        })
        .collect::<Vec<_>>()
        .join(" · ");
    ui.label(RichText::new(summary).size(10.0).color(text_secondary()));
}

fn render_sweep_row(
    ui: &mut Ui,
    bundle: &BundleRunContext,
    row: &SweepConditionSummaryRow,
    selected_obs: &str,
    action: &mut AnalyticsAction,
) {
    let is_active = row.condition_index == bundle.condition_index;
    let row_text = if row.params.is_empty() {
        format!("#{}", row.condition_index)
    } else {
        format!(
            "#{} {}",
            row.condition_index,
            format_params_compact(&row.params)
        )
    };
    if ui
        .selectable_label(is_active, RichText::new(row_text).size(10.5))
        .clicked()
        && !is_active
    {
        let next_run = bundle
            .conditions
            .iter()
            .find(|c| c.condition_index == row.condition_index)
            .and_then(|c| {
                c.runs
                    .iter()
                    .find(|r| r.run_index == bundle.run_index)
                    .or_else(|| c.runs.first())
            })
            .map_or(0, |r| r.run_index);
        *action = AnalyticsAction::SelectBundleRun {
            condition_index: row.condition_index,
            run_index: next_run,
        };
    }

    let metric = row
        .metrics
        .get(selected_obs)
        .cloned()
        .unwrap_or_else(SweepConditionMetric::default);
    ui.label(RichText::new(format_mean_sem(metric.mean, metric.sem)).size(10.5));
    render_metric_cell(ui, metric.rhat, 3, |v| v > RHAT_WARN_THRESHOLD);
    render_metric_cell(ui, metric.min_n_eff, 1, |v| v < NEFF_WARN_THRESHOLD);
    if metric.warning_count > 0 {
        let resp = ui.label(
            RichText::new(format!("⚠ {}", metric.warning_count))
                .size(10.5)
                .color(amber()),
        );
        if let Some(cd) = bundle.condition_diagnostics.get(&row.condition_index) {
            let mut tip: Vec<&str> = cd
                .runs
                .iter()
                .flat_map(|r| r.warnings.iter().map(String::as_str))
                .collect();
            if let Some(rep) = &cd.replicas {
                tip.extend(rep.warnings.iter().map(String::as_str));
            }
            if !tip.is_empty() {
                crate::ui::glass::accessible_popover_text(ui, &resp, &tip.join(", "));
            }
        }
    } else {
        ui.label(RichText::new("0").size(10.5).color(text_muted()));
    }
    ui.end_row();
}

fn show_sweep_summary_table(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    action: &mut AnalyticsAction,
) {
    let mut selected_obs = resolve_selected_observable(ui, bundle);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::BundleSweepSummary))
                .size(10.5)
                .strong()
                .color(text_muted()),
        );
        if !bundle.sweep_observable_names.is_empty() {
            ui.label(
                RichText::new(format!("{}:", lang.tr(Msg::BundleObservable)))
                    .size(10.0)
                    .color(text_muted()),
            );
            let prev = selected_obs.clone();
            ComboBox::from_id_salt("bundle_sweep_observable_selector")
                .selected_text(RichText::new(&selected_obs).size(10.5))
                .width(128.0)
                .show_ui(ui, |ui| {
                    for name in &bundle.sweep_observable_names {
                        ui.selectable_value(&mut selected_obs, name.clone(), name);
                    }
                });
            if selected_obs != prev {
                let data_id = ui.make_persistent_id(SWEEP_OBS_DATA_ID);
                ui.data_mut(|d| d.insert_temp(data_id, selected_obs.clone()));
            }
        }
    });

    ScrollArea::both()
        .id_salt("bundle_sweep_table_scroll")
        .max_height(SWEEP_TABLE_MAX_HEIGHT)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            egui::Grid::new("bundle_sweep_summary_grid")
                .striped(true)
                .spacing([8.0, 3.0])
                .show(ui, |ui| {
                    for header in [
                        lang.tr(Msg::BundleCondition),
                        lang.tr(Msg::BundleMeanSem),
                        "R-hat",
                        "min n_eff",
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
                    for row in &bundle.sweep_rows {
                        render_sweep_row(ui, bundle, row, &selected_obs, action);
                    }
                });
        });
}

fn render_metric_cell(ui: &mut Ui, val: Option<f64>, prec: usize, warn: impl FnOnce(f64) -> bool) {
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
