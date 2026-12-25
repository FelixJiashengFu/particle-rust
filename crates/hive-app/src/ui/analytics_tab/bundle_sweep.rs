//! Overview of a sweep in the Analytics tab: parameter axes, failed conditions and one table row
//! per condition.

use std::collections::BTreeSet;

use egui::{ComboBox, RichText, ScrollArea, Ui};

use crate::studio::bundle::{BundleRunContext, SweepConditionMetric, SweepConditionSummaryRow};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{amber, text_muted, text_secondary};

use super::bundle_panel::{
    format_param, format_params_compact, render_metric_cell, NEFF_WARN_THRESHOLD,
    RHAT_WARN_THRESHOLD,
};
use super::AnalyticsAction;

const SWEEP_OBS_DATA_ID: &str = "bundle_sweep_selected_observable";
const SWEEP_TABLE_MAX_HEIGHT: f32 = 148.0;

/// Shows the axes, the conditions without results and the table.
pub(super) fn show_sweep_overview(
    ui: &mut Ui,
    lang: UiLang,
    bundle: &BundleRunContext,
    action: &mut AnalyticsAction,
) {
    show_parameter_axes(ui, bundle);
    show_failed_conditions(ui, lang, bundle);
    show_sweep_summary_table(ui, lang, bundle, action);
}

/// Lists the values of an axis, or the first ones, the last one and their number if there are many.
fn format_axis_values(values: &[f64]) -> String {
    const SHOWN: usize = 12;
    let join = |part: &[f64]| {
        let texts: Vec<_> = part.iter().map(|&v| format_param(v)).collect();
        texts.join(", ")
    };
    match values {
        [first @ .., last] if values.len() > SHOWN => format!(
            "[{}, …, {}] ({})",
            join(&first[..SHOWN - 1]),
            format_param(*last),
            values.len()
        ),
        _ => format!("[{}]", join(values)),
    }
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
            format!("{short}: {}", format_axis_values(&axis.values))
        })
        .collect::<Vec<_>>()
        .join(" · ");
    ui.label(RichText::new(summary).size(10.0).color(text_secondary()));
}

/// Explains the gaps in the condition numbers of a sweep with failed runs.
fn show_failed_conditions(ui: &mut Ui, lang: UiLang, bundle: &BundleRunContext) {
    const SHOWN: usize = 12;
    let failed: BTreeSet<usize> = bundle
        .sweep_summary
        .iter()
        .flat_map(|summary| &summary.failed_runs)
        .map(|run| run.condition_index)
        .collect();
    if failed.is_empty() {
        return;
    }
    let mut list: Vec<_> = failed.iter().take(SHOWN).map(|i| format!("#{i}")).collect();
    if failed.len() > SHOWN {
        list.push(format!("… ({})", failed.len()));
    }
    let title = lang.tr(Msg::BundleFailedConditions);
    let text = format!("⚠ {title}: {}", list.join(", "));
    ui.label(RichText::new(text).size(10.5).color(amber()));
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
            let mut tip: BTreeSet<&str> = cd
                .runs
                .iter()
                .flat_map(|r| r.warnings.iter().map(String::as_str))
                .collect();
            if let Some(rep) = &cd.replicas {
                tip.extend(rep.warnings.iter().map(String::as_str));
            }
            if !tip.is_empty() {
                let tip = tip.into_iter().collect::<Vec<_>>().join(", ");
                crate::ui::glass::accessible_popover_text(ui, &resp, &tip);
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

    // Only the visible rows are drawn, as a sweep can have thousands. Row 0 is the header.
    let row_height = ui.spacing().interact_size.y;
    let spacing = egui::vec2(8.0, 3.0);
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = spacing.y;
        ScrollArea::both()
            .id_salt("bundle_sweep_table_scroll")
            .max_height(SWEEP_TABLE_MAX_HEIGHT)
            .auto_shrink([false, true])
            .show_rows(
                ui,
                row_height,
                bundle.sweep_rows.len() + 1,
                |ui, visible| {
                    egui::Grid::new("bundle_sweep_summary_grid")
                        .striped(true)
                        .start_row(visible.start)
                        .min_row_height(row_height)
                        .spacing(spacing)
                        .show(ui, |ui| {
                            for index in visible {
                                match index.checked_sub(1) {
                                    None => render_sweep_header(ui, lang),
                                    Some(row) => {
                                        let row = &bundle.sweep_rows[row];
                                        render_sweep_row(ui, bundle, row, &selected_obs, action);
                                    }
                                }
                            }
                        });
                },
            );
    });
}

fn render_sweep_header(ui: &mut Ui, lang: UiLang) {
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
}
