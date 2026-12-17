use egui::{RichText, Slider, Ui, Vec2};
use egui_plot::{Legend, Line, Plot, PlotPoints};
use hive_analytics::DiffusionFit;

use crate::app_state::{AnalyticsUiState, SimConfigState};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    accent, amber, card_frame, compact_button, emerald, labeled_compact_button_enabled,
    labeled_slider, text_muted, text_secondary,
};

use super::cache::AnalyticsCache;
use super::{
    csv_export_label, draw_playhead_vline, heavy_analytics_notice_slot, heavy_analytics_paused,
    parse_percent_fraction, read_plot_seek_time, section_header_with_csv, AnalyticsAction,
};

fn order_msd_summary_card(ui: &mut Ui, lang: UiLang, is_3d: bool, cache: &AnalyticsCache) {
    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if let Some(ord) = &cache.order {
            let (symbol, global_a, global_b, local_a, local_b) = if is_3d {
                (
                    "q",
                    ord.q4_global,
                    ord.q6_global,
                    ord.q4_local_mean,
                    ord.q6_local_mean,
                )
            } else {
                (
                    "ψ",
                    ord.psi4_global,
                    ord.psi6_global,
                    ord.psi4_local_mean,
                    ord.psi6_local_mean,
                )
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(if is_3d {
                    lang.tr(Msg::N3dSteinhardtOrder)
                } else {
                    lang.tr(Msg::N2dBondOrientationalOrder)
                });
                for (degree, value) in [(4, global_a), (6, global_b)] {
                    let global = if is_3d {
                        format!("Q_{degree}")
                    } else {
                        format!("|Ψ_{degree}|")
                    };
                    formula_styled(ui, &format!("{global} = {value:.4}"), 13.0, accent());
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.tr(Msg::Local));
                for (degree, value) in [(4, local_a), (6, local_b)] {
                    let local = if is_3d {
                        format!("⟨{symbol}_{degree}⟩")
                    } else {
                        format!("⟨|{symbol}_{degree}|⟩")
                    };
                    formula_styled(ui, &format!("{local} = {value:.3}"), 13.0, text_secondary());
                }
                formula_styled(
                    ui,
                    &format!("r_c = {:.2}", ord.cutoff_used),
                    13.0,
                    text_secondary(),
                );
                ui.label(lang.tr(Msg::QualifiedSites));
                formula_styled(
                    ui,
                    &format!("{:.0}%", ord.qualified_fraction * 100.0),
                    13.0,
                    text_secondary(),
                );
                formula_styled(
                    ui,
                    &format!(r"⟨n_{{\mathrm{{nb}}}}⟩ = {:.1}", ord.mean_neighbors),
                    13.0,
                    text_secondary(),
                );
            });
        } else {
            ui.label(
                RichText::new(lang.tr(Msg::OrderMetricsNotYetSampled))
                    .size(11.0)
                    .color(text_muted()),
            );
        }

        if let Some(msd) = cache.msd_tracker.latest() {
            ui.horizontal_wrapped(|ui| {
                formula_styled(
                    ui,
                    &format!(r"\mathrm{{MSD}} = {:.4}", msd.msd),
                    13.5,
                    emerald(),
                );
                ui.label(lang.tr(Msg::DiffusionCoefficient));
                formula_styled(
                    ui,
                    &format!("D = {:.5}", msd.diffusion_coeff),
                    13.5,
                    emerald(),
                );
            });
        }
    });
}

pub(super) fn order_msd_section(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    sim: &SimConfigState,
    lang: UiLang,
    cache: &mut AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    let is_3d = sim.effective_config().simulation.three_dimensions;
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N4OrderParametersAndMsd),
        None,
        !cache.msd_tracker.history().is_empty(),
        lang,
    ) {
        *action = AnalyticsAction::SaveMsdCsv;
    }
    ui.vertical(|ui| {
        ui.checkbox(&mut analytics.auto_order, lang.tr(Msg::AutoOrder));
        if compact_button(ui, lang.tr(Msg::ComputeOrder)).clicked() {
            *action = AnalyticsAction::ComputeOrder;
        }
        if compact_button(ui, lang.tr(Msg::ResetMsdOrigin)).clicked() {
            *action = AnalyticsAction::ResetMsd;
        }
        let order_csv_label =
            csv_export_label(lang, Msg::OrderCsv, lang.tr(Msg::N4OrderParametersAndMsd));
        if labeled_compact_button_enabled(
            ui,
            !cache.order_history.is_empty(),
            RichText::new(lang.tr(Msg::OrderCsv)).size(11.0),
            &order_csv_label,
            Vec2::splat(24.0),
        )
        .clicked()
        {
            *action = AnalyticsAction::SaveOrderHistoryCsv;
        }
    });
    heavy_analytics_notice_slot(
        ui,
        heavy_analytics_paused(cache.n_particles),
        lang,
        Msg::MetricOrderParameter,
        Msg::ClickComputeOrderToComputeManually,
    );

    order_msd_summary_card(ui, lang, is_3d, cache);

    ui.vertical(|ui| {
        let resp = labeled_slider(
            ui,
            RichText::new(lang.tr(Msg::FitSkipsFirst))
                .size(11.5)
                .color(text_secondary()),
            Slider::new(&mut analytics.msd_fit_skip, 0.0..=0.8)
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                .custom_parser(parse_percent_fraction),
        );
        crate::ui::glass::accessible_popover(ui, &resp, |ui| {
            ui.label(lang.tr(Msg::SkipTheInitialBallisticRegimeAndFitThe));
            formula(ui, r"\mathrm{MSD} ∝ t^2");
        });
    });
    let fit = cache.diffusion_fit(is_3d, analytics.msd_fit_skip as f64);
    if let Some(f) = fit {
        let regime = match f.alpha {
            Some(a) if a > 1.6 => lang.tr(Msg::Ballistic),
            Some(a) if a > 0.8 => lang.tr(Msg::Diffusive),
            Some(_) => lang.tr(Msg::SubDiffusiveCaged),
            None => "—",
        };
        let alpha_txt = f.alpha.map_or("—".into(), |a| format!("{a:.2}"));
        let fit_label = format!(
            "{} D = {:.5}, R^2 = {:.3}, α = {alpha_txt} ({regime})",
            lang.tr(Msg::LinearFit),
            f.d,
            f.r2
        );
        crate::ui::glass::focusable_popover_group(
            ui,
            "msd_linear_fit",
            &fit_label,
            |ui| {
                ui.label(lang.tr(Msg::LinearFit));
                for expression in [
                    format!("D = {:.5}", f.d),
                    format!("R^2 = {:.3}", f.r2),
                    format!("α = {alpha_txt}"),
                ] {
                    formula_styled(ui, &expression, 13.5, emerald());
                }
                ui.label(regime);
            },
            |ui| {
                ui.label(lang.tr(Msg::EinsteinRelationAndLogLogSlope));
                formula(ui, r"\mathrm{MSD} = 2dDt");
                formula(ui, r"\mathrm{MSD} ∝ t^{α}");
            },
        );
    }
    msd_and_order_plots(ui, lang, is_3d, cache, fit, action);
}

fn msd_and_order_plots(
    ui: &mut Ui,
    lang: UiLang,
    is_3d: bool,
    cache: &AnalyticsCache,
    fit: Option<DiffusionFit>,
    action: &mut AnalyticsAction,
) {
    let msd_pts: Vec<[f64; 2]> = cache
        .msd_tracker
        .history()
        .iter()
        .map(|m| [m.time, m.msd as f64])
        .collect();
    let has_msd = !msd_pts.is_empty();
    let msd_resp = Plot::new("msd_plot")
        .height(125.0)
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new(lang.tr(Msg::Msd), PlotPoints::new(msd_pts))
                    .color(emerald())
                    .width(2.0),
            );
            if let Some(f) = fit {
                let line = vec![
                    [f.t_from, f.slope * f.t_from + f.intercept],
                    [f.t_to, f.slope * f.t_to + f.intercept],
                ];
                plot_ui.line(
                    Line::new(lang.tr(Msg::LinearFit), PlotPoints::new(line))
                        .color(amber())
                        .style(egui_plot::LineStyle::dashed_dense())
                        .width(1.5),
                );
            }
            if has_msd {
                draw_playhead_vline(plot_ui, lang, cache.active_sim_time);
            }
        });
    if let Some(t) = read_plot_seek_time(&msd_resp) {
        *action = AnalyticsAction::SeekTime(t);
    }
    if cache.order_history.len() >= 2 {
        let name = if is_3d {
            lang.tr(Msg::SixthOrderSteinhardtParameter)
        } else {
            lang.tr(Msg::SixfoldBondOrder)
        };
        let pts = cache.order_history.clone();
        let order_resp = Plot::new("order_history_plot")
            .height(100.0)
            .legend(Legend::default())
            .include_y(0.0)
            .include_y(1.0)
            .show(ui, |plot_ui| {
                plot_ui.line(
                    Line::new(name, PlotPoints::new(pts))
                        .color(accent())
                        .width(1.8),
                );
                draw_playhead_vline(plot_ui, lang, cache.active_sim_time);
            });
        if let Some(t) = read_plot_seek_time(&order_resp) {
            *action = AnalyticsAction::SeekTime(t);
        }
    }
}
