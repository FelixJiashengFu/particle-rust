use egui::{RichText, Slider, Ui, Vec2};
use egui_plot::{Legend, Line, Plot, PlotPoints};
use hive_analytics::DiffusionFit;

use crate::app_state::{AnalyticsSimState, AnalyticsUiState, SimConfigState};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    accent, amber, card_frame, compact_button, emerald, labeled_combo_box,
    labeled_compact_button_enabled, labeled_slider, plot_series, text_muted, text_secondary,
};

use super::cache::AnalyticsCache;
use super::{
    csv_export_label, draw_playhead_vline, heavy_analytics_notice_slot, heavy_analytics_paused,
    parse_percent_fraction, read_plot_seek_time, section_header_with_csv, AnalyticsAction,
};

fn order_msd_summary_card(
    ui: &mut Ui,
    lang: UiLang,
    is_3d: bool,
    species_names: &[String],
    cache: &AnalyticsCache,
) {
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

        msd_latest_summary(ui, lang, species_names, cache);
    });
}

fn msd_latest_summary(ui: &mut Ui, lang: UiLang, species_names: &[String], cache: &AnalyticsCache) {
    let Some(msd) = cache.active_msd() else {
        return;
    };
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
    if species_names.len() > 1 && msd.per_species_msd.len() > 1 {
        ui.horizontal_wrapped(|ui| {
            for (idx, name) in species_names.iter().enumerate() {
                let Some(&sp_msd) = msd.per_species_msd.get(idx) else {
                    continue;
                };
                let sp_d = msd.per_species_diffusion.get(idx).copied().unwrap_or(0.0);
                if !sp_msd.is_finite() {
                    continue;
                }
                ui.label(
                    RichText::new(format!("{name}: {sp_msd:.3} (D={sp_d:.4})"))
                        .size(11.0)
                        .color(plot_series(idx)),
                );
            }
        });
    }
}

fn order_controls(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    lang: UiLang,
    cache: &AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    let particles = &sim.effective_config().particles;
    if particles.len() > 1 {
        let prev_species = analytics_sim.order_species;
        let selected_label = match analytics_sim.order_species {
            None => lang.tr(Msg::AllSpecies).to_string(),
            Some(idx) => particles
                .get(idx)
                .map(|s| s.name.clone())
                .unwrap_or_else(|| format!("{} {idx}", lang.tr(Msg::Species))),
        };
        ui.horizontal_wrapped(|ui| {
            labeled_combo_box(
                ui,
                lang.tr(Msg::SpeciesFilter),
                "order_species_combo",
                selected_label,
                Some(110.0),
                |ui| {
                    ui.selectable_value(
                        &mut analytics_sim.order_species,
                        None,
                        lang.tr(Msg::AllSpecies),
                    );
                    for (idx, sp) in particles.iter().enumerate() {
                        ui.selectable_value(&mut analytics_sim.order_species, Some(idx), &sp.name);
                    }
                },
            );
        });
        if analytics_sim.order_species != prev_species {
            *action = AnalyticsAction::ComputeOrder;
        }
    }

    ui.horizontal_wrapped(|ui| {
        let mut custom_cutoff = analytics_sim.order_cutoff_override.is_some();
        let cutoff_toggle_label = format!("{} {}", lang.tr(Msg::Custom), lang.tr(Msg::LabCutoff));
        if ui
            .checkbox(&mut custom_cutoff, cutoff_toggle_label)
            .changed()
        {
            analytics_sim.order_cutoff_override = if custom_cutoff {
                let default_rc = cache
                    .order
                    .as_ref()
                    .map(|o| o.cutoff_used)
                    .filter(|&v| v.is_finite() && v >= 0.1)
                    .unwrap_or(2.0);
                Some(default_rc)
            } else {
                None
            };
            *action = AnalyticsAction::ComputeOrder;
        }
        if let Some(rc) = analytics_sim.order_cutoff_override.as_mut() {
            let resp = labeled_slider(
                ui,
                lang.tr(Msg::LabCutoff),
                Slider::new(rc, 0.5..=20.0).clamping(egui::SliderClamping::Never),
            );
            if !rc.is_finite() || *rc < 0.1 {
                *rc = 0.1;
            }
            if resp.changed() || resp.drag_stopped() || resp.lost_focus() {
                *action = AnalyticsAction::ComputeOrder;
            }
        }
    });

    ui.horizontal_wrapped(|ui| {
        let mut min_nb = analytics_sim.order_min_neighbors.clamp(1, 12) as u32;
        let min_nb_label = format!("min {}", lang.tr(Msg::LabNeighbor));
        let resp = labeled_slider(ui, min_nb_label, Slider::new(&mut min_nb, 1..=12));
        if resp.changed() {
            analytics_sim.order_min_neighbors = min_nb as usize;
            *action = AnalyticsAction::ComputeOrder;
        }
    });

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
}

fn msd_diffusion_fits_ui(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    lang: UiLang,
    is_3d: bool,
    species_names: &[String],
    cache: &mut AnalyticsCache,
) -> Option<DiffusionFit> {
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
    if species_names.len() > 1 {
        let per_species_fits =
            cache.per_species_diffusion_fits(species_names, is_3d, analytics.msd_fit_skip as f64);
        if !per_species_fits.is_empty() {
            ui.horizontal_wrapped(|ui| {
                for (idx, (name, f)) in per_species_fits.iter().enumerate() {
                    let alpha_txt = f.alpha.map_or("—".into(), |a| format!("{a:.2}"));
                    ui.label(
                        RichText::new(format!("{name}: D={:.5} R²={:.3} α={alpha_txt}", f.d, f.r2))
                            .size(11.0)
                            .color(plot_series(idx)),
                    );
                }
            });
        }
    }
    fit
}

pub(super) fn order_msd_section(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    lang: UiLang,
    cache: &mut AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    let cfg = sim.effective_config();
    let is_3d = cfg.simulation.three_dimensions;
    let species_names: Vec<String> = cfg.particles.iter().map(|p| p.name.clone()).collect();
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N4OrderParametersAndMsd),
        None,
        !cache.msd_tracker.history().is_empty(),
        lang,
    ) {
        *action = AnalyticsAction::SaveMsdCsv;
    }
    order_controls(ui, analytics, analytics_sim, sim, lang, cache, action);
    heavy_analytics_notice_slot(
        ui,
        heavy_analytics_paused(cache.n_particles),
        lang,
        Msg::MetricOrderParameter,
        Msg::ClickComputeOrderToComputeManually,
    );

    order_msd_summary_card(ui, lang, is_3d, &species_names, cache);
    let fit = msd_diffusion_fits_ui(ui, analytics, lang, is_3d, &species_names, cache);
    msd_and_order_plots(ui, lang, is_3d, &species_names, cache, fit, action);
}

fn msd_and_order_plots(
    ui: &mut Ui,
    lang: UiLang,
    is_3d: bool,
    species_names: &[String],
    cache: &AnalyticsCache,
    fit: Option<DiffusionFit>,
    action: &mut AnalyticsAction,
) {
    let history = cache.msd_tracker.history();
    let msd_pts: Vec<[f64; 2]> = history.iter().map(|m| [m.time, m.msd as f64]).collect();
    let per_species_pts: Vec<(usize, &str, Vec<[f64; 2]>)> = if species_names.len() > 1 {
        species_names
            .iter()
            .enumerate()
            .filter_map(|(idx, name)| {
                let pts: Vec<[f64; 2]> = history
                    .iter()
                    .filter_map(|m| {
                        let v = *m.per_species_msd.get(idx)? as f64;
                        v.is_finite().then_some([m.time, v])
                    })
                    .collect();
                (!pts.is_empty()).then_some((idx, name.as_str(), pts))
            })
            .collect()
    } else {
        Vec::new()
    };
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
            for (idx, name, pts) in per_species_pts {
                plot_ui.line(
                    Line::new(name, PlotPoints::new(pts))
                        .color(plot_series(idx))
                        .width(1.4),
                );
            }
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
