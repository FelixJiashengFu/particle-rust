use crate::ui::i18n::Msg;
use egui::{RichText, Slider, Ui};
use egui_plot::{Bar, BarChart, Legend, Line, Plot, PlotPoint, PlotPoints, VLine};
use hive_analytics::VelocityHistogram;

use crate::app_state::{ActivePlotBrush, AnalyticsSimState, AnalyticsUiState, SimConfigState};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::i18n::UiLang;
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    accent, amber, compact_button, labeled_combo_box, labeled_slider, plot_series, strong,
    text_muted, text_secondary,
};

use super::brush::{
    brush_status_row, draw_brush_band, read_horizontal_brush, BrushBarSpec, BrushKind,
};
use super::cache::{AnalyticsCache, PlotBufferCache};
use super::{
    apply_distribution_slider_response, heavy_analytics_notice_slot, heavy_analytics_paused,
    section_header_with_csv, AnalyticsAction, DistributionTarget,
};

pub(super) fn velocity_section(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &mut AnalyticsSimState,
    lang: UiLang,
    cache: &AnalyticsCache,
    selection: SelectionCounts,
    action: &mut AnalyticsAction,
) {
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N2VelocityMaxwellBoltzmann),
        Some("P(v)"),
        cache.velocity_hist.is_some(),
        lang,
    ) {
        *action = AnalyticsAction::SaveSpeedsCsv;
    }
    ui.horizontal_wrapped(|ui| {
        let mut bins = analytics.velocity_bins as u32;
        let resp = labeled_slider(ui, lang.tr(Msg::Bins), Slider::new(&mut bins, 12..=64));
        if resp.changed() {
            analytics.velocity_bins = bins as usize;
        }
        apply_distribution_slider_response(&resp, DistributionTarget::Velocity, action);
        if compact_button(ui, lang.tr(Msg::Refresh)).clicked() {
            *action = AnalyticsAction::RefreshDistribution {
                target: DistributionTarget::All,
                debounced: false,
            };
        }
    });

    if let Some(vh) = &cache.velocity_hist {
        velocity_plot(ui, analytics_sim, lang, vh, selection);
    } else {
        ui.label(
            RichText::new(lang.tr(Msg::CollectingVelocitySamples))
                .size(11.0)
                .color(text_muted()),
        );
    }
}

struct SpeciesSpeedSeries {
    idx: usize,
    name: String,
    densities: Vec<[f64; 2]>,
    mb: Vec<[f64; 2]>,
}

fn build_species_speed_series(vh: &VelocityHistogram) -> Vec<SpeciesSpeedSeries> {
    if vh.per_species.len() <= 1 {
        return Vec::new();
    }
    vh.per_species
        .iter()
        .enumerate()
        .map(|(idx, sp)| SpeciesSpeedSeries {
            idx,
            name: sp.species_name.clone(),
            densities: vh
                .bin_centers
                .iter()
                .zip(&sp.densities)
                .map(|(&x, &y)| [x as f64, y as f64])
                .collect(),
            mb: vh
                .bin_centers
                .iter()
                .zip(&sp.maxwell_boltzmann)
                .map(|(&x, &y)| [x as f64, y as f64])
                .collect(),
        })
        .collect()
}

fn velocity_summary_rows(ui: &mut Ui, vh: &VelocityHistogram) {
    ui.horizontal_wrapped(|ui| {
        formula_styled(
            ui,
            &format!("⟨|v|⟩ = {:.3}", vh.mean_speed),
            14.0,
            text_secondary(),
        );
        formula_styled(
            ui,
            &format!(r"v_{{\mathrm{{rms}}}} = {:.3}", vh.rms_speed),
            14.0,
            text_secondary(),
        );
    });
    if vh.per_species.len() > 1 {
        ui.horizontal_wrapped(|ui| {
            for (idx, sp) in vh.per_species.iter().enumerate() {
                ui.label(
                    RichText::new(format!(
                        "{}: ⟨|v|⟩={:.2}, v_rms={:.2}",
                        sp.species_name, sp.mean_speed, sp.rms_speed
                    ))
                    .size(11.0)
                    .color(plot_series(idx)),
                );
            }
        });
    }
}

fn velocity_plot(
    ui: &mut Ui,
    analytics_sim: &mut AnalyticsSimState,
    lang: UiLang,
    vh: &VelocityHistogram,
    selection: SelectionCounts,
) {
    velocity_summary_rows(ui, vh);
    let width = if vh.bin_centers.len() >= 2 {
        ((vh.bin_centers[1] - vh.bin_centers[0]) * 0.85) as f64
    } else {
        0.2
    };
    let bars: Vec<Bar> = vh
        .bin_centers
        .iter()
        .zip(vh.densities.iter())
        .map(|(&x, &y)| Bar::new(x as f64, y as f64).width(width))
        .collect();
    let mb_pts: Vec<[f64; 2]> = vh
        .bin_centers
        .iter()
        .zip(vh.maxwell_boltzmann.iter())
        .map(|(&x, &y)| [x as f64, y as f64])
        .collect();
    let species_lines = build_species_speed_series(vh);

    let active_vel_brush = match analytics_sim.active_brush {
        Some(ActivePlotBrush::Velocity { min, max }) => Some((min as f64, max as f64)),
        _ => None,
    };
    brush_status_row(
        ui,
        lang,
        BrushBarSpec {
            id_salt: "velocity_brush",
            kind: BrushKind::Velocity,
            active_label: active_vel_brush
                .map(|(lo, hi)| format!("{} {lo:.2}–{hi:.2}", lang.tr(Msg::ColorModeSpeed))),
            matched_count: active_vel_brush.map(|_| (selection.brushed, selection.total)),
        },
        &mut analytics_sim.velocity_brush_draft,
        &mut analytics_sim.active_brush,
    );
    let resp = Plot::new("velocity_plot")
        .height(140.0)
        .allow_drag(false)
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.bar_chart(
                BarChart::new(lang.tr(Msg::SpeedDistribution), bars)
                    .color(accent().linear_multiply(0.7)),
            );
            plot_ui.line(
                Line::new(lang.tr(Msg::MaxwellBoltzmann), PlotPoints::new(mb_pts))
                    .color(amber())
                    .width(2.0),
            );
            for series in species_lines {
                let col = plot_series(series.idx);
                plot_ui.line(
                    Line::new(&series.name, PlotPoints::new(series.densities))
                        .color(col)
                        .width(1.6),
                );
                plot_ui.line(
                    Line::new(format!("{} (MB)", series.name), PlotPoints::new(series.mb))
                        .color(col.gamma_multiply(0.85))
                        .style(egui_plot::LineStyle::dashed_dense())
                        .width(1.3),
                );
            }
            if let Some((lo, hi)) = active_vel_brush {
                draw_brush_band(plot_ui, lo, hi);
            }
        });
    if let Some((lo, hi)) =
        read_horizontal_brush(&resp, 0, &mut analytics_sim.brush_drag_anchor, width * 0.5)
    {
        let lo = lo.max(0.0);
        let hi = hi.max(lo);
        analytics_sim.velocity_brush_draft = (lo, hi);
        analytics_sim.active_brush = Some(ActivePlotBrush::Velocity {
            min: lo as f32,
            max: hi as f32,
        });
    }
}

pub(super) fn rdf_section(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    lang: UiLang,
    cache: &mut AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N3RadialDistribution),
        Some("g(r)"),
        cache.rdf.is_some(),
        lang,
    ) {
        *action = AnalyticsAction::SaveRdfCsv;
    }
    rdf_controls(
        ui,
        analytics,
        analytics_sim,
        lang,
        cache.n_particles,
        action,
    );
    rdf_shell_summary(
        ui,
        analytics_sim,
        sim.effective_config().simulation.three_dimensions,
        lang,
        cache,
    );
    rdf_plot(ui, analytics_sim, lang, cache);
}

fn rdf_controls(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &mut AnalyticsSimState,
    lang: UiLang,
    n_particles: usize,
    action: &mut AnalyticsAction,
) {
    ui.vertical(|ui| {
        let cutoff_label = ui.label(lang.tr(Msg::CutoffRadius));
        formula(ui, r"r_{\mathrm{max}}");
        let resp = ui
            .add(Slider::new(&mut analytics_sim.rdf_r_max, 4.0..=40.0))
            .labelled_by(cutoff_label.id);
        apply_distribution_slider_response(&resp, DistributionTarget::Rdf, action);
    });
    ui.vertical(|ui| {
        let mut bins = analytics.rdf_bins as u32;
        let resp = labeled_slider(ui, lang.tr(Msg::Bins), Slider::new(&mut bins, 24..=160));
        if resp.changed() {
            analytics.rdf_bins = bins as usize;
        }
        apply_distribution_slider_response(&resp, DistributionTarget::Rdf, action);
        ui.checkbox(&mut analytics_sim.rdf_show_pairs, lang.tr(Msg::PerPair));
    });
    ui.vertical(|ui| {
        let resp = compact_button(ui, lang.tr(Msg::ComputeRdf));
        crate::ui::glass::accessible_popover_text(
            ui,
            &resp,
            lang.tr(Msg::RefreshTheRadialDistributionAndStatic),
        );
        if resp.clicked() {
            *action = AnalyticsAction::RefreshDistribution {
                target: DistributionTarget::Rdf,
                debounced: false,
            };
        }
    });
    heavy_analytics_notice_slot(
        ui,
        heavy_analytics_paused(n_particles),
        lang,
        Msg::RdfAndStructureFactor,
        Msg::ClickComputeRdfToRefreshManually,
    );
}

fn selected_rdf_shell<'a>(
    analytics_sim: &'a AnalyticsSimState,
    cache: &'a AnalyticsCache,
) -> (Option<hive_analytics::RdfShells>, Option<&'a str>) {
    if cache.pair_shells.len() > 1 {
        if let Some(pair_name) = analytics_sim.rdf_selected_pair.as_deref() {
            if let Some(&sh) = cache.pair_shells.get(pair_name) {
                return (Some(sh), Some(pair_name));
            }
        }
    }
    (cache.shells, None)
}

fn rdf_shell_summary(
    ui: &mut Ui,
    analytics_sim: &mut AnalyticsSimState,
    is_3d: bool,
    lang: UiLang,
    cache: &AnalyticsCache,
) {
    if cache.pair_shells.len() > 1 {
        if analytics_sim
            .rdf_selected_pair
            .as_deref()
            .is_some_and(|k| !cache.pair_shells.contains_key(k))
        {
            analytics_sim.rdf_selected_pair = None;
        }
        let selected_label = analytics_sim
            .rdf_selected_pair
            .clone()
            .unwrap_or_else(|| lang.tr(Msg::TotalDensity).to_string());
        ui.horizontal_wrapped(|ui| {
            labeled_combo_box(
                ui,
                lang.tr(Msg::PerPair),
                "rdf_shell_pair_combo",
                selected_label,
                Some(120.0),
                |ui| {
                    ui.selectable_value(
                        &mut analytics_sim.rdf_selected_pair,
                        None,
                        lang.tr(Msg::TotalDensity),
                    );
                    for pair_name in cache.pair_shells.keys() {
                        ui.selectable_value(
                            &mut analytics_sim.rdf_selected_pair,
                            Some(pair_name.clone()),
                            pair_name,
                        );
                    }
                },
            );
        });
    }
    let (Some(sh), selected_pair) = selected_rdf_shell(analytics_sim, cache) else {
        return;
    };
    let minimum = sh.first_min_r.map_or("—".into(), |v| format!("{v:.3}"));
    let coordination = sh.coordination.map_or("—".into(), |v| format!("{v:.2}"));
    let prefix = selected_pair.map_or_else(String::new, |p| format!("{p} · "));
    let shell_label = format!(
        "{prefix}{} r_peak = {:.3}, g_peak = {:.2}, r_min = {minimum}, n = {coordination}",
        lang.tr(Msg::FirstCoordinationShell),
        sh.first_peak_r,
        sh.first_peak_g
    );
    crate::ui::glass::focusable_popover_group(
        ui,
        "rdf_shell_summary",
        &shell_label,
        |ui| {
            if let Some(p) = selected_pair {
                ui.label(RichText::new(p).size(11.5).strong().color(text_secondary()));
            }
            ui.label(lang.tr(Msg::FirstCoordinationShell));
            for expression in [
                format!(r"r_{{\mathrm{{peak}}}} = {:.3}", sh.first_peak_r),
                format!(r"g_{{\mathrm{{peak}}}} = {:.2}", sh.first_peak_g),
                format!(r"r_{{\mathrm{{min}}}} = {minimum}"),
                format!(r"n = {coordination}"),
            ] {
                formula_styled(ui, &expression, 13.0, text_secondary());
            }
        },
        |ui| {
            ui.label(lang.tr(Msg::MeanNeighbourCountInsideTheFirstMinimum));
            let integral = if is_3d {
                r"n = 4πρ ∫_{0}^{r_{\mathrm{min}}} g(r)r^2\,\mathrm{d}r"
            } else {
                r"n = 2πρ ∫_{0}^{r_{\mathrm{min}}} g(r)r\,\mathrm{d}r"
            };
            formula(ui, integral);
        },
    );
}

fn rdf_plot(
    ui: &mut Ui,
    analytics_sim: &AnalyticsSimState,
    lang: UiLang,
    cache: &mut AnalyticsCache,
) {
    let rdf_show_pairs = analytics_sim.rdf_show_pairs;
    if let Some(rdf) = &cache.rdf {
        let key = PlotBufferCache::key(cache.rdf_gen);
        cache.plot_buffers.ensure(("rdf_total", 0), key, |buf| {
            buf.extend(
                rdf.r_bins
                    .iter()
                    .zip(&rdf.total_gr)
                    .map(|(&r, &g)| PlotPoint::new(r as f64, g as f64)),
            );
        });
        if rdf_show_pairs {
            for (idx, (_, vals)) in rdf.pair_gr.iter().enumerate() {
                cache.plot_buffers.ensure(("rdf_pair", idx), key, |buf| {
                    buf.extend(
                        rdf.r_bins
                            .iter()
                            .zip(vals)
                            .map(|(&r, &g)| PlotPoint::new(r as f64, g as f64)),
                    );
                });
            }
        }
    }
    if let Some(rdf) = &cache.rdf {
        let (shells, _) = selected_rdf_shell(analytics_sim, cache);
        let buffers = &cache.plot_buffers;
        Plot::new("rdf_plot")
            .height(145.0)
            .legend(Legend::default())
            .show(ui, |plot_ui| {
                if let Some(sh) = shells {
                    plot_ui.vline(
                        VLine::new(lang.tr(Msg::N1stPeak), sh.first_peak_r)
                            .color(accent().gamma_multiply(0.6)),
                    );
                    if let Some(m) = sh.first_min_r {
                        plot_ui.vline(
                            VLine::new(lang.tr(Msg::N1stMin), m).color(amber().gamma_multiply(0.6)),
                        );
                    }
                }
                plot_ui.line(
                    Line::new(
                        lang.tr(Msg::TotalRdf),
                        PlotPoints::Borrowed(buffers.get(("rdf_total", 0))),
                    )
                    .color(strong())
                    .width(2.0),
                );
                if rdf_show_pairs {
                    for (idx, (pair_name, _)) in rdf.pair_gr.iter().enumerate() {
                        let col = plot_series(idx);
                        let pts = PlotPoints::Borrowed(buffers.get(("rdf_pair", idx)));
                        plot_ui.line(Line::new(pair_name, pts).color(col));
                    }
                }
            });
    } else if !heavy_analytics_paused(cache.n_particles) {
        ui.label(
            RichText::new(lang.tr(Msg::WaitingForTheRadialDistribution))
                .size(11.0)
                .color(text_muted()),
        );
    }
}
