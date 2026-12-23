use crate::ui::i18n::Msg;
use egui::{Color32, Ui};
use egui_plot::{Legend, Line, Plot, PlotPoint, PlotPoints};

use crate::app_state::AnalyticsUiState;
use crate::ui::i18n::UiLang;
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{accent, amber, compact_button_enabled, emerald, rose};

use super::cache::{AnalyticsCache, PlotBufferCache, ThermoField};
use super::{draw_playhead_vline, read_plot_seek_time, section_header_with_csv, AnalyticsAction};

/// Series colours that stay apart whatever the accent (KE must not take the accent: on an
/// amber-accented theme it would match PE).
fn series_blue() -> Color32 {
    if crate::ui::themes::pal().dark {
        Color32::from_rgb(110, 200, 255)
    } else {
        Color32::from_rgb(0, 110, 220)
    }
}

fn series_violet() -> Color32 {
    if crate::ui::themes::pal().dark {
        Color32::from_rgb(186, 140, 255)
    } else {
        Color32::from_rgb(124, 58, 220)
    }
}

fn series_orange() -> Color32 {
    if crate::ui::themes::pal().dark {
        Color32::from_rgb(251, 146, 60)
    } else {
        Color32::from_rgb(214, 96, 10)
    }
}

fn thermo_series_mask(a: &AnalyticsUiState) -> u8 {
    (u8::from(a.show_ke))
        | (u8::from(a.show_pe) << 1)
        | (u8::from(a.show_tot) << 2)
        | (u8::from(a.show_temp) << 3)
        | (u8::from(a.show_msqv) << 4)
        | (u8::from(a.show_pressure) << 5)
}

pub(super) fn thermo_section(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    lang: UiLang,
    cache: &mut AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N1ThermodynamicsTimeSeries),
        None,
        !cache.thermo_history.is_empty(),
        lang,
    ) {
        *action = AnalyticsAction::SaveThermoCsv;
    }
    if let Some(bundle) = cache.bundle.as_deref() {
        super::bundle_panel::show_bundle_summary(ui, lang, bundle, action);
    }
    if let Some(step) = cache.kinetic_only_pressure_through_step {
        ui.label(format!(
            "{} {step}.",
            lang.tr(Msg::ImportedXyzKineticPressureNote)
        ));
    }
    thermo_toggles_row(
        ui,
        analytics,
        lang,
        !cache.thermo_history.is_empty(),
        action,
    );
    if let Some(active) = cache.active_thermo() {
        ui.horizontal_wrapped(|ui| {
            for expression in [
                format!("T = {:.3}", active.temperature),
                format!("⟨v^2⟩ = {:.3}", active.msqv),
                format!("P = {:.3}", active.pressure),
                format!(r"E_{{\mathrm{{tot}}}} = {:.1}", active.total_energy),
            ] {
                formula_styled(ui, &expression, 14.0, accent());
            }
        });
    }
    let robust_resp = ui.checkbox(
        &mut analytics.robust_y,
        lang.tr(Msg::IgnoreStartUpSpikesRobustYAxis),
    );
    crate::ui::glass::accessible_popover_text(
        ui,
        &robust_resp,
        lang.tr(Msg::OverlappingParticlesInARandomStartCanPut),
    );
    thermo_plot(ui, analytics, lang, cache, action);
    density_plot(ui, lang, cache, action);
}

fn thermo_toggles_row(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    lang: UiLang,
    has_data: bool,
    action: &mut AnalyticsAction,
) {
    ui.horizontal_wrapped(|ui| {
        for (enabled, caption, symbol) in [
            (&mut analytics.show_ke, lang.tr(Msg::KineticEnergy), "K"),
            (
                &mut analytics.show_pe,
                lang.tr(Msg::ColorModePotentialEnergy),
                "U",
            ),
            (
                &mut analytics.show_tot,
                lang.tr(Msg::TotalEnergy),
                r"E_{\mathrm{tot}}",
            ),
            (&mut analytics.show_temp, lang.tr(Msg::Temperature), "T"),
            (
                &mut analytics.show_msqv,
                lang.tr(Msg::MeanSquaredSpeed),
                "⟨v^2⟩",
            ),
            (&mut analytics.show_pressure, lang.tr(Msg::Pressure), "P"),
        ] {
            let resp = ui.checkbox(enabled, caption);
            crate::ui::glass::accessible_popover(ui, &resp, |ui| {
                formula(ui, symbol);
            });
        }
        if compact_button_enabled(ui, has_data, lang.tr(Msg::Clear)).clicked() {
            *action = AnalyticsAction::ClearThermo;
        }
    });
}

/// Density of a run at constant pressure. Other runs have no volumes to show.
fn density_plot(ui: &mut Ui, lang: UiLang, cache: &AnalyticsCache, action: &mut AnalyticsAction) {
    let series: Vec<[f64; 2]> = cache
        .thermo_history
        .points()
        .iter()
        .filter_map(|p| Some([p.time, p.density(cache.n_particles)?]))
        .collect();
    let Some(latest) = series.last() else {
        return;
    };
    formula_styled(ui, &format!("ρ = {:.4}", latest[1]), 14.0, accent());
    let resp = Plot::new("npt_density_plot")
        .height(110.0)
        .y_axis_min_width(36.0)
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.line(Line::new(lang.tr(Msg::Density), series).color(series_violet()));
            draw_playhead_vline(plot_ui, lang, cache.active_sim_time);
        });
    if let Some(t) = read_plot_seek_time(&resp) {
        *action = AnalyticsAction::SeekTime(t);
    }
}

fn thermo_plot(
    ui: &mut Ui,
    a: &AnalyticsUiState,
    lang: UiLang,
    cache: &mut AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    let robust = a
        .robust_y
        .then(|| cache.robust_range(thermo_series_mask(a)))
        .flatten();
    let pts = cache.thermo_history.points();
    let lines: [(bool, &str, Color32, ThermoField); 6] = [
        (a.show_ke, lang.tr(Msg::KineticEnergy), series_blue(), |p| {
            p.kinetic_energy
        }),
        (
            a.show_pe,
            lang.tr(Msg::ColorModePotentialEnergy),
            amber(),
            |p| p.potential_energy,
        ),
        (a.show_tot, lang.tr(Msg::TotalEnergy), emerald(), |p| {
            p.total_energy
        }),
        (a.show_temp, lang.tr(Msg::Temperature), rose(), |p| {
            p.temperature
        }),
        (
            a.show_msqv,
            lang.tr(Msg::MeanSquaredSpeed),
            series_violet(),
            |p| p.msqv,
        ),
        (
            a.show_pressure,
            lang.tr(Msg::Pressure),
            series_orange(),
            |p| p.pressure,
        ),
    ];
    let thermo_key = PlotBufferCache::key(cache.thermo_gen);
    for (idx, (enabled, _, _, extract)) in lines.iter().enumerate() {
        if *enabled {
            cache
                .plot_buffers
                .ensure(("thermo", idx), thermo_key, |buf| {
                    buf.extend(
                        pts.iter()
                            .map(|p| PlotPoint::new(p.time, extract(p) as f64)),
                    );
                });
        }
    }
    let has_points = !pts.is_empty();
    let active_time = cache.active_sim_time;
    let buffers = &cache.plot_buffers;
    let resp = Plot::new("thermo_plot")
        .height(150.0)
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            if let Some((lo, hi)) = robust {
                plot_ui.set_plot_bounds_y(lo..=hi);
            }
            for (idx, (enabled, label, color, _)) in lines.into_iter().enumerate() {
                if enabled {
                    let series = PlotPoints::Borrowed(buffers.get(("thermo", idx)));
                    plot_ui.line(Line::new(label, series).color(color));
                }
            }
            if has_points {
                draw_playhead_vline(plot_ui, lang, active_time);
            }
        });
    if let Some(t) = read_plot_seek_time(&resp) {
        *action = AnalyticsAction::SeekTime(t);
    }
}
