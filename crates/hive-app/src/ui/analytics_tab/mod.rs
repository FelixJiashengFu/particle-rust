mod brush;
pub(super) use brush::{
    brush_status_row, draw_brush_band, read_horizontal_brush, BrushBarSpec, BrushKind,
};
pub(crate) mod bundle_panel;
mod bundle_sweep;
mod cache;
mod clusters;
mod distributions;
mod mixing_history;
mod order_msd;
mod plot_buffers;
mod statistics;
mod structure_density;
#[cfg(test)]
mod tests;
mod thermo;

use egui::{RichText, ScrollArea, Ui, Vec2};

use crate::app_state::{
    ActivePlotBrush, AnalyticsSimState, AnalyticsUiState, SimConfigState, UiChromeState,
};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::formula_styled;
use crate::ui::theme::{
    labeled_compact_button_enabled, scientific_notation, text_muted, text_secondary, wash,
};

#[allow(unused_imports)]
pub use cache::{AnalyticsCache, PlotBufferCache, PlotBufferId};
pub use hive_analytics::ensemble_of;
#[allow(unused_imports)]
pub use mixing_history::{MixingHistoryPoint, MIXING_HISTORY_CAPACITY};

/// Particle count above which automatic heavy analytics (RDF, S(q), order parameters) are paused
/// to avoid UI stalls; users can still trigger them manually.
pub const HEAVY_ANALYTICS_LIMIT: usize = 12_000;

/// Returns `true` when automatic heavy analytics (RDF, S(q), order parameters) are paused for the
/// current particle count.
pub fn heavy_analytics_paused(n_particles: usize) -> bool {
    n_particles > HEAVY_ANALYTICS_LIMIT
}

pub(super) fn heavy_analytics_notice_text(lang: UiLang, metric: Msg, hint: Msg) -> String {
    let metric_text = lang.tr(metric);
    let hint_text = lang.tr(hint);
    match lang {
        UiLang::Zh => {
            format!("粒子数超过 {HEAVY_ANALYTICS_LIMIT}，已暂停自动更新{metric_text}；{hint_text}")
        }
        UiLang::En => format!(
            "Automatic {metric_text} updates are paused above {HEAVY_ANALYTICS_LIMIT} particles; {hint_text}"
        ),
        UiLang::Fr => format!("Au-delà de {HEAVY_ANALYTICS_LIMIT} particules, la mise à jour automatique est suspendue ({metric_text}). {hint_text}"),
        UiLang::De => format!("Bei mehr als {HEAVY_ANALYTICS_LIMIT} Teilchen pausiert die automatische Aktualisierung ({metric_text}). {hint_text}"),
        UiLang::Uk => format!(
            "Понад {HEAVY_ANALYTICS_LIMIT} частинок. Автооновлення ({metric_text}) призупинено. {hint_text}"
        ),
    }
}

pub(super) fn show_heavy_analytics_notice(ui: &mut Ui, lang: UiLang, metric: Msg, hint: Msg) {
    let text = heavy_analytics_notice_text(lang, metric, hint);
    ui.label(
        RichText::new(&text)
            .size(10.5)
            .color(crate::ui::theme::amber()),
    );
    crate::ui::glass::a11y_live_status(
        ui,
        ui.make_persistent_id(("heavy_analytics_notice", metric)),
        &text,
    );
}

pub(super) fn heavy_analytics_notice_slot(
    ui: &mut Ui,
    paused: bool,
    lang: UiLang,
    metric: Msg,
    hint: Msg,
) {
    if paused {
        show_heavy_analytics_notice(ui, lang, metric, hint);
    } else {
        crate::ui::glass::a11y_live_status(
            ui,
            ui.make_persistent_id(("heavy_analytics_notice", metric)),
            "",
        );
    }
}

/// `value ± error` with as many digits as the error deserves.
pub fn format_pm(value: f64, err: f64) -> String {
    if !value.is_finite() {
        return "—".into();
    }
    if err.is_nan() || err <= 0.0 || !err.is_finite() {
        return format!("{value:.4}");
    }
    let digits = (-(err.log10().floor()) as i32 + 1).clamp(0, 6) as usize;
    if value.abs() >= 1e5 || (value != 0.0 && value.abs() < 1e-4) {
        format!(
            "{} ± {}",
            scientific_notation(value, 3),
            scientific_notation(err, 1)
        )
    } else {
        format!("{value:.digits$} ± {err:.digits$}")
    }
}

pub(super) fn parse_percent_fraction(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    let pct = trimmed.strip_suffix('%').unwrap_or(trimmed).trim();
    pct.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v / 100.0)
}

pub(super) fn format_short(v: f64) -> String {
    if !v.is_finite() {
        "—".into()
    } else if v != 0.0 && (v.abs() >= 1e5 || v.abs() < 1e-3) {
        scientific_notation(v, 2)
    } else {
        format!("{v:.4}")
    }
}

/// A y-range for plotted values that ignores rare huge spikes: the 2nd–98th percentile, padded
/// by 8 %, used only when the full range is more than 20 times wider than that (otherwise
/// `None`: the plot's own automatic bounds are fine).
#[cfg(test)]
pub fn robust_range(values: &[f64]) -> Option<(f64, f64)> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    robust_range_sorted(&mut v)
}

/// The y-range of several series sampled together once the start-up transient is over: the
/// 1st–99th percentile of everything after the first quarter of the samples, padded by 10 %,
/// used only when the full range is more than 4 times wider (a random start relaxes violently,
/// and its first samples can sit orders of magnitude away). `None` keeps the plot's own bounds.
pub fn robust_range_series(series: &[Vec<f64>]) -> Option<(f64, f64)> {
    let mut core: Vec<f64> = Vec::new();
    let (mut amin, mut amax) = (f64::INFINITY, f64::NEG_INFINITY);
    for s in series {
        let skip = if s.len() >= 8 {
            (s.len() as f64 * 0.25).ceil() as usize
        } else {
            0
        };
        for (i, &v) in s.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            amin = amin.min(v);
            amax = amax.max(v);
            if i >= skip {
                core.push(v);
            }
        }
    }
    if core.len() < 6 {
        return None;
    }
    core.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| core[((core.len() - 1) as f64 * q).round() as usize];
    let (lo, hi) = (at(0.01), at(0.99));
    let scale = lo.abs().max(hi.abs()).max(1.0);
    let range = (hi - lo).max(1e-9 * scale);
    if amax - amin <= 4.0 * range {
        return None;
    }
    let pad = range * 0.1;
    Some((lo - pad, hi + pad))
}

#[cfg(test)]
fn robust_range_sorted(v: &mut [f64]) -> Option<(f64, f64)> {
    if v.len() < 8 {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    let (lo, hi) = (at(0.02), at(0.98));
    let full = v[v.len() - 1] - v[0];
    let core = (hi - lo).max(1e-9);
    if full <= core * 20.0 {
        return None;
    }
    let pad = core * 0.08;
    Some((lo - pad, hi + pad))
}

/// Which distribution(s) should be recomputed on the background analytics worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributionTarget {
    Velocity,
    Rdf,
    Density,
    Materials,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnalyticsAction {
    None,
    ClearThermo,
    RefreshDistribution {
        target: DistributionTarget,
        debounced: bool,
    },
    ResetMsd,
    ComputeOrder,
    ComputeClusters,
    ComputeMaterials,
    SeekTime(f64),
    SelectBundleRun {
        condition_index: usize,
        run_index: usize,
    },
    SaveMaterialsCsv,
    SaveMixingCsv,
    SaveThermoCsv,
    SaveSpeedsCsv,
    SaveRdfCsv,
    SaveMsdCsv,
    SaveOrderHistoryCsv,
    SaveClustersCsv,
    SaveStructureFactorCsv,
    SaveDensityProfileCsv,
}

/// Formats a localized contextual AccessKit label for a CSV export button that begins with the
/// visible button text (WCAG 2.2 SC 2.4.6 / SC 2.5.3 / SC 4.1.2).
pub(super) fn csv_export_label(lang: UiLang, button_msg: Msg, section_title: &str) -> String {
    format!("{}: {section_title}", lang.tr(button_msg))
}

/// Formats a localized contextual AccessKit label for a selectable axis control (`x`/`y`/`z`)
/// that includes both the owning section and the visible axis letter (WCAG 2.2 SC 2.5.3 / 4.1.2).
pub(super) fn axis_selectable_label(
    lang: UiLang,
    section_msg: Msg,
    axis_msg: Msg,
    axis: &str,
) -> String {
    format!("{}: {} {axis}", lang.tr(section_msg), lang.tr(axis_msg))
}

/// Section header with a right-aligned `Save CSV` button (disabled until data is available).
pub(super) fn section_header_with_csv(
    ui: &mut Ui,
    title: &str,
    equation: Option<&str>,
    enabled: bool,
    lang: UiLang,
) -> bool {
    let mut clicked = false;
    let csv_label = csv_export_label(lang, Msg::SaveCsv, title);
    ui.add_space(8.0);
    // Reserve the action first; long translated titles wrap in the remaining width.
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            clicked = labeled_compact_button_enabled(
                ui,
                enabled,
                RichText::new(lang.tr(Msg::SaveCsv)).size(11.0),
                &csv_label,
                Vec2::splat(24.0),
            )
            .clicked();
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(title.to_uppercase())
                            .size(10.5)
                            .strong()
                            .extra_letter_spacing(0.6)
                            .color(text_muted()),
                    )
                    .wrap(),
                );
            });
        });
    });
    if let Some(tex) = equation {
        formula_styled(ui, tex, 13.0, text_secondary());
    }
    ui.add_space(2.0);
    clicked
}

pub(super) fn apply_distribution_slider_response(
    resp: &egui::Response,
    target: DistributionTarget,
    action: &mut AnalyticsAction,
) {
    if resp.changed() {
        *action = AnalyticsAction::RefreshDistribution {
            target,
            debounced: resp.dragged(),
        };
    } else if resp.drag_stopped() || resp.lost_focus() {
        *action = AnalyticsAction::RefreshDistribution {
            target,
            debounced: false,
        };
    }
}

/// Renders a vertical playhead marker at `active_sim_time` on a time-series plot.
pub(super) fn draw_playhead_vline(
    plot_ui: &mut egui_plot::PlotUi<'_>,
    lang: UiLang,
    active_sim_time: Option<f64>,
) {
    if let Some(t) = active_sim_time.filter(|t| t.is_finite()) {
        plot_ui.vline(
            egui_plot::VLine::new(lang.tr(Msg::Playhead), t)
                .color(crate::ui::theme::amber().gamma_multiply(0.85))
                .style(egui_plot::LineStyle::dashed_dense())
                .width(1.5),
        );
    }
}

/// Reads a primary-button click on a time-series plot as a seek target time, ignoring pan/zoom drags.
pub(super) fn read_plot_seek_time<R>(resp: &egui_plot::PlotResponse<R>) -> Option<f64> {
    let r = &resp.response;
    if r.clicked_by(egui::PointerButton::Primary) && !r.dragged() {
        if let Some(pos) = r.interact_pointer_pos() {
            let x = resp.transform.value_from_position(pos).x;
            if x.is_finite() {
                return Some(x);
            }
        }
    }
    None
}

/// The sections of the tab, for the quick-jump chips.
const SECTIONS: [Msg; 9] = [
    Msg::Thermo,
    Msg::Stats,
    Msg::Speeds,
    Msg::Rdf,
    Msg::OrderMsd,
    Msg::Clusters,
    Msg::StructureFactor,
    Msg::Density,
    Msg::Materials,
];
const MATERIALS_SECTION: usize = SECTIONS.len() - 1;

/// Scrolls this section to the top when its chip was clicked.
fn jump_anchor(ui: &mut Ui, analytics_sim: &mut AnalyticsSimState, k: u8) {
    if analytics_sim.jump_to == Some(k) {
        analytics_sim.jump_to = None;
        ui.scroll_to_cursor(Some(egui::Align::TOP));
    }
}

/// Renders all 5 scientific analytics plots & interactive DBSCAN controls.
pub fn show_analytics_tab(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    chrome: &mut UiChromeState,
    cache: &mut AnalyticsCache,
    selection: SelectionCounts,
) -> AnalyticsAction {
    let mut action = AnalyticsAction::None;
    let lang = chrome.lang;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
        for (k, label) in SECTIONS.iter().enumerate() {
            let text = lang.tr(*label);
            if ui
                .add(
                    egui::Button::new(RichText::new(text).size(11.0).color(text_secondary()))
                        .fill(wash(8))
                        .corner_radius(9),
                )
                .clicked()
            {
                analytics_sim.jump_to = Some(k as u8);
            }
        }
    });
    ui.add_space(2.0);
    ui.label(
        RichText::new(lang.tr(Msg::AnalyticsAllParticlesNotice))
            .size(10.5)
            .color(text_muted()),
    );
    ui.add_space(2.0);
    if matches!(
        analytics_sim.active_brush,
        Some(ActivePlotBrush::Density { axis, .. })
            if axis != analytics_sim.density_axis && axis != analytics_sim.materials.axis
    ) {
        analytics_sim.active_brush = None;
    }
    ScrollArea::vertical()
        .id_salt("analytics_scroll")
        .show(ui, |ui| {
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
            // Leave room for numeric editors and translated control labels.
            ui.spacing_mut().slider_width = ui
                .spacing()
                .slider_width
                .min((ui.available_width() - 160.0).clamp(80.0, 140.0));
            jump_anchor(ui, analytics_sim, 0);
            thermo::thermo_section(ui, analytics, lang, cache, &mut action);
            jump_anchor(ui, analytics_sim, 1);
            statistics::statistics_card(ui, analytics, analytics_sim, sim, chrome, cache);
            jump_anchor(ui, analytics_sim, 2);
            distributions::velocity_section(
                ui,
                analytics,
                analytics_sim,
                lang,
                cache,
                selection,
                &mut action,
            );
            jump_anchor(ui, analytics_sim, 3);
            distributions::rdf_section(ui, analytics, analytics_sim, sim, lang, cache, &mut action);
            jump_anchor(ui, analytics_sim, 4);
            order_msd::order_msd_section(
                ui,
                analytics,
                analytics_sim,
                sim,
                lang,
                cache,
                &mut action,
            );
            jump_anchor(ui, analytics_sim, 5);
            clusters::clusters_section(ui, analytics_sim, sim, lang, cache, selection, &mut action);
            jump_anchor(ui, analytics_sim, 6);
            structure_density::structure_section(ui, analytics_sim, lang, cache, &mut action);
            jump_anchor(ui, analytics_sim, 7);
            structure_density::density_section(
                ui,
                analytics,
                analytics_sim,
                sim,
                lang,
                cache,
                selection,
                &mut action,
            );
            jump_anchor(ui, analytics_sim, MATERIALS_SECTION as u8);
            super::materials_tab::materials_section(
                ui,
                analytics_sim,
                sim,
                chrome,
                cache,
                selection,
                &mut action,
            );
            #[cfg(test)]
            ui.ctx().data_mut(|data| {
                data.insert_temp(
                    egui::Id::unique("analytics_layout_bounds"),
                    (ui.min_rect(), ui.clip_rect()),
                )
            });
        });

    action
}
