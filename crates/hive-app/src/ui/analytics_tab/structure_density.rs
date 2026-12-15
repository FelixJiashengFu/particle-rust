use egui::{RichText, Slider, Ui};
use egui_plot::{Legend, Line, Plot, PlotPoints, Points};
use hive_analytics::DensityProfile;

use crate::app_state::{ActivePlotBrush, StudioState};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    accent, amber, amber_dim, emerald, emerald_dim, labeled_selectable, labeled_slider, pill_badge,
    plot_series, strong, text_muted, text_secondary,
};

use super::brush::{
    brush_status_row, draw_brush_band, read_horizontal_brush, BrushBarSpec, BrushKind,
};
use super::cache::AnalyticsCache;
use super::{
    apply_distribution_slider_response, axis_selectable_label, heavy_analytics_notice_slot,
    heavy_analytics_paused, section_header_with_csv, AnalyticsAction, DistributionTarget,
};

/// `S(q)` from `g(r)`, with its main peak.
pub(super) fn structure_section(
    ui: &mut Ui,
    state: &StudioState,
    cache: &AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    let lang = state.chrome.lang;
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N6StaticStructureFactor),
        Some("S(q)"),
        cache.structure.is_some(),
        lang,
    ) {
        *action = AnalyticsAction::SaveStructureFactorCsv;
    }
    heavy_analytics_notice_slot(
        ui,
        heavy_analytics_paused(cache.n_particles),
        lang,
        Msg::StructureFactor2,
        Msg::RefreshItInTheRadialDistributionSection,
    );
    let Some(sq) = &cache.structure else {
        if !heavy_analytics_paused(cache.n_particles) {
            ui.label(
                RichText::new(lang.tr(Msg::WaitingForTheRadialDistribution))
                    .size(11.0)
                    .color(text_muted()),
            );
        }
        return;
    };
    if let Some((q, s)) = sq.peak {
        let peak_label = format!(
            "q* = {q:.3}, S(q*) = {s:.2}, 2π/q* = {:.3}",
            2.0 * std::f64::consts::PI / q
        );
        crate::ui::glass::focusable_popover_group(
            ui,
            "structure_factor_peak",
            &peak_label,
            |ui| {
                for expression in [
                    format!("q^* = {q:.3}"),
                    format!("S(q^*) = {s:.2}"),
                    format!(
                        r"\frac{{2π}}{{q^*}} = {:.3}",
                        2.0 * std::f64::consts::PI / q
                    ),
                ] {
                    formula_styled(ui, &expression, 13.0, text_secondary());
                }
            },
            |ui| {
                ui.label(lang.tr(Msg::LorchWindowedFourierTransformHansenVerlet));
                formula(ui, "S(q^*) ≈ 2.8");
            },
        );
    }
    let pts: Vec<[f64; 2]> = sq.q.iter().zip(&sq.s).map(|(&q, &s)| [q, s]).collect();
    let peak = sq.peak;
    Plot::new("sq_plot")
        .height(120.0)
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new(lang.tr(Msg::StructureFactor), PlotPoints::new(pts))
                    .color(accent())
                    .width(1.8),
            );
            if let Some((q, s)) = peak {
                plot_ui.points(
                    Points::new(lang.tr(Msg::MainPeak), vec![[q, s]])
                        .radius(4.0)
                        .color(amber()),
                );
            }
        });
}

/// Slab densities along an axis, per species, and how segregated the species are.
pub(super) fn density_section(
    ui: &mut Ui,
    state: &mut StudioState,
    cache: &AnalyticsCache,
    selection: SelectionCounts,
    action: &mut AnalyticsAction,
) {
    let lang = state.chrome.lang;
    let is_3d = state.sim.effective_config.simulation.three_dimensions;
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N7DensityProfile),
        Some(match state.analytics_sim.density_axis {
            1 => "ρ(y)",
            2 => "ρ(z)",
            _ => "ρ(x)",
        }),
        cache.density.is_some(),
        lang,
    ) {
        *action = AnalyticsAction::SaveDensityProfileCsv;
    }
    density_controls(ui, state, is_3d, action);
    let Some(d) = &cache.density else {
        ui.label(
            RichText::new(lang.tr(Msg::WaitingForDensityProfile))
                .size(11.0)
                .color(text_muted()),
        );
        return;
    };
    density_segregation_row(ui, lang, d);
    density_plot(ui, state, d, selection);
}

fn density_controls(
    ui: &mut Ui,
    state: &mut StudioState,
    is_3d: bool,
    action: &mut AnalyticsAction,
) {
    let lang = state.chrome.lang;
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::Axis))
                .size(11.5)
                .color(text_secondary()),
        );
        let axes: &[&str] = if is_3d { &["x", "y", "z"] } else { &["x", "y"] };
        for (k, name) in axes.iter().enumerate() {
            let axis_label = axis_selectable_label(lang, Msg::N7DensityProfile, Msg::Axis, name);
            if labeled_selectable(
                ui,
                state.analytics_sim.density_axis == k,
                *name,
                &axis_label,
            )
            .clicked()
                && state.analytics_sim.density_axis != k
            {
                let old_axis = state.analytics_sim.density_axis;
                state.analytics_sim.density_axis = k;
                if matches!(
                    state.analytics_sim.active_brush,
                    Some(ActivePlotBrush::Density { axis, .. })
                        if axis == old_axis && axis != state.analytics_sim.materials.axis
                ) {
                    state.analytics_sim.active_brush = None;
                }
                *action = AnalyticsAction::RefreshDistribution {
                    target: DistributionTarget::Density,
                    debounced: false,
                };
            }
        }
    });
    ui.vertical(|ui| {
        let mut bins = state.analytics.density_bins as u32;
        let resp = labeled_slider(ui, lang.tr(Msg::SlabsUnit), Slider::new(&mut bins, 8..=120));
        if resp.changed() {
            state.analytics.density_bins = bins as usize;
        }
        apply_distribution_slider_response(&resp, DistributionTarget::Density, action);
    });
}

fn density_segregation_row(ui: &mut Ui, lang: UiLang, d: &DensityProfile) {
    if d.per_species.len() <= 1 {
        return;
    }
    let seg = d.segregation;
    let (fg, bg) = if seg > 0.5 {
        (amber(), amber_dim())
    } else {
        (emerald(), emerald_dim())
    };
    ui.horizontal_wrapped(|ui| {
        pill_badge(
            ui,
            &match lang {
                UiLang::Zh => format!("分离度 {seg:.2}"),
                UiLang::En => format!("segregation {seg:.2}"),
                UiLang::Fr => format!("ségrégation {seg:.2}"),
                UiLang::De => format!("Entmischung {seg:.2}"),
                UiLang::Uk => format!("Розділення {seg:.2}"),
            },
            fg,
            bg,
        );
        ui.label(
            RichText::new(lang.tr(Msg::N0Mixed1FullySeparated))
                .size(10.5)
                .color(text_muted()),
        );
    });
}

fn density_plot(
    ui: &mut Ui,
    state: &mut StudioState,
    d: &DensityProfile,
    selection: SelectionCounts,
) {
    let lang = state.chrome.lang;
    let total: Vec<[f64; 2]> = d
        .centers
        .iter()
        .zip(&d.total)
        .map(|(&x, &y)| [x, y])
        .collect();
    let species: Vec<(String, Vec<[f64; 2]>)> = d
        .per_species
        .iter()
        .map(|(name, v)| {
            (
                name.clone(),
                d.centers.iter().zip(v).map(|(&x, &y)| [x, y]).collect(),
            )
        })
        .collect();
    let cur_axis = state.analytics_sim.density_axis;
    let active_dens_brush = match state.analytics_sim.active_brush {
        Some(ActivePlotBrush::Density { axis, min, max }) if axis == cur_axis => {
            Some((min as f64, max as f64))
        }
        _ => None,
    };
    let axis_name = match cur_axis {
        0 => "X",
        1 => "Y",
        _ => "Z",
    };
    brush_status_row(
        ui,
        lang,
        BrushBarSpec {
            id_salt: "density_brush",
            kind: BrushKind::Density { axis: cur_axis },
            active_label: active_dens_brush.map(|(lo, hi)| format!("{axis_name} {lo:.1}–{hi:.1}")),
            matched_count: active_dens_brush.map(|_| (selection.brushed, selection.total)),
        },
        &mut state.analytics_sim.density_brush_draft,
        &mut state.analytics_sim.active_brush,
    );
    let bin_half_w = if d.centers.len() >= 2 {
        (d.centers[1] - d.centers[0]).abs() * 0.5
    } else {
        0.5
    };
    let resp = Plot::new("density_plot")
        .height(125.0)
        .allow_drag(false)
        .legend(Legend::default())
        .include_y(0.0)
        .show(ui, |plot_ui| {
            plot_ui.line(
                Line::new(lang.tr(Msg::TotalDensity), PlotPoints::new(total))
                    .color(strong())
                    .width(1.8),
            );
            if species.len() > 1 {
                for (i, (name, pts)) in species.into_iter().enumerate() {
                    plot_ui.line(Line::new(name, PlotPoints::new(pts)).color(plot_series(i)));
                }
            }
            if let Some((lo, hi)) = active_dens_brush {
                draw_brush_band(plot_ui, lo, hi);
            }
        });
    if let Some((lo, hi)) = read_horizontal_brush(
        &resp,
        2,
        &mut state.analytics_sim.brush_drag_anchor,
        bin_half_w,
    ) {
        state.analytics_sim.density_brush_draft = (lo, hi);
        state.analytics_sim.active_brush = Some(ActivePlotBrush::Density {
            axis: cur_axis,
            min: lo as f32,
            max: hi as f32,
        });
    }
}
