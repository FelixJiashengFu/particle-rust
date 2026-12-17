use egui::{ComboBox, DragValue, RichText, Slider, Ui};
use hive_analytics::ClusterResult;
use hive_gpu::ScalarFilterMode;

use super::{legend, LegendRange, VisualsTabCtx};
use crate::app_state::{SimConfigState, VisualFilterState};
use crate::choices::ColorModeChoice;
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::glass;
use crate::ui::i18n::{color_mode_label, Msg, UiLang};
use crate::ui::theme::{
    amber, amber_dim, compact_button, labeled_row, pill_badge, text_muted, text_secondary,
};

pub(super) fn active_filter_count(sim: &SimConfigState, filters: &VisualFilterState) -> usize {
    let n_species = sim.effective_config().particles.len().min(64);
    let all_species_mask = if n_species == 64 {
        u64::MAX
    } else {
        (1u64 << n_species) - 1
    };
    let species_hidden = (filters.species_visibility_mask & all_species_mask) != all_species_mask;
    let is_3d = sim.effective_config().simulation.three_dimensions;
    let slab_axes = filters.slab_axis_mask(is_3d).count_ones() as usize;
    usize::from(species_hidden)
        + usize::from(filters.hide_cluster_noise)
        + usize::from(filters.isolate_cluster_id.is_some())
        + usize::from(filters.scalar_filter_mode != ScalarFilterMode::Off)
        + slab_axes
}

pub(super) fn filters_section(
    ui: &mut Ui,
    lang: UiLang,
    color_mode: ColorModeChoice,
    filters: &mut VisualFilterState,
    ctx: VisualsTabCtx<'_>,
) {
    let selection = ctx.selection;
    let active_count = active_filter_count(ctx.sim, filters);
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::Filters).to_uppercase())
                .size(10.5)
                .strong()
                .extra_letter_spacing(0.6)
                .color(text_muted()),
        );
        if active_count > 0 {
            let badge = match lang {
                UiLang::Zh => format!("{active_count} 项生效"),
                UiLang::Uk => format!("Активно: {active_count}"),
                UiLang::En => format!("{active_count} active"),
                UiLang::Fr => format!("Actifs : {active_count}"),
                UiLang::De => format!("{active_count} aktiv"),
            };
            pill_badge(ui, &badge, amber(), amber_dim());
            if selection.total > 0 {
                ui.label(
                    RichText::new(format!("{} / {}", selection.visible, selection.total))
                        .size(11.0)
                        .monospace()
                        .color(text_secondary()),
                );
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if compact_button(ui, lang.tr(Msg::ResetAll)).clicked() {
                    let is_3d = ctx.sim.effective_config().simulation.three_dimensions;
                    let box_arr = ctx.sim.effective_config().simulation.size.as_array(is_3d);
                    let extents = [
                        box_arr[0].max(1.0),
                        box_arr[1].max(1.0),
                        box_arr[2].max(1.0),
                    ];
                    filters.species_visibility_mask = u64::MAX;
                    filters.hide_cluster_noise = false;
                    filters.isolate_cluster_id = None;
                    filters.scalar_filter_mode = ScalarFilterMode::Off;
                    filters.reset_slab(extents);
                }
            });
        }
    });
    ui.add_space(2.0);
    legend::species_legend(ui, lang, &ctx.sim.effective_config().particles, filters);
    ui.add_space(4.0);
    cluster_filter_controls(ui, lang, filters, ctx.clusters);
    ui.add_space(4.0);
    scalar_filter_controls(ui, lang, color_mode, filters, ctx.legend);
}

fn cluster_filter_controls(
    ui: &mut Ui,
    lang: UiLang,
    filters: &mut VisualFilterState,
    clusters: Option<&ClusterResult>,
) {
    ui.checkbox(&mut filters.hide_cluster_noise, lang.tr(Msg::HideNoise))
        .on_hover_text(lang.tr(Msg::HideUnclusteredDbscanNoiseParticlesAnd));
    let mut iso_on = filters.isolate_cluster_id.is_some();
    let max_cid = clusters
        .map(|cl| cl.num_clusters.saturating_sub(1) as u32)
        .unwrap_or(100_000);
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut iso_on, lang.tr(Msg::IsolateCluster))
            .changed()
        {
            filters.isolate_cluster_id = iso_on.then_some(0);
        }
        if let Some(cid) = &mut filters.isolate_cluster_id {
            if clusters.is_some() {
                *cid = (*cid).min(max_cid);
            }
            ui.label(RichText::new("#").size(12.0).color(text_secondary()));
            let resp = ui.add(DragValue::new(cid).speed(0.2).range(0..=max_cid));
            glass::a11y_name(&resp, format!("{} #", lang.tr(Msg::IsolateCluster)));
        }
    });
    if filters.hide_cluster_noise || filters.isolate_cluster_id.is_some() {
        let hint = match clusters {
            None => Some(lang.tr(Msg::DbscanComputing)),
            Some(cl) if cl.num_clusters == 0 => Some(lang.tr(Msg::DbscanEmpty)),
            Some(_) => None,
        };
        if let Some(text) = hint {
            ui.label(RichText::new(text).size(11.0).color(text_muted()));
        }
    }
}

fn scalar_filter_controls(
    ui: &mut Ui,
    lang: UiLang,
    color_mode: ColorModeChoice,
    filters: &mut VisualFilterState,
    legend: LegendRange,
) {
    let mut filter_on = filters.scalar_filter_mode != ScalarFilterMode::Off;
    ui.horizontal_wrapped(|ui| {
        if ui
            .checkbox(&mut filter_on, lang.tr(Msg::FilterOutsideRange))
            .on_hover_text(lang.tr(Msg::HideOrDimParticlesWhoseScalarValueFalls))
            .changed()
        {
            filters.scalar_filter_mode = if filter_on {
                if ColorModeChoice::SCALAR_MODES.contains(&color_mode) {
                    filters.scalar_filter_metric = color_mode;
                    if let LegendRange::Auto(lo, hi) | LegendRange::Locked(lo, hi) = legend {
                        if lo.is_finite() && hi.is_finite() && hi > lo {
                            filters.scalar_filter_min = lo;
                            filters.scalar_filter_max = hi;
                        }
                    }
                }
                ScalarFilterMode::Hide
            } else {
                ScalarFilterMode::Off
            };
        }
        if filter_on {
            ui.selectable_value(
                &mut filters.scalar_filter_mode,
                ScalarFilterMode::Hide,
                lang.tr(Msg::Hide),
            );
            ui.selectable_value(
                &mut filters.scalar_filter_mode,
                ScalarFilterMode::Dim,
                lang.tr(Msg::Dim),
            );
        }
    });
    if filter_on {
        labeled_row(ui, lang.tr(Msg::ScalarFilterMetric), |ui, label_id| {
            ComboBox::from_id_salt("vis_scalar_filter_metric")
                .selected_text(color_mode_label(lang, filters.scalar_filter_metric))
                .width(160.0)
                .show_ui(ui, |ui| {
                    for mode in ColorModeChoice::SCALAR_MODES {
                        ui.selectable_value(
                            &mut filters.scalar_filter_metric,
                            mode,
                            color_mode_label(lang, mode),
                        );
                    }
                })
                .response
                .labelled_by(label_id);
        });
        ui.horizontal(|ui| {
            let speed = ((filters.scalar_filter_max - filters.scalar_filter_min).abs() * 0.005)
                .max(1e-4) as f64;
            let min_label = ui.label(RichText::new(lang.tr(Msg::StatMin)).size(12.0));
            ui.add(DragValue::new(&mut filters.scalar_filter_min).speed(speed))
                .labelled_by(min_label.id);
            let max_label = ui.label(RichText::new(lang.tr(Msg::StatMax)).size(12.0));
            ui.add(DragValue::new(&mut filters.scalar_filter_max).speed(speed))
                .labelled_by(max_label.id);
        });
        if filters.scalar_filter_max <= filters.scalar_filter_min {
            filters.scalar_filter_max = filters.scalar_filter_min + 1e-3;
        }
    }
}

/// Axis-aligned X/Y/Z slab slice controls under `Viewport & camera`.
pub(super) fn slab_slice_section(
    ui: &mut Ui,
    lang: UiLang,
    filters: &mut VisualFilterState,
    sim: &SimConfigState,
    selection: SelectionCounts,
) {
    let is_3d = sim.effective_config().simulation.three_dimensions;
    let box_arr = sim.effective_config().simulation.size.as_array(is_3d);
    let extents = [
        box_arr[0].max(1.0),
        box_arr[1].max(1.0),
        box_arr[2].max(1.0),
    ];

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::SliceSlab))
                .size(11.0)
                .strong()
                .color(text_secondary()),
        );
        if filters.slab_axis_mask(is_3d) != 0 {
            if selection.total > 0 {
                ui.label(
                    RichText::new(format!("{} / {}", selection.visible, selection.total))
                        .size(11.0)
                        .monospace()
                        .color(text_secondary()),
                );
            }
            if compact_button(ui, lang.tr(Msg::ResetSlab)).clicked() {
                filters.reset_slab(extents);
            }
        }
    });

    let axes: &[(usize, &str)] = if is_3d {
        &[(0, "X"), (1, "Y"), (2, "Z")]
    } else {
        &[(0, "X"), (1, "Y")]
    };
    for &(axis, name) in axes {
        let max_ext = extents[axis];
        let mut enabled = filters.slab_enabled[axis];
        if ui
            .checkbox(&mut enabled, format!("{} {}", name, lang.tr(Msg::Slab)))
            .changed()
        {
            filters.slab_enabled[axis] = enabled;
            if enabled {
                filters.slab_min[axis] = filters.slab_min[axis].clamp(0.0, max_ext);
                filters.slab_max[axis] = filters.slab_max[axis].clamp(0.0, max_ext);
                if filters.slab_max[axis] <= filters.slab_min[axis] {
                    filters.slab_min[axis] = 0.0;
                    filters.slab_max[axis] = max_ext;
                }
            }
        }
        if filters.slab_enabled[axis] {
            let lo = &mut filters.slab_min[axis];
            let hi = &mut filters.slab_max[axis];
            *lo = lo.clamp(0.0, max_ext);
            *hi = hi.clamp(0.0, max_ext);
            labeled_row(
                ui,
                &format!("{name} {}", lang.tr(Msg::RangeMin)),
                |ui, label_id| {
                    if ui
                        .add(Slider::new(lo, 0.0..=max_ext))
                        .labelled_by(label_id)
                        .changed()
                        && *lo > *hi
                    {
                        *hi = *lo;
                    }
                },
            );
            labeled_row(
                ui,
                &format!("{name} {}", lang.tr(Msg::RangeMax)),
                |ui, label_id| {
                    if ui
                        .add(Slider::new(hi, 0.0..=max_ext))
                        .labelled_by(label_id)
                        .changed()
                        && *hi < *lo
                    {
                        *lo = *hi;
                    }
                },
            );
        }
    }
}
