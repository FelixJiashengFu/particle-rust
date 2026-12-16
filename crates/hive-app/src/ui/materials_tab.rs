use egui::{DragValue, RichText, Ui};
use egui_plot::{Legend, Line, Plot};
use hive_analytics::MaterialMorphology;
use hive_core::SpeciesSpec;

use super::analytics_tab::{
    apply_distribution_slider_response, axis_selectable_label, brush_status_row, draw_brush_band,
    read_horizontal_brush, section_header_with_csv, AnalyticsAction, AnalyticsCache, BrushBarSpec,
    BrushKind, DistributionTarget,
};
use super::glass;
use super::i18n::UiLang;
use super::math::{formula, formula_styled_focusable};
use super::theme::{
    accent, amber, amber_dim, card_frame, labeled_combo_box, labeled_selectable, pill_badge,
    plot_series, rose, text_muted,
};
use crate::app_state::{ActivePlotBrush, AnalyticsSimState, SimConfigState, UiChromeState};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::i18n::Msg;

const AXES: [&str; 3] = ["x", "y", "z"];
const MATERIALS_BRUSH_PLOT_ID: u8 = 3;

pub(super) fn materials_section(
    ui: &mut Ui,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    chrome: &mut UiChromeState,
    cache: &AnalyticsCache,
    selection: SelectionCounts,
    action: &mut AnalyticsAction,
) {
    let lang = chrome.lang;
    let current_options = analytics_sim.materials;
    let matching = cache
        .materials
        .as_ref()
        .filter(|r| r.options == current_options);
    if section_header_with_csv(
        ui,
        lang.tr(Msg::N8MaterialMorphology),
        None,
        matching.is_some(),
        lang,
    ) {
        *action = AnalyticsAction::SaveMaterialsCsv;
    }
    materials_controls(ui, analytics_sim, sim, lang, cache, action);
    if let Some(err) = &cache.materials_error {
        let err_resp = ui.colored_label(rose(), err);
        glass::a11y_live_region(&err_resp, true, err);
    }
    let Some(result) = cache.materials.as_ref() else {
        ui.weak(lang.tr(Msg::ChooseTwoSpeciesForContactsAndInterfaces));
        return;
    };
    materials_summary_card(ui, lang, result, result.options != analytics_sim.materials);
    if matching.is_some() {
        if let Some(mixing) = &cache.mixing {
            mixing_card(ui, chrome, result, mixing);
        }
    }
    composition_profile(ui, lang, analytics_sim, result, selection);
}

fn materials_controls(
    ui: &mut Ui,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    lang: UiLang,
    cache: &AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    let config = sim.effective_config();
    ui.horizontal_wrapped(|ui| {
        let changed_a = species_picker(
            ui,
            "A",
            &mut analytics_sim.materials.species_a,
            &config.particles,
        );
        let changed_b = species_picker(
            ui,
            "B",
            &mut analytics_sim.materials.species_b,
            &config.particles,
        );
        if changed_a || changed_b {
            *action = AnalyticsAction::RefreshDistribution {
                target: DistributionTarget::Materials,
                debounced: false,
            };
        }
    });
    ui.horizontal_wrapped(|ui| {
        let label = ui.label(lang.tr(Msg::ContactCutoff));
        let resp = ui
            .add(
                DragValue::new(&mut analytics_sim.materials.cutoff)
                    .speed(0.05)
                    .range(0.05..=200.0),
            )
            .labelled_by(label.id);
        apply_distribution_slider_response(&resp, DistributionTarget::Materials, action);
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(lang.tr(Msg::ProfileAxis));
        let old_axis = analytics_sim.materials.axis;
        for (i, axis) in AXES
            .iter()
            .enumerate()
            .take(if config.simulation.three_dimensions {
                3
            } else {
                2
            })
        {
            let axis_label =
                axis_selectable_label(lang, Msg::N8MaterialMorphology, Msg::ProfileAxis, axis);
            if labeled_selectable(ui, analytics_sim.materials.axis == i, *axis, &axis_label)
                .clicked()
                && analytics_sim.materials.axis != i
            {
                analytics_sim.materials.axis = i;
                if matches!(
                    analytics_sim.active_brush,
                    Some(ActivePlotBrush::Density { axis, .. })
                        if axis == old_axis && axis != analytics_sim.density_axis
                ) {
                    analytics_sim.active_brush = None;
                }
                *action = AnalyticsAction::RefreshDistribution {
                    target: DistributionTarget::Materials,
                    debounced: false,
                };
            }
        }
        let label = ui.label(lang.tr(Msg::Slabs));
        let resp = ui
            .add(DragValue::new(&mut analytics_sim.materials.bins).range(2..=400))
            .labelled_by(label.id);
        apply_distribution_slider_response(&resp, DistributionTarget::Materials, action);
    });
    let computing_status = if cache.materials_pending.is_some() {
        lang.tr(Msg::Computing)
    } else {
        ""
    };
    glass::a11y_live_status(
        ui,
        ui.make_persistent_id("materials_computing_status"),
        computing_status,
    );
    if ui
        .add_enabled(
            cache.materials_pending.is_none(),
            egui::Button::new(if cache.materials_pending.is_some() {
                lang.tr(Msg::Computing)
            } else {
                lang.tr(Msg::AnalyzeLatestSnapshot)
            }),
        )
        .clicked()
    {
        *action = AnalyticsAction::ComputeMaterials;
    }
}

fn materials_summary_card(ui: &mut Ui, lang: UiLang, result: &MaterialMorphology, is_stale: bool) {
    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        ui.label(
            RichText::new(format!(
                "{} {}   ·   A = {} ({})   ·   B = {} ({})",
                lang.tr(Msg::SampleStep),
                result.step,
                result.species_a_name,
                result.count_a,
                result.species_b_name,
                result.count_b
            ))
            .small()
            .color(text_muted()),
        );
        if is_stale {
            let stale_text = lang.tr(Msg::StaleUpdating);
            let badge_resp = pill_badge(ui, stale_text, amber(), amber_dim());
            glass::a11y_live_region(&badge_resp, false, stale_text);
        }
    });
    card_frame(false).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.tr(Msg::ContactPairs));
            formula(ui, &format!("n={}", result.pair_count));
        });
        ui.label(lang.tr(Msg::MeanCoordination));
        ui.horizontal_wrapped(|ui| {
            let value = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |z| format!("{z:.3}"));
            let z_ab = formula_styled_focusable(
                ui,
                &format!("Z_{{AB}}={}", value(result.coordination_a)),
                15.0,
                accent(),
            );
            glass::accessible_popover_text(ui, &z_ab, lang.tr(Msg::BNeighborsPerAParticle));
            if result.options.species_a != result.options.species_b {
                let z_ba = formula_styled_focusable(
                    ui,
                    &format!("Z_{{BA}}={}", value(result.coordination_b)),
                    15.0,
                    accent(),
                );
                glass::accessible_popover_text(ui, &z_ba, lang.tr(Msg::ANeighborsPerBParticle));
            }
        });
        if let (Some(n), Some(largest)) = (result.aggregate_count, result.largest_aggregate) {
            ui.label(format!(
                "{}  {n}     {}  {largest}",
                lang.tr(Msg::Aggregates),
                lang.tr(Msg::LargestAggregateSize)
            ));
            ui.weak(lang.tr(Msg::EachIsolatedParticleCountsAsOneAggregate));
        }
        if result.options.species_a != result.options.species_b {
            ui.horizontal_wrapped(|ui| {
                ui.label(lang.tr(Msg::ProfileOverlap));
                if let Some(value) = result.overlap {
                    let overlap_resp =
                        formula_styled_focusable(ui, &format!("O={value:.3}"), 15.0, accent());
                    glass::accessible_popover(ui, &overlap_resp, |ui| {
                        formula(ui, r"O=\sum_i \mathrm{min}(p_{A,i},p_{B,i})");
                    });
                } else {
                    ui.label("—");
                }
            });
            ui.weak(lang.tr(Msg::N0MeansNoSharedSlabs1MeansIdentical));
        }
    });
}

fn mixing_card(
    ui: &mut Ui,
    chrome: &mut UiChromeState,
    material: &MaterialMorphology,
    measurement: &crate::analytics_worker::MixingResult,
) {
    let lang = chrome.lang;
    let readout = match measurement {
        Ok(r) if r.frame.step == material.step => r,
        Ok(_) => return,
        Err(reason) => {
            ui.weak(format!("{} · {reason}", lang.tr(Msg::MixingUnavailable)));
            return;
        }
    };
    let frame = &readout.frame;
    let pct = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |n| format!("{:.2}%", 100. * n));
    let ratio = |v: Option<f64>| v.map_or_else(|| "—".to_owned(), |n| format!("{n:.3}×"));
    let a = material.options.species_a;
    let b = material.options.species_b;
    let pair = frame
        .pairs
        .iter()
        .find(|p| (p.a, p.b) == (a.min(b), a.max(b)));
    ui.add_space(4.);
    card_frame(false).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(lang.tr(Msg::MixingAllSpecies));
            ui.small(format!(
                "r < {} · {} {}",
                material.options.cutoff,
                frame.contacts,
                lang.tr(Msg::ContactPairs)
            ));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.tr(Msg::MixingUnlike));
            ui.label(
                RichText::new(pct(frame.unlike_fraction))
                    .strong()
                    .color(accent()),
            );
            ui.label(format!(
                "{}  {}",
                lang.tr(Msg::MixingRandom),
                pct(frame.random_unlike)
            ));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "{}  {}",
                lang.tr(Msg::MixingRelative),
                ratio(frame.mixing_ratio)
            ));
            ui.label(format!(
                "{}  {}",
                lang.tr(Msg::MixingLargest),
                frame.largest_domain
            ));
        });
        if let Some(pair) = pair {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!(
                    "{} · {}–{}  {}",
                    lang.tr(Msg::MixingEnrichment),
                    material.species_a_name,
                    material.species_b_name,
                    ratio(pair.enrichment)
                ));
            });
        }
        ui.small(lang.tr(Msg::MixingHint));
        if ui.button(lang.tr(Msg::MixingCopyPairs)).clicked() {
            let mut csv = Vec::new();
            if crate::trajectory::mixing::pair_csv(
                &mut csv,
                &readout.names,
                f64::from(material.options.cutoff),
                frame,
                true,
            )
            .is_ok()
            {
                ui.ctx()
                    .copy_text(String::from_utf8_lossy(&csv).into_owned());
                chrome.notify(
                    lang.tr(Msg::MixingCopied),
                    crate::ui::toasts::ToastKind::Success,
                );
            }
        }
    });
}

fn species_picker(
    ui: &mut Ui,
    label: &'static str,
    choice: &mut usize,
    species: &[SpeciesSpec],
) -> bool {
    let before = *choice;
    let selected = species.get(*choice).map_or("—", |sp| sp.name.as_str());
    labeled_combo_box(
        ui,
        label,
        ("material_species", label),
        selected,
        Some(78.0),
        |ui| {
            for (index, entry) in species.iter().enumerate() {
                ui.selectable_value(choice, index, &entry.name);
            }
        },
    );
    *choice != before
}

fn composition_profile(
    ui: &mut Ui,
    lang: UiLang,
    analytics_sim: &mut AnalyticsSimState,
    result: &MaterialMorphology,
    selection: SelectionCounts,
) {
    let cur_axis = result.options.axis;
    let axis = AXES[cur_axis];
    let axis_name = match cur_axis {
        0 => "X",
        1 => "Y",
        _ => "Z",
    };
    let active_mat_brush = match analytics_sim.active_brush {
        Some(ActivePlotBrush::Density { axis, min, max }) if axis == cur_axis => {
            Some((min as f64, max as f64))
        }
        _ => None,
    };
    brush_status_row(
        ui,
        lang,
        BrushBarSpec {
            id_salt: "materials_brush",
            kind: BrushKind::Density { axis: cur_axis },
            active_label: active_mat_brush.map(|(lo, hi)| format!("{axis_name} {lo:.1}–{hi:.1}")),
            matched_count: active_mat_brush.map(|_| (selection.brushed, selection.total)),
        },
        &mut analytics_sim.materials_brush_draft,
        &mut analytics_sim.active_brush,
    );
    let bin_half_w = if !result.bins_a.is_empty() {
        (result.axis_length / result.bins_a.len() as f64) * 0.5
    } else {
        0.5
    };
    let resp = Plot::new("materials_composition")
        .height(145.0)
        .allow_drag(false)
        .legend(Legend::default())
        .x_axis_label(format!("{} ({axis})", lang.tr(Msg::Position)))
        .y_axis_label(lang.tr(Msg::ParticleFraction))
        .include_y(0.0)
        .show(ui, |plot| {
            let series = [
                (
                    &result.species_a_name,
                    &result.bins_a,
                    result.count_a,
                    plot_series(0),
                ),
                (
                    &result.species_b_name,
                    &result.bins_b,
                    result.count_b,
                    plot_series(1),
                ),
            ];
            let series_count = if result.options.species_a == result.options.species_b {
                1
            } else {
                2
            };
            for (name, bins, total, color) in series.into_iter().take(series_count) {
                if total == 0 || bins.is_empty() {
                    continue;
                }
                let width = result.axis_length / bins.len() as f64;
                let points = bins
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &n)| {
                        let left = result.axis_min + i as f64 * width;
                        let p = n as f64 / total as f64;
                        [[left, p], [left + width, p]]
                    })
                    .collect::<Vec<_>>();
                plot.line(
                    Line::new(name.as_str(), points)
                        .allow_band(false)
                        .color(color),
                );
            }
            if let Some((lo, hi)) = active_mat_brush {
                draw_brush_band(plot, lo, hi);
            }
        });
    if let Some((lo, hi)) = read_horizontal_brush(
        &resp,
        MATERIALS_BRUSH_PLOT_ID,
        &mut analytics_sim.brush_drag_anchor,
        bin_half_w,
    ) {
        analytics_sim.materials_brush_draft = (lo, hi);
        analytics_sim.active_brush = Some(ActivePlotBrush::Density {
            axis: cur_axis,
            min: lo as f32,
            max: hi as f32,
        });
    }
}

#[cfg(test)]
mod tests;
