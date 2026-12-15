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
use crate::ui::i18n::Msg;

const AXES: [&str; 3] = ["x", "y", "z"];
const MATERIALS_BRUSH_PLOT_ID: u8 = 3;

pub(super) fn materials_section(
    ui: &mut Ui,
    analytics_sim: &mut AnalyticsSimState,
    sim: &SimConfigState,
    chrome: &mut UiChromeState,
    cache: &AnalyticsCache,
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
    composition_profile(ui, lang, analytics_sim, result);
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
mod tests {
    use super::*;
    use crate::app_state::StudioState;
    use crate::ui::analytics_tab::{show_analytics_tab, AnalyticsCache};
    use crate::ui::i18n::UiLang;
    use hive_analytics::materials_morphology;
    use hive_core::{find_preset, CpuSimulation};

    #[test]
    fn materials_section_keeps_stale_plot_visible_and_inline_with_other_sections() {
        let preset = find_preset("18_oled_host_guest").expect("oled preset");
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::En,
        )
        .expect("studio state");
        let mut cfg = state.sim.effective_config().clone();
        cfg.simulation.count = 32;
        let sim = CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();

        let mut cache = AnalyticsCache::new();
        let initial_opts = state.analytics_sim.materials;
        cache.materials = Some(materials_morphology(&snap, initial_opts).expect("materials"));

        // Edit cutoff so cached result becomes stale; section 8 must keep the previous result visible.
        state.analytics_sim.materials.cutoff += 0.5;
        state.analytics_sim.jump_to = Some(8);

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = show_analytics_tab(
                    ui,
                    &mut state.analytics,
                    &mut state.analytics_sim,
                    &state.sim,
                    &mut state.chrome,
                    &mut cache,
                );
            });
        });
        out.textures_delta.clear();

        // Jump anchor was consumed inside the unified analytics ScrollArea.
        assert_eq!(state.analytics_sim.jump_to, None);
        assert!(cache.materials.is_some());
    }

    #[test]
    fn materials_brush_is_preserved_across_analytics_tab_render() {
        let preset = find_preset("18_oled_host_guest").expect("oled preset");
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::En,
        )
        .expect("studio state");
        let mut cfg = state.sim.effective_config().clone();
        cfg.simulation.count = 32;
        let sim = CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();

        let mut cache = AnalyticsCache::new();
        cache.set_density(&snap, 0, 20);
        cache.materials =
            Some(materials_morphology(&snap, state.analytics_sim.materials).expect("materials"));

        // Materials uses axis 1 (Y) while density_section uses axis 0 (X); brushing on Y must survive.
        state.analytics_sim.density_axis = 0;
        state.analytics_sim.materials.axis = 1;
        state.analytics_sim.active_brush = Some(ActivePlotBrush::Density {
            axis: 1,
            min: 2.0,
            max: 6.0,
        });

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = show_analytics_tab(
                    ui,
                    &mut state.analytics,
                    &mut state.analytics_sim,
                    &state.sim,
                    &mut state.chrome,
                    &mut cache,
                );
            });
        });
        out.textures_delta.clear();

        assert_eq!(
            state.analytics_sim.active_brush,
            Some(ActivePlotBrush::Density {
                axis: 1,
                min: 2.0,
                max: 6.0,
            })
        );
    }

    #[test]
    fn species_pickers_and_materials_error_emit_accesskit_metadata() {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
        let mut cache = AnalyticsCache::default();
        cache.materials_error = Some("No snapshot available".to_string());
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let mut action = AnalyticsAction::None;
        let mut out = ctx.run_ui(Default::default(), |ui| {
            materials_section(
                ui,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                &mut action,
            );
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let combos: Vec<_> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::ComboBox)
            .collect();
        assert_eq!(combos.len(), 2, "expected A and B species ComboBoxes");
        let mut combo_labels: Vec<_> = combos
            .iter()
            .filter_map(|(_, n)| {
                n.labelled_by().iter().find_map(|id| {
                    update
                        .nodes
                        .iter()
                        .find(|(nid, _)| nid == id)
                        .and_then(|(_, l)| l.value().or_else(|| l.label()))
                        .map(ToOwned::to_owned)
                })
            })
            .collect();
        combo_labels.sort();
        assert_eq!(combo_labels, vec!["A".to_string(), "B".to_string()]);

        let (_, alert_node) = update
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Alert)
            .expect("materials_error alert live region");
        assert_eq!(alert_node.live(), Some(egui::accesskit::Live::Assertive));
        assert!(alert_node.is_live_atomic());
        assert_eq!(alert_node.label(), Some("No snapshot available"));
    }
}

#[cfg(test)]
mod interaction_tests {
    use super::*;
    use crate::app_state::StudioState;

    fn test_state() -> StudioState {
        let yaml = r#"
simulation:
  size: { width: 20, height: 20, depth: 20 }
  threeDimensions: true
particles:
  Host:
    count: 10
    mass: 1.0
    radius: 0.5
  Guest:
    count: 10
    mass: 1.0
    radius: 0.5
  Solvent:
    count: 10
    mass: 1.0
    radius: 0.5
"#;
        StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap()
    }

    fn run_materials_frame(
        ctx: &egui::Context,
        analytics_sim: &mut AnalyticsSimState,
        sim: &SimConfigState,
        chrome: &mut UiChromeState,
        cache: &AnalyticsCache,
        events: Vec<egui::Event>,
    ) -> (AnalyticsAction, egui::FullOutput) {
        let mut action = AnalyticsAction::None;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(420.0, 700.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                materials_section(ui, analytics_sim, sim, chrome, cache, &mut action);
            });
        });
        out.textures_delta.clear();
        (action, out)
    }

    fn find_node_center(out: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        let ppp = out.pixels_per_point;
        for (_, node) in &update.nodes {
            let matches = node.label().is_some_and(|l| l == label)
                || node.value().is_some_and(|v| v == label);
            if matches {
                if let Some(b) = node.bounds() {
                    return Some(egui::pos2(
                        ((b.x0 + b.x1) * 0.5) as f32 / ppp,
                        ((b.y0 + b.y1) * 0.5) as f32 / ppp,
                    ));
                }
            }
        }
        None
    }

    fn click_events(pos: egui::Pos2) -> Vec<egui::Event> {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    }

    #[test]
    fn mixing_follows_the_current_step_and_options_and_clears_with_distributions() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let snap = hive_core::CpuSimulation::new(state.sim.effective_config(), 42).snapshot();
        let mut cache = AnalyticsCache::new();
        let readout =
            crate::analytics_worker::analyze_materials(&snap, state.analytics_sim.materials)
                .unwrap();
        let frame = &readout.mixing.as_ref().unwrap().as_ref().unwrap().frame;
        assert_eq!(frame.pairs.len(), 6);
        assert_eq!(
            frame.pairs.iter().map(|p| p.contacts).sum::<u64>(),
            frame.contacts
        );
        cache.mixing = readout.mixing;
        cache.materials = Some(readout.morphology);
        let label = UiLang::En.tr(Msg::MixingCopyPairs);
        let (_, out) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        assert!(find_node_center(&out, label).is_some());
        cache.materials.as_mut().unwrap().step += 1;
        let (_, out) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        assert!(find_node_center(&out, label).is_none());
        cache.materials.as_mut().unwrap().step -= 1;
        state.analytics_sim.materials.cutoff += 0.1;
        let (_, out) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        assert!(find_node_center(&out, label).is_none());
        cache.clear_stale_distributions(false, false);
        assert!(cache.mixing.is_none());
    }

    #[test]
    fn headless_species_selection_and_analyze_action() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let cache = AnalyticsCache::new();
        assert_eq!(state.analytics_sim.materials.species_a, 0);
        assert_eq!(state.analytics_sim.materials.species_b, 1);

        // Open species B combobox ("Guest") and select "Solvent" (index 2).
        let _ = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        let (_, out) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        let guest_combo = find_node_center(&out, "Guest").expect("Species B combobox");
        let _ = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            click_events(guest_combo),
        );
        let (_, popup_out) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        let solvent_opt = find_node_center(&popup_out, "Solvent").expect("Solvent option");
        let _ = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            click_events(solvent_opt),
        );
        assert_eq!(state.analytics_sim.materials.species_b, 2);

        // Click "Analyze latest snapshot" and verify AnalyticsAction::ComputeMaterials.
        let (_, out2) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        let analyze_btn =
            find_node_center(&out2, "Analyze latest snapshot").expect("Analyze button");
        let (action, _) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            click_events(analyze_btn),
        );
        assert_eq!(action, AnalyticsAction::ComputeMaterials);
    }

    #[test]
    fn headless_materials_summary_and_profile_render_for_distinct_and_same_species() {
        let ctx = egui::Context::default();
        let mut state = test_state();
        let mut cache = AnalyticsCache::new();

        // Distinct species (A != B)
        state.analytics_sim.materials.species_a = 0;
        state.analytics_sim.materials.species_b = 1;
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 500,
            sim_time: 2.5,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Guest".into(),
            count_a: 60,
            count_b: 40,
            pair_count: 180,
            coordination_a: Some(3.0),
            coordination_b: Some(4.5),
            aggregate_count: None,
            largest_aggregate: None,
            overlap: Some(0.75),
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![15, 20, 15, 10],
            bins_b: vec![5, 15, 15, 5],
        });
        let (_, out_distinct) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        assert!(!out_distinct.shapes.is_empty());

        // Same species (A == B) with aggregates
        state.analytics_sim.materials.species_b = 0;
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 600,
            sim_time: 3.0,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Host".into(),
            count_a: 60,
            count_b: 60,
            pair_count: 120,
            coordination_a: Some(4.0),
            coordination_b: Some(4.0),
            aggregate_count: Some(3),
            largest_aggregate: Some(42),
            overlap: None,
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![15, 20, 15, 10],
            bins_b: vec![15, 20, 15, 10],
        });
        let (_, out_same) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        assert!(!out_same.shapes.is_empty());
    }

    #[test]
    fn materials_computing_and_stale_emit_polite_live_status() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let mut cache = AnalyticsCache::new();
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 100,
            sim_time: 1.0,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Guest".into(),
            count_a: 10,
            count_b: 10,
            pair_count: 20,
            coordination_a: Some(2.0),
            coordination_b: Some(2.0),
            aggregate_count: None,
            largest_aggregate: None,
            overlap: Some(0.5),
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![5, 5],
            bins_b: vec![5, 5],
        });

        // Mark pending computation AND make cached options stale.
        cache.materials_pending = Some(1);
        state.analytics_sim.materials.cutoff += 0.5;

        let (_, out) = run_materials_frame(
            &ctx,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            vec![],
        );
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let has_polite_status = |expected: &str| {
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::accesskit::Role::Status
                    && n.live() == Some(egui::accesskit::Live::Polite)
                    && n.is_live_atomic()
                    && n.label() == Some(expected)
            })
        };
        assert!(
            has_polite_status(UiLang::En.tr(Msg::Computing)),
            "Computing status must emit polite live region"
        );
        assert!(
            has_polite_status(UiLang::En.tr(Msg::StaleUpdating)),
            "StaleUpdating pill_badge must emit polite live region"
        );
    }

    #[test]
    fn materials_scientific_popovers_support_focus_ring_hover_popup_persistence_and_escape() {
        let mut state = test_state();
        state.analytics_sim.materials.species_a = 0;
        state.analytics_sim.materials.species_b = 1;
        let mut cache = AnalyticsCache::new();
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 200,
            sim_time: 2.0,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Guest".into(),
            count_a: 60,
            count_b: 40,
            pair_count: 180,
            coordination_a: Some(3.0),
            coordination_b: Some(4.5),
            aggregate_count: None,
            largest_aggregate: None,
            overlap: Some(0.75),
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![15, 20, 15, 10],
            bins_b: vec![5, 15, 15, 5],
        });

        let targets = [
            ("Z_(AB)=3.000", UiLang::En.tr(Msg::BNeighborsPerAParticle)),
            ("Z_(BA)=4.500", UiLang::En.tr(Msg::ANeighborsPerBParticle)),
            ("O=0.750", "min"),
        ];

        for (trigger_substr, popup_substr) in targets {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();

            // Baseline frame: find trigger widget id and center.
            let (_, base_out) = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                vec![],
            );
            let base_shapes = base_out.shapes.len();
            let update = base_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("accesskit update");
            let (trigger_ak_id, trigger_node) = update
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.label()
                        .or_else(|| n.value())
                        .is_some_and(|l| l.contains(trigger_substr))
                })
                .unwrap_or_else(|| panic!("missing trigger containing `{trigger_substr}`"));
            let b = trigger_node.bounds().expect("trigger bounds");
            let trigger_center = egui::pos2(
                ((b.x0 + b.x1) * 0.5) as f32 / base_out.pixels_per_point,
                ((b.y0 + b.y1) * 0.5) as f32 / base_out.pixels_per_point,
            );

            // Hover trigger -> popover opens and shows expected content.
            let hover_ev = vec![egui::Event::PointerMoved(trigger_center)];
            let _ = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                hover_ev.clone(),
            );
            let (_, hover_out) = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                hover_ev,
            );
            let hover_up = hover_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("hover update");
            let popup_node = hover_up
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                })
                .map(|(_, n)| n)
                .unwrap_or_else(|| panic!("popover `{popup_substr}` did not open on hover"));
            let pb = popup_node.bounds().expect("popup bounds");
            let popup_center = egui::pos2(
                ((pb.x0 + pb.x1) * 0.5) as f32 / hover_out.pixels_per_point,
                ((pb.y0 + pb.y1) * 0.5) as f32 / hover_out.pixels_per_point,
            );

            // Move pointer onto popup rect -> stays open (SCR39 / F95).
            let (_, over_popup_out) = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                vec![egui::Event::PointerMoved(popup_center)],
            );
            let over_up = over_popup_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("over popup update");
            assert!(
                over_up.nodes.iter().any(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                }),
                "popover `{popup_substr}` must stay open while pointer is over popup"
            );

            // Move pointer away -> closes.
            let _ = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                vec![egui::Event::PointerMoved(egui::pos2(5.0, 5.0))],
            );

            // Tab through controls until this trigger receives keyboard focus.
            let mut focused_trigger = None;
            for _ in 0..40 {
                let _ = run_materials_frame(
                    &ctx,
                    &mut state.analytics_sim,
                    &state.sim,
                    &mut state.chrome,
                    &cache,
                    vec![egui::Event::Key {
                        key: egui::Key::Tab,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    }],
                );
                if let Some(fid) = ctx.memory(|m| m.focused()) {
                    if fid.accesskit_id() == *trigger_ak_id {
                        focused_trigger = Some(fid);
                        break;
                    }
                }
            }
            let focused_id = focused_trigger
                .unwrap_or_else(|| panic!("trigger `{trigger_substr}` was not reachable by Tab"));

            // Next frame with focus: focus ring painted and popover open.
            let (_, focused_out) = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                vec![],
            );
            assert!(
                focused_out.shapes.len() > base_shapes,
                "focused `{trigger_substr}` should paint focus ring and popover"
            );
            let focused_up = focused_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("focused update");
            assert!(
                focused_up.nodes.iter().any(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                }),
                "popover `{popup_substr}` must open on keyboard focus"
            );

            // Press Escape -> dismisses popover without moving keyboard focus.
            let (_, esc_out) = run_materials_frame(
                &ctx,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &cache,
                vec![egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
            );
            assert_eq!(
                ctx.memory(|m| m.focused()),
                Some(focused_id),
                "Escape must keep focus on `{trigger_substr}`"
            );
            let esc_up = esc_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("esc update");
            assert!(
                !esc_up.nodes.iter().any(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                }),
                "Escape must dismiss popover `{popup_substr}`"
            );
        }
    }
}
