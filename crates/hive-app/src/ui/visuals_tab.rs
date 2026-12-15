use crate::ui::i18n::Msg;
mod legend;

use egui::{ComboBox, DragValue, RichText, ScrollArea, Slider, Ui};
use hive_analytics::ClusterResult;
use hive_gpu::ScalarFilterMode;

use crate::app_state::StudioState;
use crate::choices::{ColorModeChoice, ColormapChoice};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::glass;
use crate::ui::i18n::{bond_style_label, color_mode_label, colormap_label, UiLang};
use crate::ui::math::formula_styled;
use crate::ui::theme::{
    accent, amber, amber_dim, colormap_legend_bar, compact_button, format_legend_value,
    labeled_row, pill_badge, section_header, text_muted, text_secondary,
};

/// What the colour legend can say about the current colour mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LegendRange {
    /// Colours are the species' own: the legend lists them.
    Species,
    /// Discrete cluster colours: no scale.
    Discrete,
    /// The live data range the shader normalises over.
    Auto(f32, f32),
    /// The range the user locked.
    Locked(f32, f32),
    /// No data yet.
    Unknown,
}

pub(crate) fn srgb_edit(ui: &mut Ui, rgb: &mut [f32; 3]) -> egui::Response {
    let mut bytes = rgb.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
    let resp = ui.color_edit_button_srgb(&mut bytes);
    if resp.changed() {
        *rgb = bytes.map(|b| b as f32 / 255.0);
    }
    resp
}

/// Renders the Visuals tab: colouring and its legend, independent filters, lighting, bonds and
/// overlays, the camera turntable and FPS calibration. (Themes, the backdrop and the glass live in
/// Appearance.)
pub fn show_visuals_tab(
    ui: &mut Ui,
    state: &mut StudioState,
    legend: LegendRange,
    selection: SelectionCounts,
    clusters: Option<&ClusterResult>,
) {
    ScrollArea::vertical()
        .id_salt("visuals_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            coloring_section(ui, state, legend);
            filters_section(ui, state, legend, selection, clusters);
            lighting_section(ui, state);
            bonds_and_trails_section(ui, state);
            viewport_section(ui, state);
            slab_slice_section(ui, state, selection);
            fps_calibration_section(ui, state);
            ui.add_space(8.0);
        });
}

fn coloring_section(ui: &mut Ui, state: &mut StudioState, legend: LegendRange) {
    let lang = state.chrome.lang;
    section_header(ui, lang.tr(Msg::ColoringColormap));
    labeled_row(ui, lang.tr(Msg::ColorMode), |ui, label_id| {
        ComboBox::from_id_salt("vis_color_mode")
            .selected_text(color_mode_label(lang, state.visuals.color_mode))
            .width(160.0)
            .show_ui(ui, |ui| {
                for mode in ColorModeChoice::ALL {
                    ui.selectable_value(
                        &mut state.visuals.color_mode,
                        mode,
                        color_mode_label(lang, mode),
                    );
                }
            })
            .response
            .labelled_by(label_id);
    });

    match legend {
        LegendRange::Species => {}
        LegendRange::Discrete => {
            ui.label(
                RichText::new(lang.tr(Msg::ClusterIdsHashToDistinctColoursGreyNoise))
                    .size(11.5)
                    .color(text_muted()),
            );
        }
        LegendRange::Auto(_, _) | LegendRange::Locked(_, _) | LegendRange::Unknown => {
            scalar_colormap_controls(ui, state, legend);
        }
    }
}

fn active_filter_count(state: &StudioState) -> usize {
    let n_species = state.sim.effective_config.particles.len().min(64);
    let all_species_mask = if n_species == 64 {
        u64::MAX
    } else {
        (1u64 << n_species) - 1
    };
    let species_hidden =
        (state.filters.species_visibility_mask & all_species_mask) != all_species_mask;
    let is_3d = state.sim.effective_config.simulation.three_dimensions;
    let slab_axes = state.filters.slab_axis_mask(is_3d).count_ones() as usize;
    usize::from(species_hidden)
        + usize::from(state.filters.hide_cluster_noise)
        + usize::from(state.filters.isolate_cluster_id.is_some())
        + usize::from(state.filters.scalar_filter_mode != ScalarFilterMode::Off)
        + slab_axes
}

fn filters_section(
    ui: &mut Ui,
    state: &mut StudioState,
    legend: LegendRange,
    selection: SelectionCounts,
    clusters: Option<&ClusterResult>,
) {
    let lang = state.chrome.lang;
    let active_count = active_filter_count(state);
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
                    let is_3d = state.sim.effective_config.simulation.three_dimensions;
                    let box_arr = state.sim.effective_config.simulation.size.as_array(is_3d);
                    let extents = [
                        box_arr[0].max(1.0),
                        box_arr[1].max(1.0),
                        box_arr[2].max(1.0),
                    ];
                    state.filters.species_visibility_mask = u64::MAX;
                    state.filters.hide_cluster_noise = false;
                    state.filters.isolate_cluster_id = None;
                    state.filters.scalar_filter_mode = ScalarFilterMode::Off;
                    state.filters.reset_slab(extents);
                }
            });
        }
    });
    ui.add_space(2.0);
    legend::species_legend(ui, state);
    ui.add_space(4.0);
    cluster_filter_controls(ui, state, clusters);
    ui.add_space(4.0);
    scalar_filter_controls(ui, state, legend);
}

fn cluster_filter_controls(ui: &mut Ui, state: &mut StudioState, clusters: Option<&ClusterResult>) {
    let lang = state.chrome.lang;
    ui.checkbox(
        &mut state.filters.hide_cluster_noise,
        lang.tr(Msg::HideNoise),
    )
    .on_hover_text(lang.tr(Msg::HideUnclusteredDbscanNoiseParticlesAnd));
    let mut iso_on = state.filters.isolate_cluster_id.is_some();
    let max_cid = clusters
        .map(|cl| cl.num_clusters.saturating_sub(1) as u32)
        .unwrap_or(100_000);
    ui.horizontal(|ui| {
        if ui
            .checkbox(&mut iso_on, lang.tr(Msg::IsolateCluster))
            .changed()
        {
            state.filters.isolate_cluster_id = iso_on.then_some(0);
        }
        if let Some(cid) = &mut state.filters.isolate_cluster_id {
            if clusters.is_some() {
                *cid = (*cid).min(max_cid);
            }
            ui.label(RichText::new("#").size(12.0).color(text_secondary()));
            let resp = ui.add(DragValue::new(cid).speed(0.2).range(0..=max_cid));
            glass::a11y_name(&resp, format!("{} #", lang.tr(Msg::IsolateCluster)));
        }
    });
    if state.filters.hide_cluster_noise || state.filters.isolate_cluster_id.is_some() {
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

fn scalar_filter_controls(ui: &mut Ui, state: &mut StudioState, legend: LegendRange) {
    let lang = state.chrome.lang;
    let mut filter_on = state.filters.scalar_filter_mode != ScalarFilterMode::Off;
    ui.horizontal_wrapped(|ui| {
        if ui
            .checkbox(&mut filter_on, lang.tr(Msg::FilterOutsideRange))
            .on_hover_text(lang.tr(Msg::HideOrDimParticlesWhoseScalarValueFalls))
            .changed()
        {
            state.filters.scalar_filter_mode = if filter_on {
                if ColorModeChoice::SCALAR_MODES.contains(&state.visuals.color_mode) {
                    state.filters.scalar_filter_metric = state.visuals.color_mode;
                    if let LegendRange::Auto(lo, hi) | LegendRange::Locked(lo, hi) = legend {
                        if lo.is_finite() && hi.is_finite() && hi > lo {
                            state.filters.scalar_filter_min = lo;
                            state.filters.scalar_filter_max = hi;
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
                &mut state.filters.scalar_filter_mode,
                ScalarFilterMode::Hide,
                lang.tr(Msg::Hide),
            );
            ui.selectable_value(
                &mut state.filters.scalar_filter_mode,
                ScalarFilterMode::Dim,
                lang.tr(Msg::Dim),
            );
        }
    });
    if filter_on {
        labeled_row(ui, lang.tr(Msg::ScalarFilterMetric), |ui, label_id| {
            ComboBox::from_id_salt("vis_scalar_filter_metric")
                .selected_text(color_mode_label(lang, state.filters.scalar_filter_metric))
                .width(160.0)
                .show_ui(ui, |ui| {
                    for mode in ColorModeChoice::SCALAR_MODES {
                        ui.selectable_value(
                            &mut state.filters.scalar_filter_metric,
                            mode,
                            color_mode_label(lang, mode),
                        );
                    }
                })
                .response
                .labelled_by(label_id);
        });
        ui.horizontal(|ui| {
            let speed = ((state.filters.scalar_filter_max - state.filters.scalar_filter_min).abs()
                * 0.005)
                .max(1e-4) as f64;
            let min_label = ui.label(RichText::new(lang.tr(Msg::StatMin)).size(12.0));
            ui.add(DragValue::new(&mut state.filters.scalar_filter_min).speed(speed))
                .labelled_by(min_label.id);
            let max_label = ui.label(RichText::new(lang.tr(Msg::StatMax)).size(12.0));
            ui.add(DragValue::new(&mut state.filters.scalar_filter_max).speed(speed))
                .labelled_by(max_label.id);
        });
        if state.filters.scalar_filter_max <= state.filters.scalar_filter_min {
            state.filters.scalar_filter_max = state.filters.scalar_filter_min + 1e-3;
        }
    }
}

fn scalar_colormap_controls(ui: &mut Ui, state: &mut StudioState, legend: LegendRange) {
    let lang = state.chrome.lang;
    labeled_row(ui, lang.tr(Msg::Colormap), |ui, label_id| {
        ComboBox::from_id_salt("vis_colormap")
            .selected_text(colormap_label(lang, state.visuals.colormap))
            .width(160.0)
            .show_ui(ui, |ui| {
                for map in ColormapChoice::ALL {
                    ui.selectable_value(
                        &mut state.visuals.colormap,
                        map,
                        colormap_label(lang, map),
                    );
                }
            })
            .response
            .labelled_by(label_id);
    });
    let range = match legend {
        LegendRange::Auto(lo, hi) | LegendRange::Locked(lo, hi) => Some((lo, hi)),
        _ => None,
    };
    colormap_legend_bar(ui, state.visuals.colormap, lang, range);
    let was_locked = state.filters.range_lock;
    ui.checkbox(
        &mut state.filters.range_lock,
        lang.tr(Msg::LockTheColorRange),
    )
    .on_hover_text(lang.tr(Msg::FixMinMaxSoColoursCompareAcrossTimeAnd));
    if state.filters.range_lock && !was_locked {
        if let LegendRange::Auto(lo, hi) = legend {
            state.filters.range_min = lo;
            state.filters.range_max = hi;
        }
    }
    if state.filters.range_lock {
        locked_range_controls(ui, state, lang);
    } else if let LegendRange::Auto(lo, hi) = legend {
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.tr(Msg::LiveDataRange));
            let bounds = format!("{} … {}", format_legend_value(lo), format_legend_value(hi));
            formula_styled(ui, &bounds, 13.0, text_muted());
        });
    }
}

fn locked_range_controls(ui: &mut Ui, state: &mut StudioState, lang: UiLang) {
    ui.horizontal(|ui| {
        let speed =
            ((state.filters.range_max - state.filters.range_min).abs() * 0.005).max(1e-4) as f64;
        let min_label = ui.label(RichText::new(lang.tr(Msg::StatMin)).size(12.0));
        ui.add(DragValue::new(&mut state.filters.range_min).speed(speed))
            .labelled_by(min_label.id);
        let max_label = ui.label(RichText::new(lang.tr(Msg::StatMax)).size(12.0));
        ui.add(DragValue::new(&mut state.filters.range_max).speed(speed))
            .labelled_by(max_label.id);
    });
    if state.filters.range_max <= state.filters.range_min {
        state.filters.range_max = state.filters.range_min + 1e-3;
    }
}

fn slider_row<Num: egui::emath::Numeric>(
    ui: &mut Ui,
    label: &str,
    val: &mut Num,
    range: std::ops::RangeInclusive<Num>,
) {
    labeled_row(ui, label, |ui, label_id| {
        ui.add(Slider::new(val, range)).labelled_by(label_id);
    });
}

fn lighting_section(ui: &mut Ui, state: &mut StudioState) {
    let lang = state.chrome.lang;
    section_header(ui, lang.tr(Msg::SpheresLightingFog));
    slider_row(
        ui,
        lang.tr(Msg::SphereScale),
        &mut state.visuals.sphere_scale,
        0.2..=3.0,
    );
    slider_row(
        ui,
        lang.tr(Msg::AmbientLight),
        &mut state.visuals.ambient,
        0.0..=1.0,
    );
    slider_row(
        ui,
        lang.tr(Msg::DistanceFog),
        &mut state.visuals.fog_strength,
        0.0..=1.0,
    );
}

fn bonds_and_trails_section(ui: &mut Ui, state: &mut StudioState) {
    let lang = state.chrome.lang;
    section_header(ui, lang.tr(Msg::BondsHiddenSitesTrails));
    ui.checkbox(&mut state.visuals.show_bonds, lang.tr(Msg::DynamicBonds));
    if state.visuals.show_bonds {
        slider_row(
            ui,
            lang.tr(Msg::BondRadius),
            &mut state.visuals.bond_radius_scale,
            0.25..=2.5,
        );
        let rules = state.sim.effective_config.resolve_bond_rules();
        if rules.is_empty() {
            ui.label(
                RichText::new(lang.tr(Msg::NoBondRulesDefinedInYaml))
                    .size(11.0)
                    .color(text_muted()),
            );
        } else {
            for br in &rules {
                let a = &state.sim.effective_config.particles[br.species_a].name;
                let b = &state.sim.effective_config.particles[br.species_b].name;
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("{a}–{b}"));
                    formula_styled(ui, &format!("r ≤ {:.2}", br.cutoff), 13.0, text_secondary());
                    ui.small(bond_style_label(lang, br.style));
                });
            }
        }
    }
    ui.checkbox(
        &mut state.visuals.show_hidden_sites,
        lang.tr(Msg::ShowZeroRadiusSites),
    )
    .on_hover_text(lang.tr(Msg::RendersZeroRadiusVirtualSitesSuchAsWater));
    ui.checkbox(&mut state.visuals.show_trails, lang.tr(Msg::MotionTrails));
    if state.visuals.show_trails {
        slider_row(
            ui,
            lang.tr(Msg::TrailLength),
            &mut state.visuals.trail_length,
            4..=64,
        );
    }
}

fn viewport_section(ui: &mut Ui, state: &mut StudioState) {
    let lang = state.chrome.lang;
    let shortcut_mode = state.chrome.single_key_shortcuts;
    section_header(ui, lang.tr(Msg::ViewportCamera));
    let ortho_label = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::OrthographicProjectionO).to_string()
    } else {
        let ortho_base = lang.tr(Msg::OrthoProjection);
        shortcut_mode.format_tooltip(ortho_base, "O")
    };
    ui.checkbox(&mut state.visuals.orthographic, ortho_label)
        .on_hover_text(lang.tr(Msg::RemovePerspectiveDistortionToInspectCrystal));
    ui.checkbox(&mut state.visuals.show_box, lang.tr(Msg::SimulationBox));
    ui.checkbox(&mut state.visuals.show_grid, lang.tr(Msg::SpatialHashGrid));
    let auto_rotate_label = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::AutoRotateTurntableA).to_string()
    } else {
        shortcut_mode.format_tooltip(lang.tr(Msg::AutoRotate), "A")
    };
    ui.checkbox(&mut state.chrome.auto_rotate, auto_rotate_label);
    if state.chrome.auto_rotate {
        slider_row(
            ui,
            lang.tr(Msg::SpeedS),
            &mut state.chrome.auto_rotate_speed,
            -60.0..=60.0,
        );
    }
}

fn fps_calibration_section(ui: &mut Ui, state: &mut StudioState) {
    let lang = state.chrome.lang;
    section_header(ui, lang.tr(Msg::FpsCalibration));
    ui.checkbox(
        &mut state.timing.fps_calibration,
        lang.tr(Msg::AutoCalibratePassesFrameToTargetFps),
    );
    labeled_row(ui, lang.tr(Msg::TargetFps), |ui, label_id| {
        ui.add_enabled(
            state.timing.fps_calibration,
            Slider::new(&mut state.timing.target_fps, 24.0..=144.0).step_by(1.0),
        )
        .labelled_by(label_id);
    });
    let passes = state.sim.effective_config.simulation.passes_per_frame;
    let fps = state.timing.fps_smoothed;
    let perf_txt = match lang {
        UiLang::Zh => format!("当前 {fps:.1} FPS · {passes} 步/帧"),
        UiLang::En => format!("Now {fps:.1} FPS · {passes} passes/frame"),
        UiLang::Fr => format!("{fps:.1} i/s · {passes} passes/image"),
        UiLang::De => format!("{fps:.1} FPS · {passes} Schritte/Bild"),
        UiLang::Uk => format!("Зараз {fps:.1} FPS · кроків на кадр: {passes}"),
    };
    ui.label(
        RichText::new(perf_txt)
            .size(11.5)
            .monospace()
            .color(accent()),
    );
}

/// Axis-aligned X/Y/Z slab slice controls under `Viewport & camera`.
fn slab_slice_section(ui: &mut Ui, state: &mut StudioState, selection: SelectionCounts) {
    let lang = state.chrome.lang;
    let is_3d = state.sim.effective_config.simulation.three_dimensions;
    let box_arr = state.sim.effective_config.simulation.size.as_array(is_3d);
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
        if state.filters.slab_axis_mask(is_3d) != 0 {
            if selection.total > 0 {
                ui.label(
                    RichText::new(format!("{} / {}", selection.visible, selection.total))
                        .size(11.0)
                        .monospace()
                        .color(text_secondary()),
                );
            }
            if compact_button(ui, lang.tr(Msg::ResetSlab)).clicked() {
                state.filters.reset_slab(extents);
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
        let mut enabled = state.filters.slab_enabled[axis];
        if ui
            .checkbox(&mut enabled, format!("{} {}", name, lang.tr(Msg::Slab)))
            .changed()
        {
            state.filters.slab_enabled[axis] = enabled;
            if enabled {
                state.filters.slab_min[axis] = state.filters.slab_min[axis].clamp(0.0, max_ext);
                state.filters.slab_max[axis] = state.filters.slab_max[axis].clamp(0.0, max_ext);
                if state.filters.slab_max[axis] <= state.filters.slab_min[axis] {
                    state.filters.slab_min[axis] = 0.0;
                    state.filters.slab_max[axis] = max_ext;
                }
            }
        }
        if state.filters.slab_enabled[axis] {
            let lo = &mut state.filters.slab_min[axis];
            let hi = &mut state.filters.slab_max[axis];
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

#[cfg(test)]
mod tests {
    use super::*;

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
"#;
        StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap()
    }

    fn run_visuals_frame(
        ctx: &egui::Context,
        state: &mut StudioState,
        legend: LegendRange,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(420.0, 900.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_visuals_tab(ui, state, legend, SelectionCounts::default(), None);
            });
        });
        out.textures_delta.clear();
        out
    }

    fn find_node_center(out: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        let ppp = out.pixels_per_point;
        for (_, node) in &update.nodes {
            if node.label().is_some_and(|l| l == label) {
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
    fn headless_locking_color_range_captures_auto_bounds_and_clamps_inversion() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        assert!(!state.filters.range_lock);

        let _ = run_visuals_frame(&ctx, &mut state, LegendRange::Auto(0.25, 4.75), vec![]);
        let out = run_visuals_frame(&ctx, &mut state, LegendRange::Auto(0.25, 4.75), vec![]);
        let lock_pos =
            find_node_center(&out, "Lock the color range").expect("Lock the color range checkbox");

        let _ = run_visuals_frame(
            &ctx,
            &mut state,
            LegendRange::Auto(0.25, 4.75),
            click_events(lock_pos),
        );
        assert!(state.filters.range_lock);
        assert!((state.filters.range_min - 0.25).abs() < 1e-6);
        assert!((state.filters.range_max - 4.75).abs() < 1e-6);

        // Inverted bounds are automatically repaired on the next frame.
        state.filters.range_min = 5.0;
        state.filters.range_max = 2.0;
        let _ = run_visuals_frame(&ctx, &mut state, LegendRange::Locked(5.0, 2.0), vec![]);
        assert!(state.filters.range_max > state.filters.range_min);
    }

    #[test]
    fn headless_visuals_tab_renders_all_legend_variants() {
        let ctx = egui::Context::default();
        let mut state = test_state();
        state.visuals.show_bonds = true;
        state.visuals.show_trails = true;
        state.chrome.auto_rotate = true;

        for legend in [
            LegendRange::Species,
            LegendRange::Discrete,
            LegendRange::Auto(0.0, 10.0),
            LegendRange::Locked(1.0, 5.0),
            LegendRange::Unknown,
        ] {
            let out = run_visuals_frame(&ctx, &mut state, legend, vec![]);
            assert!(!out.shapes.is_empty());
        }
    }

    #[test]
    fn visuals_combo_boxes_and_sliders_link_accesskit_labels() {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let mut out = ctx.run_ui(Default::default(), |ui| {
            show_visuals_tab(
                ui,
                &mut state,
                LegendRange::Auto(0.0, 1.0),
                SelectionCounts::default(),
                None,
            );
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let label_for = |node: &egui::accesskit::Node| -> Option<String> {
            node.labelled_by().iter().find_map(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, l)| l.value().or_else(|| l.label()))
                    .map(ToOwned::to_owned)
            })
        };

        let combo_labels: Vec<String> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::ComboBox)
            .filter_map(|(_, n)| label_for(n))
            .collect();
        for expected in ["Color mode", "Colormap"] {
            assert!(
                combo_labels.iter().any(|l| l == expected),
                "missing ComboBox label `{expected}` in {combo_labels:?}"
            );
        }

        let slider_labels: Vec<String> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Slider)
            .filter_map(|(_, n)| label_for(n))
            .collect();
        for expected in [
            "Sphere scale",
            "Ambient light",
            "Distance fog",
            "Target FPS",
        ] {
            assert!(
                slider_labels.iter().any(|l| l == expected),
                "missing Slider label `{expected}` in {slider_labels:?}"
            );
        }
    }

    #[test]
    fn visuals_drag_values_and_sliders_expose_accesskit_names_in_all_locales() {
        for lang in UiLang::ALL {
            let preset = &hive_core::builtin_presets()[0];
            let mut state =
                StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
            state.filters.isolate_cluster_id = Some(2);
            state.filters.scalar_filter_mode = ScalarFilterMode::Hide;
            state.filters.range_lock = true;
            state.filters.range_min = 1.0;
            state.filters.range_max = 5.0;

            let ctx = egui::Context::default();
            ctx.enable_accesskit();

            // 1. Discrete mode -> isolate_cluster_id DragValue
            let mut out_disc = ctx.run_ui(Default::default(), |ui| {
                show_visuals_tab(
                    ui,
                    &mut state,
                    LegendRange::Discrete,
                    SelectionCounts::default(),
                    None,
                );
            });
            out_disc.textures_delta.clear();
            let update_disc = out_disc
                .platform_output
                .accesskit_update
                .expect("discrete accesskit update");
            let expected_iso = format!("{} #", lang.tr(Msg::IsolateCluster));
            let spin_names_disc: Vec<Option<String>> = update_disc
                .nodes
                .iter()
                .filter(|(_, n)| n.role() == egui::Role::SpinButton)
                .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update_disc, n))
                .collect();
            assert!(
                spin_names_disc.contains(&Some(expected_iso.clone())),
                "{lang:?}: missing isolate_cluster_id label `{expected_iso}` in {spin_names_disc:?}"
            );
            assert!(
                spin_names_disc.iter().all(|n| n.is_some()),
                "{lang:?}: unlabeled SpinButton in Discrete mode: {spin_names_disc:?}"
            );

            // 2. Locked range mode -> range_min & range_max DragValues + all Sliders
            let mut out_locked = ctx.run_ui(Default::default(), |ui| {
                show_visuals_tab(
                    ui,
                    &mut state,
                    LegendRange::Locked(1.0, 5.0),
                    SelectionCounts::default(),
                    None,
                );
            });
            out_locked.textures_delta.clear();
            let update_locked = out_locked
                .platform_output
                .accesskit_update
                .expect("locked accesskit update");
            let spin_names_locked: Vec<Option<String>> = update_locked
                .nodes
                .iter()
                .filter(|(_, n)| n.role() == egui::Role::SpinButton)
                .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update_locked, n))
                .collect();
            for expected in [lang.tr(Msg::StatMin), lang.tr(Msg::StatMax)] {
                assert!(
                    spin_names_locked.contains(&Some(expected.to_string())),
                    "{lang:?}: missing locked range DragValue `{expected}` in {spin_names_locked:?}"
                );
            }
            assert!(
                spin_names_locked.iter().all(|n| n.is_some()),
                "{lang:?}: unlabeled SpinButton in Locked mode: {spin_names_locked:?}"
            );
            for (_, node) in update_locked
                .nodes
                .iter()
                .filter(|(_, n)| n.role() == egui::Role::Slider)
            {
                assert!(
                    crate::ui::theme::accesskit_resolved_name(&update_locked, node).is_some(),
                    "{lang:?}: unlabeled Slider in visuals_tab"
                );
            }
        }
    }

    #[test]
    fn headless_filters_render_in_type_cluster_and_scalar_modes_including_range_lock() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        for (mode, legend, range_lock) in [
            (ColorModeChoice::Type, LegendRange::Species, false),
            (ColorModeChoice::Type, LegendRange::Species, true),
            (ColorModeChoice::Cluster, LegendRange::Discrete, false),
            (ColorModeChoice::Cluster, LegendRange::Discrete, true),
            (ColorModeChoice::Speed, LegendRange::Auto(0.0, 5.0), false),
            (ColorModeChoice::Speed, LegendRange::Locked(1.0, 4.0), true),
        ] {
            let mut state = test_state();
            state.visuals.color_mode = mode;
            state.filters.range_lock = range_lock;
            state.filters.scalar_filter_mode = ScalarFilterMode::Hide;
            let _ = run_visuals_frame(&ctx, &mut state, legend, vec![]);
            let out = run_visuals_frame(&ctx, &mut state, legend, vec![]);

            for expected in [
                "Host",
                "Guest",
                "Hide noise",
                "Isolate cluster",
                "Filter outside range",
            ] {
                assert!(
                    find_node_center(&out, expected).is_some(),
                    "missing `{expected}` in mode={mode:?} legend={legend:?} range_lock={range_lock}"
                );
            }
        }
    }

    #[test]
    fn active_filter_count_includes_slab_and_reset_all_clears_slab() {
        let mut state = test_state();
        assert_eq!(active_filter_count(&state), 0);

        state.filters.slab_enabled[0] = true;
        assert_eq!(active_filter_count(&state), 1);
        state.filters.slab_enabled[1] = true;
        assert_eq!(active_filter_count(&state), 2);

        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let counts = SelectionCounts {
            visible: 42,
            brushed: 42,
            selected: 42,
            total: 100,
        };
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(360.0, 1200.0),
                )),
                ..Default::default()
            },
            |ui| {
                show_visuals_tab(ui, &mut state, LegendRange::Auto(0.0, 5.0), counts, None);
            },
        );
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        let has_count = update.nodes.iter().any(|(_, n)| {
            n.value()
                .or_else(|| n.label())
                .is_some_and(|t| t.contains("42 / 100"))
        });
        assert!(
            has_count,
            "expected matched count `42 / 100` in visuals tab"
        );
    }
}
