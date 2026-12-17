mod filters;
mod legend;
mod slab;

use egui::{ComboBox, DragValue, RichText, ScrollArea, Slider, Ui};
use hive_analytics::ClusterResult;
use hive_gpu::MAX_TRAIL_PARTICLES;

use crate::app_state::{
    SimConfigState, SingleKeyShortcutMode, TimingState, UiChromeState, VisualFilterState,
    VisualSettingsState,
};
use crate::choices::{ColorModeChoice, ColormapChoice};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::glass::accessible_popover_text as tip;
use crate::ui::i18n::{bond_style_label, color_mode_label, colormap_label, Msg, UiLang};
use crate::ui::math::formula_styled;
use crate::ui::theme::{
    accent, amber, colormap_legend_bar, format_legend_value, labeled_row, section_header,
    text_muted, text_secondary,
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

/// Read-only simulation and legend context for the Visuals tab.
#[derive(Clone, Copy)]
pub struct VisualsTabCtx<'a> {
    pub sim: &'a SimConfigState,
    pub legend: LegendRange,
    pub clusters: Option<&'a ClusterResult>,
    pub selection: SelectionCounts,
}

/// Renders the Visuals tab: colouring and its legend, independent filters, lighting, bonds and
/// overlays, the camera turntable and FPS calibration. (Themes, the backdrop and the glass live in
/// Appearance.)
pub fn show_visuals_tab(
    ui: &mut Ui,
    visuals: &mut VisualSettingsState,
    filters: &mut VisualFilterState,
    chrome: &mut UiChromeState,
    timing: &mut TimingState,
    ctx: VisualsTabCtx<'_>,
) {
    let lang = chrome.lang;
    ScrollArea::vertical()
        .id_salt("visuals_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            coloring_section(ui, lang, visuals, filters, ctx.legend);
            filters::filters_section(ui, lang, visuals.color_mode, filters, ctx);
            lighting_section(ui, lang, visuals);
            bonds_and_trails_section(ui, lang, visuals, ctx.sim, ctx.selection);
            viewport_section(ui, visuals, chrome);
            slab::slab_slice_section(ui, lang, filters, ctx.sim, ctx.selection);
            fps_calibration_section(ui, lang, timing, ctx.sim);
            ui.add_space(8.0);
        });
}

fn coloring_section(
    ui: &mut Ui,
    lang: UiLang,
    visuals: &mut VisualSettingsState,
    filters: &mut VisualFilterState,
    legend: LegendRange,
) {
    section_header(ui, lang.tr(Msg::ColoringColormap));
    labeled_row(ui, lang.tr(Msg::ColorMode), |ui, label_id| {
        ComboBox::from_id_salt("vis_color_mode")
            .selected_text(color_mode_label(lang, visuals.color_mode))
            .width(160.0)
            .show_ui(ui, |ui| {
                for mode in ColorModeChoice::ALL {
                    ui.selectable_value(
                        &mut visuals.color_mode,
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
            scalar_colormap_controls(ui, lang, visuals, filters, legend);
        }
    }
}

fn scalar_colormap_controls(
    ui: &mut Ui,
    lang: UiLang,
    visuals: &mut VisualSettingsState,
    filters: &mut VisualFilterState,
    legend: LegendRange,
) {
    labeled_row(ui, lang.tr(Msg::Colormap), |ui, label_id| {
        ComboBox::from_id_salt("vis_colormap")
            .selected_text(colormap_label(lang, visuals.colormap))
            .width(160.0)
            .show_ui(ui, |ui| {
                for map in ColormapChoice::ALL {
                    ui.selectable_value(&mut visuals.colormap, map, colormap_label(lang, map));
                }
            })
            .response
            .labelled_by(label_id);
    });
    let range = match legend {
        LegendRange::Auto(lo, hi) | LegendRange::Locked(lo, hi) => Some((lo, hi)),
        _ => None,
    };
    colormap_legend_bar(ui, visuals.colormap, lang, range);
    let was_locked = filters.range_lock;
    let r = ui.checkbox(&mut filters.range_lock, lang.tr(Msg::LockTheColorRange));
    tip(ui, &r, lang.tr(Msg::FixMinMaxSoColoursCompareAcrossTimeAnd));
    if filters.range_lock && !was_locked {
        if let LegendRange::Auto(lo, hi) = legend {
            filters.range_min = lo;
            filters.range_max = hi;
        }
    }
    if filters.range_lock {
        locked_range_controls(ui, filters, lang);
    } else if let LegendRange::Auto(lo, hi) = legend {
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.tr(Msg::LiveDataRange));
            let bounds = format!("{} … {}", format_legend_value(lo), format_legend_value(hi));
            formula_styled(ui, &bounds, 13.0, text_muted());
        });
    }
}

fn locked_range_controls(ui: &mut Ui, filters: &mut VisualFilterState, lang: UiLang) {
    ui.horizontal(|ui| {
        let speed = ((filters.range_max - filters.range_min).abs() * 0.005).max(1e-4) as f64;
        let min_label = ui.label(RichText::new(lang.tr(Msg::StatMin)).size(12.0));
        ui.add(DragValue::new(&mut filters.range_min).speed(speed))
            .labelled_by(min_label.id);
        let max_label = ui.label(RichText::new(lang.tr(Msg::StatMax)).size(12.0));
        ui.add(DragValue::new(&mut filters.range_max).speed(speed))
            .labelled_by(max_label.id);
    });
    if filters.range_max <= filters.range_min {
        filters.range_max = filters.range_min + 1e-3;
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

fn lighting_section(ui: &mut Ui, lang: UiLang, visuals: &mut VisualSettingsState) {
    section_header(ui, lang.tr(Msg::SpheresLightingFog));
    slider_row(
        ui,
        lang.tr(Msg::SphereScale),
        &mut visuals.sphere_scale,
        0.2..=3.0,
    );
    slider_row(
        ui,
        lang.tr(Msg::AmbientLight),
        &mut visuals.ambient,
        0.0..=1.0,
    );
    slider_row(
        ui,
        lang.tr(Msg::DistanceFog),
        &mut visuals.fog_strength,
        0.0..=1.0,
    );
}

fn bonds_and_trails_section(
    ui: &mut Ui,
    lang: UiLang,
    visuals: &mut VisualSettingsState,
    sim: &SimConfigState,
    selection: SelectionCounts,
) {
    section_header(ui, lang.tr(Msg::BondsHiddenSitesTrails));
    ui.checkbox(&mut visuals.show_bonds, lang.tr(Msg::DynamicBonds));
    if visuals.show_bonds {
        slider_row(
            ui,
            lang.tr(Msg::BondRadius),
            &mut visuals.bond_radius_scale,
            0.25..=2.5,
        );
        let rules = sim.effective_config().resolve_bond_rules();
        if rules.is_empty() {
            ui.label(
                RichText::new(lang.tr(Msg::NoBondRulesDefinedInYaml))
                    .size(11.0)
                    .color(text_muted()),
            );
        } else {
            for br in &rules {
                let a = &sim.effective_config().particles[br.species_a].name;
                let b = &sim.effective_config().particles[br.species_b].name;
                ui.horizontal_wrapped(|ui| {
                    ui.label(format!("{a}–{b}"));
                    formula_styled(ui, &format!("r ≤ {:.2}", br.cutoff), 13.0, text_secondary());
                    ui.small(bond_style_label(lang, br.style));
                });
            }
        }
    }
    let r = ui.checkbox(
        &mut visuals.show_hidden_sites,
        lang.tr(Msg::ShowZeroRadiusSites),
    );
    let t = lang.tr(Msg::RendersZeroRadiusVirtualSitesSuchAsWater);
    tip(ui, &r, t);

    let active_particles = if selection.total > 0 {
        selection.total
    } else {
        sim.effective_config().simulation.count as usize
    };
    let trails_over_cap = active_particles > MAX_TRAIL_PARTICLES as usize;
    ui.checkbox(&mut visuals.show_trails, lang.tr(Msg::MotionTrails));
    if trails_over_cap {
        ui.label(
            RichText::new(lang.tr(Msg::MotionTrailsParticleCapNotice))
                .size(11.0)
                .color(amber()),
        );
    }
    if visuals.show_trails {
        labeled_row(ui, lang.tr(Msg::TrailLength), |ui, label_id| {
            ui.add_enabled(
                !trails_over_cap,
                Slider::new(&mut visuals.trail_length, 4..=64),
            )
            .labelled_by(label_id);
        });
    }
}

fn viewport_section(ui: &mut Ui, visuals: &mut VisualSettingsState, chrome: &mut UiChromeState) {
    let lang = chrome.lang;
    let shortcut_mode = chrome.single_key_shortcuts;
    section_header(ui, lang.tr(Msg::ViewportCamera));
    let ortho_label = if shortcut_mode == SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::OrthographicProjectionO).to_string()
    } else {
        shortcut_mode.format_tooltip(lang.tr(Msg::OrthoProjection), "O")
    };
    let r = ui.checkbox(&mut visuals.orthographic, &ortho_label);
    let t = lang.tr(Msg::RemovePerspectiveDistortionToInspectCrystal);
    tip(ui, &r, t);
    ui.checkbox(&mut visuals.show_box, lang.tr(Msg::SimulationBox));
    ui.checkbox(&mut visuals.show_grid, lang.tr(Msg::SpatialHashGrid));
    let auto_rotate_label = if shortcut_mode == SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::AutoRotateTurntableA).to_string()
    } else {
        shortcut_mode.format_tooltip(lang.tr(Msg::AutoRotate), "A")
    };
    ui.checkbox(&mut chrome.auto_rotate, auto_rotate_label);
    if chrome.auto_rotate {
        slider_row(
            ui,
            lang.tr(Msg::SpeedS),
            &mut chrome.auto_rotate_speed,
            -60.0..=60.0,
        );
    }
}

fn fps_calibration_section(
    ui: &mut Ui,
    lang: UiLang,
    timing: &mut TimingState,
    sim: &SimConfigState,
) {
    section_header(ui, lang.tr(Msg::FpsCalibration));
    ui.checkbox(
        &mut timing.fps_calibration,
        lang.tr(Msg::AutoCalibratePassesFrameToTargetFps),
    );
    labeled_row(ui, lang.tr(Msg::TargetFps), |ui, label_id| {
        ui.add_enabled(
            timing.fps_calibration,
            Slider::new(&mut timing.target_fps, 24.0..=144.0).step_by(1.0),
        )
        .labelled_by(label_id);
    });
    let passes = sim.effective_config().simulation.passes_per_frame;
    let fps = timing.fps_smoothed();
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

#[cfg(test)]
mod tests;
