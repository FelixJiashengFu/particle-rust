mod a11y;
mod sections;

use egui::{DragValue, RichText, ScrollArea, Slider, Ui};
use hive_core::{SimSettingsOverrides, MAX_PASSES_PER_FRAME};

use crate::app_state::{SimConfigState, UiChromeState};
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled_focusable};
use crate::ui::theme::{amber, amber_dim, pill_badge, section_header, text_muted, text_primary};
use a11y::{force_symbol, live_param_a11y_name, override_badge_and_reset};

/// Renders the Live Parameters tab and returns true if any simulation parameter override changed.
pub fn show_params_tab(ui: &mut Ui, sim: &mut SimConfigState, chrome: &mut UiChromeState) -> bool {
    let mut changed = params_header_bar(ui, sim, chrome.lang);

    ScrollArea::vertical()
        .id_salt("params_scroll")
        .show(ui, |ui| {
            changed |= live_params_section(ui, sim, chrome);
            changed |= simulation_core_section(ui, sim, chrome);
            changed |= sections::simulation_modes_section(ui, sim, chrome);
            changed |= sections::soft_wall_section(ui, sim, chrome);
            changed |= sections::force_field_section(ui, sim, chrome);
        });

    changed
}

fn params_header_bar(ui: &mut Ui, sim: &mut SimConfigState, lang: UiLang) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let count = sim.overrides().params.len() + sim.overrides().sim.override_count();
        if count > 0 {
            let badge_txt = match lang {
                UiLang::Zh => format!("已修改 {count} 项"),
                UiLang::En => format!("{count} modified"),
                UiLang::Fr => format!("Modifiés : {count}"),
                UiLang::De => format!("Geändert: {count}"),
                UiLang::Uk => format!("Змінено: {count}"),
            };
            pill_badge(ui, &badge_txt, amber(), amber_dim());
        } else {
            ui.label(
                RichText::new(lang.tr(Msg::AllParametersAtYamlDefaults))
                    .size(11.5)
                    .color(text_muted()),
            );
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add_enabled(
                    !sim.overrides().is_empty(),
                    egui::Button::new(lang.tr(Msg::ResetAll)),
                )
                .clicked()
            {
                sim.reset_all_overrides();
                changed = true;
            }
        });
    });
    changed
}

fn live_params_section(ui: &mut Ui, sim: &mut SimConfigState, chrome: &mut UiChromeState) -> bool {
    let lang = chrome.lang;
    let live_specs = sim.base_config().live_params.clone();
    if live_specs.is_empty() {
        return false;
    }
    let mut changed = false;
    section_header(ui, lang.tr(Msg::YamlParamLiveControls));
    for spec in &live_specs {
        let is_ov = sim.has_param_override(&spec.path);
        let mut val = sim.current_param_value(&spec.path, spec.default);

        ui.horizontal(|ui| {
            let color = if is_ov { amber() } else { text_primary() };
            let default_symbol = spec.label.rsplit_once('.').and_then(|(kind, key)| {
                spec.path
                    .ends_with(&format!(".{}", spec.label))
                    .then(|| force_symbol(key).map(|tex| (kind, tex)))
                    .flatten()
            });
            if let Some((kind, tex)) = default_symbol {
                ui.label(RichText::new(kind).size(12.0).color(color));
                let r = formula_styled_focusable(ui, tex, 14.0, color);
                glass::accessible_popover_text(ui, &r, &spec.path);
            } else {
                let t = RichText::new(&spec.label).size(12.0).color(color);
                glass::focusable_label_popover(ui, t, &spec.label, &spec.path);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                changed |= override_badge_and_reset(ui, lang, &spec.label, is_ov, || {
                    sim.clear_param_override(&spec.path, chrome)
                });
                let def_txt = match lang {
                    UiLang::Zh => format!("默认 {:.3}", spec.default),
                    UiLang::En => format!("def {:.3}", spec.default),
                    UiLang::Fr => format!("déf. {:.3}", spec.default),
                    UiLang::De => format!("Std. {:.3}", spec.default),
                    UiLang::Uk => format!("тип. {:.3}", spec.default),
                };
                ui.label(
                    RichText::new(def_txt)
                        .size(10.0)
                        .monospace()
                        .color(text_muted()),
                );
            });
        });

        let slider_resp = ui.add(
            Slider::new(&mut val, spec.min..=spec.max)
                .step_by(((spec.max - spec.min) / 400.0).max(1e-5) as f64)
                .clamping(egui::SliderClamping::Never),
        );
        glass::a11y_name(
            &slider_resp,
            live_param_a11y_name(lang, &spec.label, &spec.path),
        );
        if slider_resp.changed() && sim.set_param_override(&spec.path, val, chrome) {
            changed = true;
        }
    }
    changed
}

pub(super) fn sim_field_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
    (label, sym): (&str, Option<&str>),
    eff: T,
    slot: fn(&mut SimSettingsOverrides) -> &mut Option<T>,
    widget: impl FnOnce(&mut Ui, &mut T, egui::Id) -> bool,
) -> bool {
    let lang = chrome.lang;
    let is_ov = {
        let mut s = sim.overrides().sim.clone();
        slot(&mut s).is_some()
    };
    let mut val = eff;
    let mut next_override: Option<Option<T>> = None;
    let label_id = ui
        .horizontal(|ui| {
            let label_resp = ui.label(label);
            if let Some(tex) = sym {
                formula(ui, tex);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if override_badge_and_reset(ui, lang, label, is_ov, || true) {
                    next_override = Some(None);
                }
            });
            label_resp.id
        })
        .inner;
    let prev_slider_w = ui.spacing().slider_width;
    ui.spacing_mut().slider_width = (ui.available_width() - 78.0).clamp(96.0, 180.0);
    if widget(ui, &mut val, label_id) {
        next_override = Some(Some(val));
    }
    ui.spacing_mut().slider_width = prev_slider_w;
    match next_override {
        Some(replacement) => sim.update_sim_overrides(|s| *slot(s) = replacement, chrome),
        None => false,
    }
}

fn simulation_core_section(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
) -> bool {
    let lang = chrome.lang;
    let mut changed = false;
    section_header(ui, lang.tr(Msg::SimulationIntegrator));
    let base_v2 = sim.base_config().simulation.target_velocity;
    let eff = sim.effective_config().simulation.clone();

    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::TimeStep), Some("Δt")),
        eff.dt,
        |ov| &mut ov.dt,
        |ui, v, label_id| {
            ui.add(
                DragValue::new(v)
                    .speed(0.0001)
                    .range(1e-5..=0.1)
                    .max_decimals(5),
            )
            .labelled_by(label_id);
            (*v - eff.dt).abs() > 1e-7
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::PassesFrame), None),
        eff.passes_per_frame,
        |ov| &mut ov.passes_per_frame,
        |ui, v, label_id| {
            ui.add(Slider::new(v, 1..=MAX_PASSES_PER_FRAME))
                .labelled_by(label_id)
                .changed()
        },
    );
    let max_v2 = (base_v2.abs() * 4.0).max(20.0);
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::TargetMeanSquaredSpeed), Some("⟨v^2⟩")),
        eff.target_velocity,
        |ov| &mut ov.target_velocity,
        |ui, v, label_id| {
            ui.add(Slider::new(v, 0.0..=max_v2).clamping(egui::SliderClamping::Never))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::ThermoCoupling), None),
        eff.target_velocity_strength,
        |ov| &mut ov.target_velocity_strength,
        |ui, v, label_id| {
            ui.add(Slider::new(v, 0.0..=15.0).clamping(egui::SliderClamping::Never))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::Maxvelocity), None),
        eff.max_velocity,
        |ov| &mut ov.max_velocity,
        |ui, v, label_id| {
            ui.add(DragValue::new(v).speed(0.1).range(0.1..=500.0))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::Maxforce), None),
        eff.max_force,
        |ov| &mut ov.max_force,
        |ui, v, label_id| {
            ui.add(DragValue::new(v).speed(50.0).range(1.0..=1_000_000.0))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed
}

#[cfg(test)]
mod tests;
