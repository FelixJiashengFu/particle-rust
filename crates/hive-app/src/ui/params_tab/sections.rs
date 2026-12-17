use std::collections::BTreeMap;

use egui::{CollapsingHeader, DragValue, RichText, Slider, Ui};
use hive_core::{BoundaryMode, IntegratorMode, SimSettingsOverrides, ThermostatMode};

use super::a11y::{force_field_param_a11y_name, force_symbol, override_badge_and_reset};
use super::sim_field_row;
use crate::app_state::{SimConfigState, UiChromeState};
use crate::ui::glass;
use crate::ui::i18n::{boundary_label, integrator_label, thermostat_label, Msg, UiLang};
use crate::ui::math::formula_styled_focusable;
use crate::ui::theme::{amber, labeled_combo_box, section_header, text_primary, text_secondary};

type ModeChoices<'a, T> = (&'a [T], fn(UiLang, T) -> &'static str);

fn sim_combo_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
    (label, id_salt): (&str, &str),
    eff: T,
    (modes, label_fn): ModeChoices<'_, T>,
    slot: fn(&mut SimSettingsOverrides) -> &mut Option<T>,
) -> bool {
    let lang = chrome.lang;
    let is_ov = {
        let mut s = sim.overrides().sim.clone();
        slot(&mut s).is_some()
    };
    let mut val = eff;
    let mut next_override: Option<Option<T>> = None;
    ui.horizontal(|ui| {
        labeled_combo_box(ui, label, id_salt, label_fn(lang, val), None, |ui| {
            for &mode in modes {
                if ui
                    .selectable_value(&mut val, mode, label_fn(lang, mode))
                    .changed()
                {
                    next_override = Some(Some(val));
                }
            }
        });
        if override_badge_and_reset(ui, lang, label, is_ov, || true) {
            next_override = Some(None);
        }
    });
    match next_override {
        Some(replacement) => sim.update_sim_overrides(|s| *slot(s) = replacement, chrome),
        None => false,
    }
}

pub(super) fn simulation_modes_section(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
) -> bool {
    let lang = chrome.lang;
    let eff = sim.effective_config().simulation.clone();
    let mut changed = false;

    changed |= sim_combo_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::Boundary), "sim_boundary"),
        eff.boundary,
        (
            &[
                BoundaryMode::Periodic,
                BoundaryMode::SoftWall,
                BoundaryMode::Reflect,
            ],
            boundary_label,
        ),
        |ov| &mut ov.boundary,
    );
    changed |= sim_combo_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::Integrator), "sim_integrator"),
        eff.integrator,
        (
            &[
                IntegratorMode::VelocityVerlet,
                IntegratorMode::Langevin,
                IntegratorMode::Minimize,
            ],
            integrator_label,
        ),
        |ov| &mut ov.integrator,
    );
    changed |= sim_combo_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::Thermostat), "sim_thermostat"),
        eff.thermostat,
        (
            &[
                ThermostatMode::None,
                ThermostatMode::Berendsen,
                ThermostatMode::Langevin,
                ThermostatMode::NoseHoover,
            ],
            thermostat_label,
        ),
        |ov| &mut ov.thermostat,
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::LangevinFriction), Some("γ")),
        eff.langevin_gamma,
        |ov| &mut ov.langevin_gamma,
        |ui, v, label_id| {
            ui.add(Slider::new(v, 0.0..=10.0).clamping(egui::SliderClamping::Never))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed
}

pub(super) fn soft_wall_section(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
) -> bool {
    let eff = sim.effective_config().simulation.clone();
    if eff.boundary != BoundaryMode::SoftWall {
        return false;
    }
    let lang = chrome.lang;
    let mut changed = false;
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::WallLengthScale), Some("σ")),
        eff.wall_sigma,
        |ov| &mut ov.wall_sigma,
        |ui, v, label_id| {
            ui.add(DragValue::new(v).speed(0.05).range(0.1..=50.0))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::WallEnergyScale), Some("ε")),
        eff.wall_epsilon,
        |ov| &mut ov.wall_epsilon,
        |ui, v, label_id| {
            ui.add(
                DragValue::new(v)
                    .speed(0.0001)
                    .range(0.0..=10.0)
                    .max_decimals(5),
            )
            .labelled_by(label_id)
            .changed()
        },
    );
    changed
}

pub(super) fn force_field_section(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
) -> bool {
    let lang = chrome.lang;
    let editable = crate::ui::param_metadata::list_editable_force_params(sim.base_config());
    if editable.is_empty() {
        return false;
    }
    let mut changed = false;
    section_header(ui, lang.tr(Msg::ForceFieldParameters));
    let mut grouped: BTreeMap<String, Vec<crate::ui::param_metadata::EditableForceParam>> =
        BTreeMap::new();
    for item in editable {
        grouped.entry(item.group.clone()).or_default().push(item);
    }

    for (group, items) in grouped {
        let display_group = match lang {
            UiLang::Zh => group.replace("(global)", "(全局)"),
            UiLang::Uk => group.replace("(global)", "(глобально)"),
            UiLang::En | UiLang::Fr | UiLang::De => group.clone(),
        };
        let any_overridden = items.iter().any(|it| sim.has_param_override(&it.path));
        let header_title = if any_overridden {
            format!("{display_group} (*)")
        } else {
            display_group.clone()
        };
        CollapsingHeader::new(RichText::new(header_title).color(if any_overridden {
            amber()
        } else {
            text_primary()
        }))
        .id_salt(format!("fg_{group}"))
        .default_open(any_overridden)
        .show(ui, |ui| {
            for item in items {
                let is_ov = sim.has_param_override(&item.path);
                let mut val = sim.current_param_value(&item.path, item.value);
                ui.horizontal(|ui| {
                    let color = if is_ov { amber() } else { text_secondary() };
                    if let Some(symbol) = force_symbol(&item.label) {
                        let resp = formula_styled_focusable(ui, symbol, 14.0, color);
                        glass::accessible_popover_text(ui, &resp, &item.path);
                    } else {
                        let text = RichText::new(&item.label).size(11.5).color(color);
                        glass::focusable_label_popover(ui, text, &item.label, &item.path);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let reset_target = format!("{group}: {}", item.label);
                        changed |= override_badge_and_reset(ui, lang, &reset_target, is_ov, || {
                            sim.clear_param_override(&item.path, chrome)
                        });
                    });
                });
                let slider_resp = ui.add(
                    Slider::new(&mut val, item.min..=item.max)
                        .clamping(egui::SliderClamping::Never),
                );
                glass::a11y_name(
                    &slider_resp,
                    force_field_param_a11y_name(lang, &group, &item.label),
                );
                if slider_resp.changed() && sim.set_param_override(&item.path, val, chrome) {
                    changed = true;
                }
            }
        });
    }
    changed
}
