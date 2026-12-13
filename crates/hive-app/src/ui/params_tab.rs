use crate::ui::i18n::Msg;
use std::collections::BTreeMap;

use egui::{CollapsingHeader, DragValue, RichText, ScrollArea, Slider, Ui, Vec2};
use hive_core::{
    BoundaryMode, IntegratorMode, SimSettingsOverrides, ThermostatMode, MAX_PASSES_PER_FRAME,
};

use crate::app_state::StudioState;
use crate::ui::glass;
use crate::ui::i18n::{boundary_label, integrator_label, thermostat_label, UiLang};
use crate::ui::math::{formula, formula_styled};
use crate::ui::theme::{
    amber, amber_dim, labeled_combo_box, labeled_compact_button, pill_badge, section_header,
    text_muted, text_primary, text_secondary,
};

/// Canonical force coefficients get their conventional printed symbols. The YAML key
/// remains in the tooltip. Unknown coefficients and user-defined labels stay literal.
fn force_symbol(key: &str) -> Option<&str> {
    Some(match key {
        "De" | "de" => "D_e",
        "r0" => "r_0",
        "re" => "r_e",
        "epsilon" => "ε",
        "sigma" => "σ",
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "kappa" => "κ",
        "lambda" => "λ",
        "lambda1" => "λ_1",
        "lambda2" => "λ_2",
        "lambda3" => "λ_3",
        "cosTheta0" => r"\mathrm{cos}(θ_0)",
        "fx" => "F_x",
        "fy" => "F_y",
        "fz" => "F_z",
        "ex" => "E_x",
        "ey" => "E_y",
        "ez" => "E_z",
        "bx" => "B_x",
        "by" => "B_y",
        "bz" => "B_z",
        "cutoff" => "r_c",
        key if key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic() => key,
        _ => return None,
    })
}

fn force_param_spoken_name(lang: UiLang, key: &str) -> Option<&'static str> {
    Some(match (lang, key) {
        (UiLang::En, "De" | "de") => "well depth De",
        (UiLang::Zh, "De" | "de") => "势阱深度 De",
        (UiLang::Uk, "De" | "de") => "глибина ями De",
        (UiLang::En, "r0") => "equilibrium distance r0",
        (UiLang::Zh, "r0") => "平衡距离 r0",
        (UiLang::Uk, "r0") => "рівноважна відстань r0",
        (UiLang::En, "re") => "equilibrium distance re",
        (UiLang::Zh, "re") => "平衡距离 re",
        (UiLang::Uk, "re") => "рівноважна відстань re",
        (UiLang::En, "epsilon") => "energy scale epsilon",
        (UiLang::Zh, "epsilon") => "能量尺度 epsilon",
        (UiLang::Uk, "epsilon") => "енергетичний масштаб epsilon",
        (UiLang::En, "sigma") => "length scale sigma",
        (UiLang::Zh, "sigma") => "长度尺度 sigma",
        (UiLang::Uk, "sigma") => "масштаб довжини sigma",
        (UiLang::En, "alpha") => "alpha",
        (UiLang::Zh, "alpha") => "参数 alpha",
        (UiLang::Uk, "alpha") => "параметр alpha",
        (UiLang::En, "beta") => "beta",
        (UiLang::Zh, "beta") => "参数 beta",
        (UiLang::Uk, "beta") => "параметр beta",
        (UiLang::En, "gamma") => "gamma",
        (UiLang::Zh, "gamma") => "参数 gamma",
        (UiLang::Uk, "gamma") => "параметр gamma",
        (UiLang::En, "kappa") => "kappa",
        (UiLang::Zh, "kappa") => "参数 kappa",
        (UiLang::Uk, "kappa") => "параметр kappa",
        (UiLang::En, "lambda") => "lambda",
        (UiLang::Zh, "lambda") => "参数 lambda",
        (UiLang::Uk, "lambda") => "параметр lambda",
        (UiLang::En, "lambda1") => "lambda 1",
        (UiLang::Zh, "lambda1") => "参数 lambda 1",
        (UiLang::Uk, "lambda1") => "параметр lambda 1",
        (UiLang::En, "lambda2") => "lambda 2",
        (UiLang::Zh, "lambda2") => "参数 lambda 2",
        (UiLang::Uk, "lambda2") => "параметр lambda 2",
        (UiLang::En, "lambda3") => "lambda 3",
        (UiLang::Zh, "lambda3") => "参数 lambda 3",
        (UiLang::Uk, "lambda3") => "параметр lambda 3",
        (UiLang::En, "cosTheta0") => "cosine theta 0",
        (UiLang::Zh, "cosTheta0") => "平衡角余弦 cos(theta 0)",
        (UiLang::Uk, "cosTheta0") => "косинус кута cos(theta 0)",
        (UiLang::En, "fx") => "force X",
        (UiLang::Zh, "fx") => "X 方向力",
        (UiLang::Uk, "fx") => "сила X",
        (UiLang::En, "fy") => "force Y",
        (UiLang::Zh, "fy") => "Y 方向力",
        (UiLang::Uk, "fy") => "сила Y",
        (UiLang::En, "fz") => "force Z",
        (UiLang::Zh, "fz") => "Z 方向力",
        (UiLang::Uk, "fz") => "сила Z",
        (UiLang::En, "ex") => "electric field X",
        (UiLang::Zh, "ex") => "X 方向电场",
        (UiLang::Uk, "ex") => "електричне поле X",
        (UiLang::En, "ey") => "electric field Y",
        (UiLang::Zh, "ey") => "Y 方向电场",
        (UiLang::Uk, "ey") => "електричне поле Y",
        (UiLang::En, "ez") => "electric field Z",
        (UiLang::Zh, "ez") => "Z 方向电场",
        (UiLang::Uk, "ez") => "електричне поле Z",
        (UiLang::En, "bx") => "magnetic field X",
        (UiLang::Zh, "bx") => "X 方向磁场",
        (UiLang::Uk, "bx") => "магнітне поле X",
        (UiLang::En, "by") => "magnetic field Y",
        (UiLang::Zh, "by") => "Y 方向磁场",
        (UiLang::Uk, "by") => "магнітне поле Y",
        (UiLang::En, "bz") => "magnetic field Z",
        (UiLang::Zh, "bz") => "Z 方向磁场",
        (UiLang::Uk, "bz") => "магнітне поле Z",
        (UiLang::En, "cutoff") => "cutoff radius",
        (UiLang::Zh, "cutoff") => "截断半径",
        (UiLang::Uk, "cutoff") => "радіус обрізання",
        _ => return None,
    })
}

fn live_param_a11y_name(lang: UiLang, label: &str, path: &str) -> String {
    if let Some((kind, key)) = label.rsplit_once('.') {
        if path.ends_with(&format!(".{label}")) {
            if let Some(spoken) = force_param_spoken_name(lang, key) {
                return format!("{kind} {spoken}");
            }
        }
    }
    let trimmed = label.trim();
    if trimmed.is_empty() {
        path.to_string()
    } else {
        trimmed.to_string()
    }
}

fn force_field_param_a11y_name(lang: UiLang, group: &str, label: &str) -> String {
    if let Some(spoken) = force_param_spoken_name(lang, label) {
        format!("{group}: {spoken}")
    } else {
        format!("{group}: {label}")
    }
}

fn param_reset_label(lang: UiLang, param_label: &str) -> String {
    let reset = lang.tr(Msg::Reset);
    match lang {
        UiLang::Zh => format!("{reset}{param_label}"),
        UiLang::En | UiLang::Uk => format!("{reset} {param_label}"),
    }
}

fn override_badge_and_reset(
    ui: &mut Ui,
    lang: UiLang,
    param_label: &str,
    overridden: bool,
    reset_fn: impl FnOnce() -> bool,
) -> bool {
    if !overridden {
        return false;
    }
    pill_badge(ui, "(*)", amber(), amber_dim());
    let a11y_name = param_reset_label(lang, param_label);
    if labeled_compact_button(ui, lang.tr(Msg::Reset), &a11y_name, Vec2::splat(24.0))
        .on_hover_text(lang.tr(Msg::RestoreDefaultValueFromYaml))
        .clicked()
    {
        return reset_fn();
    }
    false
}

/// Renders the Live Parameters tab and returns true if any simulation parameter override changed.
pub fn show_params_tab(ui: &mut Ui, state: &mut StudioState) -> bool {
    let mut changed = params_header_bar(ui, state);

    ScrollArea::vertical()
        .id_salt("params_scroll")
        .show(ui, |ui| {
            changed |= live_params_section(ui, state);
            changed |= simulation_core_section(ui, state);
            changed |= simulation_modes_section(ui, state);
            changed |= soft_wall_section(ui, state);
            changed |= force_field_section(ui, state);
        });

    changed
}

fn params_header_bar(ui: &mut Ui, state: &mut StudioState) -> bool {
    let mut changed = false;
    let lang = state.chrome.lang;
    ui.horizontal(|ui| {
        let count = state.sim.overrides.params.len() + state.sim.overrides.sim.override_count();
        if count > 0 {
            let badge_txt = match lang {
                UiLang::Zh => format!("已修改 {count} 项"),
                UiLang::En => format!("{count} modified"),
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
                    !state.sim.overrides.is_empty(),
                    egui::Button::new(lang.tr(Msg::ResetAll)),
                )
                .clicked()
            {
                state.reset_all_overrides();
                changed = true;
            }
        });
    });
    changed
}

fn live_params_section(ui: &mut Ui, state: &mut StudioState) -> bool {
    let lang = state.chrome.lang;
    let live_specs = state.sim.base_config.live_params.clone();
    if live_specs.is_empty() {
        return false;
    }
    let mut changed = false;
    section_header(ui, lang.tr(Msg::YamlParamLiveControls));
    for spec in &live_specs {
        let is_ov = state.has_param_override(&spec.path);
        let mut val = state.current_param_value(&spec.path, spec.default);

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
                formula_styled(ui, tex, 14.0, color).on_hover_text(&spec.path);
            } else {
                ui.label(RichText::new(&spec.label).size(12.0).color(color))
                    .on_hover_text(&spec.path);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                changed |= override_badge_and_reset(ui, lang, &spec.label, is_ov, || {
                    state.clear_param_override(&spec.path)
                });
                let def_txt = match lang {
                    UiLang::Zh => format!("默认 {:.3}", spec.default),
                    UiLang::En => format!("def {:.3}", spec.default),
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
        if slider_resp.changed() && state.set_param_override(&spec.path, val) {
            changed = true;
        }
    }
    changed
}

fn sim_field_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    state: &mut StudioState,
    label: &str,
    sym: Option<&str>,
    eff: T,
    slot: fn(&mut SimSettingsOverrides) -> &mut Option<T>,
    widget: impl FnOnce(&mut Ui, &mut T, egui::Id) -> bool,
) -> bool {
    let lang = state.chrome.lang;
    let is_ov = slot(&mut state.sim.overrides.sim).is_some();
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
        Some(replacement) => state.update_sim_overrides(|sim| *slot(sim) = replacement),
        None => false,
    }
}

fn simulation_core_section(ui: &mut Ui, state: &mut StudioState) -> bool {
    let lang = state.chrome.lang;
    let mut changed = false;
    section_header(ui, lang.tr(Msg::SimulationIntegrator));
    let base_v2 = state.sim.base_config.simulation.target_velocity;
    let eff = state.sim.effective_config.simulation.clone();

    changed |= sim_field_row(
        ui,
        state,
        lang.tr(Msg::TimeStep),
        Some("Δt"),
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
        state,
        lang.tr(Msg::PassesFrame),
        None,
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
        state,
        lang.tr(Msg::TargetMeanSquaredSpeed),
        Some("⟨v^2⟩"),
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
        state,
        lang.tr(Msg::ThermoCoupling),
        None,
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
        state,
        lang.tr(Msg::Maxvelocity),
        None,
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
        state,
        lang.tr(Msg::Maxforce),
        None,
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

fn sim_combo_row<T: Copy + PartialEq>(
    ui: &mut Ui,
    state: &mut StudioState,
    (label, id_salt): (&str, &str),
    eff: T,
    modes: &[T],
    label_fn: fn(UiLang, T) -> &'static str,
    slot: fn(&mut SimSettingsOverrides) -> &mut Option<T>,
) -> bool {
    let lang = state.chrome.lang;
    let is_ov = slot(&mut state.sim.overrides.sim).is_some();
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
        Some(replacement) => state.update_sim_overrides(|sim| *slot(sim) = replacement),
        None => false,
    }
}

fn simulation_modes_section(ui: &mut Ui, state: &mut StudioState) -> bool {
    let lang = state.chrome.lang;
    let eff = state.sim.effective_config.simulation.clone();
    let mut changed = false;

    changed |= sim_combo_row(
        ui,
        state,
        (lang.tr(Msg::Boundary), "sim_boundary"),
        eff.boundary,
        &[
            BoundaryMode::Periodic,
            BoundaryMode::SoftWall,
            BoundaryMode::Reflect,
        ],
        boundary_label,
        |ov| &mut ov.boundary,
    );
    changed |= sim_combo_row(
        ui,
        state,
        (lang.tr(Msg::Integrator), "sim_integrator"),
        eff.integrator,
        &[
            IntegratorMode::VelocityVerlet,
            IntegratorMode::Langevin,
            IntegratorMode::Minimize,
        ],
        integrator_label,
        |ov| &mut ov.integrator,
    );
    changed |= sim_combo_row(
        ui,
        state,
        (lang.tr(Msg::Thermostat), "sim_thermostat"),
        eff.thermostat,
        &[
            ThermostatMode::None,
            ThermostatMode::Berendsen,
            ThermostatMode::Langevin,
            ThermostatMode::NoseHoover,
        ],
        thermostat_label,
        |ov| &mut ov.thermostat,
    );
    changed |= sim_field_row(
        ui,
        state,
        lang.tr(Msg::LangevinFriction),
        Some("γ"),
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

fn soft_wall_section(ui: &mut Ui, state: &mut StudioState) -> bool {
    let eff = state.sim.effective_config.simulation.clone();
    if eff.boundary != BoundaryMode::SoftWall {
        return false;
    }
    let lang = state.chrome.lang;
    let mut changed = false;
    changed |= sim_field_row(
        ui,
        state,
        lang.tr(Msg::WallLengthScale),
        Some("σ"),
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
        state,
        lang.tr(Msg::WallEnergyScale),
        Some("ε"),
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

fn force_field_section(ui: &mut Ui, state: &mut StudioState) -> bool {
    let lang = state.chrome.lang;
    let editable = super::param_metadata::list_editable_force_params(&state.sim.base_config);
    if editable.is_empty() {
        return false;
    }
    let mut changed = false;
    section_header(ui, lang.tr(Msg::ForceFieldParameters));
    let mut grouped: BTreeMap<String, Vec<super::param_metadata::EditableForceParam>> =
        BTreeMap::new();
    for item in editable {
        grouped.entry(item.group.clone()).or_default().push(item);
    }

    for (group, items) in grouped {
        let display_group = match lang {
            UiLang::Zh => group.replace("(global)", "(全局)"),
            UiLang::Uk => group.replace("(global)", "(глобально)"),
            UiLang::En => group.clone(),
        };
        let any_overridden = items.iter().any(|it| state.has_param_override(&it.path));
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
                let is_ov = state.has_param_override(&item.path);
                let mut val = state.current_param_value(&item.path, item.value);
                ui.horizontal(|ui| {
                    let color = if is_ov { amber() } else { text_secondary() };
                    if let Some(symbol) = force_symbol(&item.label) {
                        formula_styled(ui, symbol, 14.0, color).on_hover_text(&item.path);
                    } else {
                        ui.label(RichText::new(&item.label).size(11.5).color(color))
                            .on_hover_text(&item.path);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let reset_target = format!("{group}: {}", item.label);
                        changed |= override_badge_and_reset(ui, lang, &reset_target, is_ov, || {
                            state.clear_param_override(&item.path)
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
                if slider_resp.changed() && state.set_param_override(&item.path, val) {
                    changed = true;
                }
            }
        });
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> StudioState {
        let yaml = r#"
simulation:
  boundary: soft_wall
  size: { width: 20, height: 20, depth: 20 }
  threeDimensions: true
particles:
  A:
    count: 10
    mass: 1.0
    radius: 0.5
"#;
        let mut state = StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap();
        state
            .sim
            .base_config
            .live_params
            .push(hive_core::LiveParamSpec {
                path: "pairwise[0].lj.epsilon".into(),
                label: "lj.epsilon".into(),
                default: 1.0,
                min: 0.1,
                max: 5.0,
            });
        state
    }

    fn run_params_frame(
        ctx: &egui::Context,
        state: &mut StudioState,
        events: Vec<egui::Event>,
    ) -> (bool, egui::FullOutput) {
        let mut changed = false;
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
                changed = show_params_tab(ui, state);
            });
        });
        out.textures_delta.clear();
        (changed, out)
    }

    fn find_topmost_node_center(out: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        let ppp = out.pixels_per_point;
        update
            .nodes
            .iter()
            .filter(|(_, node)| node.label().is_some_and(|l| l == label))
            .filter_map(|(_, node)| {
                let b = node.bounds()?;
                Some(egui::pos2(
                    ((b.x0 + b.x1) * 0.5) as f32 / ppp,
                    ((b.y0 + b.y1) * 0.5) as f32 / ppp,
                ))
            })
            .min_by(|a, b| a.y.total_cmp(&b.y))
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
    fn headless_reset_all_button_clears_param_and_sim_overrides() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let param_path = state.sim.base_config.live_params[0].path.clone();
        state.set_param_override(&param_path, 2.5);
        state.sim.overrides.sim.dt = Some(0.005);
        state.recompute_effective();
        assert!(!state.sim.overrides.is_empty());

        let _ = run_params_frame(&ctx, &mut state, vec![]);
        let (_, out) = run_params_frame(&ctx, &mut state, vec![]);
        let reset_all_pos = find_topmost_node_center(&out, "Reset All").expect("Reset All button");

        let (changed, _) = run_params_frame(&ctx, &mut state, click_events(reset_all_pos));
        assert!(changed);
        assert!(state.sim.overrides.is_empty());
        assert!((state.current_param_value(&param_path, 1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn headless_single_param_reset_button_restores_yaml_default() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let param_path = state.sim.base_config.live_params[0].path.clone();
        state.sim.overrides.params.insert(param_path.clone(), 3.0);
        state.sim.overrides.sim.max_velocity = Some(42.0);
        state.recompute_effective();
        assert!(state.has_param_override(&param_path));

        let _ = run_params_frame(&ctx, &mut state, vec![]);
        let (_, out) = run_params_frame(&ctx, &mut state, vec![]);
        let reset_pos =
            find_topmost_node_center(&out, "Reset lj.epsilon").expect("per-param Reset button");

        let (changed, _) = run_params_frame(&ctx, &mut state, click_events(reset_pos));
        assert!(changed);
        assert!(!state.has_param_override(&param_path));
        // Unrelated sim override must remain intact.
        assert_eq!(state.sim.overrides.sim.max_velocity, Some(42.0));
    }

    #[test]
    fn params_combo_boxes_link_accesskit_labels() {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_params_tab(ui, &mut state);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let combo_labels: Vec<String> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::ComboBox)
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

        for expected in ["Boundary", "Integrator", "Thermostat"] {
            assert!(
                combo_labels.iter().any(|l| l == expected),
                "missing labelled_by `{expected}` in {combo_labels:?}"
            );
        }
    }

    #[test]
    fn params_controls_and_dynamic_sliders_expose_accesskit_names_in_all_locales() {
        for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
            let preset = &hive_core::builtin_presets()[0];
            let mut state =
                StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
            // Ensure SoftWall section renders (all 9 sim_field_row controls).
            state.sim.overrides.sim.boundary = Some(BoundaryMode::SoftWall);
            // Add a live_params slider with canonical symbol so live_params_section renders.
            state
                .sim
                .base_config
                .live_params
                .push(hive_core::LiveParamSpec {
                    path: "pairwise[0].lj.epsilon".into(),
                    label: "lj.epsilon".into(),
                    default: 1.0,
                    min: 0.1,
                    max: 5.0,
                });
            // Override first editable force-field param so its CollapsingHeader defaults open.
            let editable =
                super::super::param_metadata::list_editable_force_params(&state.sim.base_config);
            if let Some(first) = editable.first() {
                state
                    .sim
                    .overrides
                    .params
                    .insert(first.path.clone(), first.value + 0.1);
            }
            state.recompute_effective();

            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(500.0, 2400.0),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                let _ = show_params_tab(ui, &mut state);
            });
            out.textures_delta.clear();
            let update = out
                .platform_output
                .accesskit_update
                .expect("accesskit update");

            let controls: Vec<(egui::Role, Option<String>)> = update
                .nodes
                .iter()
                .filter(|(_, n)| matches!(n.role(), egui::Role::Slider | egui::Role::SpinButton))
                .map(|(_, n)| {
                    (
                        n.role(),
                        crate::ui::theme::accesskit_resolved_name(&update, n),
                    )
                })
                .collect();

            assert!(
                controls.len() >= 10,
                "{lang:?}: expected at least 10 sliders/dragvalues in params_tab, got {}",
                controls.len()
            );
            for (role, name) in &controls {
                assert!(
                    name.as_deref().is_some_and(|s| !s.is_empty()),
                    "{lang:?}: unlabeled {role:?} in params_tab: {controls:?}"
                );
            }

            let names: Vec<&str> = controls.iter().filter_map(|(_, n)| n.as_deref()).collect();
            for msg in [
                Msg::TimeStep,
                Msg::PassesFrame,
                Msg::TargetMeanSquaredSpeed,
                Msg::ThermoCoupling,
                Msg::Maxvelocity,
                Msg::Maxforce,
                Msg::LangevinFriction,
                Msg::WallLengthScale,
                Msg::WallEnergyScale,
            ] {
                let expected = lang.tr(msg);
                assert!(
                    names.contains(&expected),
                    "{lang:?}: missing sim_field_row name `{expected}` in {names:?}"
                );
            }
            let expected_live = live_param_a11y_name(lang, "lj.epsilon", "pairwise[0].lj.epsilon");
            assert!(
                names.contains(&expected_live.as_str()),
                "{lang:?}: missing live_params slider `{expected_live}` in {names:?}"
            );
            if let Some(first) = editable.first() {
                let expected_ff = force_field_param_a11y_name(lang, &first.group, &first.label);
                assert!(
                    names.contains(&expected_ff.as_str()),
                    "{lang:?}: missing force_field slider `{expected_ff}` in {names:?}"
                );
            }
        }
    }

    #[test]
    fn overridden_param_reset_buttons_emit_unique_localized_accesskit_labels() {
        let preset = &hive_core::builtin_presets()[0];
        for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
            let mut state =
                StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
            state
                .sim
                .base_config
                .live_params
                .push(hive_core::LiveParamSpec {
                    path: "pairwise[0].lj.epsilon".into(),
                    label: "lj.epsilon".into(),
                    default: 1.0,
                    min: 0.1,
                    max: 5.0,
                });
            state
                .sim
                .overrides
                .params
                .insert("pairwise[0].lj.epsilon".into(), 2.5);
            state.sim.overrides.sim.dt = Some(0.005);
            state.sim.overrides.sim.boundary = Some(BoundaryMode::Reflect);
            let editable =
                crate::ui::param_metadata::list_editable_force_params(&state.sim.base_config);
            let force_item = editable
                .iter()
                .find(|it| it.path != "pairwise[0].lj.epsilon")
                .expect("at least one editable force param");
            let force_target = format!("{}: {}", force_item.group, force_item.label);
            state
                .sim
                .overrides
                .params
                .insert(force_item.path.clone(), force_item.value + 0.25);
            state.recompute_effective();

            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
            let _ = run_params_frame(&ctx, &mut state, vec![]);
            let (_, out) = run_params_frame(&ctx, &mut state, vec![]);
            let update = out
                .platform_output
                .accesskit_update
                .expect("accesskit update");

            let reset_word = lang.tr(Msg::Reset);
            for (_, node) in &update.nodes {
                if node.role() == egui::Role::Button {
                    assert_ne!(
                        node.label(),
                        Some(reset_word),
                        "{lang:?}: bare Reset button found"
                    );
                }
            }

            let expected = [
                param_reset_label(lang, "lj.epsilon"),
                param_reset_label(lang, lang.tr(Msg::TimeStep)),
                param_reset_label(lang, lang.tr(Msg::Boundary)),
                param_reset_label(lang, &force_target),
            ];
            for label in &expected {
                assert!(
                    label.contains(reset_word),
                    "{lang:?}: Label in Name violated for {label:?}"
                );
                let matches: Vec<_> = update
                    .nodes
                    .iter()
                    .filter(|(_, n)| {
                        n.role() == egui::Role::Button && n.label() == Some(label.as_str())
                    })
                    .collect();
                assert_eq!(
                    matches.len(),
                    1,
                    "{lang:?}: expected exactly one Reset button labeled {label:?}, found {}",
                    matches.len()
                );
                let b = matches[0].1.bounds().expect("reset bounds");
                assert!(
                    b.x1 - b.x0 >= 24.0 && b.y1 - b.y0 >= 24.0,
                    "{lang:?}: Reset button {label:?} too small: {b:?}"
                );
            }
        }
    }
}
