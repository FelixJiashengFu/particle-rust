//! Controls for runs at constant pressure.

use egui::{DragValue, RichText, Slider, Ui};
use hive_core::BarostatMode;

use super::{sim_combo_row, sim_field_row};
use crate::app_state::{SimConfigState, UiChromeState};
use crate::ui::i18n::{barostat_label, Msg};
use crate::ui::theme::{amber, text_muted};

pub(super) fn barostat_section(
    ui: &mut Ui,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
) -> bool {
    let lang = chrome.lang;
    let eff = sim.effective_config().simulation.clone();
    let mut changed = sim_combo_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::Barostat), "sim_barostat"),
        eff.barostat,
        (
            &[BarostatMode::None, BarostatMode::CellRescale],
            barostat_label,
        ),
        |ov| &mut ov.barostat,
    );
    if eff.barostat.is_none() {
        return changed;
    }
    let mut note = |msg, color| ui.label(RichText::new(lang.tr(msg)).size(11.0).color(color));
    note(Msg::BarostatNote, text_muted());
    if eff.target_pressure <= 0.0 {
        note(Msg::BarostatLowPressure, amber());
    }
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::TargetPressure), Some("P_0")),
        eff.target_pressure,
        |ov| &mut ov.target_pressure,
        |ui, v, label_id| {
            ui.add(DragValue::new(v).speed(0.01).max_decimals(4))
                .labelled_by(label_id)
                .changed()
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::BarostatTime), Some("τ_P")),
        eff.barostat_tau,
        |ov| &mut ov.barostat_tau,
        |ui, v, label_id| {
            ui.add(
                Slider::new(v, 0.05..=20.0)
                    .logarithmic(true)
                    .clamping(egui::SliderClamping::Never),
            )
            .labelled_by(label_id)
            .changed()
        },
    );
    changed |= sim_field_row(
        ui,
        sim,
        chrome,
        (lang.tr(Msg::CompressibilityEstimate), Some("β")),
        eff.compressibility,
        |ov| &mut ov.compressibility,
        |ui, v, label_id| {
            ui.add(
                Slider::new(v, 1e-3..=10.0)
                    .logarithmic(true)
                    .clamping(egui::SliderClamping::Never),
            )
            .labelled_by(label_id)
            .changed()
        },
    );
    changed
}

#[cfg(test)]
mod tests {
    use hive_core::{find_preset, BarostatMode, BoundaryMode};

    use super::super::show_params_tab;
    use crate::app_state::StudioState;
    use crate::ui::i18n::{Msg, UiLang};

    fn labels(state: &mut StudioState) -> Vec<String> {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(420.0, 2400.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                show_params_tab(ui, &mut state.sim, &mut state.chrome);
            });
        });
        out.textures_delta.clear();
        let update = out.platform_output.accesskit_update.expect("accesskit");
        update
            .nodes
            .iter()
            .filter_map(|(_, node)| node.value().or_else(|| node.label()).map(str::to_owned))
            .collect()
    }

    fn preset_state(lang: UiLang) -> StudioState {
        let preset = find_preset("31_constant_pressure_fluid").unwrap();
        StudioState::from_yaml(preset.yaml, None, None, 1, lang).unwrap()
    }

    #[test]
    fn pressure_controls_follow_the_barostat() {
        for lang in UiLang::ALL {
            let mut state = preset_state(lang);
            let details = [
                Msg::TargetPressure,
                Msg::BarostatTime,
                Msg::CompressibilityEstimate,
                Msg::BarostatNote,
            ];
            let shown = labels(&mut state);
            let has = |shown: &[String], msg: Msg| shown.iter().any(|l| l == lang.tr(msg));
            assert!(has(&shown, Msg::Barostat), "{shown:?}");
            for msg in details {
                assert!(has(&shown, msg), "{lang:?}: {}", lang.tr(msg));
            }
            assert!(!has(&shown, Msg::BarostatLowPressure));

            // The slider of the preset and the field below show the same setting.
            let StudioState { sim, chrome, .. } = &mut state;
            assert!(sim.set_param_override("simulation.targetPressure", 2.0, chrome));
            assert!(sim.update_sim_overrides(|s| s.target_pressure = Some(0.0), chrome));
            assert_eq!(sim.effective_config().simulation.target_pressure, 0.0);
            assert!(has(&labels(&mut state), Msg::BarostatLowPressure));

            let StudioState { sim, chrome, .. } = &mut state;
            assert!(sim.update_sim_overrides(|s| s.barostat = Some(BarostatMode::None), chrome));
            let shown = labels(&mut state);
            assert!(has(&shown, Msg::Barostat));
            for msg in details {
                assert!(!has(&shown, msg), "{lang:?}: {}", lang.tr(msg));
            }
        }
    }

    #[test]
    fn an_unsuitable_change_is_refused_and_reported() {
        let mut state = preset_state(UiLang::En);
        let StudioState { sim, chrome, .. } = &mut state;
        let walls = |s: &mut hive_core::SimSettingsOverrides| {
            s.boundary = Some(BoundaryMode::Reflect);
        };
        assert!(!sim.update_sim_overrides(walls, chrome));
        let simulation = &sim.effective_config().simulation;
        assert_eq!(simulation.boundary, BoundaryMode::Periodic);
        assert_eq!(simulation.barostat, BarostatMode::CellRescale);
    }
}
