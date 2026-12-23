//! Controls of the repulsive box walls.

use egui::{DragValue, Ui};
use hive_core::BoundaryMode;

use super::sim_field_row;
use crate::app_state::{SimConfigState, UiChromeState};
use crate::ui::i18n::Msg;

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
