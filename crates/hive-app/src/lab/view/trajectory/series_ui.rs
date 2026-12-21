//! Time-series plot header, metric selector, scan progress, and collapsible frame table.
use super::{TrajectoryAction, TrajectoryState};
use crate::lab::reading::Metric;
use crate::lab::view::{
    plots::{self, num, TrajectoryPlotParams},
    results::metric_caption,
};
use crate::ui::{
    glass,
    i18n::{Msg, UiLang},
    theme::{accent, wash},
};
use egui::{vec2, CollapsingHeader, ComboBox, Grid, RichText, ScrollArea, Ui};

impl TrajectoryState {
    pub(in crate::lab::view) fn show_controls(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        computing: bool,
        metric: &mut Metric,
    ) -> TrajectoryAction {
        let series_action = show_series_panel(ui, l, metric, self);
        ui.add_space(6.);
        let scrubber_action = self.show_scrubber(ui, l, computing);
        if !matches!(scrubber_action, TrajectoryAction::None) {
            scrubber_action
        } else {
            series_action
        }
    }
}

pub(in crate::lab::view) fn show_series_panel(
    ui: &mut Ui,
    l: UiLang,
    metric: &mut Metric,
    trajectory: &TrajectoryState,
) -> TrajectoryAction {
    if !trajectory.is_multi_frame() {
        return TrajectoryAction::None;
    }
    let mut action = TrajectoryAction::None;
    let total = trajectory.frames.len();
    let done = trajectory.summary_done.min(total);
    let scanning = trajectory.summary_scan.is_some();

    egui::Frame::new()
        .fill(wash(12))
        .corner_radius(8)
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.strong(l.tr(Msg::LabTrajectorySeries));
                let combo = ComboBox::from_id_salt("lab-trajectory-metric")
                    .width(160.)
                    .selected_text(l.tr(metric_caption(*metric)))
                    .show_ui(ui, |ui| {
                        for m in Metric::ALL {
                            ui.selectable_value(metric, m, l.tr(metric_caption(m)));
                        }
                    })
                    .response;
                glass::a11y_name(&combo, l.tr(Msg::LabTrajectorySeries));
                if scanning {
                    ui.spinner();
                    ui.small(
                        RichText::new(format!("{} {done} / {total}", l.tr(Msg::LabScanningFrames)))
                            .monospace()
                            .color(accent()),
                    );
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(50));
                }
            });
            ui.add_space(4.);
            let params = TrajectoryPlotParams {
                frames: &trajectory.frames,
                summaries: &trajectory.summaries,
                metric: *metric,
                active_idx: trajectory.active_idx,
                reference_idx: trajectory.reference_idx,
            };
            if let Some(clicked_idx) = plots::trajectory_series(ui, l, &params) {
                action = TrajectoryAction::SelectFrame(clicked_idx);
            }
            ui.add_space(4.);
            let table_action = show_frame_table(ui, l, *metric, trajectory);
            if !matches!(table_action, TrajectoryAction::None) {
                action = table_action;
            }
        });
    action
}

fn show_frame_table(
    ui: &mut Ui,
    l: UiLang,
    metric: Metric,
    trajectory: &TrajectoryState,
) -> TrajectoryAction {
    let mut action = TrajectoryAction::None;
    CollapsingHeader::new(RichText::new(l.tr(Msg::LabFrameTable)).size(12.).strong())
        .id_salt("lab-trajectory-frame-table")
        .default_open(false)
        .show(ui, |ui| {
            ScrollArea::vertical()
                .id_salt("lab-trajectory-frame-table-scroll")
                .max_height(180.)
                .show(ui, |ui| {
                    Grid::new("lab-trajectory-frame-grid")
                        .striped(true)
                        .spacing(vec2(18., 5.))
                        .min_col_width(64.)
                        .show(ui, |ui| {
                            ui.strong(l.tr(Msg::LabFrame));
                            ui.strong(l.tr(Msg::Step));
                            ui.strong("t");
                            ui.strong(l.tr(metric_caption(metric)));
                            ui.end_row();
                            for (idx, frame) in trajectory.frames.iter().enumerate() {
                                let is_active = idx == trajectory.active_idx;
                                let is_ref = trajectory.reference_idx == Some(idx);
                                let label = if is_ref {
                                    format!("{} ({})", idx + 1, l.tr(Msg::LabRefFrame))
                                } else {
                                    format!("{}", idx + 1)
                                };
                                if ui
                                    .selectable_label(is_active, RichText::new(label).monospace())
                                    .clicked()
                                {
                                    action = TrajectoryAction::SelectFrame(idx);
                                }
                                ui.monospace(frame.step.to_string());
                                ui.monospace(num(Some(frame.sim_time)));
                                let val = trajectory
                                    .summaries
                                    .get(idx)
                                    .and_then(Option::as_ref)
                                    .and_then(|r| metric.value(r));
                                ui.monospace(num(val));
                                ui.end_row();
                            }
                        });
                });
        });
    action
}
