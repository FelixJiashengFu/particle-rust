use egui::{DragValue, RichText, Ui};
use egui_plot::{PlotPoints, Polygon};

use crate::app_state::ActivePlotBrush;
use crate::ui::glass::a11y_name;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{brush_fg, brush_fill, compact_button, pill_badge, text_muted};

/// Identifies which plot brush an inline numeric range bar controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::ui) enum BrushKind {
    Velocity,
    ClusterSize,
    Density { axis: usize },
}

/// Configuration for [`brush_status_row`].
pub(in crate::ui) struct BrushBarSpec {
    pub id_salt: &'static str,
    pub kind: BrushKind,
    pub active_label: Option<String>,
    /// Optional `(matched, total)` particle count shown while this plot's brush is active.
    pub matched_count: Option<(usize, usize)>,
}

/// Normalizes continuous `[min, max]` bounds, swapping if `min > max` and sanitizing non-finite values.
pub(in crate::ui) fn normalize_brush_range(min: f64, max: f64) -> (f64, f64) {
    let a = if min.is_finite() { min } else { 0.0 };
    let b = if max.is_finite() { max } else { a };
    // ActivePlotBrush stores f32 bounds. Finite f64 input can still overflow on conversion.
    let bound = |value: f64| value.clamp(f32::MIN as f64, f32::MAX as f64);
    (bound(a.min(b)), bound(a.max(b)))
}

/// Normalizes cluster-size `[min, max]` bounds into sorted integer bounds clamped to `>= 1.0`.
pub(in crate::ui) fn normalize_cluster_brush_range(min: f64, max: f64) -> (f64, f64) {
    let (lo, hi) = normalize_brush_range(min, max);
    (lo.round().max(1.0), hi.round().max(1.0))
}

/// Converts cluster-size draft bounds into an `ActivePlotBrush::ClusterSize`, expanding single-size
/// selections by `±0.45` so the histogram band stays visible and matches `ceil`/`floor` display.
pub(in crate::ui) fn cluster_brush_from_bounds(min: f64, max: f64) -> ActivePlotBrush {
    let (lo, hi) = normalize_cluster_brush_range(min, max);
    if (hi - lo) < 0.9 {
        ActivePlotBrush::ClusterSize {
            min_size: (lo - 0.45) as f32,
            max_size: (hi + 0.45) as f32,
        }
    } else {
        ActivePlotBrush::ClusterSize {
            min_size: lo as f32,
            max_size: hi as f32,
        }
    }
}

/// Applies draft `(min, max)` bounds to `active_brush` for `kind`, normalizing `draft` in place.
pub(in crate::ui) fn apply_brush_draft(
    kind: BrushKind,
    draft: &mut (f64, f64),
    active_brush: &mut Option<ActivePlotBrush>,
) {
    match kind {
        BrushKind::Velocity => {
            let (lo, hi) = normalize_brush_range(draft.0, draft.1);
            let lo = lo.max(0.0);
            let hi = hi.max(lo);
            *draft = (lo, hi);
            *active_brush = Some(ActivePlotBrush::Velocity {
                min: lo as f32,
                max: hi as f32,
            });
        }
        BrushKind::ClusterSize => {
            let (lo, hi) = normalize_cluster_brush_range(draft.0, draft.1);
            *draft = (lo, hi);
            *active_brush = Some(cluster_brush_from_bounds(lo, hi));
        }
        BrushKind::Density { axis } => {
            let (lo, hi) = normalize_brush_range(draft.0, draft.1);
            *draft = (lo, hi);
            *active_brush = Some(ActivePlotBrush::Density {
                axis,
                min: lo as f32,
                max: hi as f32,
            });
        }
    }
}

fn brush_drag_value<'a>(kind: BrushKind, value: &'a mut f64) -> DragValue<'a> {
    match kind {
        BrushKind::Velocity => DragValue::new(value)
            .speed(0.05)
            .range(0.0..=1.0e6)
            .max_decimals(2),
        BrushKind::ClusterSize => DragValue::new(value)
            .speed(1.0)
            .range(1.0..=1.0e6)
            .fixed_decimals(0),
        BrushKind::Density { .. } => DragValue::new(value).speed(0.1).max_decimals(2),
    }
}

/// Renders a polarity-aware vertical selection band over `[x_min, x_max]` on an `egui_plot`.
pub(in crate::ui) fn draw_brush_band(plot_ui: &mut egui_plot::PlotUi<'_>, x_min: f64, x_max: f64) {
    let bounds = plot_ui.plot_bounds();
    let y_lo = bounds.min()[1];
    let y_hi = bounds.max()[1];
    if !y_lo.is_finite() || !y_hi.is_finite() || y_hi <= y_lo {
        return;
    }
    let pts = PlotPoints::new(vec![
        [x_min, y_lo],
        [x_max, y_lo],
        [x_max, y_hi],
        [x_min, y_hi],
    ]);
    plot_ui.polygon(
        Polygon::new("", pts)
            .fill_color(brush_fill())
            .stroke(egui::Stroke::new(1.2, brush_fg())),
    );
}

/// Shows the active brushed range badge, inline keyboard/pointer `Min`/`Max`/`Apply` controls,
/// and a `Clear brush` action above a brushable plot.
pub(in crate::ui) fn brush_status_row(
    ui: &mut Ui,
    lang: UiLang,
    spec: BrushBarSpec,
    draft: &mut (f64, f64),
    active_brush: &mut Option<ActivePlotBrush>,
) {
    ui.push_id(spec.id_salt, |ui| {
        ui.horizontal_wrapped(|ui| {
            if let Some(label) = spec.active_label {
                let badge = match spec.matched_count {
                    Some((matched, total)) if total > 0 => {
                        format!("{} {label} ({matched} / {total})", lang.tr(Msg::Brush))
                    }
                    _ => format!("{} {label}", lang.tr(Msg::Brush)),
                };
                pill_badge(ui, &badge, brush_fg(), brush_fill());
                if compact_button(ui, lang.tr(Msg::ClearBrush)).clicked() {
                    *active_brush = None;
                }
            } else {
                ui.label(
                    RichText::new(lang.tr(Msg::DragHorizontallyOrClickABarToHighlight))
                        .size(10.5)
                        .color(text_muted()),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            let scope = match spec.kind {
                BrushKind::Velocity => lang.tr(Msg::Speeds),
                BrushKind::ClusterSize => lang.tr(Msg::Clusters),
                BrushKind::Density { .. } => {
                    if spec.id_salt == "materials_brush" {
                        lang.tr(Msg::Materials)
                    } else {
                        lang.tr(Msg::Density)
                    }
                }
            };
            let min_label = ui.label(RichText::new(lang.tr(Msg::BrushMin)).size(11.0));
            let min_resp = ui
                .add(brush_drag_value(spec.kind, &mut draft.0))
                .labelled_by(min_label.id);
            a11y_name(&min_resp, format!("{}: {scope}", lang.tr(Msg::BrushMin)));
            let max_label = ui.label(RichText::new(lang.tr(Msg::BrushMax)).size(11.0));
            let max_resp = ui
                .add(brush_drag_value(spec.kind, &mut draft.1))
                .labelled_by(max_label.id);
            a11y_name(&max_resp, format!("{}: {scope}", lang.tr(Msg::BrushMax)));
            let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
            let submitted = (min_resp.lost_focus() || max_resp.lost_focus()) && enter_pressed;
            if compact_button(ui, lang.tr(Msg::BrushApply)).clicked() || submitted {
                apply_brush_draft(spec.kind, draft, active_brush);
            }
        });
    });
}

/// Reads primary-button horizontal drag ranges or single clicks from a `PlotResponse`.
pub(in crate::ui) fn read_horizontal_brush<R>(
    resp: &egui_plot::PlotResponse<R>,
    plot_id: u8,
    anchor: &mut Option<(u8, f64)>,
    click_half_width: f64,
) -> Option<(f64, f64)> {
    let r = &resp.response;
    if r.drag_started_by(egui::PointerButton::Primary) {
        if let Some(pos) = r.interact_pointer_pos() {
            let x = resp.transform.value_from_position(pos).x;
            if x.is_finite() {
                *anchor = Some((plot_id, x));
            }
        }
    }
    if r.dragged_by(egui::PointerButton::Primary) {
        if let (Some((id, start_x)), Some(pos)) = (*anchor, r.interact_pointer_pos()) {
            if id == plot_id {
                let cur_x = resp.transform.value_from_position(pos).x;
                if cur_x.is_finite() {
                    return Some((start_x.min(cur_x), start_x.max(cur_x)));
                }
            }
        }
    }
    if r.drag_stopped() && anchor.is_some_and(|(id, _)| id == plot_id) {
        *anchor = None;
    }
    if r.clicked_by(egui::PointerButton::Primary) {
        if let Some(pos) = r.interact_pointer_pos() {
            let x = resp.transform.value_from_position(pos).x;
            if x.is_finite() {
                let hw = click_half_width.max(1e-3);
                return Some((x - hw, x + hw));
            }
        }
    }
    None
}
