//! Clickable trajectory time-series plot with active and reference frame markers.
use super::canvas::accessible_plot_canvas;
use super::projection::{num, step_cursor};
use super::PlotTheme;
use crate::lab::reading::{Metric, Reading};
use crate::ui::{
    i18n::{Msg, UiLang},
    themes::pal,
};
use egui::{pos2, vec2, Align2, FontId, Key, Modifiers, Pos2, Rect, Stroke, Ui};
use hive_core::ParticleSnapshot;
use std::sync::Arc;

pub(in crate::lab::view) struct TrajectoryPlotParams<'a> {
    pub frames: &'a [Arc<ParticleSnapshot>],
    pub summaries: &'a [Option<Reading>],
    pub metric: Metric,
    pub active_idx: usize,
    pub reference_idx: Option<usize>,
}

/// Draws a clickable time-series plot for a multi-frame trajectory and returns
/// the newly selected frame index when clicked or navigated via keyboard.
pub(in crate::lab::view) fn trajectory_series(
    ui: &mut Ui,
    lang: UiLang,
    params: &TrajectoryPlotParams<'_>,
) -> Option<usize> {
    let total = params.frames.len();
    if total == 0 {
        return None;
    }
    let theme = PlotTheme::from_palette(&pal());
    let ctx = ui.ctx().clone();
    let mut selected: Option<usize> = None;
    accessible_plot_canvas(
        ui,
        "lab-trajectory-series-canvas",
        164.,
        lang.tr(Msg::LabTrajectorySeries),
        |resp, p| {
            p.rect_filled(resp.rect, 10, theme.canvas);
            let rect = resp.rect.shrink2(vec2(18., 22.));
            if rect.width() <= 76. || rect.height() <= 24. {
                return None;
            }
            if resp.has_focus() {
                let mut cur = Some(params.active_idx.min(total - 1));
                if step_cursor(&ctx, &mut cur, total, (total / 10).max(1)) {
                    if let Some(next) = cur {
                        if next != params.active_idx {
                            selected = Some(next);
                        }
                    }
                }
            }
            if resp.has_focus() || resp.lost_focus() {
                ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
            }
            let x = |i: usize| {
                let left = rect.left() + 68.;
                let span = (rect.width() - 74.).max(1.);
                if total <= 1 {
                    left + span * 0.5
                } else {
                    left + (i as f32 / (total - 1) as f32) * span
                }
            };
            if let Some(pos) = resp.interact_pointer_pos() {
                let nearest = (0..total)
                    .min_by(|&i, &j| (pos.x - x(i)).abs().total_cmp(&(pos.x - x(j)).abs()))
                    .unwrap_or(0);
                if nearest != params.active_idx {
                    selected = Some(nearest);
                }
            }
            let values: Vec<Option<f64>> = (0..total)
                .map(|i| {
                    params
                        .summaries
                        .get(i)
                        .and_then(Option::as_ref)
                        .and_then(|r| params.metric.value(r))
                        .filter(|v| v.is_finite())
                })
                .collect();
            let (min, max) = finite_bounds(&values);
            paint_axes_and_markers(p, rect, &theme, params, &x, min, max);
            if min.is_finite() {
                let pad = ((max - min) * 0.12).max(min.abs() * 0.001).max(1e-8);
                paint_series_curve(p, rect, &theme, &values, params, &x, [min - pad, max + pad]);
            } else {
                p.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "—",
                    FontId::proportional(20.),
                    theme.label,
                );
            }
            let idx = selected.unwrap_or(params.active_idx).min(total - 1);
            let step = params.frames[idx].step;
            let val = values.get(idx).copied().flatten();
            Some(format!(
                "{} {} / {} · {} {} · {}",
                lang.tr(Msg::LabFrame),
                idx + 1,
                total,
                lang.tr(Msg::Step),
                step,
                num(val)
            ))
        },
    );
    selected
}

fn finite_bounds(values: &[Option<f64>]) -> (f64, f64) {
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for v in values.iter().flatten() {
        min = min.min(*v);
        max = max.max(*v);
    }
    (min, max)
}

fn paint_axes_and_markers(
    p: &egui::Painter,
    rect: Rect,
    theme: &PlotTheme,
    params: &TrajectoryPlotParams<'_>,
    x: &dyn Fn(usize) -> f32,
    min: f64,
    max: f64,
) {
    let total = params.frames.len();
    if min.is_finite() {
        let pad = ((max - min) * 0.12).max(min.abs() * 0.001).max(1e-8);
        let (low, high) = (min - pad, max + pad);
        for row in 0..=3 {
            let frac = row as f64 / 3.;
            let v = low + frac * (high - low);
            let py = rect.bottom() - frac as f32 * rect.height();
            p.hline(
                rect.left() + 62.0..=rect.right(),
                py,
                Stroke::new(1., theme.grid),
            );
            p.text(
                pos2(rect.left() + 55., py),
                Align2::RIGHT_CENTER,
                num(Some(v)),
                FontId::monospace(10.),
                theme.label,
            );
        }
    }
    if let Some(ref_idx) = params.reference_idx.filter(|&i| i < total) {
        let rx = x(ref_idx);
        p.vline(
            rx,
            rect.top()..=rect.bottom(),
            Stroke::new(1.5, theme.peak_high),
        );
    }
    let active = params.active_idx.min(total - 1);
    p.vline(
        x(active),
        rect.top()..=rect.bottom(),
        Stroke::new(1.5, theme.primary),
    );
    let tick_indices: Vec<usize> = if total <= 2 {
        (0..total).collect()
    } else {
        vec![0, total / 2, total - 1]
    };
    for idx in tick_indices {
        p.text(
            pos2(x(idx), rect.bottom() + 11.),
            Align2::CENTER_CENTER,
            format!("{}", params.frames[idx].step),
            FontId::monospace(10.),
            theme.label,
        );
    }
}

fn paint_series_curve(
    p: &egui::Painter,
    rect: Rect,
    theme: &PlotTheme,
    values: &[Option<f64>],
    params: &TrajectoryPlotParams<'_>,
    x: &dyn Fn(usize) -> f32,
    bounds: [f64; 2],
) {
    let [low, high] = bounds;
    let total = values.len();
    let y = |v: f64| rect.bottom() - ((v - low) / (high - low)) as f32 * rect.height();
    let draw_dots = total <= 120;
    let mut prev: Option<Pos2> = None;
    for (i, val) in values.iter().enumerate() {
        let Some(v) = val else {
            prev = None;
            continue;
        };
        let pt = pos2(x(i), y(*v));
        if let Some(q) = prev {
            p.line_segment([q, pt], Stroke::new(1.6, theme.primary));
        }
        if draw_dots {
            p.circle_filled(pt, 2.5, theme.primary);
        }
        prev = Some(pt);
    }
    if let Some(ref_idx) = params.reference_idx.filter(|&i| i < total) {
        if let Some(v) = values[ref_idx] {
            let pt = pos2(x(ref_idx), y(v));
            p.circle_stroke(pt, 6.5, Stroke::new(1.6, theme.peak_high));
        }
    }
    let active = params.active_idx.min(total - 1);
    if let Some(v) = values[active] {
        let pt = pos2(x(active), y(v));
        p.circle_stroke(pt, 8., Stroke::new(1.8, theme.highlight));
        p.circle_filled(pt, 4., theme.primary);
    }
}
