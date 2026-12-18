//! Equal-axis projections. Periodic links crossing a boundary are omitted, not
//! drawn through the box. Their contacts still count in all measurements.
use super::*;
use crate::ui::{
    glass,
    themes::{color32, pal, Palette},
};
use egui::{pos2, vec2, Align2, EventFilter, FontId, Key, Modifiers, Rect, Role, Sense, Stroke};
use hive_analytics::{
    local::{LocalMap, Site},
    scattering::ReciprocalPlane,
};

mod canvas;
mod projection;
use canvas::{accessible_plot_canvas, accessible_plot_canvas_with_ui};
mod readout;
pub(super) use projection::{aspect, num, spot, MapProjection};
use projection::{paint_response_series, step_cursor};
pub(in crate::lab::view) use readout::{
    format_diffraction_readout, top_three_peaks, wavevector_metrics,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlotTheme {
    pub(super) canvas: Color32,
    pub(super) grid: Color32,
    pub(super) link: Color32,
    pub(super) label: Color32,
    pub(super) highlight: Color32,
    pub(super) primary: Color32,
    pub(super) alert: Color32,
    pub(super) heat_low: Color32,
    pub(super) peak_low: Color32,
    pub(super) peak_high: Color32,
}

impl PlotTheme {
    pub(super) fn from_palette(p: &Palette) -> Self {
        let canvas = if p.dark {
            color32(p.panel_tint).lerp_to_gamma(p.clear, 0.35)
        } else {
            color32(p.panel_tint.map(|c| c + (1.0 - c) * 0.35))
        };
        Self {
            canvas,
            grid: p.border,
            link: p.border_strong,
            label: p.text2,
            highlight: p.strong(),
            primary: p.emerald,
            alert: p.rose,
            heat_low: p.accent,
            peak_low: canvas.lerp_to_gamma(p.accent, 0.70),
            peak_high: p.amber,
        }
    }

    pub(super) fn heat(&self, t: f32) -> Color32 {
        let t = t.clamp(0., 1.);
        if t < 0.5 {
            self.heat_low.lerp_to_gamma(self.primary, 2. * t)
        } else {
            self.primary.lerp_to_gamma(self.alert, 2. * t - 1.)
        }
    }
}

fn grid(
    ui: &mut Ui,
    id_salt: &str,
    height: f32,
    label: &str,
    theme: &PlotTheme,
    paint: impl FnOnce(&egui::Response, &egui::Painter) -> Option<String>,
) -> egui::Response {
    accessible_plot_canvas(ui, id_salt, height, label, |resp, p| {
        p.rect_filled(resp.rect, 10, theme.canvas);
        paint(resp, p)
    })
}

const UV_FULL: Rect = Rect::from_min_max(pos2(0., 0.), pos2(1., 1.));

pub(super) fn has_paint_data(map: &LocalMap, mode: Paint) -> bool {
    mode == Paint::Species
        || map
            .sites
            .iter()
            .any(|s| spot(mode, s, map.probe.target).is_some())
}

pub(super) struct MapView<'a> {
    pub lang: UiLang,
    pub map: &'a LocalMap,
    pub axes: [usize; 2],
    pub colors: &'a [Color32],
    pub mode: Paint,
    pub ruler: &'a mut ruler::Ruler,
    pub cursor: &'a mut Option<usize>,
    pub cache: &'a mut cache::ViewCache,
    pub obs_key: cache::ObsKey,
    pub viewport: &'a mut viewport::Viewport2D,
}

fn handle_map_input(
    ctx: &egui::Context,
    resp: &egui::Response,
    len: usize,
    closest: Option<usize>,
    ruler: &mut ruler::Ruler,
    cursor: &mut Option<usize>,
) {
    if cursor.is_some_and(|i| i >= len) {
        *cursor = None;
    }
    if resp.gained_focus() && cursor.is_none() && len > 0 {
        *cursor = Some(0);
    }
    if resp.has_focus() {
        step_cursor(ctx, cursor, len, 10);
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Backspace)) {
            ruler.pop();
        }
    }
    if (resp.has_focus() || resp.lost_focus())
        && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape))
    {
        let had_state = !ruler.0.is_empty() || cursor.is_some();
        if !ruler.0.is_empty() {
            ruler.clear();
        } else {
            *cursor = None;
        }
        if had_state {
            resp.request_focus();
        }
    }
    let kb_activate = resp.has_focus()
        && ctx.input_mut(|i| {
            i.consume_key(Modifiers::NONE, Key::Enter) || i.consume_key(Modifiers::NONE, Key::Space)
        });
    if resp.clicked() && resp.hover_pos().is_some() {
        if let Some(i) = closest {
            *cursor = Some(i);
            ruler.pick(Some(i));
        } else {
            ruler.clear();
        }
    } else if kb_activate || (resp.clicked() && resp.hover_pos().is_none()) {
        if cursor.is_none() && len > 0 {
            *cursor = Some(0);
        }
        ruler.pick(*cursor);
    }
}

/// Paints the heat-scale legend, or `no_data_hint` in its place when the mode has nothing to show.
fn paint_heat_legend(
    p: &egui::Painter,
    rect: Rect,
    theme: &PlotTheme,
    max: f64,
    no_data_hint: Option<&str>,
) {
    let o = rect.left_bottom() + vec2(12., -13.);
    if let Some(hint) = no_data_hint {
        p.text(
            o,
            Align2::LEFT_CENTER,
            hint,
            FontId::proportional(11.),
            theme.peak_high,
        );
        return;
    }
    for i in 0..64 {
        p.line_segment(
            [o + vec2(i as f32, -2.), o + vec2(i as f32, 2.)],
            Stroke::new(1.2, theme.heat(i as f32 / 63.)),
        );
    }
    p.text(
        o + vec2(72., 0.),
        Align2::LEFT_CENTER,
        format!("0 – {}", num(Some(max))),
        FontId::monospace(10.),
        theme.label,
    );
}

/// Rings the highlighted site and its neighbours and returns its readout (plus any ruler text).
#[allow(clippy::too_many_arguments)]
fn paint_site_highlight(
    p: &egui::Painter,
    map: &LocalMap,
    ruler: &ruler::Ruler,
    theme: &PlotTheme,
    canvas: Rect,
    idx: usize,
    radius: f32,
    project_idx: &dyn Fn(usize) -> egui::Pos2,
) -> Option<String> {
    let s = map.sites.get(idx)?;
    for &j in s.neighbors.iter().flatten() {
        p.circle_stroke(project_idx(j), radius + 2., Stroke::new(1.4, theme.primary));
    }
    p.circle_stroke(
        project_idx(idx),
        radius + 4.,
        Stroke::new(2., theme.highlight),
    );
    let site_text = format!(
        "#{}  {}  z={}",
        s.id,
        map.species[s.kind as usize],
        s.neighbors
            .as_ref()
            .map_or("—".into(), |q| q.len().to_string())
    );
    p.text(
        canvas.min + vec2(10., 8.),
        Align2::LEFT_TOP,
        &site_text,
        FontId::monospace(12.),
        theme.highlight,
    );
    Some(match ruler.summary(map) {
        Some(ruler_text) => format!("{site_text} · {ruler_text}"),
        None => site_text,
    })
}

impl MapView<'_> {
    pub fn draw(&mut self, ui: &mut Ui, height: f32) {
        let theme = PlotTheme::from_palette(&pal());
        let label = self.lang.tr(Msg::LabReal);
        let ctx = ui.ctx().clone();
        let canvas_sense = Sense::click_and_drag();
        accessible_plot_canvas_with_ui(
            ui,
            "lab-map-canvas",
            height,
            label,
            canvas_sense,
            |ui, resp, p| {
                if resp.rect.width() <= 46.0 || resp.rect.height() <= 46.0 {
                    return None;
                }
                let projection_ratio = MapProjection::new(self.map, self.axes).ratio;
                let base_rect = aspect(resp.rect.shrink(23.), projection_ratio);
                // Clicks are handled by `handle_map_input`; the viewport only zooms and pans.
                let _ = self.viewport.handle_input(ui, resp, base_rect);
                let rect = self.viewport.transform_rect(base_rect);
                let (geom, paint, tex) = self.cache.ensure_map(
                    &ctx,
                    cache::MapCacheRequest {
                        obs_key: self.obs_key,
                        map: self.map,
                        axes: self.axes,
                        colors: self.colors,
                        mode: self.mode,
                        outer_rect: resp.rect,
                        viewport: *self.viewport,
                    },
                );
                p.image(tex.id(), resp.rect, UV_FULL, Color32::WHITE);

                let max = paint.max;
                let has_data = paint.has_data;
                let radius = ((rect.area() / self.map.sites.len().max(1) as f32).sqrt() * 0.23)
                    .clamp(1.4, 7.0);
                let closest = geom.closest(rect, resp.hover_pos());
                handle_map_input(
                    &ctx,
                    resp,
                    self.map.sites.len(),
                    closest,
                    self.ruler,
                    self.cursor,
                );

                let project_idx = |idx: usize| {
                    let [nx, ny] = geom.norm_pos[idx];
                    pos2(
                        rect.left() + nx * rect.width(),
                        rect.bottom() - ny * rect.height(),
                    )
                };
                let highlight = closest.or(*self.cursor).or(self.ruler.0.last().copied());
                for (j, &index) in self.ruler.0.iter().enumerate() {
                    if index >= geom.norm_pos.len() {
                        continue;
                    }
                    let pos = project_idx(index);
                    p.circle_stroke(pos, radius + 3.0, Stroke::new(1.5, theme.highlight));
                    p.text(
                        pos + vec2(radius + 5., -radius - 2.),
                        Align2::LEFT_BOTTOM,
                        ["A", "B", "C"][j],
                        FontId::monospace(13.),
                        theme.highlight,
                    );
                }
                let status = highlight.and_then(|idx| {
                    paint_site_highlight(
                        p,
                        self.map,
                        self.ruler,
                        &theme,
                        resp.rect,
                        idx,
                        radius,
                        &project_idx,
                    )
                });
                if self.mode != Paint::Species {
                    let hint = (!has_data).then(|| self.lang.tr(Msg::LabNoReference));
                    paint_heat_legend(p, resp.rect, &theme, max, hint);
                }
                status
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn diffraction(
    ui: &mut Ui,
    lang: UiLang,
    section: &ReciprocalPlane,
    height: f32,
    cursor: &mut Option<usize>,
    cache: &mut cache::ViewCache,
    obs_key: cache::ObsKey,
    viewport: &mut viewport::Viewport2D,
) {
    let theme = PlotTheme::from_palette(&pal());
    let ctx = ui.ctx().clone();
    accessible_plot_canvas_with_ui(
        ui,
        "lab-diffraction-canvas",
        height,
        lang.tr(Msg::LabDiffraction),
        Sense::click_and_drag(),
        |ui, resp, p| {
            if resp.rect.width() <= 46.0 || resp.rect.height() <= 46.0 {
                return None;
            }
            let [sx, sy] = section.spacing.map(|s| s as f32);
            let base_rect = aspect(resp.rect.shrink(23.), (sx / sy).clamp(1e-4, 1e4));
            let _ = viewport.handle_input(ui, resp, base_rect);
            let rect = viewport.transform_rect(base_rect);
            let (data, tex) =
                cache.ensure_diffraction(&ctx, obs_key, section, resp.rect, *viewport);
            p.image(tex.id(), resp.rect, UV_FULL, Color32::WHITE);

            if let Some(i) = *cursor {
                if i >= section.points.len() {
                    *cursor = None;
                }
            }
            if resp.gained_focus() && cursor.is_none() && !section.points.is_empty() {
                *cursor = Some(0);
            }
            if resp.has_focus() {
                step_cursor(&ctx, cursor, section.points.len(), 10);
            }
            if (resp.has_focus() || resp.lost_focus())
                && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape))
            {
                let had_state = cursor.is_some();
                *cursor = None;
                if had_state {
                    resp.request_focus();
                }
            }

            let hover_info = resp
                .hover_pos()
                .and_then(|mouse| data.hit_test(section, rect, mouse));
            let cursor_info = cursor.and_then(|idx| {
                let pt = section.points.get(idx)?;
                if section.order <= 0 {
                    return None;
                }
                let scale = rect.size() / (2.0 * section.order as f32);
                let pos = rect.center() + vec2(pt.index[0] as f32, -pt.index[1] as f32) * scale;
                Some((pos, pt.index[0], pt.index[1], pt.intensity))
            });
            let info = hover_info.or(cursor_info);
            let (text, status) = if let Some((pos, h, k, v)) = info {
                p.circle_stroke(pos, 7., Stroke::new(1.3, theme.highlight));
                let readout = format_diffraction_readout(h, k, v, section.spacing);
                (readout.clone(), Some(readout))
            } else {
                ("log(1 + S)    ±k".to_owned(), None)
            };
            p.text(
                resp.rect.left_bottom() + vec2(11., -7.),
                Align2::LEFT_BOTTOM,
                text,
                FontId::monospace(11.),
                theme.label,
            );
            p.text(
                resp.rect.right_bottom() + vec2(-11., -7.),
                Align2::RIGHT_BOTTOM,
                format!("N = {}", section.particles),
                FontId::monospace(11.),
                theme.label,
            );
            status
        },
    );
}

pub(super) fn response(ui: &mut Ui, lang: UiLang, study: &Study, metric: Metric, case: &mut usize) {
    let theme = PlotTheme::from_palette(&pal());
    let ctx = ui.ctx().clone();
    grid(
        ui,
        "lab-response-canvas",
        214.,
        lang.tr(Msg::LabCurve),
        &theme,
        |resp, p| {
            let rect = resp.rect.shrink2(vec2(20., 24.));
            let stats: Vec<_> = study.conditions.iter().map(|c| c.stats(metric)).collect();
            if resp.has_focus() && !stats.is_empty() {
                let mut cur = Some((*case).min(stats.len() - 1));
                if step_cursor(&ctx, &mut cur, stats.len(), 5) {
                    if let Some(next) = cur {
                        *case = next;
                    }
                }
            }
            if resp.has_focus() || resp.lost_focus() {
                ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
            }
            let min = stats
                .iter()
                .flatten()
                .map(|s| s.mean - s.sem.unwrap_or_default())
                .fold(f64::INFINITY, f64::min);
            let max = stats
                .iter()
                .flatten()
                .map(|s| s.mean + s.sem.unwrap_or_default())
                .fold(f64::NEG_INFINITY, f64::max);
            if !min.is_finite() {
                p.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "—",
                    FontId::proportional(24.),
                    theme.label,
                );
                return None;
            }
            let x = |i: usize| {
                rect.left() + 68. + (i as f32 + 0.5) * (rect.width() - 68.) / stats.len() as f32
            };
            if let Some(m) = resp.interact_pointer_pos() {
                *case = (0..stats.len())
                    .min_by(|&i, &j| (m.x - x(i)).abs().total_cmp(&(m.x - x(j)).abs()))
                    .unwrap_or(0);
            }
            let pad = ((max - min) * 0.12).max(min.abs() * 0.001).max(1e-8);
            paint_response_series(p, rect, &theme, study, &stats, *case, min - pad, max + pad);
            study.conditions.get(*case).map(|cond| {
                let cond_label = cond.value.map_or_else(
                    || lang.tr(Msg::LabSingle).to_owned(),
                    |v| num(Some(v as f64)),
                );
                let mean = stats.get(*case).and_then(|s| s.map(|e| e.mean));
                format!("{cond_label}: {}", num(mean))
            })
        },
    );
}

#[cfg(test)]
mod a11y_tests;
#[cfg(test)]
mod tests;
