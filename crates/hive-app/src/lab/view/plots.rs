//! Equal-axis projections. Periodic links crossing a boundary are omitted, not
//! drawn through the box. Their contacts still count in all measurements.
use super::*;
use crate::ui::themes::{color32, pal, Palette};
use egui::{pos2, vec2, Align2, FontId, Pos2, Rect, Sense, Stroke};
use hive_analytics::{
    local::{LocalMap, Site},
    scattering::ReciprocalPlane,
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
            peak_low: canvas.lerp_to_gamma(p.accent, 0.35),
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

fn grid(ui: &mut Ui, height: f32, theme: &PlotTheme) -> (egui::Response, egui::Painter) {
    let (resp, p) = ui.allocate_painter(vec2(ui.available_width(), height), Sense::click());
    p.rect_filled(resp.rect, 10, theme.canvas);
    (resp, p)
}

pub(super) fn aspect(rect: Rect, ratio: f32) -> Rect {
    let w = rect.width().min(rect.height() * ratio);
    Rect::from_center_size(rect.center(), vec2(w, w / ratio))
}

pub(super) fn spot(mode: Paint, p: &Site, target: Option<u32>) -> Option<f64> {
    match mode {
        Paint::Species => None,
        Paint::Coordination => p
            .neighbors
            .as_ref()
            .map(|n| target.map_or(n.len() as f64, |t| n.len().abs_diff(t as usize) as f64)),
        Paint::Displacement => p.shift,
        Paint::Nonaffinity => p.d2_min,
    }
}

pub(super) struct MapProjection {
    axes: [usize; 2],
    lo: [f32; 3],
    hi: [f32; 3],
    pub(super) ratio: f32,
    periodic: bool,
}

impl MapProjection {
    pub(super) fn new(map: &LocalMap, axes: [usize; 2]) -> Self {
        let [a, b] = axes;
        let (mut lo, mut hi) = ([0.; 3], map.lengths);
        if !map.periodic {
            for site in &map.sites {
                for ax in [a, b] {
                    lo[ax] = f32::min(lo[ax], site.position[ax]);
                    hi[ax] = f32::max(hi[ax], site.position[ax]);
                }
            }
        }
        let ratio = (hi[a] - lo[a]) / (hi[b] - lo[b]);

        Self {
            axes,
            lo,
            hi,
            ratio: ratio.clamp(1e-5, 1e5),
            periodic: map.periodic,
        }
    }

    pub(super) fn normalize(&self, position: [f32; 3]) -> [f32; 2] {
        let [a, b] = self.axes;
        let frac = |ax: usize| {
            let t = (position[ax] - self.lo[ax]) / (self.hi[ax] - self.lo[ax]);
            if self.periodic {
                t.rem_euclid(1.)
            } else {
                t
            }
        };
        [frac(a), frac(b)]
    }
}

const UV_FULL: Rect = Rect::from_min_max(pos2(0., 0.), pos2(1., 1.));

pub(super) fn has_paint_data(map: &LocalMap, mode: Paint) -> bool {
    mode == Paint::Species
        || map
            .sites
            .iter()
            .any(|s| spot(mode, s, map.probe.target).is_some())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn draw_map_view(
    ui: &mut Ui,
    map: &LocalMap,
    axes: [usize; 2],
    colors: &[Color32],
    mode: Paint,
    lang: UiLang,
    ruler: &mut ruler::Ruler,
    cache: &mut cache::ViewCache,
    obs_key: cache::ObsKey,
    height: f32,
) -> bool {
    MapView {
        map,
        axes,
        colors,
        mode,
        lang,
        ruler,
        cache,
        obs_key,
    }
    .draw(ui, height);
    !matches!(mode, Paint::Displacement | Paint::Nonaffinity) || has_paint_data(map, mode)
}

pub(super) struct MapView<'a> {
    pub map: &'a LocalMap,
    pub axes: [usize; 2],
    pub colors: &'a [Color32],
    pub mode: Paint,
    pub lang: UiLang,
    pub ruler: &'a mut ruler::Ruler,
    pub cache: &'a mut cache::ViewCache,
    pub obs_key: cache::ObsKey,
}

impl MapView<'_> {
    pub fn draw(&mut self, ui: &mut Ui, height: f32) {
        let theme = PlotTheme::from_palette(&pal());
        let (resp, p) = ui.allocate_painter(vec2(ui.available_width(), height), Sense::click());
        if resp.rect.width() <= 46.0 || resp.rect.height() <= 46.0 {
            return;
        }
        let map = self.map;
        let (geom, paint, tex) = self.cache.ensure_map(
            ui.ctx(),
            self.obs_key,
            map,
            self.axes,
            self.colors,
            self.mode,
            resp.rect,
        );
        p.image(tex.id(), resp.rect, UV_FULL, Color32::WHITE);

        let rect = aspect(resp.rect.shrink(23.), geom.ratio);
        let project_idx = |idx: usize| {
            let [nx, ny] = geom.norm_pos[idx];
            pos2(
                rect.left() + nx * rect.width(),
                rect.bottom() - ny * rect.height(),
            )
        };
        let max = paint.max;
        let radius = ((rect.area() / map.sites.len().max(1) as f32).sqrt() * 0.23).clamp(1.4, 7.0);

        let closest = geom.closest(rect, resp.hover_pos());
        if resp.clicked() {
            self.ruler.pick(closest);
        }
        let highlight = closest.or(self.ruler.0.last().copied());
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
        if let Some(idx) = highlight {
            if let Some(s) = map.sites.get(idx) {
                for &j in s.neighbors.iter().flatten() {
                    p.circle_stroke(project_idx(j), radius + 2., Stroke::new(1.4, theme.primary));
                }
                p.circle_stroke(
                    project_idx(idx),
                    radius + 4.,
                    Stroke::new(2., theme.highlight),
                );
                p.text(
                    resp.rect.min + vec2(10., 8.),
                    Align2::LEFT_TOP,
                    format!(
                        "#{}  {}  z={}",
                        s.id,
                        map.species[s.kind as usize],
                        s.neighbors
                            .as_ref()
                            .map_or("—".into(), |q| q.len().to_string())
                    ),
                    FontId::monospace(12.),
                    theme.highlight,
                );
            }
        }
        if self.mode != Paint::Species {
            let o = resp.rect.left_bottom() + vec2(12., -13.);
            if matches!(self.mode, Paint::Displacement | Paint::Nonaffinity) && !paint.has_data {
                p.text(
                    o,
                    Align2::LEFT_CENTER,
                    self.lang.tr(Msg::LabNoReference),
                    FontId::proportional(11.),
                    theme.peak_high,
                );
            } else {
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
        }
    }
}

pub(super) fn diffraction(
    ui: &mut Ui,
    section: &ReciprocalPlane,
    height: f32,
    cache: &mut cache::ViewCache,
    obs_key: cache::ObsKey,
) {
    let theme = PlotTheme::from_palette(&pal());
    let (resp, p) = ui.allocate_painter(vec2(ui.available_width(), height), Sense::click());
    if resp.rect.width() <= 46.0 || resp.rect.height() <= 46.0 {
        return;
    }
    let (data, tex) = cache.ensure_diffraction(ui.ctx(), obs_key, section, resp.rect);
    p.image(tex.id(), resp.rect, UV_FULL, Color32::WHITE);

    let [sx, sy] = section.spacing.map(|s| s as f32);
    let rect = aspect(resp.rect.shrink(23.), (sx / sy).clamp(1e-4, 1e4));
    let info = resp
        .hover_pos()
        .and_then(|mouse| data.hit_test(section, rect, mouse));
    let text = if let Some((pos, h, k, v)) = info {
        p.circle_stroke(pos, 7., Stroke::new(1.3, theme.highlight));
        format!("({h}, {k})   S = {}", num(Some(v)))
    } else {
        "log(1 + S)    ±k".to_owned()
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
}

pub(super) fn response(ui: &mut Ui, study: &Study, metric: Metric, case: &mut usize) {
    let theme = PlotTheme::from_palette(&pal());
    let (resp, p) = grid(ui, 214., &theme);
    let rect = resp.rect.shrink2(vec2(20., 24.));
    let stats: Vec<_> = study.conditions.iter().map(|c| c.stats(metric)).collect();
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
        return;
    }
    let pad = ((max - min) * 0.12).max(min.abs() * 0.001).max(1e-8);
    let (low, high) = (min - pad, max + pad);
    let y = |v: f64| rect.bottom() - ((v - low) / (high - low)) as f32 * rect.height();
    let x =
        |i: usize| rect.left() + 68. + (i as f32 + 0.5) * (rect.width() - 68.) / stats.len() as f32;
    for row in 0..=4 {
        let f = row as f64 / 4.;
        let v = low + f * (high - low);
        p.hline(
            rect.left() + 62.0..=rect.right(),
            y(v),
            Stroke::new(1., theme.grid),
        );
        p.text(
            pos2(rect.left() + 55., y(v)),
            Align2::RIGHT_CENTER,
            num(Some(v)),
            FontId::monospace(10.5),
            theme.label,
        );
    }
    if let Some(m) = resp.interact_pointer_pos() {
        *case = (0..stats.len())
            .min_by(|&i, &j| (m.x - x(i)).abs().total_cmp(&(m.x - x(j)).abs()))
            .unwrap_or(0);
    }
    let mut prev: Option<Pos2> = None;
    for (i, s) in stats.iter().enumerate() {
        let c = if i == *case {
            theme.primary
        } else {
            theme.label
        };
        let v = study.conditions[i].value.map(|v| v as f64);
        p.text(
            pos2(x(i), rect.bottom() + 12.),
            Align2::CENTER_CENTER,
            num(v),
            FontId::monospace(11.),
            c,
        );
        let Some(s) = s else {
            prev = None;
            continue;
        };
        let point = pos2(x(i), y(s.mean));
        if let Some(q) = prev {
            p.line_segment([q, point], Stroke::new(1.6, theme.primary));
        }
        if let Some(sem) = s.sem {
            let bounds = [y(s.mean + sem), y(s.mean - sem)];
            p.vline(x(i), bounds[0]..=bounds[1], Stroke::new(1.5, theme.label));
            for b in bounds {
                p.hline(x(i) - 5.0..=x(i) + 5., b, Stroke::new(1.5, theme.label));
            }
        }
        if i == *case {
            p.circle_stroke(point, 9., Stroke::new(1.5, c));
        }
        p.circle_filled(point, 4.5, c);
        prev = Some(point);
    }
}

#[cfg(test)]
mod tests;
