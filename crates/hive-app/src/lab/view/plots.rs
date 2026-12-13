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

pub(super) struct MapView<'a> {
    pub map: &'a LocalMap,
    pub axes: [usize; 2],
    pub colors: &'a [Color32],
    pub mode: Paint,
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
mod tests {
    use super::*;
    use crate::ui::themes::{luminance, AppearanceState, THEMES};

    fn contrast_ratio(a: f32, b: f32) -> f32 {
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    fn rgb_array(c: Color32) -> [f32; 3] {
        [
            c.r() as f32 / 255.0,
            c.g() as f32 / 255.0,
            c.b() as f32 / 255.0,
        ]
    }

    fn composite_over(fg: Color32, bg: [f32; 3]) -> [f32; 3] {
        let a = fg.a() as f32 / 255.0;
        let inv = 1.0 - a;
        [
            (fg.r() as f32 / 255.0 + bg[0] * inv).clamp(0.0, 1.0),
            (fg.g() as f32 / 255.0 + bg[1] * inv).clamp(0.0, 1.0),
            (fg.b() as f32 / 255.0 + bg[2] * inv).clamp(0.0, 1.0),
        ]
    }

    #[test]
    fn plot_theme_and_surface_meet_wcag_contrast_across_all_thirty_themes() {
        assert_eq!(THEMES.len(), 30);
        for t in THEMES {
            let p = AppearanceState {
                theme_id: t.id.into(),
                ..Default::default()
            }
            .palette();
            let surface_lum = luminance(rgb_array(surface_fill(&p)));
            assert!(
                contrast_ratio(luminance(rgb_array(p.text)), surface_lum) >= 7.0,
                "{}: panel text contrast",
                t.id
            );

            let theme = PlotTheme::from_palette(&p);
            let canvas_rgb = rgb_array(theme.canvas);
            let canvas_lum = luminance(canvas_rgb);

            let hi_cr = contrast_ratio(luminance(rgb_array(theme.highlight)), canvas_lum);
            assert!(hi_cr >= 7.0, "{}: highlight {hi_cr:.2} < 7.0", t.id);

            for (name, color) in [
                ("label", theme.label),
                ("primary", theme.primary),
                ("alert", theme.alert),
                ("heat_low", theme.heat_low),
                ("peak_high", theme.peak_high),
            ] {
                let cr = contrast_ratio(luminance(rgb_array(color)), canvas_lum);
                assert!(cr >= 4.5, "{}: {name} {cr:.2} < 4.5", t.id);
            }

            for (name, stroke) in [("grid", theme.grid), ("link", theme.link)] {
                let composited = composite_over(stroke, canvas_rgb);
                let cr = contrast_ratio(luminance(composited), canvas_lum);
                assert!(cr >= 3.0, "{}: {name} {cr:.2} < 3.0", t.id);
            }
        }
    }

    #[test]
    fn aspect_and_projection_handle_periodic_and_non_periodic_maps() {
        let fitted = aspect(Rect::from_min_size(Pos2::ZERO, vec2(400., 200.)), 1.0);
        assert!((fitted.width() - 200.).abs() < 1e-4);
        assert!((fitted.height() - 200.).abs() < 1e-4);
        assert_eq!(fitted.center(), pos2(200., 100.));

        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let snap = hive_core::CpuSimulation::new(&cfg, 7).snapshot();
        let mut map = hive_analytics::local::local_map(&snap, None, defaults(&cfg).0).unwrap();

        let periodic_proj = MapProjection::new(&map, [0, 1]);
        let p0 = periodic_proj.normalize([0.0, 0.0, 0.0]);
        let p_wrap = periodic_proj.normalize([map.lengths[0], map.lengths[1], 0.0]);
        assert!((p0[0] - p_wrap[0]).abs() < 1e-3);
        assert!((p0[1] - p_wrap[1]).abs() < 1e-3);

        map.periodic = false;
        map.sites[0].position = [-5.0, map.lengths[1] + 5.0, 0.0];
        let open_proj = MapProjection::new(&map, [0, 1]);
        let top_left = open_proj.normalize(map.sites[0].position);
        assert!((top_left[0]).abs() < 1e-3);
        assert!((top_left[1] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn spot_modes_and_heat_clamping_behave_as_expected() {
        let site = Site {
            id: 1,
            kind: 0,
            position: [0.0; 3],
            neighbors: Some(vec![1, 2, 3]),
            mean_distance: None,
            shift: Some(0.25),
            d2_min: Some(0.5),
            dilation: None,
            lost: None,
        };
        assert_eq!(spot(Paint::Species, &site, Some(3)), None);
        assert_eq!(spot(Paint::Coordination, &site, None), Some(3.0));
        assert_eq!(spot(Paint::Coordination, &site, Some(5)), Some(2.0));
        assert_eq!(spot(Paint::Displacement, &site, None), Some(0.25));
        assert_eq!(spot(Paint::Nonaffinity, &site, None), Some(0.5));

        let theme = PlotTheme::from_palette(&Palette::default());
        assert_eq!(theme.heat(-1.0), theme.heat_low);
        assert_eq!(theme.heat(0.5), theme.primary);
        assert_eq!(theme.heat(2.0), theme.alert);
    }

    #[test]
    fn headless_map_diffraction_and_response_render_and_pick() {
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut plan = Plan::new(&cfg);
        plan.steps = 4;
        plan.discard = 2;
        plan.samples = 2;
        plan.order = 5;
        plan.seeds = vec![13, 27];
        plan.parameter = Some(cfg.live_params[0].path.clone());
        plan.values = vec![cfg.live_params[0].min, cfg.live_params[0].max];

        let Output::Frame(obs) = worker::preview(&cfg, &plan, 42, 0, &|_, _| true).unwrap() else {
            panic!("expected frame")
        };
        let Output::Run(study) =
            worker::experiment(&cfg, plan, Default::default(), &|_, _| true).unwrap()
        else {
            panic!("expected study")
        };

        let ctx = egui::Context::default();
        let mut ruler = ruler::Ruler::default();
        let colors = vec![Palette::default().accent];
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(400., 300.));
        let projection = MapProjection::new(&obs.map, [0, 1]);
        let rect = aspect(screen.shrink(23.), projection.ratio);
        let [x, y] = projection.normalize(obs.map.sites[0].position);
        let target_pos = pos2(
            rect.left() + x * rect.width(),
            rect.bottom() - y * rect.height(),
        );
        let obs_key = cache::ObsKey::new(1, &obs, false, 0);
        let mut cache = cache::ViewCache::default();

        let mut run_map = |events: Vec<egui::Event>, ruler: &mut ruler::Ruler| {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    MapView {
                        map: &obs.map,
                        axes: [0, 1],
                        colors: &colors,
                        mode: Paint::Species,
                        ruler,
                        cache: &mut cache,
                        obs_key,
                    }
                    .draw(ui, 300.);
                });
            });
            out.textures_delta.clear();
        };

        run_map(vec![], &mut ruler);
        for pressed in [true, false] {
            run_map(
                vec![
                    egui::Event::PointerMoved(target_pos),
                    egui::Event::PointerButton {
                        pos: target_pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                &mut ruler,
            );
        }
        assert_eq!(ruler.0.len(), 1);

        let mut case = 0usize;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(500., 600.))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                if let Some(plane) = &obs.plane {
                    diffraction(ui, plane, 240., &mut cache, obs_key);
                }
                response(ui, &study, Metric::Coordination, &mut case);
                response(ui, &study, Metric::AngleRms, &mut case);
            });
        });
        out.textures_delta.clear();
        assert_eq!(case, 0);
    }
}
