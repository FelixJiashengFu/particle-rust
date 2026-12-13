//! Equal-axis projections. Periodic links crossing a boundary are omitted, not
//! drawn through the box. Their contacts still count in all measurements.
use super::*;
use crate::ui::themes::{color32, pal, Palette};
use egui::{pos2, vec2, Align2, FontId, Pos2, Rect, Sense, Stroke};
use hive_analytics::{
    local::{LocalMap, Site},
    scattering::ReciprocalPlane,
};

#[derive(Debug, Clone, Copy)]
struct PlotTheme {
    canvas: Color32,
    grid: Color32,
    link: Color32,
    label: Color32,
    highlight: Color32,
    primary: Color32,
    alert: Color32,
    heat_low: Color32,
    peak_low: Color32,
    peak_high: Color32,
}

impl PlotTheme {
    fn from_palette(p: &Palette) -> Self {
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

    fn heat(&self, t: f32) -> Color32 {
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

fn aspect(rect: Rect, ratio: f32) -> Rect {
    let w = rect.width().min(rect.height() * ratio);
    Rect::from_center_size(rect.center(), vec2(w, w / ratio))
}

fn spot(mode: Paint, p: &Site, target: Option<u32>) -> Option<f64> {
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

struct MapProjection {
    axes: [usize; 2],
    lo: [f32; 3],
    hi: [f32; 3],
    rect: Rect,
    periodic: bool,
}

impl MapProjection {
    fn new(map: &LocalMap, axes: [usize; 2], bounds: Rect) -> Self {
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
        let rect = aspect(bounds.shrink(23.), ratio.clamp(1e-5, 1e5));
        Self {
            axes,
            lo,
            hi,
            rect,
            periodic: map.periodic,
        }
    }

    fn project(&self, position: [f32; 3]) -> Pos2 {
        let [a, b] = self.axes;
        let frac = |ax: usize| {
            let t = (position[ax] - self.lo[ax]) / (self.hi[ax] - self.lo[ax]);
            if self.periodic {
                t.rem_euclid(1.)
            } else {
                t
            }
        };
        pos2(
            self.rect.left() + frac(a) * self.rect.width(),
            self.rect.bottom() - frac(b) * self.rect.height(),
        )
    }
}

pub(super) struct MapView<'a> {
    pub map: &'a LocalMap,
    pub axes: [usize; 2],
    pub colors: &'a [Color32],
    pub mode: Paint,
    pub ruler: &'a mut ruler::Ruler,
}

impl MapView<'_> {
    pub fn draw(&mut self, ui: &mut Ui, height: f32) {
        let theme = PlotTheme::from_palette(&pal());
        let (resp, p) = grid(ui, height, &theme);
        let proj = MapProjection::new(self.map, self.axes, resp.rect);
        p.rect_stroke(
            proj.rect,
            0,
            Stroke::new(1., theme.grid),
            egui::StrokeKind::Inside,
        );
        let max = self
            .map
            .sites
            .iter()
            .filter_map(|s| spot(self.mode, s, self.map.probe.target))
            .fold(0., f64::max);
        let radius =
            ((proj.rect.area() / self.map.sites.len().max(1) as f32).sqrt() * 0.23).clamp(1.4, 7.0);
        let closest = self.draw_links_and_pick(&p, &proj, resp.hover_pos(), &theme);
        if resp.clicked() {
            self.ruler.pick(closest);
        }
        let highlight = closest.or(self.ruler.0.last().copied());
        self.draw_sites(&p, &proj, radius, max, &theme);
        self.draw_overlays(&p, &proj, resp.rect, radius, highlight, &theme);
        if self.mode != Paint::Species {
            self.draw_colorbar(&p, resp.rect, max, &theme);
        }
    }

    fn draw_links_and_pick(
        &self,
        p: &egui::Painter,
        proj: &MapProjection,
        hover_pos: Option<Pos2>,
        theme: &PlotTheme,
    ) -> Option<usize> {
        let [a, b] = self.axes;
        let lengths = self.map.lengths;
        let mut closest = None;
        let mut distance = 12.;
        for (i, site) in self.map.sites.iter().enumerate() {
            let xy = proj.project(site.position);
            if let Some(pos) = hover_pos {
                let d = xy.distance(pos);
                if d < distance {
                    distance = d;
                    closest = Some(i);
                }
            }
            if let Some(list) = &site.neighbors {
                for &j in list {
                    let other = &self.map.sites[j];
                    if j < i && other.neighbors.is_some() {
                        continue;
                    }
                    if self.map.periodic
                        && [a, b].iter().any(|&ax| {
                            (site.position[ax] - other.position[ax]).abs() > lengths[ax] * 0.5
                        })
                    {
                        continue;
                    }
                    p.line_segment(
                        [xy, proj.project(other.position)],
                        Stroke::new(1., theme.link),
                    );
                }
            }
        }
        closest
    }

    fn draw_sites(
        &self,
        p: &egui::Painter,
        proj: &MapProjection,
        radius: f32,
        max: f64,
        theme: &PlotTheme,
    ) {
        let [a, b] = self.axes;
        let mut order: Vec<_> = (0..self.map.sites.len()).collect();
        if self.map.is_3d {
            let z = 3 - a - b;
            order.sort_unstable_by(|&i, &j| {
                self.map.sites[i].position[z].total_cmp(&self.map.sites[j].position[z])
            });
        }
        for i in order {
            let site = &self.map.sites[i];
            let pos = proj.project(site.position);
            let color = match self.mode {
                Paint::Species => self
                    .colors
                    .get(site.kind as usize)
                    .copied()
                    .unwrap_or(theme.primary),
                _ => spot(self.mode, site, self.map.probe.target)
                    .map_or(theme.grid, |v| theme.heat((v / max.max(1e-15)) as f32)),
            };
            p.circle_filled(pos, radius, color);
            if self.mode == Paint::Species
                && site
                    .neighbors
                    .as_ref()
                    .is_some_and(|q| self.map.probe.target.is_some_and(|n| q.len() != n as usize))
            {
                p.circle_stroke(pos, radius + 1.8, Stroke::new(1.6, theme.alert));
            }
        }
    }

    fn draw_overlays(
        &self,
        p: &egui::Painter,
        proj: &MapProjection,
        resp_rect: Rect,
        radius: f32,
        highlight: Option<usize>,
        theme: &PlotTheme,
    ) {
        for (j, &index) in self.ruler.0.iter().enumerate() {
            let pos = proj.project(self.map.sites[index].position);
            p.circle_stroke(pos, radius + 3.0, Stroke::new(1.5, theme.highlight));
            p.text(
                pos + vec2(radius + 5., -radius - 2.),
                Align2::LEFT_BOTTOM,
                ["A", "B", "C"][j],
                FontId::monospace(13.),
                theme.highlight,
            );
        }
        if let Some(s) = highlight.and_then(|i| self.map.sites.get(i)) {
            for &j in s.neighbors.iter().flatten() {
                p.circle_stroke(
                    proj.project(self.map.sites[j].position),
                    radius + 2.,
                    Stroke::new(1.4, theme.primary),
                );
            }
            p.circle_stroke(
                proj.project(s.position),
                radius + 4.,
                Stroke::new(2., theme.highlight),
            );
            p.text(
                resp_rect.min + vec2(10., 8.),
                Align2::LEFT_TOP,
                format!(
                    "#{}  {}  z={}",
                    s.id,
                    self.map.species[s.kind as usize],
                    s.neighbors
                        .as_ref()
                        .map_or("—".into(), |q| q.len().to_string())
                ),
                FontId::monospace(12.),
                theme.highlight,
            );
        }
    }

    fn draw_colorbar(&self, p: &egui::Painter, resp_rect: Rect, max: f64, theme: &PlotTheme) {
        let o = resp_rect.left_bottom() + vec2(12., -13.);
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

pub(super) fn diffraction(ui: &mut Ui, section: &ReciprocalPlane, height: f32) {
    let theme = PlotTheme::from_palette(&pal());
    let (resp, p) = grid(ui, height, &theme);
    let [sx, sy] = section.spacing.map(|s| s as f32);
    let rect = aspect(resp.rect.shrink(23.), (sx / sy).clamp(1e-4, 1e4));
    let mid = rect.center();
    let n = section.order as f32;
    let scale = rect.size() / (2. * n);
    for step in -2..=2 {
        let f = step as f32 / 2.;
        let y = mid.y + f * rect.height() / 2.;
        let x = mid.x + f * rect.width() / 2.;
        p.hline(rect.x_range(), y, Stroke::new(1., theme.grid));
        p.vline(x, rect.y_range(), Stroke::new(1., theme.grid));
    }
    let max = section
        .points
        .iter()
        .map(|x| x.intensity)
        .fold(0., f64::max)
        .ln_1p()
        .max(1e-12);
    let mut nearest = 10.0;
    let mut info = None;
    for point in &section.points {
        let [h, k] = point.index;
        let v = (point.intensity.ln_1p() / max) as f32;
        for sign in [-1, 1] {
            let xy = mid + vec2((h * sign) as f32, -(k * sign) as f32) * scale;
            if let Some(mouse) = resp.hover_pos() {
                let dist = xy.distance(mouse);
                if dist < nearest {
                    nearest = dist;
                    info = Some((xy, sign * h, sign * k, point.intensity));
                }
            }
            let radius = (scale.x.min(scale.y) * 0.26).clamp(0.8, 2.4);
            if v > 0.3 {
                p.circle_filled(xy, radius + 7. * v, theme.primary.gamma_multiply(0.12 * v));
            }
            let c = theme
                .peak_low
                .lerp_to_gamma(theme.primary, (v * 1.8).min(1.))
                .lerp_to_gamma(theme.peak_high, (v * 2. - 1.).max(0.));
            p.circle_filled(xy, radius + 2.5 * v, c);
        }
    }
    p.circle_stroke(mid, 3., Stroke::new(1., theme.label));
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
        let bounds = Rect::from_min_size(Pos2::ZERO, vec2(320., 320.));

        let periodic_proj = MapProjection::new(&map, [0, 1], bounds);
        let p0 = periodic_proj.project([0.0, 0.0, 0.0]);
        let p_wrap = periodic_proj.project([map.lengths[0], map.lengths[1], 0.0]);
        assert!((p0.x - p_wrap.x).abs() < 1e-3);
        assert!((p0.y - p_wrap.y).abs() < 1e-3);

        map.periodic = false;
        map.sites[0].position = [-5.0, map.lengths[1] + 5.0, 0.0];
        let open_proj = MapProjection::new(&map, [0, 1], bounds);
        let top_left = open_proj.project(map.sites[0].position);
        assert!((top_left.x - open_proj.rect.left()).abs() < 1e-3);
        assert!((top_left.y - open_proj.rect.top()).abs() < 1e-3);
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
        let target_pos =
            MapProjection::new(&obs.map, [0, 1], screen).project(obs.map.sites[0].position);

        let run_map = |events: Vec<egui::Event>, ruler: &mut ruler::Ruler| {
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
                    diffraction(ui, plane, 240.);
                }
                response(ui, &study, Metric::Coordination, &mut case);
                response(ui, &study, Metric::AngleRms, &mut case);
            });
        });
        out.textures_delta.clear();
        assert_eq!(case, 0);
    }
}
