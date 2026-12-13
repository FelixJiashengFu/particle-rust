use egui::{
    epaint::{Mesh, Vertex, WHITE_UV},
    Color32, CornerRadius, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2,
};
use hive_gpu::BackdropPattern;

use crate::ui::glass;
use crate::ui::theme::{accent, border, border_strong, strong, text_secondary};
use crate::ui::themes::{color32, CustomBackdrop};

/// A theme card: the backdrop painted in miniature (gradient, glow and a hint of its pattern),
/// its name, and a dot saying whether its panels are light or dark.
pub(super) fn swatch_card(
    ui: &mut Ui,
    size: Vec2,
    b: &CustomBackdrop,
    name: &str,
    dark: bool,
    selected: bool,
    seed: usize,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    glass::a11y_selected(&resp, egui::Role::RadioButton, selected, name);
    if !ui.is_rect_visible(rect) {
        return resp;
    }
    let painter = ui.painter_at(rect.expand(4.0));
    let preview = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.bottom() - 20.0));
    let radius = 9.0;
    painter.add(gradient_rounded_rect(preview, radius, b.stops));
    if b.glow[3] > 0.01 {
        let c = preview.center_top() + Vec2::new(0.0, preview.height() * 0.32);
        for k in 0..5 {
            let t = k as f32 / 5.0;
            let a = b.glow[3] * 0.32 * (1.0 - t);
            painter.circle_filled(
                c,
                preview.height() * (0.18 + 0.16 * k as f32),
                Color32::from_rgba_unmultiplied(
                    (b.glow[0] * 255.0) as u8,
                    (b.glow[1] * 255.0) as u8,
                    (b.glow[2] * 255.0) as u8,
                    (a * 255.0) as u8,
                ),
            );
        }
    }
    let inner = ui.painter_at(preview.shrink(2.5));
    paint_pattern_hint(&inner, preview.shrink(2.5), b, seed);

    paint_swatch_chrome(
        ui,
        &painter,
        rect,
        preview,
        radius,
        b,
        name,
        dark,
        selected,
        resp.hovered(),
    );
    glass::paint_focus_ring_rect(&painter, &resp, rect.expand(0.5), radius + 1.0);
    resp
}

#[allow(clippy::too_many_arguments)]
fn paint_swatch_chrome(
    ui: &Ui,
    painter: &egui::Painter,
    rect: Rect,
    preview: Rect,
    radius: f32,
    b: &CustomBackdrop,
    name: &str,
    dark: bool,
    selected: bool,
    hovered: bool,
) {
    let rim = if selected {
        Stroke::new(2.0, accent())
    } else if hovered {
        Stroke::new(1.2, border_strong())
    } else {
        Stroke::new(1.0, border())
    };
    painter.rect_stroke(
        preview,
        CornerRadius::same(radius as u8),
        rim,
        egui::StrokeKind::Inside,
    );
    if selected {
        let c = Pos2::new(preview.right() - 10.0, preview.top() + 10.0);
        painter.circle_filled(c, 7.5, accent());
        let ink = if accent().intensity() > 0.6 {
            Color32::from_rgb(12, 14, 18)
        } else {
            Color32::WHITE
        };
        painter.add(Shape::line(
            vec![
                c + Vec2::new(-3.2, 0.2),
                c + Vec2::new(-0.8, 2.6),
                c + Vec2::new(3.4, -2.4),
            ],
            Stroke::new(1.6, ink),
        ));
    }
    let label_y = preview.bottom() + 10.0;
    let dot = Pos2::new(rect.left() + 5.0, label_y);
    let _ = dark;
    painter.circle(dot, 3.6, color32(b.stops[1]), Stroke::new(1.0, border()));
    let col = if selected { strong() } else { text_secondary() };
    let mut job = egui::text::LayoutJob::single_section(
        name.to_string(),
        egui::TextFormat::simple(egui::FontId::proportional(11.5), col),
    );
    job.wrap = egui::text::TextWrapping {
        max_rows: 1,
        break_anywhere: true,
        overflow_character: Some('…'),
        max_width: (rect.width() - 16.0).max(20.0),
    };
    let galley = ui.fonts_mut(|f| f.layout_job(job));
    painter.galley(
        Pos2::new(rect.left() + 12.0, label_y - galley.size().y * 0.5),
        galley,
        col,
    );
}

/// A rounded rectangle filled with a three-stop vertical gradient (convex: a triangle fan).
pub(super) fn gradient_rounded_rect(rect: Rect, radius: f32, stops: [[f32; 3]; 3]) -> Shape {
    let r = radius.min(rect.height() * 0.5).min(rect.width() * 0.5);
    let color_at = |y: f32| -> Color32 {
        let t = ((y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
        let (a, b, k) = if t < 0.5 {
            (stops[0], stops[1], t * 2.0)
        } else {
            (stops[1], stops[2], (t - 0.5) * 2.0)
        };
        color32([
            a[0] + (b[0] - a[0]) * k,
            a[1] + (b[1] - a[1]) * k,
            a[2] + (b[2] - a[2]) * k,
        ])
    };
    let mut outline: Vec<Pos2> = Vec::with_capacity(32);
    let corners = [
        (
            Pos2::new(rect.right() - r, rect.top() + r),
            -std::f32::consts::FRAC_PI_2,
        ),
        (Pos2::new(rect.right() - r, rect.bottom() - r), 0.0),
        (
            Pos2::new(rect.left() + r, rect.bottom() - r),
            std::f32::consts::FRAC_PI_2,
        ),
        (
            Pos2::new(rect.left() + r, rect.top() + r),
            std::f32::consts::PI,
        ),
    ];
    for (i, (c, a0)) in corners.iter().enumerate() {
        for k in 0..=6 {
            let a = a0 + std::f32::consts::FRAC_PI_2 * k as f32 / 6.0;
            outline.push(*c + Vec2::new(a.cos(), a.sin()) * r);
        }
        if i == 0 {
            outline.push(Pos2::new(rect.right(), rect.center().y));
        } else if i == 2 {
            outline.push(Pos2::new(rect.left(), rect.center().y));
        }
    }
    let mut mesh = Mesh::default();
    let center = rect.center();
    mesh.vertices.push(Vertex {
        pos: center,
        uv: WHITE_UV,
        color: color_at(center.y),
    });
    for p in &outline {
        mesh.vertices.push(Vertex {
            pos: *p,
            uv: WHITE_UV,
            color: color_at(p.y),
        });
    }
    let n = outline.len() as u32;
    for i in 0..n {
        mesh.add_triangle(0, 1 + i, 1 + (i + 1) % n);
    }
    Shape::mesh(mesh)
}

/// A tiny deterministic generator for pattern hints.
struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }

    fn point_in(&mut self, r: Rect) -> Pos2 {
        Pos2::new(
            r.left() + self.next() * r.width(),
            r.top() + self.next() * r.height(),
        )
    }
}

fn pattern_color(b: &CustomBackdrop, alpha: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (b.pattern_color[0] * 255.0) as u8,
        (b.pattern_color[1] * 255.0) as u8,
        (b.pattern_color[2] * 255.0) as u8,
        ((alpha * b.pattern_color[3]).clamp(0.0, 1.0) * 255.0) as u8,
    )
}

/// A few strokes that say which pattern a backdrop has; not the shader, just its gist.
fn paint_pattern_hint(p: &egui::Painter, r: Rect, b: &CustomBackdrop, seed: usize) {
    use BackdropPattern as P;
    if b.pattern_color[3] < 0.02 {
        return;
    }
    let mut rng = Lcg((seed as u32).wrapping_mul(2_654_435_761).wrapping_add(17));
    match b.pattern_kind() {
        P::None | P::BlankSpace => {}
        P::Grid | P::Linen | P::PaperGrain | P::Marble | P::WoodDesk | P::Terrazzo => {
            paint_texture_hint(p, r, b, &mut rng);
        }
        P::Charcoal | P::StarrySky | P::Candlelight | P::RainWindow | P::Tundra | P::Sunset => {
            paint_atmosphere_hint(p, r, b, &mut rng);
        }
    }
}

fn paint_texture_hint(p: &egui::Painter, r: Rect, b: &CustomBackdrop, rng: &mut Lcg) {
    use BackdropPattern as P;
    let col = |a: f32| pattern_color(b, a);
    match b.pattern_kind() {
        P::Grid => {
            let mut x = r.left() + 9.0;
            while x < r.right() {
                p.line_segment(
                    [Pos2::new(x, r.top()), Pos2::new(x, r.bottom())],
                    Stroke::new(0.6, col(0.7)),
                );
                x += 9.0;
            }
            let mut y = r.top() + 9.0;
            while y < r.bottom() {
                p.line_segment(
                    [Pos2::new(r.left(), y), Pos2::new(r.right(), y)],
                    Stroke::new(0.6, col(0.7)),
                );
                y += 9.0;
            }
        }
        P::Linen => {
            let mut y = r.top() + 2.0;
            while y < r.bottom() {
                p.line_segment(
                    [Pos2::new(r.left(), y), Pos2::new(r.right(), y)],
                    Stroke::new(0.7, col(0.55)),
                );
                y += 3.0;
            }
            let mut x = r.left() + 2.0;
            while x < r.right() {
                p.line_segment(
                    [Pos2::new(x, r.top()), Pos2::new(x, r.bottom())],
                    Stroke::new(0.5, col(0.35)),
                );
                x += 4.0;
            }
        }
        P::PaperGrain => {
            for _ in 0..60 {
                let a = rng.point_in(r);
                let d = Vec2::new(rng.next() - 0.5, rng.next() - 0.5) * 7.0;
                p.line_segment([a, a + d], Stroke::new(0.6, col(0.6)));
            }
        }
        P::Marble => {
            for k in 0..3 {
                let y0 = r.top() + r.height() * (0.2 + 0.3 * k as f32);
                let pts: Vec<Pos2> = (0..=24)
                    .map(|i| {
                        let t = i as f32 / 24.0;
                        Pos2::new(
                            r.left() + t * r.width(),
                            y0 + (t * 9.0 + k as f32).sin() * 5.0 + (t * 23.0).sin() * 1.5,
                        )
                    })
                    .collect();
                p.add(Shape::line(pts, Stroke::new(0.9, col(0.85))));
            }
        }
        P::WoodDesk => {
            let (mut y, mut k) = (r.top() + 3.0, 0.0);
            while y < r.bottom() {
                let pts: Vec<Pos2> = (0..=20)
                    .map(|i| {
                        let t = i as f32 / 20.0;
                        Pos2::new(r.left() + t * r.width(), y + (t * 6.0 + k).sin() * 1.6)
                    })
                    .collect();
                p.add(Shape::line(pts, Stroke::new(1.0, col(0.9))));
                y += 5.0;
                k += 1.3;
            }
        }
        P::Terrazzo => {
            for _ in 0..22 {
                let c = rng.point_in(r);
                let tone = 0.55 + rng.next() * 0.45;
                p.circle_filled(c, 1.0 + rng.next() * 2.2, col(tone));
            }
        }
        _ => {}
    }
}

fn paint_atmosphere_hint(p: &egui::Painter, r: Rect, b: &CustomBackdrop, rng: &mut Lcg) {
    use BackdropPattern as P;
    let col = |a: f32| pattern_color(b, a);
    match b.pattern_kind() {
        P::Charcoal => {
            for _ in 0..5 {
                let c = rng.point_in(r);
                p.circle_filled(c, 6.0 + rng.next() * 10.0, col(0.35));
            }
        }
        P::StarrySky => {
            for _ in 0..34 {
                let c = rng.point_in(r);
                let big = rng.next();
                p.circle_filled(c, 0.5 + big * big * 1.4, col(0.6 + big * 0.4));
            }
        }
        P::Candlelight => {
            let c = Pos2::new(r.center().x, r.bottom() - r.height() * 0.15);
            for k in 0..6 {
                p.circle_filled(c, 4.0 + 6.0 * k as f32, col(0.26 * (1.0 - k as f32 / 6.0)));
            }
            p.circle_filled(c, 2.2, col(1.0));
        }
        P::RainWindow => {
            for _ in 0..16 {
                let a = rng.point_in(r);
                let len = 4.0 + rng.next() * 12.0;
                p.line_segment([a, a + Vec2::new(0.4, len)], Stroke::new(0.8, col(0.75)));
                p.circle_filled(a + Vec2::new(0.4, len), 1.1, col(0.9));
            }
        }
        P::Tundra => {
            for k in 0..4 {
                let y = r.top() + r.height() * (0.35 + 0.17 * k as f32);
                p.rect_filled(
                    Rect::from_min_max(Pos2::new(r.left(), y), Pos2::new(r.right(), y + 3.0)),
                    1.5,
                    col(0.3),
                );
            }
        }
        P::Sunset => {
            let horizon = r.top() + r.height() * 0.72;
            let c = Pos2::new(r.center().x, horizon);
            for k in 0..5 {
                p.circle_filled(c, 5.0 + 5.0 * k as f32, col(0.22 * (1.0 - k as f32 / 5.0)));
            }
            p.circle_filled(c, 5.0, col(1.0));
            p.rect_filled(
                Rect::from_min_max(Pos2::new(r.left(), horizon), r.max),
                0.0,
                Color32::from_black_alpha(60),
            );
        }
        _ => {}
    }
}
