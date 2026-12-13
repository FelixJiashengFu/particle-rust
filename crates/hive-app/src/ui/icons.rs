//! Small vector icons drawn with egui's painter, so the glass toolbars need no icon font and
//! look the same on every platform and at every scale.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, Vec2};

use crate::app_state::InteractiveTool;

/// Every icon the studio draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Orbit,
    Inspect,
    Attract,
    Repel,
    Vortex,
    Heat,
    Freeze,
    Spawn,
    Play,
    Pause,
    Step,
    StepBack,
    Reset,
    Record,
    Stop,
    SidebarLeft,
    SidebarRight,
    Search,
    AutoRotate,
    Follow,
    Fit,
    Help,
    Close,
    /// Half a disc: light and dark.
    Appearance,
    /// A window split into panels.
    Layout,
    /// Four-way directional arrows for single-click camera navigation.
    Navigate,
    /// Left chevron for previous item.
    ChevronLeft,
    /// Right chevron for next item.
    ChevronRight,
    /// Compact horizontal sliders for settings popovers.
    Settings,
}

impl Icon {
    pub fn for_tool(tool: InteractiveTool) -> Self {
        match tool {
            InteractiveTool::Orbit => Self::Orbit,
            InteractiveTool::Inspect => Self::Inspect,
            InteractiveTool::Attract => Self::Attract,
            InteractiveTool::Repel => Self::Repel,
            InteractiveTool::Vortex => Self::Vortex,
            InteractiveTool::Heat => Self::Heat,
            InteractiveTool::Freeze => Self::Freeze,
            InteractiveTool::Spawn => Self::Spawn,
        }
    }
}

fn arc(c: Pos2, r: f32, a0: f32, a1: f32, segs: usize) -> Vec<Pos2> {
    (0..=segs)
        .map(|i| {
            let a = a0 + (a1 - a0) * i as f32 / segs as f32;
            c + Vec2::new(a.cos(), a.sin()) * r
        })
        .collect()
}

fn polyline(p: &Painter, pts: Vec<Pos2>, stroke: Stroke) {
    p.add(Shape::line(pts, stroke));
}

fn arrow_head(p: &Painter, tip: Pos2, dir: Vec2, size: f32, stroke: Stroke) {
    let d = dir.normalized();
    let n = Vec2::new(-d.y, d.x);
    let a = tip - d * size + n * size * 0.7;
    let b = tip - d * size - n * size * 0.7;
    polyline(p, vec![a, tip, b], stroke);
}

/// Paints `icon` inside `rect` in `color`.
pub fn paint(p: &Painter, icon: Icon, rect: Rect, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height());
    let r = s * 0.5;
    let w = (s * 0.11).clamp(1.2, 2.4);
    let stroke = Stroke::new(w, color);
    match icon {
        Icon::Orbit
        | Icon::Inspect
        | Icon::Attract
        | Icon::Repel
        | Icon::Vortex
        | Icon::Heat
        | Icon::Freeze
        | Icon::Spawn => paint_tool_icon(p, icon, c, r, color, stroke),
        Icon::Play
        | Icon::Pause
        | Icon::Step
        | Icon::StepBack
        | Icon::Reset
        | Icon::AutoRotate
        | Icon::Record
        | Icon::Stop => paint_transport_icon(p, icon, c, r, color, stroke),
        _ => paint_chrome_icon(p, icon, c, r, w, color, stroke),
    }
}

fn paint_tool_icon(p: &Painter, icon: Icon, c: Pos2, r: f32, color: Color32, stroke: Stroke) {
    match icon {
        Icon::Orbit => {
            p.add(Shape::ellipse_stroke(
                c,
                Vec2::new(r * 0.90, r * 0.58),
                stroke,
            ));
            p.circle_filled(c, r * 0.23, color);
        }
        Icon::Inspect => {
            p.circle_stroke(c - Vec2::splat(r * 0.18), r * 0.55, stroke);
            p.line_segment(
                [c + Vec2::splat(r * 0.22), c + Vec2::splat(r * 0.85)],
                stroke,
            );
        }
        Icon::Attract | Icon::Repel => {
            p.circle_filled(c, r * 0.2, color);
            for k in 0..4 {
                let a = k as f32 * FRAC_PI_2 + PI / 4.0;
                let d = Vec2::new(a.cos(), a.sin());
                let (from, to) = if icon == Icon::Attract {
                    (c + d * r * 0.95, c + d * r * 0.42)
                } else {
                    (c + d * r * 0.42, c + d * r * 0.95)
                };
                p.line_segment([from, to], stroke);
                arrow_head(p, to, to - from, r * 0.26, stroke);
            }
        }
        Icon::Vortex => {
            let pts: Vec<Pos2> = (0..=60)
                .map(|i| {
                    let t = i as f32 / 60.0;
                    let a = t * TAU * 1.6;
                    c + Vec2::new(a.cos(), a.sin()) * r * (0.12 + 0.85 * t)
                })
                .collect();
            let tip = *pts.last().unwrap_or(&c);
            let before = pts[pts.len().saturating_sub(4)];
            polyline(p, pts, stroke);
            arrow_head(p, tip, tip - before, r * 0.28, stroke);
        }
        Icon::Heat => {
            let mut outline = arc(c + Vec2::new(0.0, r * 0.3), r * 0.55, 0.0, PI, 16);
            outline.push(c + Vec2::new(-r * 0.55, r * 0.05));
            outline.push(c + Vec2::new(-r * 0.15, -r * 0.45));
            outline.push(c + Vec2::new(0.05 * r, -r * 0.95));
            outline.push(c + Vec2::new(r * 0.35, -r * 0.35));
            outline.push(c + Vec2::new(r * 0.55, r * 0.3));
            polyline(p, outline, stroke);
            p.circle_filled(c + Vec2::new(0.0, r * 0.42), r * 0.2, color);
        }
        Icon::Freeze => {
            for k in 0..3 {
                let a = k as f32 * PI / 3.0 + FRAC_PI_2;
                let d = Vec2::new(a.cos(), a.sin()) * r * 0.95;
                p.line_segment([c - d, c + d], stroke);
                for sgn in [-1.0, 1.0] {
                    let tip = c + d * sgn;
                    let back = c + d * sgn * 0.62;
                    let n = Vec2::new(-d.y, d.x).normalized() * r * 0.22;
                    p.line_segment([back + n, tip - d * sgn * 0.12], stroke);
                    p.line_segment([back - n, tip - d * sgn * 0.12], stroke);
                }
            }
        }
        Icon::Spawn => {
            p.circle_stroke(c, r * 0.85, stroke);
            p.line_segment(
                [c - Vec2::new(r * 0.45, 0.0), c + Vec2::new(r * 0.45, 0.0)],
                stroke,
            );
            p.line_segment(
                [c - Vec2::new(0.0, r * 0.45), c + Vec2::new(0.0, r * 0.45)],
                stroke,
            );
        }
        _ => {}
    }
}

fn paint_transport_icon(p: &Painter, icon: Icon, c: Pos2, r: f32, color: Color32, stroke: Stroke) {
    match icon {
        Icon::Play => {
            let pts = vec![
                c + Vec2::new(-r * 0.5, -r * 0.75),
                c + Vec2::new(r * 0.8, 0.0),
                c + Vec2::new(-r * 0.5, r * 0.75),
            ];
            p.add(Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        Icon::Pause => {
            for dx in [-0.38, 0.38] {
                let bar = Rect::from_center_size(
                    c + Vec2::new(r * dx, 0.0),
                    Vec2::new(r * 0.36, r * 1.5),
                );
                p.rect_filled(bar, 2.0, color);
            }
        }
        Icon::Step => {
            let pts = vec![
                c + Vec2::new(-r * 0.75, -r * 0.7),
                c + Vec2::new(r * 0.35, 0.0),
                c + Vec2::new(-r * 0.75, r * 0.7),
            ];
            p.add(Shape::convex_polygon(pts, color, Stroke::NONE));
            let bar =
                Rect::from_center_size(c + Vec2::new(r * 0.62, 0.0), Vec2::new(r * 0.3, r * 1.4));
            p.rect_filled(bar, 1.5, color);
        }
        Icon::StepBack => {
            let bar =
                Rect::from_center_size(c + Vec2::new(-r * 0.62, 0.0), Vec2::new(r * 0.3, r * 1.4));
            p.rect_filled(bar, 1.5, color);
            let pts = vec![
                c + Vec2::new(r * 0.75, -r * 0.7),
                c + Vec2::new(-r * 0.35, 0.0),
                c + Vec2::new(r * 0.75, r * 0.7),
            ];
            p.add(Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        Icon::Reset | Icon::AutoRotate => {
            let a0 = -PI * 0.85;
            let a1 = PI * 0.75;
            let pts = arc(c, r * 0.78, a0, a1, 28);
            let tip = *pts.last().unwrap_or(&c);
            polyline(p, pts, stroke);
            arrow_head(p, tip, Vec2::new(-a1.sin(), a1.cos()), r * 0.32, stroke);
            if icon == Icon::AutoRotate {
                p.circle_filled(c, r * 0.18, color);
            }
        }
        Icon::Record => {
            p.circle_filled(c, r * 0.62, color);
        }
        Icon::Stop => {
            p.rect_filled(Rect::from_center_size(c, Vec2::splat(r * 1.15)), 3.0, color);
        }
        _ => {}
    }
}

fn paint_chrome_icon(
    p: &Painter,
    icon: Icon,
    c: Pos2,
    r: f32,
    w: f32,
    color: Color32,
    stroke: Stroke,
) {
    match icon {
        Icon::SidebarLeft | Icon::SidebarRight => {
            let frame = Rect::from_center_size(c, Vec2::new(r * 1.8, r * 1.5));
            p.rect_stroke(frame, 3.0, stroke, egui::StrokeKind::Middle);
            let x = if icon == Icon::SidebarLeft {
                frame.left() + frame.width() * 0.36
            } else {
                frame.right() - frame.width() * 0.36
            };
            p.line_segment(
                [Pos2::new(x, frame.top()), Pos2::new(x, frame.bottom())],
                stroke,
            );
        }
        Icon::Search => {
            p.circle_stroke(c - Vec2::splat(r * 0.18), r * 0.52, stroke);
            p.line_segment([c + Vec2::splat(r * 0.2), c + Vec2::splat(r * 0.8)], stroke);
        }
        Icon::Follow => {
            p.circle_stroke(c, r * 0.62, stroke);
            p.circle_filled(c, r * 0.2, color);
            for k in 0..4 {
                let a = k as f32 * FRAC_PI_2;
                let d = Vec2::new(a.cos(), a.sin());
                p.line_segment([c + d * r * 0.62, c + d * r * 0.98], stroke);
            }
        }
        Icon::Fit => {
            let (k, l) = (r * 0.85, r * 0.42);
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = c + Vec2::new(sx * k, sy * k);
                polyline(
                    p,
                    vec![
                        corner - Vec2::new(0.0, sy * l),
                        corner,
                        corner - Vec2::new(sx * l, 0.0),
                    ],
                    stroke,
                );
            }
        }
        Icon::Help => {
            p.circle_stroke(c, r * 0.85, stroke);
            let pts = arc(c - Vec2::new(0.0, r * 0.2), r * 0.3, PI, TAU + 0.6, 14);
            let end = *pts.last().unwrap_or(&c);
            polyline(p, pts, stroke);
            p.line_segment([end, c + Vec2::new(0.0, r * 0.22)], stroke);
            p.circle_filled(c + Vec2::new(0.0, r * 0.5), w * 0.75, color);
        }
        Icon::Close => {
            let k = r * 0.6;
            p.line_segment([c - Vec2::splat(k), c + Vec2::splat(k)], stroke);
            p.line_segment([c + Vec2::new(-k, k), c + Vec2::new(k, -k)], stroke);
        }
        Icon::Appearance => {
            let rr = r * 0.82;
            p.circle_stroke(c, rr, stroke);
            let mut pts = arc(c, rr, FRAC_PI_2, FRAC_PI_2 + PI, 18);
            pts.push(c + Vec2::new(0.0, -rr));
            p.add(Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        Icon::Layout => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.75, r * 1.45));
            p.rect_stroke(b, 2.0, stroke, egui::StrokeKind::Middle);
            let x = b.left() + b.width() * 0.36;
            p.line_segment([Pos2::new(x, b.top()), Pos2::new(x, b.bottom())], stroke);
            let y = b.top() + b.height() * 0.62;
            p.line_segment([Pos2::new(x, y), Pos2::new(b.right(), y)], stroke);
        }
        Icon::Navigate | Icon::ChevronLeft | Icon::ChevronRight | Icon::Settings => {
            paint_nav_chrome_icon(p, icon, c, r, stroke);
        }
        _ => {}
    }
}

fn paint_nav_chrome_icon(p: &Painter, icon: Icon, c: Pos2, r: f32, stroke: Stroke) {
    match icon {
        Icon::Navigate => {
            let arm = r * 0.85;
            p.line_segment([c - Vec2::new(arm, 0.0), c + Vec2::new(arm, 0.0)], stroke);
            p.line_segment([c - Vec2::new(0.0, arm), c + Vec2::new(0.0, arm)], stroke);
            for dir in [
                Vec2::new(1.0, 0.0),
                Vec2::new(-1.0, 0.0),
                Vec2::new(0.0, 1.0),
                Vec2::new(0.0, -1.0),
            ] {
                arrow_head(p, c + dir * arm, dir, r * 0.3, stroke);
            }
        }
        Icon::ChevronLeft | Icon::ChevronRight => {
            let dx = if icon == Icon::ChevronLeft {
                r * 0.35
            } else {
                -r * 0.35
            };
            let dy = r * 0.62;
            polyline(
                p,
                vec![
                    c + Vec2::new(dx, -dy),
                    c + Vec2::new(-dx, 0.0),
                    c + Vec2::new(dx, dy),
                ],
                stroke,
            );
        }
        Icon::Settings => {
            for (y_off, knob_x) in [(-r * 0.52, -r * 0.25), (0.0, r * 0.3), (r * 0.52, -r * 0.1)] {
                let y = c.y + y_off;
                p.line_segment(
                    [Pos2::new(c.x - r * 0.78, y), Pos2::new(c.x + r * 0.78, y)],
                    stroke,
                );
                p.circle_filled(
                    Pos2::new(c.x + knob_x, y),
                    (stroke.width * 1.15).max(1.8),
                    stroke.color,
                );
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_icon_paints_without_panicking() {
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let painter = ui.painter().clone();
            let rect = Rect::from_min_size(Pos2::new(4.0, 4.0), Vec2::splat(18.0));
            for icon in [
                Icon::Orbit,
                Icon::Inspect,
                Icon::Attract,
                Icon::Repel,
                Icon::Vortex,
                Icon::Heat,
                Icon::Freeze,
                Icon::Spawn,
                Icon::Play,
                Icon::Pause,
                Icon::Step,
                Icon::Reset,
                Icon::Record,
                Icon::Stop,
                Icon::SidebarLeft,
                Icon::SidebarRight,
                Icon::Search,
                Icon::AutoRotate,
                Icon::Follow,
                Icon::Fit,
                Icon::Help,
                Icon::Close,
                Icon::Appearance,
                Icon::Layout,
                Icon::Navigate,
                Icon::ChevronLeft,
                Icon::ChevronRight,
                Icon::Settings,
            ] {
                paint(&painter, icon, rect, Color32::WHITE);
            }
            for tool in InteractiveTool::ALL {
                paint(&painter, Icon::for_tool(tool), rect, Color32::WHITE);
            }
        });
        assert!(!out.shapes.is_empty());
        // No renderer here: drop the font atlas upload on purpose (epaint asserts otherwise).
        out.textures_delta.clear();
    }
}
