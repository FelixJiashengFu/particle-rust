use super::{Msg, UiLang};
use crate::zao::molecule::Molecule;
use egui::{vec2, Align2, Color32, FontId, Sense, Stroke, Ui};
use glam::{Quat, Vec3};

pub(super) struct Scene {
    rotation: Quat,
    pub labels: bool,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            rotation: Quat::from_rotation_x(0.35) * Quat::from_rotation_y(-0.18),
            labels: true,
        }
    }
}

fn element_color(s: &str) -> Color32 {
    match s {
        "H" => Color32::from_rgb(215, 232, 240),
        "C" => Color32::from_rgb(87, 122, 159),
        "O" => Color32::from_rgb(229, 78, 78),
        "N" => Color32::from_rgb(58, 107, 244),
        "F" | "Cl" => Color32::from_rgb(47, 192, 130),
        "S" => Color32::from_rgb(245, 195, 44),
        "P" => Color32::from_rgb(249, 142, 54),
        "Br" => Color32::from_rgb(170, 79, 54),
        _ => Color32::from_rgb(148, 107, 190),
    }
}

impl Scene {
    pub fn reset(&mut self) {
        self.rotation = Self::default().rotation;
    }
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
    pub fn show(&mut self, ui: &mut Ui, mol: &Molecule, l: UiLang) {
        let (r, response) = ui.allocate_exact_size(
            vec2(
                ui.available_width(),
                (ui.available_height() - 108.).max(200.),
            ),
            Sense::drag(),
        );
        let paint = ui.painter_at(r);
        paint.rect_filled(r, 14., Color32::from_rgb(11, 23, 38));
        let origin = r.center();
        let grid = Color32::from_rgb(23, 39, 57);
        let spacing = 32.;
        for i in 0..(r.width() / spacing) as i32 {
            for j in 0..(r.height() / spacing) as i32 {
                paint.circle_filled(
                    r.min + vec2((i as f32 + 0.5) * spacing, (j as f32 + 0.5) * spacing),
                    1.2,
                    grid,
                );
            }
        }
        if response.dragged() {
            let d = response.drag_delta();
            self.rotation = (Quat::from_rotation_y(d.x * 0.01)
                * Quat::from_rotation_x(d.y * 0.01)
                * self.rotation)
                .normalize();
        }
        let center = mol.positions.iter().copied().sum::<Vec3>() / (mol.positions.len() as f32);
        let pts: Vec<_> = mol
            .positions
            .iter()
            .map(|&p| self.rotation * (p - center))
            .collect();
        let extent = pts.iter().map(|p| p.length()).fold(0.1_f32, f32::max);
        let scale = ((r.width() - 24.) / (2. * extent + 1.))
            .min((r.height() - 74.) / (2. * extent + 1.))
            .clamp(1., 155.);
        let pos = |p: Vec3| origin + vec2(p.x, -p.y) * scale;
        let radius = |i: usize| {
            let size = if mol.elements[i] == "H" { 0.16 } else { 0.275 };
            (size * scale * (1. + pts[i].z / extent * 0.1)).clamp(3., 40.)
        };
        let mut order: Vec<usize> = (0..pts.len()).collect();
        order.sort_by(|&i, &j| pts[i].z.total_cmp(&pts[j].z));
        // Draw each bond from its rear atom, then cover its ends with the
        // depth-sorted atom disks. This keeps projected bond ends out of labels.
        let mut hover = None;
        for i in order {
            let p = pos(pts[i]);
            for &(a, b, bond) in &mol.bonds {
                let (far, near) = if pts[a].z.total_cmp(&pts[b].z).then(a.cmp(&b)).is_le() {
                    (a, b)
                } else {
                    (b, a)
                };
                if far != i {
                    continue;
                }
                let other = pos(pts[near]);
                let thick = (scale * 0.078).clamp(1.3, 9.);
                let num = match bond {
                    2 | 3 => bond,
                    _ => 1,
                };
                let dir = (other - p).normalized().rot90();
                for k in 0..num {
                    let delta = dir * (k as f32 - (num - 1) as f32 * 0.5) * thick * 1.75;
                    paint.line_segment(
                        [p + delta, other + delta],
                        Stroke::new(thick, Color32::from_rgb(147, 172, 199)),
                    );
                }
            }
            let rad = radius(i);
            let symbol = &mol.elements[i];
            let color = element_color(symbol);
            paint.circle_filled(p, rad + 1.4, Color32::from_rgb(6, 16, 33));
            for k in 0..12 {
                let s = k as f32 / 12.;
                paint.circle_filled(
                    p - vec2(0.26, 0.33) * rad * s,
                    rad * (1. - 0.84 * s),
                    color.gamma_multiply(0.68 + 0.42 * s),
                );
            }
            if self.labels && rad >= 9. {
                let ink = if matches!(symbol.as_str(), "H" | "F" | "Cl" | "S" | "P") {
                    Color32::BLACK
                } else {
                    Color32::WHITE
                };
                paint.text(
                    p,
                    Align2::CENTER_CENTER,
                    symbol,
                    FontId::proportional((rad * 0.9).clamp(11., 21.)),
                    ink,
                );
            }
            if response
                .hover_pos()
                .is_some_and(|v| v.distance(p) < rad + 3.)
            {
                hover = Some(i);
            }
        }
        let info = if let Some(i) = hover {
            paint.circle_stroke(
                pos(pts[i]),
                radius(i) + 3.,
                Stroke::new(1.6, Color32::WHITE),
            );
            let xyz = mol.positions[i];
            format!(
                "{}{}    ({:.4}, {:.4}, {:.4}) Å",
                mol.elements[i],
                i + 1,
                xyz.x,
                xyz.y,
                xyz.z
            )
        } else {
            l.tr(Msg::ZaoView).to_owned()
        };
        paint.text(
            r.left_bottom() + vec2(18., -14.),
            Align2::LEFT_BOTTOM,
            info,
            FontId::proportional(14.),
            Color32::from_rgb(181, 208, 231),
        );
        let length = if scale < 45. { 2. } else { 1. };
        let start = r.left_top() + vec2(20., 27.);
        let end = start + vec2(length * scale, 0.);
        paint.line_segment([start, end], Stroke::new(1.6, Color32::LIGHT_BLUE));
        for x in [start, end] {
            paint.line_segment(
                [x - vec2(0., 4.), x + vec2(0., 4.)],
                Stroke::new(1.6, Color32::LIGHT_BLUE),
            );
        }
        paint.text(
            end + vec2(8., 0.),
            Align2::LEFT_CENTER,
            format!("{length} Å"),
            FontId::proportional(13.),
            Color32::LIGHT_BLUE,
        );
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.labels, l.tr(Msg::ZaoLabels));
            if ui.button(l.tr(Msg::ZaoReset)).clicked() {
                self.reset();
            }
            ui.add_space(15.);
            for el in mol
                .elements
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
            {
                let (rect, _) = ui.allocate_exact_size(vec2(12., 12.), Sense::hover());
                ui.painter()
                    .circle_filled(rect.center(), 5., element_color(el));
                ui.label(el);
            }
        });
    }
}
