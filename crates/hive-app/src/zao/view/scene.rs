use super::{Msg, UiLang};
use crate::ui::glass;
use crate::ui::theme::{
    brush_fg, cpk_element_color, cpk_label_ink, molecule_atom_outline, molecule_bond_color,
    molecule_canvas_bg, molecule_canvas_grid, strong, text_secondary,
};
use crate::zao::molecule::Molecule;
use egui::{vec2, Align2, FontId, Key, Modifiers, Painter, Pos2, Rect, Role, Sense, Stroke, Ui};
use glam::{Quat, Vec3};

const KEY_ROTATE_STEP: f32 = 0.15;
const KEY_ROTATE_FINE_STEP: f32 = 0.03;

pub(in crate::zao) struct Scene {
    pub(in crate::zao) rotation: Quat,
    pub labels: bool,
    pub(in crate::zao) inspected: Option<usize>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            rotation: Quat::from_rotation_x(0.35) * Quat::from_rotation_y(-0.18),
            labels: true,
            inspected: None,
        }
    }
}

impl Scene {
    pub fn reset(&mut self) {
        self.rotation = Self::default().rotation;
        self.inspected = None;
    }

    pub fn show(&mut self, ui: &mut Ui, mol: &Molecule, l: UiLang) {
        let (r, response) = ui.allocate_exact_size(
            vec2(
                ui.available_width(),
                (ui.available_height() - 108.).max(200.),
            ),
            Sense::click_and_drag(),
        );
        if response.clicked() {
            response.request_focus();
        }
        glass::a11y_label(
            &response,
            Role::Canvas,
            format!(
                "{} — {} ({} {})",
                l.tr(Msg::ZaoOpen),
                l.tr(Msg::ZaoView),
                mol.elements.len(),
                l.tr(Msg::ZaoAtoms)
            ),
        );
        let paint = ui.painter_at(r);
        paint_canvas_background(&paint, r);

        if response.dragged() {
            let d = response.drag_delta();
            self.rotation = (Quat::from_rotation_y(d.x * 0.01)
                * Quat::from_rotation_x(d.y * 0.01)
                * self.rotation)
                .normalize();
        }
        if self.inspected.is_some_and(|i| i >= mol.elements.len()) {
            self.inspected = None;
        }
        if response.has_focus() {
            ui.ctx().memory_mut(|m| {
                m.set_focus_lock_filter(
                    response.id,
                    egui::EventFilter {
                        horizontal_arrows: true,
                        vertical_arrows: true,
                        ..Default::default()
                    },
                );
            });
            self.handle_keyboard(ui.ctx(), mol.elements.len());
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

        let hover = self.paint_molecule(
            &paint,
            r.center(),
            mol,
            &pts,
            extent,
            scale,
            response.hover_pos(),
        );
        let active_atom = hover.or(self.inspected);
        paint_overlay_hud(&paint, r, mol, &pts, extent, scale, active_atom, l);
        glass::paint_focus_ring_rect(&paint, &response, r.shrink(2.0), 14.0);
        let live_readout = active_atom
            .map(|i| format_atom_readout(mol, i))
            .unwrap_or_default();
        glass::a11y_live_status(
            ui,
            ui.make_persistent_id("zao-scene-atom-status"),
            &live_readout,
        );
        self.show_legend_bar(ui, mol, l);
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context, atom_count: usize) {
        let mut dyaw = 0.0_f32;
        let mut dpitch = 0.0_f32;
        let mut reset = false;
        let mut prev_atom = false;
        let mut next_atom = false;
        ctx.input_mut(|i| {
            if i.consume_key(Modifiers::SHIFT, Key::ArrowLeft) {
                dyaw -= KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowLeft) {
                dyaw -= KEY_ROTATE_STEP;
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowRight) {
                dyaw += KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowRight) {
                dyaw += KEY_ROTATE_STEP;
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowUp) {
                dpitch -= KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                dpitch -= KEY_ROTATE_STEP;
            }
            if i.consume_key(Modifiers::SHIFT, Key::ArrowDown) {
                dpitch += KEY_ROTATE_FINE_STEP;
            } else if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                dpitch += KEY_ROTATE_STEP;
            }
            reset =
                i.consume_key(Modifiers::NONE, Key::R) || i.consume_key(Modifiers::NONE, Key::Home);
            prev_atom = i.consume_key(Modifiers::NONE, Key::OpenBracket);
            next_atom = i.consume_key(Modifiers::NONE, Key::CloseBracket);
        });
        if reset {
            self.reset();
            return;
        }
        if dyaw != 0.0 || dpitch != 0.0 {
            self.rotation =
                (Quat::from_rotation_y(dyaw) * Quat::from_rotation_x(dpitch) * self.rotation)
                    .normalize();
        }
        if atom_count > 0 {
            if next_atom {
                self.inspected = Some(match self.inspected {
                    Some(idx) => (idx + 1) % atom_count,
                    None => 0,
                });
            } else if prev_atom {
                self.inspected = Some(match self.inspected {
                    Some(idx) => (idx + atom_count - 1) % atom_count,
                    None => atom_count - 1,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_molecule(
        &self,
        paint: &Painter,
        origin: Pos2,
        mol: &Molecule,
        pts: &[Vec3],
        extent: f32,
        scale: f32,
        hover_pos: Option<Pos2>,
    ) -> Option<usize> {
        let pos = |p: Vec3| origin + vec2(p.x, -p.y) * scale;
        let radius = |i: usize| atom_radius(mol, pts, extent, scale, i);
        let bond_color = molecule_bond_color();
        let outline_color = molecule_atom_outline();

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
                    paint.line_segment([p + delta, other + delta], Stroke::new(thick, bond_color));
                }
            }
            let rad = radius(i);
            let symbol = &mol.elements[i];
            let color = cpk_element_color(symbol);
            paint.circle_filled(p, rad + 1.4, outline_color);
            for k in 0..12 {
                let s = k as f32 / 12.;
                paint.circle_filled(
                    p - vec2(0.26, 0.33) * rad * s,
                    rad * (1. - 0.84 * s),
                    color.gamma_multiply(0.68 + 0.42 * s),
                );
            }
            if self.labels && rad >= 9. {
                paint.text(
                    p,
                    Align2::CENTER_CENTER,
                    symbol,
                    FontId::proportional((rad * 0.9).clamp(11., 21.)),
                    cpk_label_ink(symbol),
                );
            }
            if hover_pos.is_some_and(|v| v.distance(p) < rad + 3.) {
                hover = Some(i);
            }
        }
        hover
    }

    fn show_legend_bar(&mut self, ui: &mut Ui, mol: &Molecule, l: UiLang) {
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
                    .circle_filled(rect.center(), 5., cpk_element_color(el));
                ui.label(el);
            }
        });
    }
}

fn atom_radius(mol: &Molecule, pts: &[Vec3], extent: f32, scale: f32, i: usize) -> f32 {
    let size = if mol.elements[i] == "H" { 0.16 } else { 0.275 };
    (size * scale * (1. + pts[i].z / extent * 0.1)).clamp(3., 40.)
}

fn paint_canvas_background(paint: &Painter, r: Rect) {
    paint.rect_filled(r, 14., molecule_canvas_bg());
    let grid = molecule_canvas_grid();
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
}

fn format_atom_readout(mol: &Molecule, i: usize) -> String {
    let xyz = mol.positions[i];
    format!(
        "{}{}    ({:.4}, {:.4}, {:.4}) Å",
        mol.elements[i],
        i + 1,
        xyz.x,
        xyz.y,
        xyz.z
    )
}

#[allow(clippy::too_many_arguments)]
fn paint_overlay_hud(
    paint: &Painter,
    r: Rect,
    mol: &Molecule,
    pts: &[Vec3],
    extent: f32,
    scale: f32,
    hover: Option<usize>,
    l: UiLang,
) {
    let origin = r.center();
    let info = if let Some(i) = hover {
        let p = origin + vec2(pts[i].x, -pts[i].y) * scale;
        paint.circle_stroke(
            p,
            atom_radius(mol, pts, extent, scale, i) + 3.,
            Stroke::new(1.6, strong()),
        );
        format_atom_readout(mol, i)
    } else {
        format!("{} · ←↑↓→ · R · [ ]", l.tr(Msg::ZaoView))
    };
    paint.text(
        r.left_bottom() + vec2(18., -14.),
        Align2::LEFT_BOTTOM,
        info,
        FontId::proportional(14.),
        text_secondary(),
    );

    let scale_color = brush_fg();
    let length = if scale < 45. { 2. } else { 1. };
    let start = r.left_top() + vec2(20., 27.);
    let end = start + vec2(length * scale, 0.);
    paint.line_segment([start, end], Stroke::new(1.6, scale_color));
    for x in [start, end] {
        paint.line_segment(
            [x - vec2(0., 4.), x + vec2(0., 4.)],
            Stroke::new(1.6, scale_color),
        );
    }
    paint.text(
        end + vec2(8., 0.),
        Align2::LEFT_CENTER,
        format!("{length} Å"),
        FontId::proportional(13.),
        scale_color,
    );
}
