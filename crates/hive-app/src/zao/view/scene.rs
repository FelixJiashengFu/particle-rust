use super::{Msg, UiLang};
use crate::ui::glass;
use crate::ui::theme::{
    accent, accent_dim, border, brush_fg, cpk_element_color, cpk_label_ink, molecule_atom_outline,
    molecule_bond_color, molecule_canvas_bg, molecule_canvas_grid, strong, text_secondary,
};
use crate::zao::analysis::kabsch_align;
use crate::zao::molecule::Molecule;
use egui::{vec2, Align2, Color32, FontId, Painter, Pos2, Rect, Role, Sense, Stroke, Ui};
use glam::{Quat, Vec3};

mod input;
mod readout;
use readout::format_atom_readout;
pub(in crate::zao) use readout::format_measurement;

const KEY_ROTATE_STEP: f32 = 0.15;
const KEY_ROTATE_FINE_STEP: f32 = 0.03;

pub(in crate::zao) struct Scene {
    pub(in crate::zao) rotation: Quat,
    zoom: f32,
    pan: egui::Vec2,
    pub labels: bool,
    pub overlay_ref: bool,
    pub selected: Vec<usize>,
    pub(in crate::zao) inspected: Option<usize>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            rotation: Quat::from_rotation_x(0.35) * Quat::from_rotation_y(-0.18),
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            labels: true,
            overlay_ref: false,
            selected: Vec::new(),
            inspected: None,
        }
    }
}

impl Scene {
    pub fn reset(&mut self) {
        self.rotation = Self::default().rotation;
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
        self.inspected = None;
    }

    pub fn clear_selection(&mut self) {
        self.selected.clear();
    }

    pub fn toggle_atom(&mut self, idx: usize) {
        if let Some(pos) = self.selected.iter().position(|&i| i == idx) {
            self.selected.remove(pos);
        } else if self.selected.len() >= 4 {
            self.selected.clear();
            self.selected.push(idx);
        } else {
            self.selected.push(idx);
        }
    }

    pub fn show(&mut self, ui: &mut Ui, mol: &Molecule, ref_mol: Option<&Molecule>, l: UiLang) {
        self.selected.retain(|&i| i < mol.elements.len());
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

        self.handle_camera_input(ui, &response);
        self.handle_focused_keys(ui, &response, mol.elements.len());

        let center = mol.positions.iter().copied().sum::<Vec3>() / (mol.positions.len() as f32);
        let pts: Vec<_> = mol
            .positions
            .iter()
            .map(|&p| self.rotation * (p - center))
            .collect();
        let extent = pts.iter().map(|p| p.length()).fold(0.1_f32, f32::max);
        let base_scale = ((r.width() - 24.) / (2. * extent + 1.))
            .min((r.height() - 74.) / (2. * extent + 1.))
            .clamp(1., 155.);
        let scale = (base_scale * self.zoom).clamp(1., 600.);
        let origin = r.center() + self.pan;

        if self.overlay_ref {
            if let Some(rm) = ref_mol {
                let (aligned, _) = kabsch_align(&rm.positions, &mol.positions);
                let ghost_pts: Vec<_> = aligned
                    .iter()
                    .map(|&p| self.rotation * (p - center))
                    .collect();
                paint_ghost_conformer(&paint, origin, rm, &ghost_pts, scale);
            }
        }

        let hover = self.paint_molecule(
            &paint,
            origin,
            mol,
            &pts,
            extent,
            scale,
            response.hover_pos(),
        );

        if response.clicked() {
            if let Some(click_pos) = response.interact_pointer_pos() {
                if let Some(hit) = pick_atom(origin, mol, &pts, extent, scale, click_pos) {
                    self.toggle_atom(hit);
                } else {
                    self.selected.clear();
                }
            }
        }

        self.paint_selection(&paint, origin, mol, &pts, extent, scale);
        let active_atom = hover.or(self.inspected);
        paint_overlay_hud(
            &paint,
            r,
            origin,
            mol,
            &pts,
            extent,
            scale,
            active_atom,
            &self.selected,
            l,
        );
        glass::paint_focus_ring_rect(&paint, &response, r.shrink(2.0), 14.0);
        let live_readout = format_measurement(mol, &self.selected)
            .or_else(|| active_atom.map(|i| format_atom_readout(mol, i)))
            .unwrap_or_default();
        glass::a11y_live_status(
            ui,
            ui.make_persistent_id("zao-scene-atom-status"),
            &live_readout,
        );
        self.show_legend_bar(ui, mol, l);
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

    fn paint_selection(
        &self,
        paint: &Painter,
        origin: Pos2,
        mol: &Molecule,
        pts: &[Vec3],
        extent: f32,
        scale: f32,
    ) {
        if self.selected.is_empty() {
            return;
        }
        let ring = accent();
        let pos = |i: usize| origin + vec2(pts[i].x, -pts[i].y) * scale;
        for pair in self.selected.windows(2) {
            paint.line_segment(
                [pos(pair[0]), pos(pair[1])],
                Stroke::new(2.0, ring.gamma_multiply(0.75)),
            );
        }
        for (order_idx, &atom_idx) in self.selected.iter().enumerate() {
            let p = pos(atom_idx);
            let rad = atom_radius(mol, pts, extent, scale, atom_idx);
            paint.circle_stroke(p, rad + 5.0, Stroke::new(2.4, ring));
            let tag = format!("{}{}", mol.elements[atom_idx], atom_idx + 1);
            paint.text(
                p - vec2(0.0, rad + 13.0),
                Align2::CENTER_BOTTOM,
                format!("#{}: {tag}", order_idx + 1),
                FontId::monospace(11.5),
                ring,
            );
        }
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

fn pick_atom(
    origin: Pos2,
    mol: &Molecule,
    pts: &[Vec3],
    extent: f32,
    scale: f32,
    pointer: Pos2,
) -> Option<usize> {
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&i, &j| pts[j].z.total_cmp(&pts[i].z));
    for i in order {
        let p = origin + vec2(pts[i].x, -pts[i].y) * scale;
        let rad = atom_radius(mol, pts, extent, scale, i);
        if pointer.distance(p) <= rad + 4.0 {
            return Some(i);
        }
    }
    None
}

fn paint_ghost_conformer(paint: &Painter, origin: Pos2, mol: &Molecule, pts: &[Vec3], scale: f32) {
    let ghost = accent().gamma_multiply(0.32);
    let pos = |p: Vec3| origin + vec2(p.x, -p.y) * scale;
    let stroke = Stroke::new((scale * 0.045).clamp(1.0, 3.5), ghost);
    for &(a, b, _) in &mol.bonds {
        paint.line_segment([pos(pts[a]), pos(pts[b])], stroke);
    }
    let r = (scale * 0.085).clamp(2.0, 7.0);
    for &p in pts {
        paint.circle_filled(pos(p), r, ghost);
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

#[allow(clippy::too_many_arguments)]
fn paint_overlay_hud(
    paint: &Painter,
    r: Rect,
    origin: Pos2,
    mol: &Molecule,
    pts: &[Vec3],
    extent: f32,
    scale: f32,
    hover: Option<usize>,
    selected: &[usize],
    l: UiLang,
) {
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
        FontId::monospace(12.5),
        text_secondary(),
    );

    if let Some(pill) = format_measurement(mol, selected) {
        let font = FontId::monospace(12.5);
        let galley = paint.layout_no_wrap(pill, font, accent());
        let pad = vec2(12.0, 6.0);
        let size = galley.size() + pad * 2.0;
        let rect = Rect::from_min_size(r.right_top() + vec2(-size.x - 16.0, 14.0), size);
        paint.rect(
            rect,
            10.0,
            accent_dim().gamma_multiply(0.85),
            Stroke::new(1.2, accent()),
            egui::StrokeKind::Inside,
        );
        paint.galley(rect.min + pad, galley, Color32::TRANSPARENT);
    }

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
        FontId::monospace(12.5),
        scale_color,
    );
    let _ = border();
}
