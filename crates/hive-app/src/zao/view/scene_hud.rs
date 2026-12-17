//! Canvas background, ghost conformer overlay, and HUD measurement readouts
//! for the ZAO 3D molecular viewport.

use super::scene::atom_radius;
use super::{Msg, UiLang};
use crate::ui::theme::{
    accent, accent_dim, border, brush_fg, molecule_canvas_bg, molecule_canvas_grid, strong,
    text_secondary,
};
use crate::zao::analysis::{bond_angle_deg, bond_distance, dihedral_angle_deg};
use crate::zao::molecule::Molecule;
use egui::{vec2, Align2, Color32, FontId, Painter, Pos2, Rect, Stroke};
use glam::Vec3;

pub(super) fn paint_ghost_conformer(
    paint: &Painter,
    origin: Pos2,
    mol: &Molecule,
    pts: &[Vec3],
    scale: f32,
) {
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

pub(super) fn paint_canvas_background(paint: &Painter, r: Rect) {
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

pub(in crate::zao) fn format_measurement(mol: &Molecule, selected: &[usize]) -> Option<String> {
    let tag = |i: usize| format!("{}{}", mol.elements[i], i + 1);
    match selected {
        [a] => {
            let p = mol.positions[*a];
            Some(format!(
                "{} · ({:.3}, {:.3}, {:.3}) Å",
                tag(*a),
                p.x,
                p.y,
                p.z
            ))
        }
        [a, b] => {
            let d = bond_distance(mol.positions[*a], mol.positions[*b]);
            Some(format!("{}–{}: {d:.3} Å", tag(*a), tag(*b)))
        }
        [a, b, c] => {
            let deg = bond_angle_deg(mol.positions[*a], mol.positions[*b], mol.positions[*c]);
            let val = deg.map_or_else(|| "—".into(), |v| format!("{v:.1}°"));
            Some(format!("∠ {}–{}–{}: {val}", tag(*a), tag(*b), tag(*c)))
        }
        [a, b, c, d] => {
            let deg = dihedral_angle_deg(
                mol.positions[*a],
                mol.positions[*b],
                mol.positions[*c],
                mol.positions[*d],
            );
            let val = deg.map_or_else(|| "—".into(), |v| format!("{v:+.1}°"));
            Some(format!(
                "τ {}–{}–{}–{}: {val}",
                tag(*a),
                tag(*b),
                tag(*c),
                tag(*d)
            ))
        }
        _ => None,
    }
}

pub(super) fn format_atom_readout(mol: &Molecule, i: usize) -> String {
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
pub(super) fn paint_overlay_hud(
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
