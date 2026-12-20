//! Footer card for Materials Lab structure view (coordination histogram and site ruler readout).
use super::{accent, accent_dim, card_frame, num, pill_badge, ruler, LocalMap, Msg, Ui, UiLang};

pub(super) fn structure_footer(ui: &mut Ui, l: UiLang, m: &LocalMap, ruler: &mut ruler::Ruler) {
    let s = &m.stats;
    card_frame(false).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.strong(l.tr(Msg::LabDegree));
            for (z, &count) in s.histogram.iter().enumerate().filter(|(_, n)| **n != 0) {
                pill_badge(ui, &format!("z = {z}   × {count}"), accent(), accent_dim());
            }
            ui.label(format!(
                "{}  {}/{}",
                l.tr(Msg::LabFitted),
                s.fitted,
                s.centers
            ));
            ui.label(format!("D²min  {}", num(s.mean_d2_min)));
        });
        ui.separator();
        if let Some(site) = ruler.0.last().and_then(|&i| m.sites.get(i)) {
            ruler.show(ui, m, l);
            ui.horizontal_wrapped(|ui| {
                ui.strong(format!("#{}  {}", site.id, m.species[site.kind as usize]));
                ui.monospace(format!(
                    "({:.3}, {:.3}, {:.3})",
                    site.position[0], site.position[1], site.position[2]
                ));
                ui.label(format!(
                    "z = {}     D²min = {}     det F − 1 = {}     |Δr| = {}",
                    num(site.neighbors.as_ref().map(|v| v.len() as f64)),
                    num(site.d2_min),
                    num(site.dilation),
                    num(site.shift)
                ));
                ui.label(format!(
                    "{}  {}",
                    l.tr(Msg::LabLost),
                    num(site.lost.map(|v| v as f64))
                ));
            });
        } else {
            ui.weak(l.tr(Msg::LabFocus));
        }
    });
}
