use super::command::export;
use super::dynamics::{Frame, LINKS, MAX_STEPS};
use super::network::Model;
use crate::ui::{
    file_dialog::{AsyncDialogRunner, DialogResult, FileDialogSpec},
    i18n::{Msg, UiLang},
    palette::ModalFocusState,
    theme::accent,
    themes::{color32, pal},
    workspace_header::{show_workspace_header_with_focus, WorkspaceHeaderConfig},
};
use egui::{Align2, Color32, FontId, Pos2, RichText, Sense, Stroke, Ui, Vec2};
use std::time::Duration;

pub struct Panel {
    model: Model,
    frames: Vec<Frame>,
    cursor: usize,
    kelvin: f64,
    playing: bool,
    guard: bool,
    view: View,
    dialogs: AsyncDialogRunner<()>,
    notice: String,
}

struct View {
    yaw: f32,
    elevation: f32,
    zoom: f32,
    hydrogen: bool,
    forces: bool,
}

impl Panel {
    pub fn new() -> Self {
        let model = Model::load();
        let initial = Frame::start(&model, 300.).expect("validated bundled geometry");
        Self {
            model,
            frames: vec![initial],
            cursor: 0,
            kelvin: 300.,
            playing: true,
            guard: false,
            view: View {
                yaw: -0.27,
                elevation: 0.54,
                zoom: 1.,
                hydrogen: true,
                forces: false,
            },
            dialogs: AsyncDialogRunner::new(),
            notice: String::new(),
        }
    }
    pub fn busy(&self) -> bool {
        self.dialogs.has_active()
    }
    fn restart(&mut self) {
        self.frames.clear();
        self.frames
            .push(Frame::start(&self.model, self.kelvin).expect("temperature slider is bounded"));
        self.cursor = 0;
        self.guard = false;
        self.notice.clear();
    }
    fn advance(&mut self) {
        if self.cursor + 1 < self.frames.len() {
            self.cursor += 1;
            return;
        }
        if self.cursor == MAX_STEPS {
            self.playing = false;
            return;
        }
        if let Some(f) = self.frames[self.cursor].next(&self.model) {
            self.frames.push(f);
            self.cursor += 1;
        } else {
            self.guard = true;
            self.playing = false;
        }
    }
    fn controls(&mut self, ui: &mut Ui, lang: UiLang) {
        ui.horizontal_wrapped(|ui| {
            let can_step =
                self.cursor < MAX_STEPS && (!self.guard || self.cursor + 1 < self.frames.len());
            let button = if self.playing {
                Msg::DeepmdStop
            } else {
                Msg::DeepmdStart
            };
            if ui
                .add_enabled(can_step, egui::Button::new(lang.tr(button)))
                .clicked()
            {
                self.playing = !self.playing;
            }
            if ui
                .add_enabled(can_step, egui::Button::new(lang.tr(Msg::DeepmdStep)))
                .clicked()
            {
                self.playing = false;
                self.advance();
            }
            if ui.button(lang.tr(Msg::DeepmdReset)).clicked() {
                self.restart();
                self.playing = false;
            }
            ui.separator();
            if ui
                .add(
                    egui::Slider::new(&mut self.kelvin, 50.0..=450.0)
                        .step_by(10.)
                        .text(lang.tr(Msg::DeepmdLabel)),
                )
                .changed()
            {
                self.restart();
                self.playing = false;
            }
            ui.separator();
            ui.checkbox(&mut self.view.hydrogen, lang.tr(Msg::DeepmdHydrogen));
            ui.checkbox(&mut self.view.forces, lang.tr(Msg::DeepmdForces));
            if ui.button(lang.tr(Msg::DeepmdSide)).clicked() {
                self.view.yaw = 0.11;
                self.view.elevation = 0.18;
                self.view.zoom = 1.;
            }
            if ui
                .add_enabled(!self.busy(), egui::Button::new(lang.tr(Msg::DeepmdExport)))
                .clicked()
            {
                self.playing = false;
                self.dialogs
                    .open((), FileDialogSpec::pick_folder(), ui.ctx());
            }
        });
    }
    fn body(&mut self, ui: &mut Ui, lang: UiLang, available: f32) {
        self.controls(ui, lang);
        ui.horizontal_wrapped(|ui| {
            ui.weak(lang.tr(Msg::DeepmdScope));
            if self.guard {
                ui.colored_label(Color32::from_rgb(238, 140, 57), lang.tr(Msg::DeepmdWarning));
            }
            if self.cursor == MAX_STEPS {
                ui.strong(lang.tr(Msg::DeepmdLimit));
            }
        });
        if !self.notice.is_empty() {
            ui.label(&self.notice);
        }
        let f = &self.frames[self.cursor];
        let h = (available - 260.).max(180.);
        self.view.scene(ui, f, h, lang);
        ui.add_space(7.);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(format!("{:.1} fs", f.time()))
                    .strong()
                    .size(20.)
                    .color(accent()),
            );
            ui.separator();
            ui.monospace(format!("T  {:.1} K", f.temperature()));
            ui.separator();
            ui.monospace(format!("{}  {:.4} Å", lang.tr(Msg::DeepmdCc), f.mean_cc()));
            ui.separator();
            ui.monospace(format!(
                "{}  {:+0.3} meV",
                lang.tr(Msg::DeepmdDelta),
                1000. * (f.total() - self.frames[0].total())
            ));
        });
        let end = self.frames.len() - 1;
        let (space, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 90.), Sense::hover());
        let painter = ui.painter_at(space);
        let mut rect = space;
        rect.max.x -= 40.;
        rect.max.y -= 16.;
        let y = |a: f64| rect.bottom() - rect.height() * ((a - 1.44) / 0.18) as f32;
        let x = |i: usize| rect.left() + rect.width() * (i as f32 / end.max(100) as f32);
        for level in [1.46, 1.53, 1.60] {
            painter.hline(
                rect.x_range(),
                y(level),
                Stroke::new(1., ui.visuals().weak_text_color().gamma_multiply(0.3)),
            );
            painter.text(
                Pos2::new(space.right() - 4., y(level)),
                Align2::RIGHT_CENTER,
                format!("{level:.2}"),
                FontId::monospace(11.),
                ui.visuals().text_color(),
            );
        }
        for (t, pos, align) in [
            (0., rect.left(), Align2::LEFT_BOTTOM),
            (
                end.max(100) as f32 / 4.,
                rect.center().x,
                Align2::CENTER_BOTTOM,
            ),
            (end.max(100) as f32 / 2., rect.right(), Align2::RIGHT_BOTTOM),
        ] {
            painter.text(
                Pos2::new(pos, space.bottom()),
                align,
                format!("{t} fs"),
                FontId::monospace(11.),
                ui.visuals().text_color(),
            );
        }
        if end > 0 {
            let points = self
                .frames
                .iter()
                .map(|p| Pos2::new(x(p.step), y(p.mean_cc())))
                .collect();
            painter.add(egui::Shape::line(points, Stroke::new(1.6, accent())));
        }
        painter.circle_filled(
            Pos2::new(x(f.step), y(f.mean_cc())),
            4.,
            Color32::from_rgb(255, 180, 54),
        );
        ui.spacing_mut().slider_width = (ui.available_width() - 250.).max(80.);
        if ui
            .add_enabled(
                end > 0,
                egui::Slider::new(&mut self.cursor, 0..=end).text(lang.tr(Msg::DeepmdTimeline)),
            )
            .changed()
        {
            self.playing = false;
        }
    }

    pub fn show(&mut self, ui: &mut Ui, lang: &mut UiLang, focus: &mut ModalFocusState) -> bool {
        for result in self.dialogs.poll() {
            if let DialogResult::Selected { path, .. } = result {
                let mut dir = path.join("cyclohexane-deepmd");
                for i in 2..=1000 {
                    if !dir.exists() {
                        break;
                    }
                    dir = path.join(format!("cyclohexane-deepmd-{i}"));
                }
                self.notice = match export(&dir, &self.frames[..=self.cursor]) {
                    Ok(()) => dir.display().to_string(),
                    Err(e) => format!("{e:#}"),
                };
            }
        }
        let mut back = false;
        egui::CentralPanel::no_frame()
            .frame(
                egui::Frame::new()
                    .fill(color32(pal().panel_tint))
                    .inner_margin(18),
            )
            .show(ui, |ui| {
                let title = lang.tr(Msg::DeepmdLab);
                back = show_workspace_header_with_focus(
                    ui,
                    lang,
                    WorkspaceHeaderConfig {
                        title,
                        back_enabled: !self.busy(),
                        right_note: Some("DeepPot-SE   /   C₆H₁₂"),
                    },
                    focus.take_pending(),
                    |_| {},
                );
                ui.separator();
                let available = ui.available_height();
                egui::ScrollArea::vertical().show(ui, |ui| self.body(ui, *lang, available));
            });
        if self.playing && !self.busy() {
            self.advance();
            ui.ctx().request_repaint_after(Duration::from_millis(17));
        }
        let close = back
            || (!self.busy()
                && !egui::Popup::is_any_open(ui.ctx())
                && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)));
        if close {
            self.playing = false;
        }
        close
    }
}

impl View {
    fn scene(&mut self, ui: &mut Ui, fr: &Frame, h: f32, lang: UiLang) {
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), h), Sense::drag());
        if response.dragged() {
            let d = response.drag_delta();
            self.yaw += d.x * 0.008;
            self.elevation = (self.elevation + d.y * 0.008).clamp(-1.57, 1.57);
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            self.zoom = (self.zoom * (scroll * 0.002).exp()).clamp(0.55, 2.5);
        }
        let paint = ui.painter_at(rect);
        paint.rect_filled(rect, 9., Color32::from_rgb(10, 24, 43));
        let scale = (rect.width() / 6.2).min((rect.height() - 34.) / 5.2) * self.zoom;
        let (sy, cy) = self.yaw.sin_cos();
        let (se, ce) = self.elevation.sin_cos();
        let project = |xyz: [f64; 3]| {
            let [a, b, c] = xyz.map(|v| v as f32);
            let u = a * cy + b * sy;
            let v = b * cy - a * sy;
            (Vec2::new(u, -(v * se + c * ce)) * scale, c * se - v * ce)
        };
        let px = fr.x.map(|v| {
            let (p, z) = project(v);
            (rect.center() + p, z)
        });
        let mut shapes = Vec::with_capacity(170);
        for (a, b) in LINKS {
            if !self.hydrogen && b >= 6 {
                continue;
            }
            let ((p, z), (q, w)) = (px[a], px[b]);
            let line = q - p;
            let width = if b < 6 { 0.21 } else { 0.14 };
            for k in 0..8 {
                let t = k as f32 / 8.;
                let seg = [p + line * t, p + line * (t + 0.13)];
                let mut layers = Vec::with_capacity(8);
                for level in 0..8 {
                    let light = level as f32 / 8.;
                    let channels = if b < 6 {
                        [45. + 90. * light, 82. + 103. * light, 135. + 107. * light]
                    } else {
                        [102. + 107. * light, 133. + 99. * light, 163. + 91. * light]
                    };
                    let [r, g, b] = channels.map(|v| v as u8);
                    let delta = line.normalized().rot90() * scale * width * 0.18 * light;
                    layers.push(egui::Shape::line_segment(
                        [seg[0] + delta, seg[1] + delta],
                        Stroke::new(scale * width * (1. - light), Color32::from_rgb(r, g, b)),
                    ));
                }
                shapes.push((z + (w - z) * (t + 0.0625), egui::Shape::Vec(layers)));
            }
        }
        for (i, &(p, z)) in px.iter().enumerate() {
            if !self.hydrogen && i >= 6 {
                continue;
            }
            let r = if i < 6 { 0.408 } else { 0.253 };
            let sphere = atom_shapes(p, i, scale, r);
            shapes.push((z + r * 0.94, egui::Shape::Vec(sphere)));
        }
        shapes.sort_by(|a, b| a.0.total_cmp(&b.0));
        paint.extend(shapes.into_iter().map(|s| s.1));
        if self.forces {
            for (i, &(p, _)) in px.iter().enumerate() {
                if self.hydrogen || i < 6 {
                    let vec = project(fr.f[i]).0 * 0.24;
                    if vec.length() > 2. {
                        paint.arrow(p, vec, Stroke::new(2., Color32::from_rgb(255, 187, 87)));
                    }
                }
            }
        }
        let fg = Color32::from_rgb(189, 215, 240);
        paint.text(
            rect.left_top() + Vec2::splat(15.),
            Align2::LEFT_TOP,
            "NVE   /   0.5 fs   /   PBE · def2-SVP",
            FontId::monospace(14.),
            fg,
        );
        paint.text(
            rect.left_bottom() + Vec2::new(15., -14.),
            Align2::LEFT_BOTTOM,
            lang.tr(Msg::DeepmdDrag),
            FontId::proportional(14.),
            fg,
        );
    }
}

fn atom_shapes(p: Pos2, i: usize, scale: f32, r: f32) -> Vec<egui::Shape> {
    let mut sphere = vec![];
    for k in 0..28 {
        let t = k as f32 / 28.;
        let color = if i < 6 {
            [36. + 65. * t, 78. + 106. * t, 151. + 102. * t]
        } else {
            [143. + 113. * t, 173. + 83. * t, 204. + 52. * t]
        };
        let [red, green, blue] = color.map(|v| v as u8);
        sphere.push(egui::Shape::circle_filled(
            p - Vec2::new(0.32, 0.48) * scale * r * t,
            scale * r * (1. - t),
            Color32::from_rgb(red, green, blue),
        ));
    }
    sphere.push(egui::Shape::circle_filled(
        p - Vec2::new(0.26, 0.40) * scale * r,
        scale * r * 0.11,
        Color32::from_white_alpha(180),
    ));
    sphere
}
