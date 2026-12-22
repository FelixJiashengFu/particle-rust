use super::{theme, tr, Settings, Study, UiLang};
use egui::{
    pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, TextureHandle, Ui,
};
use hive_analytics::landscape::{Cell, Region, Surface};

#[derive(Default, Clone, Copy, PartialEq)]
enum Quantity {
    #[default]
    Energy,
    Mass,
    Support,
}
impl Quantity {
    fn value(self, c: &Cell) -> Option<f64> {
        c.free_energy_kbt.map(|f| match self {
            Self::Energy => f,
            Self::Mass => c.probability,
            Self::Support => c.kish_ess,
        })
    }
    fn symbol(self) -> &'static str {
        match self {
            Self::Energy => "F / kBT",
            Self::Mass => "P",
            Self::Support => "ESS",
        }
    }
}

#[derive(Default)]
pub(super) struct Map {
    mode: Quantity,
    texture: Option<TextureHandle>,
    maximum: f64,
    select: usize,
    cursor: Option<(usize, usize)>,
    origin: Option<(usize, usize)>,
}

fn colour(t: f64) -> Color32 {
    let stops: [[f64; 3]; 6] = [
        [31., 27., 72.],
        [60., 65., 141.],
        [38., 125., 166.],
        [39., 173., 145.],
        [159., 212., 102.],
        [255., 227., 107.],
    ];
    let v = t.clamp(0., 1.) * 5.;
    let i = (v as usize).min(4);
    let mix =
        |k: usize| (stops[i][k] + (stops[i + 1][k] - stops[i][k]) * (v - i as f64)).round() as u8;
    Color32::from_rgb(mix(0), mix(1), mix(2))
}

fn value(x: f64) -> String {
    if x == 0. {
        "0".into()
    } else if !(0.001..10000.).contains(&x.abs()) {
        format!("{x:.2e}")
    } else {
        format!("{x:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    }
}
fn label(ui: &Ui, pos: Pos2, align: Align2, text: impl ToString) {
    ui.painter().text(
        pos,
        align,
        text.to_string(),
        FontId::proportional(12.),
        theme::text_secondary(),
    );
}

fn outlined(ui: &Ui, r: Rect, color: Color32) {
    ui.painter().rect_stroke(
        r,
        0.,
        Stroke::new(3.5, Color32::from_black_alpha(195)),
        StrokeKind::Middle,
    );
    ui.painter()
        .rect_stroke(r, 0., Stroke::new(1.9, color), StrokeKind::Middle);
}

fn pieces(start: usize, end: usize, n: usize) -> Vec<(usize, usize)> {
    if start <= end {
        vec![(start, end + 1)]
    } else {
        vec![(0, end + 1), (start, n)]
    }
}

fn outline_region(ui: &Ui, area: Rect, s: &Surface, region: Region, name: &str, color: Color32) {
    let dx = area.width() / s.x.bins as f32;
    let dy = area.height() / s.y.bins as f32;
    for (x0, x1) in pieces(region.x_start, region.x_end, s.x.bins) {
        for (y0, y1) in pieces(region.y_start, region.y_end, s.y.bins) {
            let r = Rect::from_min_max(
                pos2(area.left() + x0 as f32 * dx, area.bottom() - y1 as f32 * dy),
                pos2(area.left() + x1 as f32 * dx, area.bottom() - y0 as f32 * dy),
            );
            outlined(ui, r, color);
            if r.width() > 20. && r.height() > 20. {
                let p = r.left_top() + vec2(10., 10.);
                ui.painter()
                    .circle_filled(p, 8., Color32::from_black_alpha(220));
                ui.painter().text(
                    p,
                    Align2::CENTER_CENTER,
                    name,
                    FontId::proportional(12.),
                    color,
                );
            }
        }
    }
}

fn marginals(ui: &Ui, s: &Surface, r: Rect) {
    let peak = |cells: &[Cell]| {
        cells
            .iter()
            .map(|c| c.probability)
            .fold(f64::MIN_POSITIVE, f64::max)
    };
    let (px, py) = (peak(&s.marginal_x), peak(&s.marginal_y));
    let path = |points: Vec<_>| {
        ui.painter()
            .add(egui::Shape::line(points, Stroke::new(1.6, theme::accent())))
    };
    let x = s.marginal_x.iter().enumerate().map(|(i, c)| {
        pos2(
            r.left() + (i as f32 + 0.5) * r.width() / s.x.bins as f32,
            r.top() - 6. - 29. * (c.probability / px) as f32,
        )
    });
    let y = s.marginal_y.iter().enumerate().map(|(i, c)| {
        pos2(
            r.right() + 6. + 29. * (c.probability / py) as f32,
            r.bottom() - (i as f32 + 0.5) * r.height() / s.y.bins as f32,
        )
    });
    path(x.collect());
    path(y.collect());
    for tick in 0..=4 {
        let t = tick as f32 / 4.;
        let axis = |lo, hi| value(lo + (hi - lo) * t as f64);
        label(
            ui,
            pos2(r.left() + t * r.width(), r.bottom() + 4.),
            Align2::CENTER_TOP,
            axis(s.x.min, s.x.max),
        );
        label(
            ui,
            pos2(r.left() - 6., r.bottom() - t * r.height()),
            Align2::RIGHT_CENTER,
            axis(s.y.min, s.y.max),
        );
    }
    label(ui, r.left_top() - vec2(16., 24.), Align2::RIGHT_CENTER, "Y");
    label(ui, r.right_bottom() + vec2(22., 5.), Align2::LEFT_TOP, "X");
}

impl Map {
    pub fn invalidate(&mut self) {
        self.texture = None;
        self.cursor = None;
        self.origin = None;
    }
    fn prepare(&mut self, ui: &Ui, s: &Surface) {
        if self.texture.is_some() {
            return;
        }
        self.maximum = s
            .cells
            .iter()
            .filter_map(|c| self.mode.value(c))
            .fold(0., f64::max);
        let peak = self.maximum.max(f64::MIN_POSITIVE);
        let pixels = s
            .cells
            .chunks_exact(s.x.bins)
            .rev()
            .flatten()
            .map(|c| {
                self.mode
                    .value(c)
                    .map_or(Color32::from_rgb(109, 111, 121), |v| {
                        let t = v / peak;
                        colour(if self.mode == Quantity::Energy {
                            1. - t
                        } else {
                            t
                        })
                    })
            })
            .collect();
        self.texture = Some(ui.ctx().load_texture(
            "landscape-values",
            egui::ColorImage::new([s.x.bins, s.y.bins], pixels),
            egui::TextureOptions::NEAREST,
        ));
    }
    fn toolbar(&mut self, ui: &mut Ui, l: UiLang, draft: &mut Settings, edit: bool) {
        ui.horizontal_wrapped(|ui| {
            for (mode, title) in [
                (
                    Quantity::Energy,
                    tr(
                        l,
                        "Free energy",
                        "自由能",
                        "Énergie libre",
                        "Freie Energie",
                        "Вільна енергія",
                    ),
                ),
                (
                    Quantity::Mass,
                    tr(
                        l,
                        "Probability",
                        "概率",
                        "Probabilité",
                        "Wahrscheinlichkeit",
                        "Імовірність",
                    ),
                ),
                (
                    Quantity::Support,
                    tr(
                        l,
                        "Weight ESS",
                        "权重 ESS",
                        "ESS pondéré",
                        "Gewichtete ESS",
                        "Зважена ESS",
                    ),
                ),
            ] {
                if ui.selectable_value(&mut self.mode, mode, title).changed() {
                    self.texture = None;
                }
            }
            ui.separator();
            if !draft.compare {
                self.select = 0;
            }
            ui.selectable_value(
                &mut self.select,
                0,
                tr(l, "Inspect", "查看", "Examiner", "Prüfen", "Огляд"),
            );
            ui.add_enabled_ui(edit && draft.compare, |ui| {
                let tag = tr(l, "Draw", "框选", "Tracer", "Markieren", "Вибрати");
                ui.selectable_value(&mut self.select, 1, format!("{tag} A"));
                ui.selectable_value(&mut self.select, 2, format!("{tag} B"));
            });
        });
    }
    fn pointer(
        &mut self,
        resp: &egui::Response,
        r: Rect,
        s: &Surface,
        draft: &mut Settings,
        edit: bool,
    ) {
        let index = |p: Pos2| {
            let x = (((p.x - r.left()) / r.width() * s.x.bins as f32) as usize).min(s.x.bins - 1);
            let y =
                (((r.bottom() - p.y) / r.height() * s.y.bins as f32) as usize).min(s.y.bins - 1);
            (x, y)
        };
        if resp.drag_started() {
            self.origin = resp
                .ctx
                .input(|i| i.pointer.press_origin())
                .filter(|&p| r.contains(p))
                .map(index);
        }
        if let Some(p) = resp
            .interact_pointer_pos()
            .filter(|p| r.contains(*p) || self.origin.is_some())
        {
            let (x, y) = index(p);
            self.cursor = Some((x, y));
            if edit && self.select != 0 && (resp.dragged() || resp.clicked()) {
                let (a, b) = self.origin.unwrap_or((x, y));
                let region = Region {
                    x_start: x.min(a),
                    x_end: x.max(a),
                    y_start: y.min(b),
                    y_end: y.max(b),
                };
                if self.select == 1 {
                    draft.a = region;
                } else {
                    draft.b = region;
                }
            }
        }
        if resp.drag_stopped() {
            self.origin = None;
        }
    }
    fn legend(&self, ui: &mut Ui, box_rect: Rect) {
        let start = box_rect.left() + 60.;
        let end = box_rect.right() - 42.;
        let y = box_rect.bottom() - 18.;
        label(
            ui,
            pos2(start - 5., y),
            Align2::RIGHT_CENTER,
            self.mode.symbol(),
        );
        for i in 0..100 {
            let f = i as f32 / 100.;
            let t = if self.mode == Quantity::Energy {
                1. - f
            } else {
                f
            };
            ui.painter().rect_filled(
                Rect::from_min_size(
                    pos2(start + (end - start) * f, y - 4.),
                    vec2((end - start) * 0.01 + 0.5, 8.),
                ),
                0.,
                colour(t.into()),
            );
        }
        label(ui, pos2(start, y + 4.), Align2::LEFT_TOP, "0");
        label(
            ui,
            pos2(end, y + 4.),
            Align2::RIGHT_TOP,
            value(self.maximum),
        );
    }
    fn inspect(&mut self, ui: &mut Ui, s: &Surface) {
        let (x, y) = self.cursor.get_or_insert_with(|| {
            let k = s
                .cells
                .iter()
                .position(|c| c.free_energy_kbt == Some(0.))
                .unwrap_or(0);
            (k % s.x.bins, k / s.x.bins)
        });
        ui.horizontal_wrapped(|ui| {
            let id = ui.label("X").id;
            ui.add(egui::DragValue::new(x).range(0..=s.x.bins - 1))
                .labelled_by(id);
            ui.label(value(s.x.center(*x)));
            let id = ui.label("Y").id;
            ui.add(egui::DragValue::new(y).range(0..=s.y.bins - 1))
                .labelled_by(id);
            ui.label(value(s.y.center(*y)));
        });
        let c = &s.cells[*y * s.x.bins + *x];
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!(
                "F  {} kBT",
                c.free_energy_kbt.map_or("—".into(), value)
            ));
            ui.label(format!(
                "P  {}   N  {}   ESS  {}",
                value(c.probability),
                c.count,
                value(c.kish_ess)
            ));
        });
    }
    pub fn draw(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        study: &Study,
        draft: &mut Settings,
        edit: bool,
    ) {
        let s = &study.surface;
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.toolbar(ui, l, draft, edit);
            self.prepare(ui, s);
            let w = ui.available_width().min(770.);
            let h = (w * 0.86).clamp(260., 580.);
            let (outer, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click_and_drag());
            let r = Rect::from_min_max(outer.min + vec2(55., 44.), outer.max - vec2(45., 56.));
            if let Some(tex) = &self.texture {
                ui.painter().image(
                    tex.id(),
                    r,
                    Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                    Color32::WHITE,
                );
            }
            marginals(ui, s, r);
            self.pointer(&resp, r, s, draft, edit);
            let areas = if edit { &*draft } else { &study.settings };
            if areas.compare {
                outline_region(ui, r, s, areas.a, "A", Color32::from_rgb(117, 237, 255));
                outline_region(ui, r, s, areas.b, "B", Color32::from_rgb(255, 172, 96));
            }
            if let Some((x, y)) = self.cursor {
                let size = vec2(r.width() / s.x.bins as f32, r.height() / s.y.bins as f32);
                let p =
                    r.left_bottom() + vec2((x as f32 + 0.5) * size.x, -(y as f32 + 0.5) * size.y);
                outlined(
                    ui,
                    Rect::from_center_size(p, size.max(vec2(4., 4.))),
                    Color32::WHITE,
                );
            }
            self.legend(ui, outer);
            self.inspect(ui, s);
            ui.weak(tr(
                l,
                "Grey = no support. Side traces show marginal probabilities.",
                "灰色表示没有有效样本，边缘曲线显示边际概率。",
                "Gris sans observations. Marginales sur les côtés.",
                "Grau ohne Daten. Randkurven zeigen Randverteilungen.",
                "Сірі клітинки без даних. На краях — маргінальні ймовірності.",
            ));
        });
    }
}
