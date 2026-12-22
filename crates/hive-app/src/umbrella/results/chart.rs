//! Two vertically aligned panels share the same bin boundaries.
use super::{display, num, theme, Bin, Results};
use egui::{pos2, vec2, Align2, FontId, Painter, Pos2, Rect, Sense, Shape, Stroke, Ui};
use serde_json::Value;

struct Plot {
    panel: Rect,
    dx: f32,
    low: f64,
    high: f64,
    count_base: f32,
    max_count: u64,
    painter: Painter,
}

#[derive(Clone, Copy)]
enum Trace {
    Wham,
    Mbar,
    Analytic,
}

impl Results {
    fn value(&self, b: &Bin, trace: Trace) -> Option<f64> {
        match (trace, self.probability) {
            (Trace::Wham, true) => b.probability,
            (Trace::Wham, false) => b.energy,
            (Trace::Mbar, true) if self.mbar => b.mbar_probability,
            (Trace::Mbar, false) if self.mbar => b.mbar,
            (Trace::Analytic, false) if self.analytic => b.analytic,
            _ => None,
        }
    }
    fn band(&self, b: &Bin) -> Option<(f64, f64)> {
        b.interval.filter(|_| self.band && !self.probability)
    }
    pub(super) fn limits(&self, bins: &[Bin]) -> (f64, f64) {
        let (mut low, mut high) = (0_f64, 0_f64);
        for b in bins {
            for trace in [Trace::Wham, Trace::Mbar, Trace::Analytic] {
                if let Some(v) = self.value(b, trace) {
                    low = low.min(v);
                    high = high.max(v);
                }
            }
            if let Some((a, z)) = self.band(b) {
                low = low.min(a);
                high = high.max(z);
            }
        }
        if high == low || !(high - low).is_finite() {
            return (0., 1.);
        }
        (low, high)
    }
}

impl Plot {
    fn x(&self, i: usize) -> f32 {
        self.panel.left() + (i as f32 + 0.5) * self.dx
    }
    fn y(&self, v: f64) -> f32 {
        let t = ((v - self.low) / (self.high - self.low)).clamp(0., 1.);
        self.panel.bottom() - self.panel.height() * (t as f32)
    }
    fn index(&self, x: f32, n: usize) -> usize {
        (((x - self.panel.left()) / self.dx).floor() as usize).min(n - 1)
    }
    fn label(&self, at: Pos2, align: Align2, text: impl ToString) {
        self.painter.text(
            at,
            align,
            text.to_string(),
            FontId::monospace(11.),
            theme::text_secondary(),
        );
    }
    fn axes(&self, profile: &Value, unit: &str) {
        let p = &self.painter;
        for i in 0..=4 {
            let v = self.low + (self.high - self.low) * (i as f64 / 4.);
            let y = self.y(v);
            p.hline(self.panel.x_range(), y, Stroke::new(1., theme::wash(31)));
            self.label(
                pos2(self.panel.left() - 7., y),
                Align2::RIGHT_CENTER,
                tick(v),
            );
        }
        let min = num(&profile["min"]).unwrap_or_default();
        let max = num(&profile["max"]).unwrap_or(1.);
        let ticks = (self.panel.width() / 85.).floor().clamp(2., 10.) as usize;
        for i in 0..=ticks {
            let t = i as f64 / ticks as f64;
            let x = self.panel.left() + self.panel.width() * t as f32;
            p.vline(
                x,
                self.panel.top()..=self.count_base,
                Stroke::new(1., theme::wash(12)),
            );
            let align = if i == ticks {
                Align2::RIGHT_TOP
            } else {
                Align2::CENTER_TOP
            };
            self.label(
                pos2(x, self.count_base + 5.),
                align,
                tick(min + (max - min) * t),
            );
        }
        let axis = if unit.is_empty() {
            "CV".into()
        } else {
            format!("CV / {unit}")
        };
        self.label(
            pos2(self.panel.center().x, self.count_base + 21.),
            Align2::CENTER_TOP,
            axis,
        );
        self.label(
            pos2(self.panel.left() - 7., self.count_base - 40.),
            Align2::RIGHT_CENTER,
            self.max_count,
        );
        self.label(
            pos2(self.panel.left() - 7., self.count_base - 15.),
            Align2::RIGHT_CENTER,
            "N",
        );
        p.hline(
            self.panel.x_range(),
            self.count_base,
            Stroke::new(1., theme::wash(72)),
        );
    }

    fn support(&self, results: &Results, bins: &[Bin]) {
        for (i, b) in bins.iter().enumerate().filter(|(_, b)| b.count > 0) {
            let x = self.x(i);
            if let Some((lo, hi)) = results.band(b) {
                let r = Rect::from_min_max(
                    pos2(x - self.dx / 2., self.y(hi)),
                    pos2(x + self.dx / 2., self.y(lo)),
                );
                self.painter
                    .rect_filled(r, 0., theme::plot_series(0).gamma_multiply(0.24));
            }
            let color = if b.windows <= 1 {
                theme::amber()
            } else {
                theme::text_secondary()
            };
            let h = 40. * b.count as f32 / self.max_count.max(1) as f32;
            let half = (self.dx * 0.42).max(0.25);
            let r = Rect::from_min_max(
                pos2(x - half, self.count_base - h.max(1.)),
                pos2(x + half, self.count_base),
            );
            self.painter.rect_filled(r, 0., color.gamma_multiply(0.72));
        }
    }

    fn curve(&self, results: &Results, bins: &[Bin], trace: Trace) {
        let (color, weight) = match trace {
            Trace::Wham => (theme::plot_series(0), 2.5),
            Trace::Mbar => (theme::plot_series(1), 1.8),
            Trace::Analytic => (theme::plot_series(2), 1.7),
        };
        let stroke = Stroke::new(weight, color);
        let mut points = Vec::new();
        // Flush at every gap, including the two sides of the analytic domain.
        for i in 0..=bins.len() {
            if let Some(y) = bins.get(i).and_then(|b| results.value(b, trace)) {
                points.push(pos2(self.x(i), self.y(y)));
                continue;
            }
            if points.is_empty() {
                continue;
            }
            if points.len() == 1 || (self.dx >= 12. && matches!(trace, Trace::Wham)) {
                for point in &points {
                    self.painter.circle_filled(*point, 2.5, color);
                }
            }
            if points.len() > 1 {
                match trace {
                    Trace::Wham => {
                        self.painter
                            .add(Shape::line(std::mem::take(&mut points), stroke));
                    }
                    Trace::Mbar => self
                        .painter
                        .extend(Shape::dashed_line(&points, stroke, 6., 5.)),
                    Trace::Analytic => self
                        .painter
                        .extend(Shape::dotted_line(&points, color, 7., 1.8)),
                }
            }
            points.clear();
        }
    }

    fn markers(&self, results: &Results, bins: &[Bin]) {
        let p = &self.painter;
        let top = self.panel.top();
        let x = self.x(results.cursor);
        if let Some(i) = results.anchor.filter(|&i| i != results.cursor) {
            let ax = self.x(i);
            let line = [pos2(ax, top), pos2(ax, self.count_base)];
            p.extend(Shape::dashed_line(
                &line,
                Stroke::new(1., theme::text_secondary()),
                3.,
                4.,
            ));
            if let Some(v) = results.value(&bins[i], Trace::Wham) {
                p.circle_stroke(
                    pos2(ax, self.y(v)),
                    5.,
                    Stroke::new(2., theme::text_primary()),
                );
            }
        }
        p.vline(x, top..=self.count_base, Stroke::new(1.5, theme::accent()));
        if let Some(v) = results.value(&bins[results.cursor], Trace::Wham) {
            let center = pos2(x, self.y(v));
            p.circle_filled(center, 7., theme::accent_dim());
            p.circle_filled(center, 4.5, theme::plot_series(0));
            p.circle_stroke(center, 5., Stroke::new(1.5, theme::strong()));
        }
    }
}

fn tick(v: f64) -> String {
    if v == 0. {
        "0".into()
    } else if (0.01..10_000.).contains(&v.abs()) {
        format!("{v:.3}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .into()
    } else {
        format!("{v:.2e}")
    }
}

pub(super) fn show(ui: &mut Ui, results: &mut Results, profile: &Value, bins: &[Bin], unit: &str) {
    let width = ui.available_width().max(130.);
    let height = (width * 0.34).clamp(230., 307.);
    let (r, response) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    if !ui.is_rect_visible(r) {
        return;
    }
    let (low, high) = results.limits(bins);
    let panel = Rect::from_min_max(r.min + vec2(60., 13.), r.max - vec2(10., 96.));
    let plot = Plot {
        panel,
        dx: panel.width() / bins.len() as f32,
        low,
        high,
        count_base: r.bottom() - 38.,
        max_count: bins.iter().map(|b| b.count).max().unwrap_or(1),
        painter: ui.painter_at(r),
    };
    let response = response.on_hover_cursor(egui::CursorIcon::Crosshair);
    if let Some(pos) = response.interact_pointer_pos() {
        let i = plot.index(pos.x, bins.len());
        if response.clicked() || response.dragged() {
            results.cursor = i;
        }
        if response.secondary_clicked() && bins[i].count > 0 {
            results.anchor = Some(i);
        }
    }
    if response.has_focus() {
        ui.input_mut(|input| {
            if input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft) {
                results.cursor = results.cursor.saturating_sub(1);
            }
            if input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight) {
                results.cursor = (results.cursor + 1).min(bins.len() - 1);
            }
            if input.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                && bins[results.cursor].count > 0
            {
                results.anchor = Some(results.cursor);
            }
        });
    }
    let inspect = response
        .hover_pos()
        .map_or(results.cursor, |pos| plot.index(pos.x, bins.len()));
    let b = bins[inspect];
    let readout = format!(
        "CV   {} {unit}\nF     {} kBT\nP     {}\nN     {}",
        display(Some(b.center)),
        display(b.energy),
        display(b.probability),
        b.count
    );
    crate::ui::glass::accessible_popover_text(ui, &response, &readout);
    plot.axes(profile, unit);
    plot.support(results, bins);
    plot.curve(results, bins, Trace::Wham);
    if results.mbar {
        plot.curve(results, bins, Trace::Mbar);
    }
    if results.analytic && !results.probability {
        plot.curve(results, bins, Trace::Analytic);
    }
    plot.markers(results, bins);
}
