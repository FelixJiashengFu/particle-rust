//! Offline typesetting for the Studio's scientific readouts. The input is a small TeX math
//! vocabulary used by our views. Geometry is in egui points, so text and rules scale together.
use std::{iter::Peekable, str::Chars, sync::Arc};

use egui::{
    Color32, FontData, FontDefinitions, FontFamily, FontId, Response, Sense, Stroke, Ui, Vec2,
    WidgetInfo,
};

const FONT: &str = "STIX Two Math";

pub fn install_font(fonts: &mut FontDefinitions) {
    fonts.font_data.insert(
        FONT.into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../../assets/fonts/STIXTwoMath-Regular.otf"
        ))),
    );
    let mut fallback = fonts.families[&FontFamily::Proportional].clone();
    fallback.insert(0, FONT.into());
    fonts
        .families
        .insert(FontFamily::Name(FONT.into()), fallback);
}

pub fn formula(ui: &mut Ui, tex: &str) -> Response {
    formula_styled(
        ui,
        tex,
        egui::TextStyle::Body.resolve(ui.style()).size,
        ui.visuals().text_color(),
    )
}

pub fn formula_styled(ui: &mut Ui, tex: &str, size: f32, color: Color32) -> Response {
    formula_with_sense(ui, tex, size, color, Sense::hover())
}

/// Like [`formula_styled`], but accepts keyboard Tab focus so readouts paired with accessible
/// popovers are reachable without a pointer (WCAG 2.2 SC 1.4.13 / 2.1.1).
pub fn formula_styled_focusable(ui: &mut Ui, tex: &str, size: f32, color: Color32) -> Response {
    formula_with_sense(ui, tex, size, color, Sense::focusable_noninteractive())
}

fn formula_with_sense(ui: &mut Ui, tex: &str, size: f32, color: Color32, sense: Sense) -> Response {
    let expr = Parser(tex.chars().peekable()).row(false);
    let math = FontFamily::Name(FONT.into());
    // Headless embedding clients can supply a default egui Context without Studio fonts.
    let family = if ui.fonts(|f| f.definitions().families.contains_key(&math)) {
        math
    } else {
        FontFamily::Proportional
    };
    let layout = expr.layout(ui, &family, size, color);
    // Centre the mathematical axis in the egui row. Adjacent formulas keep a common
    // baseline even if one contains a fraction or a deeply nested script.
    let axis_height = size * 0.258;
    let half_height = (layout.ascent - axis_height)
        .max(layout.descent + axis_height)
        .max(size * 0.45)
        + 1.0;
    let size = egui::vec2(layout.width + 2.0, 2.0 * half_height);
    let (rect, response) = ui.allocate_exact_size(size, sense);
    response.widget_info(|| WidgetInfo::labeled(egui::Role::Label, ui.is_enabled(), expr.plain()));
    if ui.is_rect_visible(rect) {
        let origin = egui::pos2(rect.left() + 1.0, rect.center().y + axis_height);
        for (offset, mark) in layout.marks {
            let pos = origin + offset;
            match mark {
                Mark::Text(galley) => {
                    ui.painter().galley(pos, galley, color);
                }
                Mark::Line(end, stroke) => {
                    ui.painter()
                        .line_segment([pos, pos + end], Stroke::new(stroke, color));
                }
            }
        }
    }
    response
}

enum Expr {
    Text(String, bool),
    Space(f32),
    Row(Vec<Self>),
    Scripts {
        base: Box<Self>,
        sub: Option<Box<Self>>,
        sup: Option<Box<Self>>,
    },
    Fraction(Box<Self>, Box<Self>),
    Root(Box<Self>),
    Delimited(char, Box<Self>, char),
}

struct Parser<'a>(Peekable<Chars<'a>>);

impl Parser<'_> {
    fn row(&mut self, roman: bool) -> Expr {
        self.row_until(roman, '}')
    }

    fn row_until(&mut self, roman: bool, closing: char) -> Expr {
        let mut row = Vec::new();
        while let Some(&ch) = self.0.peek() {
            if ch == closing {
                self.0.next();
                break;
            }
            let mut atom = self.atom(roman);
            let mut sub = None;
            let mut sup = None;
            while let Some(&marker @ ('_' | '^')) = self.0.peek() {
                self.0.next();
                let arg = Some(Box::new(self.atom(roman)));
                if marker == '_' {
                    sub = arg;
                } else {
                    sup = arg;
                }
            }
            if sub.is_some() || sup.is_some() {
                atom = Expr::Scripts {
                    base: Box::new(atom),
                    sub,
                    sup,
                };
            }
            // Feed runs to the text shaper, including decimal numbers, operators and variables.
            match (row.last_mut(), &atom) {
                (Some(Expr::Text(previous, mode)), Expr::Text(next, new_mode))
                    if mode == new_mode =>
                {
                    previous.push_str(next);
                }
                _ => row.push(atom),
            }
        }
        Expr::Row(row)
    }

    fn atom(&mut self, roman: bool) -> Expr {
        let Some(ch) = self.0.next() else {
            return Expr::Row(Vec::new());
        };
        if ch == '{' {
            return self.row(roman);
        }
        if !roman {
            let closing = match ch {
                '(' => Some(')'),
                '[' => Some(']'),
                '⟨' => Some('⟩'),
                _ => None,
            };
            if let Some(closing) = closing {
                let body = self.row_until(roman, closing);
                return Expr::Delimited(ch, Box::new(body), closing);
            }
        }
        if ch != '\\' {
            let shown = if !roman && ch == '-' { '−' } else { ch };
            return Expr::Text(shown.to_string(), roman);
        }
        let mut cmd = String::new();
        while self.0.peek().is_some_and(char::is_ascii_alphabetic) {
            cmd.push(self.0.next().unwrap());
        }
        if cmd.is_empty() {
            return match self.0.next() {
                Some(',') => Expr::Space(1.0 / 6.0),
                Some(';') => Expr::Space(5.0 / 18.0),
                Some('!') => Expr::Space(-1.0 / 6.0),
                c => Expr::Text(c.unwrap_or(' ').to_string(), true),
            };
        }
        match cmd.as_str() {
            "frac" | "dfrac" | "tfrac" => {
                Expr::Fraction(Box::new(self.atom(roman)), Box::new(self.atom(roman)))
            }
            "sqrt" => Expr::Root(Box::new(self.atom(roman))),
            "mathrm" | "text" | "operatorname" => self.atom(true),
            "mathit" => self.atom(false),
            "left" | "right" => Expr::Space(0.0),
            "quad" => Expr::Space(1.0),
            "qquad" => Expr::Space(2.0),
            "min" | "max" | "exp" | "ln" | "log" | "sin" | "cos" => Expr::Text(cmd, true),
            _ => Expr::Text(symbol(&cmd).unwrap_or(&cmd).to_owned(), roman),
        }
    }
}

fn symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" => "ϵ",
        "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" => "π",
        "rho" => "ρ",
        "sigma" => "σ",
        "tau" => "τ",
        "phi" => "ϕ",
        "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Delta" => "Δ",
        "Gamma" => "Γ",
        "Theta" => "Θ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Sigma" => "Σ",
        "Omega" => "Ω",
        "ell" => "ℓ",
        "partial" => "∂",
        "langle" => "⟨",
        "rangle" => "⟩",
        "lvert" | "rvert" | "vert" => "|",
        "times" => "×",
        "cdot" => "·",
        "pm" => "±",
        "approx" => "≈",
        "propto" => "∝",
        "le" | "leq" => "≤",
        "ge" | "geq" => "≥",
        "ne" => "≠",
        "infty" => "∞",
        "sum" => "∑",
        "int" => "∫",
        "rightarrow" | "to" => "→",
        _ => return None,
    })
}

fn italic(ch: char) -> char {
    // Unicode Mathematical Italic code points in the math face. Small h is the legacy ℎ.
    let code = match ch {
        'A'..='Z' => 0x1d434 + (ch as u32 - 'A' as u32),
        'h' => return 'ℎ',
        'a'..='z' => 0x1d44e + (ch as u32 - 'a' as u32),
        'α'..='ω' => 0x1d6fc + (ch as u32 - 'α' as u32),
        'ϵ' => 0x1d716,
        'ϕ' => 0x1d719,
        _ => return ch,
    };
    char::from_u32(code).unwrap_or(ch)
}

enum Mark {
    Text(Arc<egui::Galley>),
    Line(Vec2, f32),
}

/// Mark offsets and child positions are relative to the mathematical baseline (y increases down).
#[derive(Default)]
struct Layout {
    width: f32,
    ascent: f32,
    descent: f32,
    marks: Vec<(Vec2, Mark)>,
}

impl Layout {
    fn place(&mut self, child: Self, x: f32, y: f32) {
        self.width = self.width.max(x + child.width);
        self.ascent = self.ascent.max(child.ascent - y);
        self.descent = self.descent.max(child.descent + y);
        let delta = egui::vec2(x, y);
        self.marks
            .extend(child.marks.into_iter().map(|(p, mark)| (p + delta, mark)));
    }

    fn rule(&mut self, start: Vec2, end: Vec2, thickness: f32) {
        self.width = self.width.max(start.x.max(end.x));
        self.ascent = self.ascent.max(-start.y.min(end.y) + thickness / 2.0);
        self.descent = self.descent.max(start.y.max(end.y) + thickness / 2.0);
        self.marks.push((start, Mark::Line(end - start, thickness)));
    }
}

impl Expr {
    fn plain(&self) -> String {
        match self {
            Self::Text(text, _) => text.clone(),
            Self::Space(_) => " ".to_owned(),
            Self::Row(items) => items.iter().map(Self::plain).collect(),
            Self::Scripts { base, sub, sup } => {
                let mut s = base.plain();
                if let Some(sub) = sub {
                    s.push_str(&format!("_({})", sub.plain()));
                }
                if let Some(sup) = sup {
                    s.push_str(&format!("^({})", sup.plain()));
                }
                s
            }
            Self::Fraction(num, den) => format!("({}) / ({})", num.plain(), den.plain()),
            Self::Root(radicand) => format!("√({})", radicand.plain()),
            Self::Delimited(left, arg, right) => format!("{left}{}{right}", arg.plain()),
        }
    }

    fn layout_text(
        text: &str,
        roman: bool,
        ui: &Ui,
        family: &FontFamily,
        em: f32,
        color: Color32,
    ) -> Layout {
        let chars = if roman || *family == FontFamily::Proportional {
            text.to_owned()
        } else {
            let mut chars = text.chars().peekable();
            let mut shown = String::with_capacity(text.len());
            while let Some(ch) = chars.next() {
                if matches!(ch, '=' | '≈' | '≤' | '≥' | '≠' | '∝' | '±' | '×') {
                    if !shown.ends_with(char::is_whitespace) {
                        shown.push(' ');
                    }
                    shown.push(ch);
                    if !chars.peek().is_some_and(|c| c.is_whitespace()) {
                        shown.push(' ');
                    }
                } else {
                    shown.push(italic(ch));
                }
            }
            shown
        };
        let galley = ui
            .painter()
            .layout_no_wrap(chars, FontId::new(em, family.clone()), color);
        let baseline = galley
            .rows
            .first()
            .and_then(|r| r.glyphs.first().map(|g| r.pos.y + g.pos.y))
            .unwrap_or(em * 0.762);
        let mut out = Layout {
            width: galley.size().x.max(galley.mesh_bounds.right()),
            ..Default::default()
        };
        if galley.mesh_bounds.is_positive() {
            out.ascent = (baseline - galley.mesh_bounds.top()).max(0.0);
            out.descent = (galley.mesh_bounds.bottom() - baseline).max(0.0);
        }
        out.marks
            .push((egui::vec2(0.0, -baseline), Mark::Text(galley)));
        out
    }

    fn layout(&self, ui: &Ui, family: &FontFamily, em: f32, color: Color32) -> Layout {
        let child = |e: &Self, size| e.layout(ui, family, size, color);
        let mut out = Layout::default();
        match self {
            Self::Text(text, roman) => {
                return Self::layout_text(text, *roman, ui, family, em, color)
            }
            Self::Space(ems) => out.width = em * ems,
            Self::Row(items) => {
                let mut x = 0.0;
                for e in items {
                    let item = child(e, em);
                    let w = item.width;
                    out.place(item, x, 0.0);
                    x += w;
                }
                out.width = x;
            }
            Self::Scripts { base, sub, sup } => {
                let base = child(base, em);
                let x = base.width + 0.025 * em;
                // STIX Two Math MATH constants: script size 70%, sub/sup shifts 210/360 units per em.
                let sub = sub.as_ref().map(|e| child(e, em * 0.70));
                let sup = sup.as_ref().map(|e| child(e, em * 0.70));
                let mut sub_y = (0.21 * em).max(base.descent + 0.05 * em);
                let sup_y = (-0.36 * em).min(-base.ascent + 0.25 * em);
                if let (Some(sub), Some(sup)) = (&sub, &sup) {
                    sub_y = sub_y.max(sup_y + sup.descent + 0.15 * em + sub.ascent);
                }
                out.place(base, 0.0, 0.0);
                if let Some(sub) = sub {
                    out.place(sub, x, sub_y);
                }
                if let Some(sup) = sup {
                    out.place(sup, x, sup_y);
                }
            }
            Self::Fraction(num, den) => {
                let num = child(num, em * 0.87);
                let den = child(den, em * 0.87);
                let width = num.width.max(den.width) + em * 0.22;
                let axis = -em * 0.258;
                let stroke = em * 0.068;
                let gap = em * 0.15 + stroke / 2.0;
                let num_y = (-em * 0.64).min(axis - gap - num.descent);
                let den_y = (em * 0.64).max(axis + gap + den.ascent);
                let num_x = (width - num.width) / 2.0;
                let den_x = (width - den.width) / 2.0;
                out.place(num, num_x, num_y);
                out.place(den, den_x, den_y);
                out.rule(egui::vec2(0.0, axis), egui::vec2(width, axis), stroke);
            }
            Self::Delimited(left, body, right) => {
                let body = child(body, em);
                let axis = -em * 0.258;
                let height = 2.0 * (body.ascent + axis).max(body.descent - axis);
                let delimiter = |ch: char| {
                    let glyph = Self::Text(ch.to_string(), true);
                    let base = child(&glyph, em);
                    let ratio = height / (base.ascent + base.descent).max(1.0);
                    let delim = if ratio > 1.15 {
                        child(&glyph, em * ratio)
                    } else {
                        base
                    };
                    let y = axis + (delim.ascent - delim.descent) * 0.5;
                    (delim, y)
                };
                let (left, left_y) = delimiter(*left);
                out.place(left, 0.0, left_y);
                out.place(body, out.width, 0.0);
                let (right, right_y) = delimiter(*right);
                out.place(right, out.width, right_y);
            }
            Self::Root(expr) => {
                let arg = child(expr, em);
                let top = -arg.ascent - em * 0.13;
                let bottom = arg.descent;
                let width = arg.width + em * 0.65;
                let arm = em * 0.55;
                for [start, end] in [
                    [
                        egui::vec2(0.0, -0.19 * em),
                        egui::vec2(0.14 * em, -0.23 * em),
                    ],
                    [
                        egui::vec2(0.14 * em, -0.23 * em),
                        egui::vec2(0.27 * em, bottom),
                    ],
                    [egui::vec2(0.27 * em, bottom), egui::vec2(arm, top)],
                    [egui::vec2(arm, top), egui::vec2(width, top)],
                ] {
                    out.rule(start, end, 0.068 * em);
                }
                out.place(arg, arm + em * 0.04, 0.0);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_face_covers_variables_and_nested_fraction_has_separate_baselines() {
        let ctx = egui::Context::default();
        let mut fonts = FontDefinitions::default();
        install_font(&mut fonts);
        ctx.set_fonts(fonts);
        let mut frame = ctx.run_ui(egui::RawInput::default(), |ui| {
            let family = FontFamily::Name(FONT.into());
            let id = FontId::new(16.0, family.clone());
            ui.fonts_mut(|f| assert!(f.has_glyphs(&id, "𝑣ℎ𝛼𝜌𝜓⟨⟩×±∫√")));
            let expr = Parser(r"\frac{C_V}{N k_{\mathrm{B}}}".chars().peekable()).row(false);
            assert_eq!(expr.plain(), "(C_(V)) / (N k_(B))");
            let laid = expr.layout(ui, &family, 16.0, Color32::WHITE);
            let mut numerator_bottom = f32::NEG_INFINITY;
            let mut denominator_top = f32::INFINITY;
            let rule_y = laid
                .marks
                .iter()
                .find(|(_, m)| matches!(m, Mark::Line(..)))
                .unwrap()
                .0
                .y;
            for (offset, mark) in &laid.marks {
                if let Mark::Text(g) = mark {
                    let top = offset.y + g.mesh_bounds.top();
                    let bottom = offset.y + g.mesh_bounds.bottom();
                    if top < rule_y {
                        numerator_bottom = numerator_bottom.max(bottom);
                    } else {
                        denominator_top = denominator_top.min(top);
                    }
                }
            }
            assert!(numerator_bottom.is_finite() && numerator_bottom < rule_y - 1.0);
            assert!(denominator_top.is_finite() && denominator_top > rule_y + 1.0);

            let scientific = Parser(r"q_6^* = 2.5 × 10^{-4}".chars().peekable()).row(false);
            let layout = scientific.layout(ui, &family, 16.0, Color32::WHITE);
            let baseline = |text: &str| {
                layout
                    .marks
                    .iter()
                    .find_map(|(offset, mark)| {
                        let Mark::Text(g) = mark else {
                            return None;
                        };
                        (g.text() == text)
                            .then(|| offset.y + g.rows[0].pos.y + g.rows[0].glyphs[0].pos.y)
                    })
                    .unwrap()
            };
            assert!(baseline("6") > baseline("𝑞"));
            assert!(baseline("*") < baseline("𝑞"));
            assert!(baseline("−4") < baseline("0"));
        });
        frame.textures_delta.clear();
    }
}
