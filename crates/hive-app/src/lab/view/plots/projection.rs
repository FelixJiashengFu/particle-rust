use super::super::super::reading::Estimate;
use super::{Paint, PlotTheme, Site, Study};
use egui::{pos2, vec2, Align2, FontId, Key, Modifiers, Pos2, Rect, Stroke};
use hive_analytics::local::LocalMap;

pub(in crate::lab::view) fn num(v: Option<f64>) -> String {
    match v {
        Some(x) if !x.is_finite() => "—".to_owned(),
        Some(0.) => "0".to_owned(),
        Some(x) if x.abs() < 0.001 || x.abs() >= 1e5 => format!("{x:.3e}"),
        Some(x) => format!("{x:.5}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
        None => "—".to_owned(),
    }
}

pub(in crate::lab::view) fn wavevector_metrics(
    h: i32,
    k: i32,
    spacing: [f64; 2],
) -> (f64, Option<f64>) {
    let k_mag = (f64::from(h) * spacing[0]).hypot(f64::from(k) * spacing[1]);
    let d_spacing = (k_mag > 0.0 && k_mag.is_finite()).then(|| std::f64::consts::TAU / k_mag);
    (k_mag, d_spacing)
}

pub(in crate::lab::view) fn format_diffraction_readout(
    h: i32,
    k: i32,
    intensity: f64,
    spacing: [f64; 2],
) -> String {
    let (k_mag, d_spacing) = wavevector_metrics(h, k, spacing);
    format!(
        "({h}, {k})  S = {}  |k| = {}  d = {}",
        num(Some(intensity)),
        num(Some(k_mag)),
        num(d_spacing)
    )
}

pub(in crate::lab::view) fn top_three_peaks(
    points: &[hive_analytics::scattering::ReciprocalPoint],
) -> ([hive_analytics::scattering::ReciprocalPoint; 3], usize) {
    let dummy = hive_analytics::scattering::ReciprocalPoint {
        index: [0, 0],
        intensity: f64::NEG_INFINITY,
    };
    let mut top = [dummy; 3];
    let mut len = 0usize;
    for &pt in points {
        let mut insert_at = len;
        for (i, existing) in top.iter().enumerate().take(len) {
            if pt.intensity.total_cmp(&existing.intensity).is_gt() {
                insert_at = i;
                break;
            }
        }
        if insert_at < 3 {
            let new_len = (len + 1).min(3);
            for j in (insert_at + 1..new_len).rev() {
                top[j] = top[j - 1];
            }
            top[insert_at] = pt;
            len = new_len;
        }
    }
    (top, len)
}

pub(in crate::lab::view) fn aspect(rect: Rect, ratio: f32) -> Rect {
    let w = rect.width().min(rect.height() * ratio);
    Rect::from_center_size(rect.center(), vec2(w, w / ratio))
}

pub(in crate::lab::view) fn spot(mode: Paint, p: &Site, target: Option<u32>) -> Option<f64> {
    match mode {
        Paint::Species => None,
        Paint::Coordination => p
            .neighbors
            .as_ref()
            .map(|n| target.map_or(n.len() as f64, |t| n.len().abs_diff(t as usize) as f64)),
        Paint::Displacement => p.shift,
        Paint::Nonaffinity => p.d2_min,
    }
}

pub(in crate::lab::view) struct MapProjection {
    axes: [usize; 2],
    lo: [f32; 3],
    hi: [f32; 3],
    pub(in crate::lab::view) ratio: f32,
    periodic: bool,
}

impl MapProjection {
    pub(in crate::lab::view) fn new(map: &LocalMap, axes: [usize; 2]) -> Self {
        let [a, b] = axes;
        let (mut lo, mut hi) = ([0.; 3], map.lengths);
        if !map.periodic {
            for site in &map.sites {
                for ax in [a, b] {
                    lo[ax] = f32::min(lo[ax], site.position[ax]);
                    hi[ax] = f32::max(hi[ax], site.position[ax]);
                }
            }
        }
        let ratio = (hi[a] - lo[a]) / (hi[b] - lo[b]);
        Self {
            axes,
            lo,
            hi,
            ratio: ratio.clamp(1e-5, 1e5),
            periodic: map.periodic,
        }
    }

    pub(in crate::lab::view) fn normalize(&self, position: [f32; 3]) -> [f32; 2] {
        let [a, b] = self.axes;
        let frac = |ax: usize| {
            let t = (position[ax] - self.lo[ax]) / (self.hi[ax] - self.lo[ax]);
            if self.periodic {
                t.rem_euclid(1.)
            } else {
                t
            }
        };
        [frac(a), frac(b)]
    }
}

pub(super) fn step_cursor(
    ctx: &egui::Context,
    cursor: &mut Option<usize>,
    len: usize,
    coarse: usize,
) -> bool {
    if len == 0 {
        *cursor = None;
        return false;
    }
    if let Some(i) = *cursor {
        if i >= len {
            *cursor = Some(len - 1);
        }
    }
    let last = len - 1;
    let delta = ctx.input_mut(|i| {
        if i.consume_key(Modifiers::NONE, Key::Home) {
            Some(isize::MIN)
        } else if i.consume_key(Modifiers::NONE, Key::End) {
            Some(isize::MAX)
        } else if i.consume_key(Modifiers::SHIFT, Key::ArrowRight)
            || i.consume_key(Modifiers::SHIFT, Key::ArrowDown)
        {
            Some(coarse as isize)
        } else if i.consume_key(Modifiers::SHIFT, Key::ArrowLeft)
            || i.consume_key(Modifiers::SHIFT, Key::ArrowUp)
        {
            Some(-(coarse as isize))
        } else if i.consume_key(Modifiers::NONE, Key::ArrowRight)
            || i.consume_key(Modifiers::NONE, Key::ArrowDown)
        {
            Some(1)
        } else if i.consume_key(Modifiers::NONE, Key::ArrowLeft)
            || i.consume_key(Modifiers::NONE, Key::ArrowUp)
        {
            Some(-1)
        } else {
            None
        }
    });
    let Some(d) = delta else {
        return false;
    };
    let next = match d {
        isize::MIN => 0,
        isize::MAX => last,
        n if n > 0 => cursor.map_or(0, |cur| cur.saturating_add(n as usize).min(last)),
        n => cursor.map_or(0, |cur| cur.saturating_sub(n.unsigned_abs())),
    };
    *cursor = Some(next);
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn paint_response_series(
    p: &egui::Painter,
    rect: Rect,
    theme: &PlotTheme,
    study: &Study,
    stats: &[Option<Estimate>],
    case: usize,
    low: f64,
    high: f64,
) {
    let y = |v: f64| rect.bottom() - ((v - low) / (high - low)) as f32 * rect.height();
    let x =
        |i: usize| rect.left() + 68. + (i as f32 + 0.5) * (rect.width() - 68.) / stats.len() as f32;
    for row in 0..=4 {
        let v = low + (row as f64 / 4.) * (high - low);
        p.hline(
            rect.left() + 62.0..=rect.right(),
            y(v),
            Stroke::new(1., theme.grid),
        );
        p.text(
            pos2(rect.left() + 55., y(v)),
            Align2::RIGHT_CENTER,
            num(Some(v)),
            FontId::monospace(10.5),
            theme.label,
        );
    }
    let mut prev: Option<Pos2> = None;
    for (i, s) in stats.iter().enumerate() {
        let c = if i == case {
            theme.primary
        } else {
            theme.label
        };
        let v = study.conditions[i].value.map(f64::from);
        p.text(
            pos2(x(i), rect.bottom() + 12.),
            Align2::CENTER_CENTER,
            num(v),
            FontId::monospace(11.),
            c,
        );
        let Some(s) = s else {
            prev = None;
            continue;
        };
        let point = pos2(x(i), y(s.mean));
        if let Some(q) = prev {
            p.line_segment([q, point], Stroke::new(1.6, theme.primary));
        }
        if let Some(sem) = s.sem {
            let bounds = [y(s.mean + sem), y(s.mean - sem)];
            p.vline(x(i), bounds[0]..=bounds[1], Stroke::new(1.5, theme.label));
            for b in bounds {
                p.hline(x(i) - 5.0..=x(i) + 5., b, Stroke::new(1.5, theme.label));
            }
        }
        if i == case {
            p.circle_stroke(point, 9., Stroke::new(1.5, c));
        }
        p.circle_filled(point, 4.5, c);
        prev = Some(point);
    }
}
