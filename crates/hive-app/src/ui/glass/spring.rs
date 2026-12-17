use egui::Id;

use super::prefs;

/// Springs of the kit: `(omega, zeta)`.
pub const SPRING_SLIDE: (f32, f32) = (14.0, 0.75);
pub const SPRING_STRETCH: (f32, f32) = (17.0, 0.42);
pub const SPRING_PANEL: (f32, f32) = (13.0, 0.82);

/// A damped spring (`x'' = -2ζω x' - ω² (x - target)`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Spring {
    pub value: f32,
    pub velocity: f32,
    started: bool,
}

impl Spring {
    pub fn at(value: f32) -> Self {
        Self {
            value,
            velocity: 0.0,
            started: true,
        }
    }

    /// Advances by `dt` seconds towards `target`; returns the new value.
    pub fn step(&mut self, target: f32, (omega, zeta): (f32, f32), dt: f32) -> f32 {
        if !self.started || !target.is_finite() {
            *self = Self::at(if target.is_finite() { target } else { 0.0 });
            return self.value;
        }
        let dt = dt.clamp(0.0, 0.1);
        let substeps = ((dt * 240.0).ceil() as usize).clamp(1, 32);
        let h = dt / substeps as f32;
        for _ in 0..substeps {
            let accel = -2.0 * zeta * omega * self.velocity - omega * omega * (self.value - target);
            self.velocity += accel * h;
            self.value += self.velocity * h;
        }
        if self.is_settled(target) {
            self.value = target;
            self.velocity = 0.0;
        }
        self.value
    }

    pub fn is_settled(&self, target: f32) -> bool {
        (self.value - target).abs() < 1e-3 && self.velocity.abs() < 1e-2
    }
}

/// A spring kept in egui's memory under `id`, moved towards `target` once per frame.
/// Under Reduce motion it is always at its target.
pub fn spring(ctx: &egui::Context, id: Id, target: f32, params: (f32, f32)) -> f32 {
    let motion = prefs(ctx).motion;
    let dt = ctx.input(|i| i.stable_dt).min(1.0 / 20.0);
    let mut s = ctx.data_mut(|d| *d.get_temp_mut_or_default::<Spring>(id));
    let value = if motion {
        s.step(target, params, dt)
    } else {
        s = Spring::at(target);
        target
    };
    if !s.is_settled(target) {
        ctx.request_repaint();
    }
    ctx.data_mut(|d| d.insert_temp(id, s));
    value
}

/// Sets a spring's value without moving it (e.g. to start a pulse).
pub fn spring_kick(ctx: &egui::Context, id: Id, value: f32) {
    ctx.data_mut(|d| d.insert_temp(id, Spring::at(value)));
    ctx.request_repaint();
}

/// The light of a press on a surface: 1 when pressed, then sinking back. Returns its amount
/// (`LIGHT.strengthDark` × the press) for the glass.
pub fn press_light(ctx: &egui::Context, id: Id, pressed_now: bool) -> f32 {
    let pid = id.with("press_light");
    if pressed_now {
        spring_kick(ctx, pid, 1.0);
    }
    let v = spring(ctx, pid, 0.0, (9.0, 1.0));
    (v * 0.45).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spring_settles_on_target_and_overshoots_when_underdamped() {
        let mut s = Spring::at(0.0);
        let mut peak: f32 = 0.0;
        for _ in 0..240 {
            peak = peak.max(s.step(1.0, SPRING_STRETCH, 1.0 / 60.0));
        }
        assert!(peak > 1.05, "ζ = 0.42 should overshoot, peak {peak}");
        assert_eq!(s.value, 1.0);
        assert!(s.is_settled(1.0));

        let mut slide = Spring::at(0.0);
        let mut slide_peak: f32 = 0.0;
        for _ in 0..240 {
            slide_peak = slide_peak.max(slide.step(1.0, SPRING_SLIDE, 1.0 / 60.0));
        }
        assert!(slide_peak < peak, "ζ = 0.75 overshoots less than ζ = 0.42");
    }

    #[test]
    fn spring_survives_huge_and_invalid_steps() {
        let mut s = Spring::at(0.0);
        let v = s.step(10.0, SPRING_SLIDE, 5.0);
        assert!(v.is_finite());
        let v = s.step(f32::NAN, SPRING_SLIDE, 0.016);
        assert_eq!(v, 0.0);
    }
}
