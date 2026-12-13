//! Glass toasts: short notices that rise in above the status bar, stack newest at the bottom,
//! pause on hover or focus, can be dismissed manually, and announce themselves to AccessKit.

use std::time::Duration;

use egui::{Align2, Id, Pos2, Rect, RichText, Sense, Vec2};
use serde::{Deserialize, Serialize};

use crate::ui::glass::{self, GlassKind, SPRING_PANEL};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{accent, emerald, rose, text_primary};

pub const MIN_TIMEOUT_SCALE: f32 = 1.0;
pub const MAX_TIMEOUT_SCALE: f32 = 10.0;
const FADE_OUT_GRACE: Duration = Duration::from_millis(400);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Error,
}

/// User preferences controlling toast timing and persistence (WCAG 2.2 SC 2.2.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToastPrefs {
    /// Whether non-persistent toasts automatically dismiss after their lifetime.
    pub auto_dismiss: bool,
    /// When true, `ToastKind::Error` notices stay on screen until manually dismissed.
    pub persist_errors: bool,
    /// Multiplier applied to default toast lifetimes (clamped to `1.0..=10.0`).
    pub timeout_scale: f32,
}

impl Default for ToastPrefs {
    fn default() -> Self {
        Self {
            auto_dismiss: true,
            persist_errors: true,
            timeout_scale: 1.0,
        }
    }
}

impl ToastPrefs {
    /// Clamps `timeout_scale` to `1.0..=10.0` and replaces non-finite values with `1.0`.
    pub fn sanitized(self) -> Self {
        let timeout_scale = if self.timeout_scale.is_finite() {
            self.timeout_scale
                .clamp(MIN_TIMEOUT_SCALE, MAX_TIMEOUT_SCALE)
        } else {
            1.0
        };
        Self {
            auto_dismiss: self.auto_dismiss,
            persist_errors: self.persist_errors,
            timeout_scale,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Toast {
    pub id: u64,
    pub text: String,
    pub kind: ToastKind,
    pub elapsed: Duration,
    pub dismissed: bool,
}

impl Toast {
    /// Base auto-dismiss lifetime before applying `ToastPrefs::timeout_scale`.
    pub fn lifetime(&self) -> Duration {
        match self.kind {
            ToastKind::Error => Duration::from_secs(8),
            _ => Duration::from_millis(4200),
        }
    }

    /// Effective auto-dismiss lifetime under `prefs`, or `None` if this toast stays until dismissed.
    pub fn effective_lifetime(&self, prefs: ToastPrefs) -> Option<Duration> {
        let prefs = prefs.sanitized();
        if !prefs.auto_dismiss {
            return None;
        }
        if self.kind == ToastKind::Error && prefs.persist_errors {
            return None;
        }
        Some(self.lifetime().mul_f32(prefs.timeout_scale))
    }

    pub fn auto_dismisses(&self, prefs: ToastPrefs) -> bool {
        self.effective_lifetime(prefs).is_some()
    }

    pub fn expired(&self, prefs: ToastPrefs) -> bool {
        if self.dismissed {
            return true;
        }
        match self.effective_lifetime(prefs) {
            Some(life) => self.elapsed > life + FADE_OUT_GRACE,
            None => false,
        }
    }
}

/// Most toasts shown at once; older ones leave first.
pub const MAX_TOASTS: usize = 4;

/// Adds a toast, keeping at most [`MAX_TOASTS`]. A toast with the same text as the newest one
/// refreshes it instead of stacking a duplicate.
pub fn push_toast(toasts: &mut Vec<Toast>, next_id: &mut u64, text: String, kind: ToastKind) {
    if let Some(last) = toasts.last_mut() {
        if last.text == text && last.kind == kind {
            last.elapsed = Duration::ZERO;
            last.dismissed = false;
            return;
        }
    }
    *next_id += 1;
    toasts.push(Toast {
        id: *next_id,
        text,
        kind,
        elapsed: Duration::ZERO,
        dismissed: false,
    });
    while toasts.len() > MAX_TOASTS {
        toasts.remove(0);
    }
}

/// Draws the stack with its bottom edge at `bottom_center`; pauses timers on hover/focus and
/// drops dismissed or expired toasts.
pub fn show_toasts(
    ctx: &egui::Context,
    toasts: &mut Vec<Toast>,
    bottom_center: Pos2,
    dt: f32,
    lang: UiLang,
    prefs: ToastPrefs,
) {
    let prefs = prefs.sanitized();
    let dt_dur = Duration::from_secs_f32(if dt.is_finite() { dt.max(0.0) } else { 0.0 });

    toasts.retain(|t| !t.expired(prefs));
    let mut y = bottom_center.y;
    let close_label = lang.tr(Msg::DismissNotification);

    for toast in toasts.iter_mut().rev() {
        let effective_life = toast.effective_lifetime(prefs);
        let leaving = effective_life.is_some_and(|life| toast.elapsed > life);
        let id = Id::unique(("toast", toast.id));
        // Rises in from below on a spring, fades out at the end of its life.
        let rise = glass::spring(
            ctx,
            id.with("rise"),
            if leaving { 0.0 } else { 1.0 },
            SPRING_PANEL,
        );
        let opacity = rise.clamp(0.0, 1.0);
        let (accent_col, mark) = match toast.kind {
            ToastKind::Info => (accent(), "●"),
            ToastKind::Success => (emerald(), "✔"),
            ToastKind::Error => (rose(), "⚠"),
        };
        let close_size = 24.0;
        let viewport_w = ctx.content_rect().width();
        let max_pill_w = if viewport_w.is_finite() && viewport_w > 0.0 {
            (viewport_w - 24.0).clamp(192.0, 584.0)
        } else {
            584.0
        };
        let max_text_w = (max_pill_w - 72.0).max(80.0);
        let measured = ctx.fonts_mut(|fonts| {
            fonts
                .layout_job(egui::text::LayoutJob::simple(
                    toast.text.clone(),
                    egui::FontId::proportional(12.5),
                    text_primary(),
                    max_text_w,
                ))
                .size()
        });
        let galley_w = (toast.text.chars().count() as f32 * 7.2 + 84.0)
            .max(measured.x + 84.0)
            .clamp(192.0, max_pill_w);
        let pill_h = (measured.y + 18.0).clamp(36.0, 144.0);
        let size = Vec2::new(galley_w, pill_h);
        let offset = (1.0 - rise) * 18.0;
        let mut x = bottom_center.x - size.x * 0.5;
        if viewport_w.is_finite() && viewport_w > 0.0 && viewport_w < 8000.0 {
            let content = ctx.content_rect();
            let min_x = content.left() + 12.0;
            let max_x = (content.right() - 12.0 - size.x).max(min_x);
            x = x.clamp(min_x, max_x);
        }
        let rect = Rect::from_min_size(Pos2::new(x, y - size.y + offset), size);
        glass::push(
            ctx,
            rect,
            (size.y * 0.5).min(18.0),
            GlassKind::Toast,
            opacity,
        );

        let (paused, clicked_close) = render_toast_pill(
            ctx,
            id,
            rect,
            size,
            opacity,
            toast,
            accent_col,
            mark,
            close_size,
            close_label,
        );

        if clicked_close {
            toast.dismissed = true;
        } else if !paused && effective_life.is_some() {
            toast.elapsed = toast.elapsed.saturating_add(dt_dur);
        }
        y -= size.y + 8.0;
    }

    toasts.retain(|t| !t.expired(prefs));
    if toasts.iter().any(|t| t.auto_dismisses(prefs)) {
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

#[allow(clippy::too_many_arguments)]
fn render_toast_pill(
    ctx: &egui::Context,
    id: Id,
    rect: Rect,
    size: Vec2,
    opacity: f32,
    toast: &Toast,
    accent_col: egui::Color32,
    mark: &str,
    close_size: f32,
    close_label: &str,
) -> (bool, bool) {
    let mut paused = false;
    let mut clicked_close = false;
    egui::Area::new(id)
        .order(egui::Order::Foreground)
        .fixed_pos(rect.min)
        .constrain(false)
        .show(ctx, |ui| {
            ui.set_opacity(opacity);
            ui.set_min_size(size);
            ui.set_max_size(size);
            let pill_resp = ui.allocate_rect(rect, Sense::hover());
            let painter = ui.painter_at(rect);
            painter.text(
                rect.left_center() + Vec2::new(16.0, 0.0),
                Align2::LEFT_CENTER,
                mark,
                egui::FontId::proportional(12.0),
                accent_col,
            );
            let close_rect = Rect::from_min_size(
                Pos2::new(
                    rect.right() - 8.0 - close_size,
                    rect.center().y - close_size * 0.5,
                ),
                Vec2::splat(close_size),
            );
            let text_rect = Rect::from_min_max(
                rect.min + Vec2::new(34.0, 6.0),
                Pos2::new(close_rect.left() - 6.0, rect.max.y - 6.0),
            );
            let label_resp = ui
                .scope_builder(
                    egui::UiBuilder::new()
                        .max_rect(text_rect)
                        .layout(egui::Layout::left_to_right(egui::Align::Center)),
                    |ui| {
                        ui.set_max_width(text_rect.width().max(1.0));
                        ui.add(
                            egui::Label::new(
                                RichText::new(&toast.text).size(12.5).color(text_primary()),
                            )
                            .wrap()
                            .sense(Sense::hover()),
                        )
                    },
                )
                .inner;

            glass::a11y_live_region(&label_resp, toast.kind == ToastKind::Error, &toast.text);

            let close_resp = ui
                .scope_builder(egui::UiBuilder::new().max_rect(close_rect), |ui| {
                    glass::icon_button(ui, close_size, false, close_label, |p, r, c| {
                        icons::paint(p, Icon::Close, r, c)
                    })
                    .on_hover_text(close_label)
                })
                .inner;
            ctx.accesskit_node_builder(close_resp.id, |node| {
                node.set_role(egui::accesskit::Role::Button);
                node.set_label(close_label);
            });

            if close_resp.clicked() {
                clicked_close = true;
            }
            let hovered = ui.rect_contains_pointer(rect)
                || pill_resp.hovered()
                || label_resp.hovered()
                || close_resp.hovered();
            let focused = pill_resp.has_focus() || label_resp.has_focus() || close_resp.has_focus();
            paused = hovered || focused;
        });
    (paused, clicked_close)
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Modifiers, PointerButton, RawInput};

    fn run_toasts_frame(
        ctx: &egui::Context,
        input: RawInput,
        toasts: &mut Vec<Toast>,
        dt: f32,
        prefs: ToastPrefs,
    ) -> egui::FullOutput {
        let mut out = ctx.run_ui(input, |ui| {
            show_toasts(
                ui.ctx(),
                toasts,
                Pos2::new(400.0, 500.0),
                dt,
                UiLang::En,
                prefs,
            );
        });
        out.textures_delta.clear();
        out
    }

    #[test]
    fn duplicate_toasts_refresh_and_stack_is_bounded() {
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(&mut toasts, &mut next, "a".into(), ToastKind::Info);
        toasts[0].elapsed = Duration::from_secs(2);
        push_toast(&mut toasts, &mut next, "a".into(), ToastKind::Info);
        assert_eq!(toasts.len(), 1);
        assert_eq!(toasts[0].elapsed, Duration::ZERO);
        for i in 0..10 {
            push_toast(&mut toasts, &mut next, format!("n{i}"), ToastKind::Success);
        }
        assert_eq!(toasts.len(), MAX_TOASTS);
        assert_eq!(toasts.last().unwrap().text, "n9");
    }

    #[test]
    fn errors_live_longer_and_persist_when_enabled() {
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(&mut toasts, &mut next, "ok".into(), ToastKind::Info);
        push_toast(&mut toasts, &mut next, "bad".into(), ToastKind::Error);
        assert!(toasts[1].lifetime() > toasts[0].lifetime());

        let non_persistent = ToastPrefs {
            auto_dismiss: true,
            persist_errors: false,
            timeout_scale: 1.0,
        };
        toasts[0].elapsed = Duration::from_secs(5);
        toasts[1].elapsed = Duration::from_secs(5);
        assert!(toasts[0].expired(non_persistent));
        assert!(!toasts[1].expired(non_persistent));

        // With persist_errors = true, error toast never expires on its own.
        let persistent = ToastPrefs {
            auto_dismiss: true,
            persist_errors: true,
            timeout_scale: 1.0,
        };
        toasts[1].elapsed = Duration::from_secs(1000);
        assert!(!toasts[1].expired(persistent));
    }

    #[test]
    fn auto_dismiss_off_and_timeout_scale_10x() {
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(&mut toasts, &mut next, "info".into(), ToastKind::Info);

        let no_auto = ToastPrefs {
            auto_dismiss: false,
            persist_errors: false,
            timeout_scale: 1.0,
        };
        toasts[0].elapsed = Duration::from_secs(10_000);
        assert!(!toasts[0].expired(no_auto));

        let scaled = ToastPrefs {
            auto_dismiss: true,
            persist_errors: false,
            timeout_scale: 10.0,
        };
        // 4.2s * 10 = 42s (+ 0.4s grace = 42.4s)
        toasts[0].elapsed = Duration::from_secs(42);
        assert!(!toasts[0].expired(scaled));
        toasts[0].elapsed = Duration::from_secs(43);
        assert!(toasts[0].expired(scaled));
    }

    #[test]
    fn hover_and_focus_pause_toast_timer() {
        let ctx = egui::Context::default();
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(&mut toasts, &mut next, "Hover me".into(), ToastKind::Info);
        let prefs = ToastPrefs {
            auto_dismiss: true,
            persist_errors: false,
            timeout_scale: 1.0,
        };

        // Initial unhovered frame advances elapsed.
        let _ = run_toasts_frame(&ctx, RawInput::default(), &mut toasts, 0.5, prefs);
        assert!((toasts[0].elapsed.as_secs_f32() - 0.5).abs() < 1e-4);

        // Hover over the toast pill center (bottom_center = (400, 500), height = 36 => center y ~ 482).
        let hover_input = RawInput {
            events: vec![Event::PointerMoved(Pos2::new(400.0, 482.0))],
            ..Default::default()
        };
        let _ = run_toasts_frame(&ctx, hover_input.clone(), &mut toasts, 2.0, prefs);
        let elapsed_after_first_hover = toasts[0].elapsed;
        let _ = run_toasts_frame(&ctx, hover_input, &mut toasts, 2.0, prefs);
        assert_eq!(
            toasts[0].elapsed, elapsed_after_first_hover,
            "hovered toast timer must stay paused"
        );

        // Move pointer away and give keyboard focus to the Close button via Tab.
        let leave_and_tab = RawInput {
            events: vec![
                Event::PointerMoved(Pos2::new(10.0, 10.0)),
                Event::Key {
                    key: egui::Key::Tab,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = run_toasts_frame(&ctx, leave_and_tab, &mut toasts, 0.0, prefs);
        let elapsed_before_focus_frame = toasts[0].elapsed;
        let _ = run_toasts_frame(
            &ctx,
            RawInput {
                events: vec![Event::PointerMoved(Pos2::new(10.0, 10.0))],
                ..Default::default()
            },
            &mut toasts,
            2.0,
            prefs,
        );
        assert_eq!(
            toasts[0].elapsed, elapsed_before_focus_frame,
            "focused toast child must pause timer"
        );

        // Clearing keyboard focus resumes the timer from where it paused.
        ctx.memory_mut(|m| {
            if let Some(focused_id) = m.focused() {
                m.surrender_focus(focused_id);
            }
        });
        let _ = run_toasts_frame(
            &ctx,
            RawInput {
                events: vec![Event::PointerMoved(Pos2::new(10.0, 10.0))],
                ..Default::default()
            },
            &mut toasts,
            1.0,
            prefs,
        );
        assert!(
            toasts[0].elapsed > elapsed_before_focus_frame,
            "timer must resume once hover and focus are cleared"
        );
    }

    #[test]
    fn manual_close_button_dismisses_toast() {
        let ctx = egui::Context::default();
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(
            &mut toasts,
            &mut next,
            "Persistent error".into(),
            ToastKind::Error,
        );
        let prefs = ToastPrefs::default();

        // Warm up two frames: frame 1 is egui::Area's sizing pass, frame 2 populates hit-test rects.
        let _ = run_toasts_frame(&ctx, RawInput::default(), &mut toasts, 0.016, prefs);
        let _ = run_toasts_frame(&ctx, RawInput::default(), &mut toasts, 0.016, prefs);
        assert_eq!(toasts.len(), 1);

        let galley_w = ("Persistent error".chars().count() as f32 * 7.2 + 84.0).clamp(192.0, 584.0);
        let right = 400.0 + galley_w * 0.5;
        let close_center = Pos2::new(right - 8.0 - 12.0, 500.0 - 18.0);

        let press = RawInput {
            events: vec![
                Event::PointerMoved(close_center),
                Event::PointerButton {
                    pos: close_center,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = run_toasts_frame(&ctx, press, &mut toasts, 0.016, prefs);

        let release = RawInput {
            events: vec![
                Event::PointerMoved(close_center),
                Event::PointerButton {
                    pos: close_center,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = run_toasts_frame(&ctx, release, &mut toasts, 0.016, prefs);
        assert!(
            toasts.is_empty(),
            "clicking the Close button must dismiss the toast"
        );
    }

    #[test]
    fn toasts_emit_accesskit_live_roles() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(
            &mut toasts,
            &mut next,
            "Saved file".into(),
            ToastKind::Success,
        );
        push_toast(&mut toasts, &mut next, "Disk full".into(), ToastKind::Error);

        // Frame 1 is egui::Area's sizing pass (invisible); frame 2 emits visible AccessKit nodes.
        let _ = run_toasts_frame(
            &ctx,
            RawInput::default(),
            &mut toasts,
            0.016,
            ToastPrefs::default(),
        );
        let out = run_toasts_frame(
            &ctx,
            RawInput::default(),
            &mut toasts,
            0.016,
            ToastPrefs::default(),
        );
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit TreeUpdate should be present");

        let status_node = update
            .nodes
            .iter()
            .find(|(_, n)| n.label() == Some("Saved file"))
            .map(|(_, n)| n)
            .expect("status toast node");
        assert_eq!(status_node.role(), egui::accesskit::Role::Status);
        assert_eq!(status_node.live(), Some(egui::accesskit::Live::Polite));
        assert!(status_node.is_live_atomic());

        let alert_node = update
            .nodes
            .iter()
            .find(|(_, n)| n.label() == Some("Disk full"))
            .map(|(_, n)| n)
            .expect("error toast node");
        assert_eq!(alert_node.role(), egui::accesskit::Role::Alert);
        assert_eq!(alert_node.live(), Some(egui::accesskit::Live::Assertive));
        assert!(alert_node.is_live_atomic());
    }

    #[test]
    fn long_toast_wraps_across_multiple_lines_without_truncation_while_preserving_live_region_and_focus_pause(
    ) {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let long_msg = "Export completed with full trajectory metadata, thermodynamic summary, and extended provenance details across all selected frames so keyboard users can read every word immediately without hovering.";
        let mut toasts = Vec::new();
        let mut next = 0;
        push_toast(&mut toasts, &mut next, long_msg.into(), ToastKind::Info);
        let prefs = ToastPrefs {
            auto_dismiss: true,
            persist_errors: false,
            timeout_scale: 1.0,
        };

        // Frame 1 sizing pass, frame 2 visible pass.
        let _ = run_toasts_frame(&ctx, RawInput::default(), &mut toasts, 0.016, prefs);
        let out = run_toasts_frame(&ctx, RawInput::default(), &mut toasts, 0.016, prefs);
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let (_, status_node) = update
            .nodes
            .iter()
            .find(|(_, n)| n.label() == Some(long_msg))
            .expect("long toast status node");
        assert_eq!(status_node.role(), egui::accesskit::Role::Status);
        assert_eq!(status_node.live(), Some(egui::accesskit::Live::Polite));
        assert!(status_node.is_live_atomic());

        // Wrapped label bounds must be taller than a single line (and bounded <= 144px).
        let bounds = status_node.bounds().expect("label bounds");
        let label_h = bounds.y1 - bounds.y0;
        assert!(
            label_h > 22.0 && label_h <= 144.0,
            "expected multi-line wrapped toast label height, got {label_h}"
        );

        // No ellipsis truncation in painted text shapes.
        let has_ellipsis = out.shapes.iter().any(|cs| match &cs.shape {
            egui::Shape::Text(ts) => ts.galley.text().contains('…'),
            _ => false,
        });
        assert!(!has_ellipsis, "long toast must wrap instead of truncating");

        // Tabbing to Close button still pauses timer on the wrapped toast.
        let tab = RawInput {
            events: vec![Event::Key {
                key: egui::Key::Tab,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..Default::default()
        };
        let _ = run_toasts_frame(&ctx, tab, &mut toasts, 0.0, prefs);
        let elapsed_before = toasts[0].elapsed;
        let _ = run_toasts_frame(&ctx, RawInput::default(), &mut toasts, 2.0, prefs);
        assert_eq!(
            toasts[0].elapsed, elapsed_before,
            "focus on wrapped toast close button must pause timer"
        );
    }
}
