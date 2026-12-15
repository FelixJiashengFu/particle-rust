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
