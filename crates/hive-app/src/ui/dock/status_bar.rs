use crate::ui::i18n::Msg;
use egui::{Align2, Color32, Id, Pos2, Rect, RichText, Slider, Ui, Vec2};

use crate::actions::StudioAction;
use crate::app_state::StudioState;
use crate::history::PlaybackMode;
use crate::ui::glass::{self, GlassKind};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{accent, amber, emerald, rose, text_muted, text_primary, text_secondary};

use super::StudioLayout;

/// Live numbers for the status bar.
#[derive(Debug, Clone, Copy, Default)]
pub struct Telemetry {
    pub step: u64,
    pub time: f64,
    pub count: usize,
    /// When any filter, slab slice, or plot brush is active, the number of visible particles.
    pub visible_count: Option<usize>,
    pub temperature: Option<f32>,
    /// Relative drift of the total energy since the last reset, when the run is microcanonical.
    pub energy_drift: Option<f64>,
    pub timeline: TimelineInfo,
}

/// Timeline state shown in the bottom capsule.
#[derive(Debug, Clone, Copy, Default)]
pub struct TimelineInfo {
    pub mode: PlaybackMode,
    pub frame_index: usize,
    pub frame_count: usize,
    pub bytes_used: usize,
    pub max_bytes: usize,
    pub capture_stride: u64,
}

/// Reserve the same leading column for both lines of the status capsule.
fn status_indicator(ui: &mut Ui, dot: Color32, label: RichText) -> egui::Response {
    let spacing = ui.spacing().item_spacing.x;
    ui.spacing_mut().item_spacing.x = 6.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
    ui.painter().circle_filled(rect.center(), 3.5, dot);
    ui.spacing_mut().item_spacing.x = spacing;
    ui.label(label)
}

/// The status capsule at the bottom of the viewport, with the history timeline above it.
pub fn show_status_bar(
    ctx: &egui::Context,
    state: &StudioState,
    layout: &StudioLayout,
    t: Telemetry,
) -> (StudioAction, Rect) {
    let free = layout.free;
    let wide = free.width() > 760.0;
    let anchor = layout
        .status_rail_anchor
        .unwrap_or_else(|| Pos2::new(free.center().x, free.bottom()));
    let mut action = StudioAction::None;
    let tl = t.timeline;
    let rect = glass::floating(
        ctx,
        Id::unique("status_bar"),
        Align2::CENTER_BOTTOM,
        anchor,
        GlassKind::Dock,
        None,
        egui::Margin::symmetric(14, 6),
        1.0,
        |ui| {
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                if tl.frame_count > 0 {
                    timeline_row(ui, state, &tl, wide, &mut action);
                }
                let status_row_id = ui.make_persistent_id("status_bar_row");
                ui.scope_builder(egui::UiBuilder::new().scope_id(status_row_id), |ui| {
                    telemetry_row(ui, state, t, &tl, wide);
                });
            });
        },
    )
    .response
    .rect;
    (action, rect)
}

fn show_playback_status(ui: &mut Ui, state: &StudioState, mode: PlaybackMode) {
    let lang = state.chrome.lang;
    let (dot, label, live_summary, is_alert) = if state.runtime.has_gpu_fault() {
        let text = lang.tr(Msg::GpuFaultResetToRecover).to_string();
        (rose(), text.clone(), text, true)
    } else if let Some(rec) = state.runtime.recording() {
        (
            rose(),
            format!("REC {}", rec.frames_written),
            lang.tr(Msg::Recording).to_string(),
            false,
        )
    } else if state.sim.paused {
        let text = lang.tr(Msg::Paused);
        let summary = if mode == PlaybackMode::Replay {
            lang.tr(Msg::ReplayPaused)
        } else {
            text
        };
        (amber(), text.to_string(), summary.to_string(), false)
    } else if mode == PlaybackMode::Replay {
        let text = lang.tr(Msg::Replaying).to_string();
        (accent(), text.clone(), text, false)
    } else {
        let text = lang.tr(Msg::Running).to_string();
        (emerald(), text.clone(), text, false)
    };
    let indicator_resp = status_indicator(
        ui,
        dot,
        RichText::new(label)
            .size(12.0)
            .strong()
            .color(text_primary()),
    );
    glass::a11y_live_region(&indicator_resp, is_alert, &live_summary);
}

fn telemetry_row(ui: &mut Ui, state: &StudioState, t: Telemetry, tl: &TimelineInfo, wide: bool) {
    let lang = state.chrome.lang;
    ui.horizontal(|ui| {
        ui.set_height(22.0);
        ui.spacing_mut().item_spacing.x = 10.0;
        show_playback_status(ui, state, tl.mode);
        let mono = |s: String| {
            RichText::new(s)
                .size(12.0)
                .monospace()
                .color(text_secondary())
        };
        ui.label(mono(format!("{:.0} FPS", state.timing.fps_smoothed())));
        if wide && tl.mode == PlaybackMode::Live {
            ui.label(mono(format!(
                "{:.0} {}",
                state.timing.sims_per_sec(),
                lang.tr(Msg::StepsS)
            )));
        }
        if let Some(vis) = t.visible_count {
            ui.label(mono(format!("N={vis} / {}", t.count)));
        } else {
            crate::ui::math::formula_styled(ui, &format!("N={}", t.count), 12.0, text_secondary());
        }
        ui.label(mono(format!("{} {}", lang.tr(Msg::StepLower), t.step)));
        crate::ui::math::formula_styled(ui, &format!("t={:.3}", t.time), 12.0, text_secondary());
        if let Some(temp) = t.temperature {
            crate::ui::math::formula_styled(ui, &format!("T={temp:.3}"), 12.0, text_secondary());
        }
        if let Some(drift) = t.energy_drift {
            let col = if drift.abs() < 0.01 {
                emerald()
            } else {
                amber()
            };
            let drift_resp = crate::ui::math::formula_styled_focusable(
                ui,
                &format!(r"\frac{{\Delta E}}{{E_0}}={:+.3}\%", drift * 100.0),
                12.0,
                col,
            );
            glass::accessible_popover_text(
                ui,
                &drift_resp,
                lang.tr(Msg::RelativeDriftOfTheTotalEnergySinceThe),
            );
        }
        if wide && tl.bytes_used > 0 {
            let mb = tl.bytes_used as f64 / (1024.0 * 1024.0);
            let cap_mb = tl.max_bytes as f64 / (1024.0 * 1024.0);
            let mem_txt = format!("{mb:.1}/{cap_mb:.0} MB");
            glass::focusable_label_popover(
                ui,
                RichText::new(&mem_txt)
                    .size(11.0)
                    .monospace()
                    .color(text_muted()),
                &mem_txt,
                lang.tr(Msg::SnapshotRingBufferMemoryUsedCap),
            );
        }
        let dim = if state.sim.effective_config().simulation.three_dimensions {
            "3D"
        } else {
            "2D"
        };
        ui.label(
            RichText::new(dim)
                .size(11.5)
                .strong()
                .monospace()
                .color(accent()),
        );
    });
}

fn timeline_transport_buttons(ui: &mut Ui, state: &StudioState, action: &mut StudioAction) {
    let lang = state.chrome.lang;
    let shortcut_mode = state.chrome.single_key_shortcuts;
    let back_tip = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::StepBack2)
    } else {
        lang.tr(Msg::StepBack)
    };
    if glass::icon_button_labeled(ui, 24.0, false, back_tip, |p, r, c| {
        icons::paint(p, Icon::StepBack, r, c)
    })
    .clicked()
    {
        *action = StudioAction::StepBack;
    }

    let paused = state.sim.paused;
    let play_icon = if paused { Icon::Play } else { Icon::Pause };
    let play_tip = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
        lang.tr(if paused {
            Msg::PlaySpace
        } else {
            Msg::PauseSpace
        })
        .to_string()
    } else {
        shortcut_mode.format_tooltip(
            lang.tr(if paused { Msg::Play } else { Msg::Pause }),
            lang.tr(Msg::KeySpace),
        )
    };
    if glass::icon_button_labeled(ui, 24.0, !paused, &play_tip, |p, r, c| {
        icons::paint(p, play_icon, r, c)
    })
    .clicked()
    {
        *action = StudioAction::TogglePlay;
    }

    let fwd_tip = if shortcut_mode == crate::app_state::SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::StepForward2)
    } else {
        lang.tr(Msg::StepForward)
    };
    if glass::icon_button_labeled(ui, 24.0, false, fwd_tip, |p, r, c| {
        icons::paint(p, Icon::Step, r, c)
    })
    .clicked()
    {
        *action = StudioAction::StepOnce;
    }
}

/// History transport: mode badge, step back / play / step forward, scrubber and "Resume live".
fn timeline_row(
    ui: &mut Ui,
    state: &StudioState,
    tl: &TimelineInfo,
    wide: bool,
    action: &mut StudioAction,
) {
    let lang = state.chrome.lang;
    ui.horizontal(|ui| {
        ui.set_height(24.0);
        ui.spacing_mut().item_spacing.x = 6.0;
        let is_replay = tl.mode == PlaybackMode::Replay;
        let (badge_col, badge_text) = if is_replay {
            (amber(), lang.tr(Msg::Replay))
        } else {
            (emerald(), lang.tr(Msg::Live))
        };
        status_indicator(
            ui,
            badge_col,
            RichText::new(badge_text)
                .size(11.0)
                .strong()
                .monospace()
                .color(badge_col),
        );
        glass::hairline_v(ui, 18.0);
        timeline_transport_buttons(ui, state, action);

        let max_frame = tl.frame_count.max(1);
        let mut frame_1based = (tl.frame_index + 1).clamp(1, max_frame);
        ui.spacing_mut().slider_width = if wide { 220.0 } else { 130.0 };
        let slider_resp = ui.add_enabled(
            max_frame > 1,
            Slider::new(&mut frame_1based, 1..=max_frame).show_value(false),
        );
        glass::accessible_popover_text(
            ui,
            &slider_resp,
            lang.tr(Msg::ScrubTimelineAcrossBufferedFrames),
        );
        glass::a11y_name(&slider_resp, lang.tr(Msg::TimelineFrame));
        if slider_resp.changed() {
            *action = StudioAction::SeekFrame(frame_1based.saturating_sub(1));
        }
        ui.label(
            RichText::new(format!("{frame_1based} / {max_frame}"))
                .size(11.5)
                .monospace()
                .strong()
                .color(text_primary()),
        );

        if is_replay {
            let resume_resp = ui.add(
                egui::Button::new(
                    RichText::new(lang.tr(Msg::ResumeLive))
                        .size(11.5)
                        .strong()
                        .color(emerald()),
                )
                .corner_radius(12),
            );
            glass::accessible_popover_text(
                ui,
                &resume_resp,
                lang.tr(Msg::ContinueLiveGpuSimulationFromThisFrame),
            );
            if resume_resp.clicked() {
                *action = StudioAction::ReturnToLive;
            }
        }
        timeline_settings_popover(ui, state, tl, action);
    });
}

const REPLAY_SPEED_PRESETS: &[(f32, &str)] = &[
    (0.25, "0.25×"),
    (0.5, "0.5×"),
    (1.0, "1×"),
    (2.0, "2×"),
    (4.0, "4×"),
];

const CAPTURE_STRIDE_PRESETS: &[u64] = &[0, 10, 25, 50, 100, 250];

const MEMORY_BUDGET_MB_PRESETS: &[usize] = &[64, 128, 256, 512, 1024];

fn preset_chip(ui: &mut Ui, label: &str, selected: bool) -> bool {
    let mut btn = egui::Button::new(RichText::new(label).size(11.0).monospace()).corner_radius(8);
    if selected {
        btn = btn.fill(accent().gamma_multiply(0.24));
    }
    let resp = ui.add(btn);
    glass::a11y_selected(&resp, egui::Role::Button, selected, label);
    resp.clicked()
}

fn timeline_settings_popover(
    ui: &mut Ui,
    state: &StudioState,
    tl: &TimelineInfo,
    action: &mut StudioAction,
) {
    let lang = state.chrome.lang;
    let tip = lang.tr(Msg::TimelineSettings);
    let btn_resp = glass::icon_button_labeled(ui, 24.0, false, tip, |p, r, c| {
        icons::paint(p, Icon::Settings, r, c)
    });
    egui::Popup::menu(&btn_resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(228.0);
            popover_speed_and_loop(ui, state, action);
            ui.add_space(6.0);
            popover_capture_and_budget(ui, state, tl, action);
        });
}

fn popover_speed_and_loop(ui: &mut Ui, state: &StudioState, action: &mut StudioAction) {
    let lang = state.chrome.lang;
    ui.label(
        RichText::new(lang.tr(Msg::ReplaySpeed))
            .size(11.0)
            .color(text_muted()),
    );
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for &(speed, label) in REPLAY_SPEED_PRESETS {
            let active = (state.sim.replay_speed - speed).abs() < 0.01;
            if preset_chip(ui, label, active) {
                *action = StudioAction::SetReplaySpeed(speed);
            }
        }
    });
    ui.add_space(4.0);
    let mut loop_enabled = state.sim.replay_loop;
    if ui
        .checkbox(&mut loop_enabled, lang.tr(Msg::LoopPlayback))
        .changed()
    {
        *action = StudioAction::ToggleReplayLoop;
    }
}

fn popover_capture_and_budget(
    ui: &mut Ui,
    state: &StudioState,
    tl: &TimelineInfo,
    action: &mut StudioAction,
) {
    let lang = state.chrome.lang;
    ui.label(
        RichText::new(lang.tr(Msg::CaptureStride))
            .size(11.0)
            .color(text_muted()),
    );
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for &stride in CAPTURE_STRIDE_PRESETS {
            let label = if stride == 0 {
                lang.tr(Msg::CaptureOff).to_string()
            } else {
                stride.to_string()
            };
            if preset_chip(ui, &label, tl.capture_stride == stride) {
                *action = StudioAction::SetCaptureStride(stride);
            }
        }
    });
    ui.add_space(6.0);
    let mb = tl.bytes_used as f64 / (1024.0 * 1024.0);
    let cap_mb = tl.max_bytes as f64 / (1024.0 * 1024.0);
    ui.label(
        RichText::new(format!(
            "{} ({mb:.1}/{cap_mb:.0} MB)",
            lang.tr(Msg::MemoryBudget)
        ))
        .size(11.0)
        .color(text_muted()),
    );
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for &budget_mb in MEMORY_BUDGET_MB_PRESETS {
            let bytes = budget_mb * 1024 * 1024;
            if preset_chip(ui, &format!("{budget_mb}M"), tl.max_bytes == bytes) {
                *action = StudioAction::SetHistoryMaxBytes(bytes);
            }
        }
    });
}
