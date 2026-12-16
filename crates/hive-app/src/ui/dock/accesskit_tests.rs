use std::collections::HashSet;
use std::path::PathBuf;

use super::layout_menu::layout_menu;
use crate::actions::StudioAction;
use crate::app_state::RecordingState;
use crate::ui::theme;

use super::*;
use crate::app_state::{InteractiveTool, StudioState};
use crate::history::PlaybackMode;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::panels::{DockLayout, DockSide, PanelId};
use egui::{Pos2, Rect, Vec2};
use hive_core::builtin_presets;

fn test_state(lang: UiLang) -> StudioState {
    let preset = builtin_presets()
        .iter()
        .find(|p| p.id == "01_ideal_gas")
        .unwrap_or(&builtin_presets()[0]);
    StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang)
        .expect("valid preset state")
}

fn pointer_click_input(screen: Rect, pos: Pos2, pressed: bool) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(screen),
        events: vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        ..Default::default()
    }
}

fn run_open_popup<F>(
    ctx: &egui::Context,
    screen: Rect,
    trigger_label: &str,
    mut render: F,
) -> egui::accesskit::TreeUpdate
where
    F: FnMut(&egui::Context),
{
    // Warmup frame so egui Areas settle their layout and emit AccessKit nodes.
    let mut warmup = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| render(ui.ctx()),
    );
    warmup.textures_delta.clear();

    // Frame 2: locate trigger button via AccessKit bounds.
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| render(ui.ctx()),
    );
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("frame 2 accesskit update");
    let (_, trigger_node) = update
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some(trigger_label))
        .unwrap_or_else(|| {
            let found: Vec<_> = update
                .nodes
                .iter()
                .filter_map(|(_, n)| n.label().map(|l| (n.role(), l)))
                .collect();
            panic!("missing trigger button {trigger_label:?}; found labeled nodes: {found:?}")
        });
    let b = trigger_node.bounds().expect("trigger bounds");
    let center = Pos2::new(((b.x0 + b.x1) * 0.5) as f32, ((b.y0 + b.y1) * 0.5) as f32);

    // Pointer down + pointer up (triggers click & opens popup).
    for pressed in [true, false] {
        let mut click_out = ctx.run_ui(pointer_click_input(screen, center, pressed), |ui| {
            render(ui.ctx())
        });
        click_out.textures_delta.clear();
    }

    // Run two frames after opening so the popup Area settles its layout and emits AccessKit nodes.
    let mut open_out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| render(ui.ctx()),
    );
    open_out.textures_delta.clear();
    let mut settled_out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| render(ui.ctx()),
    );
    settled_out.textures_delta.clear();
    settled_out
        .platform_output
        .accesskit_update
        .expect("open popup accesskit update")
}

fn assert_buttons_present_unique_and_sized(
    update: &egui::accesskit::TreeUpdate,
    expected_labels: &[&str],
    min_w: f64,
    min_h: f64,
    forbidden_bare_labels: &[&str],
) {
    let buttons: Vec<&egui::accesskit::Node> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::accesskit::Role::Button)
        .map(|(_, n)| n)
        .collect();

    for node in &buttons {
        if let Some(label) = node.label() {
            assert!(
                !forbidden_bare_labels.contains(&label),
                "found forbidden bare/generic AccessKit button label: {label:?}"
            );
        }
    }

    let mut seen = HashSet::new();
    for &expected in expected_labels {
        let matches: Vec<_> = buttons
            .iter()
            .filter(|n| n.label() == Some(expected))
            .collect();
        assert_eq!(
            matches.len(),
            1,
            "expected exactly one AccessKit button labeled {expected:?}, found {}",
            matches.len()
        );
        assert!(seen.insert(expected));
        let bounds = matches[0]
            .bounds()
            .unwrap_or_else(|| panic!("missing bounds for {expected:?}"));
        let w = bounds.x1 - bounds.x0;
        let h = bounds.y1 - bounds.y0;
        assert!(
            w >= min_w && h >= min_h,
            "button {expected:?} too small: {w:.1}x{h:.1} < {min_w}x{min_h}"
        );
    }
}

#[test]
fn layout_menu_step_and_reset_buttons_have_24px_targets_and_unique_accesskit_labels() {
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0));
    let forbidden = ["−", "+", "Reset", "重置"];

    for lang in [UiLang::En, UiLang::Zh] {
        // Case 1: Both panels docked on Left (exercises Left/Right width + shared-edge Split).
        {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
            let mut state = test_state(lang);
            state.chrome.panels.get_mut(PanelId::Workbench).side = DockSide::Left;
            state.chrome.panels.get_mut(PanelId::Inspector).side = DockSide::Left;
            assert!(state.chrome.panels.shares_edge());

            let trigger = lang.tr(Msg::LayoutMenu);
            let update = run_open_popup(&ctx, screen, trigger, |ctx| {
                egui::Area::new(Id::unique("test_layout_menu_shared"))
                    .fixed_pos(Pos2::new(20.0, 20.0))
                    .show(ctx, |ui| {
                        let mut action = StudioAction::None;
                        layout_menu(ui, &mut state.chrome, &mut action);
                    });
            });

            let expected: Vec<&str> = match lang {
                UiLang::En => vec![
                    "Workbench: Narrower (Alt+Left)",
                    "Workbench: Wider (Alt+Right)",
                    "Reset Workbench width",
                    "Inspector: Narrower (Alt+Left)",
                    "Inspector: Wider (Alt+Right)",
                    "Reset Inspector width",
                    "Decrease workbench share (Alt+,)",
                    "Increase workbench share (Alt+.)",
                    "Reset split ratio to 50%",
                ],
                UiLang::Zh => vec![
                    "工作台: 变窄 (Alt+←)",
                    "工作台: 加宽 (Alt+→)",
                    "重置工作台宽度",
                    "检视器: 变窄 (Alt+←)",
                    "检视器: 加宽 (Alt+→)",
                    "重置检视器宽度",
                    "减小工作台占比 (Alt+,)",
                    "增大工作台占比 (Alt+.)",
                    "重置分割比例为 50%",
                ],
                _ => unreachable!(),
            };
            assert_buttons_present_unique_and_sized(&update, &expected, 24.0, 24.0, &forbidden);
        }

        // Case 2: Workbench on Top, Inspector Floating (exercises Top/Bottom height + Float W/H).
        {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
            let mut state = test_state(lang);
            state.chrome.panels.get_mut(PanelId::Workbench).side = DockSide::Top;
            state.chrome.panels.get_mut(PanelId::Inspector).side = DockSide::Float;

            let trigger = lang.tr(Msg::LayoutMenu);
            let update = run_open_popup(&ctx, screen, trigger, |ctx| {
                egui::Area::new(Id::unique("test_layout_menu_mixed"))
                    .fixed_pos(Pos2::new(20.0, 20.0))
                    .show(ctx, |ui| {
                        let mut action = StudioAction::None;
                        layout_menu(ui, &mut state.chrome, &mut action);
                    });
            });

            let expected: Vec<&str> = match lang {
                UiLang::En => vec![
                    "Workbench: Shorter (Alt+Down)",
                    "Workbench: Taller (Alt+Up)",
                    "Reset Workbench height",
                    "Inspector: Narrower (Alt+Left)",
                    "Inspector: Wider (Alt+Right)",
                    "Inspector: Shorter (Alt+Down)",
                    "Inspector: Taller (Alt+Up)",
                    "Reset Inspector floating size",
                ],
                UiLang::Zh => vec![
                    "工作台: 变矮 (Alt+↓)",
                    "工作台: 加高 (Alt+↑)",
                    "重置工作台高度",
                    "检视器: 变窄 (Alt+←)",
                    "检视器: 加宽 (Alt+→)",
                    "检视器: 变矮 (Alt+↓)",
                    "检视器: 加高 (Alt+↑)",
                    "重置检视器浮动尺寸",
                ],
                _ => unreachable!(),
            };
            assert_buttons_present_unique_and_sized(&update, &expected, 24.0, 24.0, &forbidden);
        }
    }
}

#[test]
fn camera_pill_navigate_step_buttons_have_24px_targets_and_unique_accesskit_labels() {
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0));
    let forbidden = ["←", "→", "↑", "↓", "−", "+"];

    for lang in [UiLang::En, UiLang::Zh] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
        let mut state = test_state(lang);
        state
            .sim
            .effective_config_mut_for_test()
            .simulation
            .three_dimensions = true;
        let layout = DockLayout::compute(screen, &state.chrome.panels, [1.0, 1.0], None);

        let trigger = lang.tr(Msg::NavigateSingleClickOrbitPanZoomParticle);
        let update = run_open_popup(&ctx, screen, trigger, |ctx| {
            let _ = show_camera_pill(ctx, &state, &layout, true);
        });

        let expected: Vec<&str> = match lang {
            UiLang::En => vec![
                "Orbit left (Left)",
                "Orbit right (Right)",
                "Orbit up (Up)",
                "Orbit down (Down)",
                "Pan left (Shift+Left)",
                "Pan right (Shift+Right)",
                "Pan up (Shift+Up)",
                "Pan down (Shift+Down)",
                "Zoom out (-)",
                "Zoom in (+)",
                "Previous particle (Shift+N)",
                "Next particle (N)",
            ],
            UiLang::Zh => vec![
                "向左旋转 (←)",
                "向右旋转 (→)",
                "向上旋转 (↑)",
                "向下旋转 (↓)",
                "向左平移 (Shift+←)",
                "向右平移 (Shift+→)",
                "向上平移 (Shift+↑)",
                "向下平移 (Shift+↓)",
                "缩小 (-)",
                "放大 (+)",
                "选择上一个粒子 (Shift+N)",
                "选择下一个粒子 (N)",
            ],
            _ => unreachable!(),
        };
        assert_buttons_present_unique_and_sized(&update, &expected, 34.0, 26.0, &forbidden);
    }
}

fn test_layout() -> StudioLayout {
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    DockLayout::compute(
        screen,
        &crate::ui::panels::PanelPrefs::default(),
        [0.0, 0.0],
        None,
    )
}

#[test]
fn dock_controls_and_timeline_scrubber_emit_accesskit_names() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        1,
        UiLang::En,
    )
    .expect("preset");
    state.tool.active_tool = InteractiveTool::Spawn;
    let layout = test_layout();
    let telemetry = Telemetry {
        timeline: TimelineInfo {
            mode: PlaybackMode::Replay,
            frame_index: 2,
            frame_count: 10,
            ..Default::default()
        },
        ..Default::default()
    };

    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut run = || {
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_top_bar(
                ui.ctx(),
                &mut state.sim,
                &mut state.chrome,
                &state.runtime,
                &mut state.filters,
                &state.analytics_sim,
                &layout,
                crate::studio::SelectionCounts::default(),
            );
            let _ = show_tool_rail(
                ui.ctx(),
                &mut state.tool,
                &state.chrome,
                &state.sim,
                &layout,
            );
            let _ = show_status_bar(ui.ctx(), &state, &layout, telemetry);
        });
        out.textures_delta.clear();
        out
    };
    // Frame 1 sizes floating Areas; frame 2 emits visible AccessKit nodes.
    let _ = run();
    let out = run();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    // 1. dock_preset_combo has non-empty accessible name via glass::a11y_name
    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.role() == egui::Role::ComboBox && n.label().is_some_and(|l| l.starts_with("Preset:"))
        }),
        "dock_preset_combo should expose a non-empty Preset AccessKit name"
    );

    // 2. spawn_species_combo links to its visible "Species" label via labelled_by
    let has_spawn_species = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .any(|(_, n)| {
            n.labelled_by().iter().any(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, l)| l.value().or_else(|| l.label()))
                    == Some("Species")
            })
        });
    assert!(
        has_spawn_species,
        "spawn_species_combo should be labelled_by Species"
    );

    // 3. timeline_row scrubber Slider preserves Role::Slider, numeric value (1-based frame 3),
    //    and exposes localized accessible name
    let (_, scrubber) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::Role::Slider && n.label() == Some("Timeline frame"))
        .expect("timeline scrubber Slider node");
    assert_eq!(scrubber.numeric_value(), Some(3.0));
}

#[test]
fn status_bar_emits_live_alert_status_and_throttles_recording_ticks() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let layout = test_layout();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let run_status = |state: &StudioState, mode: PlaybackMode| {
        let telemetry = Telemetry {
            timeline: TimelineInfo {
                mode,
                frame_count: if mode == PlaybackMode::Replay { 5 } else { 0 },
                ..Default::default()
            },
            ..Default::default()
        };
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_status_bar(ui.ctx(), state, &layout, telemetry);
        });
        out.textures_delta.clear();
        out.platform_output
            .accesskit_update
            .expect("accesskit update")
    };

    // Warm up floating Area on frame 1, inspect on frame 2 (Running).
    let _ = run_status(&state, PlaybackMode::Live);
    let running = run_status(&state, PlaybackMode::Live);
    let (status_id, run_node) = running
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .expect("Running status live region");
    assert_eq!(run_node.live(), Some(egui::accesskit::Live::Polite));
    assert!(run_node.is_live_atomic());
    assert_eq!(run_node.label(), Some("Running"));

    // Paused -> Role::Status, Live::Polite
    state.sim.paused = true;
    let paused = run_status(&state, PlaybackMode::Live);
    let (paused_id, paused_node) = paused
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .expect("Paused status live region");
    assert_eq!(paused_id, status_id);
    assert_eq!(paused_node.live(), Some(egui::accesskit::Live::Polite));
    assert_eq!(paused_node.label(), Some("Paused"));

    // Seeking or opening a trajectory switches from paused live to paused replay.
    let replay_paused = run_status(&state, PlaybackMode::Replay);
    let (replay_paused_id, replay_paused_node) = replay_paused
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .expect("Replay paused status live region");
    assert_eq!(replay_paused_id, status_id);
    assert_eq!(replay_paused_node.label(), Some("Replay paused"));

    // Replaying -> Role::Status, Live::Polite
    state.sim.paused = false;
    let replaying = run_status(&state, PlaybackMode::Replay);
    let (replay_id, replay_node) = replaying
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .expect("Replaying status live region");
    assert_eq!(replay_id, status_id);
    assert_eq!(replay_node.label(), Some("Replaying"));

    // Recording frame 1 -> announces "Recording" once; frame 2 keeps identical label
    state.runtime.start_recording(RecordingState {
        dir: PathBuf::from("/tmp"),
        every: 1,
        frames_written: 1,
        frame_counter: 1,
        max_frames: 0,
    });
    let rec1 = run_status(&state, PlaybackMode::Live);
    let (rec1_id, rec1_node) = rec1
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .expect("Recording status live region");
    assert_eq!(rec1_id, status_id);
    assert_eq!(rec1_node.live(), Some(egui::accesskit::Live::Polite));
    assert_eq!(rec1_node.label(), Some("Recording"));

    state.runtime.recording_mut().unwrap().frames_written = 2;
    let rec2 = run_status(&state, PlaybackMode::Live);
    let (rec2_id, rec2_node) = rec2
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .expect("Recording frame 2 status live region");
    assert_eq!(rec2_id, status_id);
    assert_eq!(
        rec2_node.label(),
        Some("Recording"),
        "recording frame ticks must not change the live region summary"
    );

    // GPU fault -> Role::Alert, Live::Assertive on the same stable node ID
    state.runtime.stop_recording();
    state.runtime.mark_gpu_fault();
    let fault = run_status(&state, PlaybackMode::Live);
    let (fault_id, fault_node) = fault
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Alert)
        .expect("GPU fault alert live region");
    assert_eq!(fault_id, status_id);
    assert_eq!(fault_node.live(), Some(egui::accesskit::Live::Assertive));
    assert!(fault_node.is_live_atomic());
    assert_eq!(fault_node.label(), Some("GPU fault · Reset to recover"));
}

#[test]
fn dock_sliders_and_ortho_toggle_emit_accesskit_metadata_in_all_locales() {
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0));
    for lang in UiLang::ALL {
        let mut state = test_state(lang);
        state.tool.active_tool = InteractiveTool::Attract;
        let layout = test_layout();

        for ortho in [false, true] {
            state.visuals.orthographic = ortho;
            let ctx = egui::Context::default();
            ctx.enable_accesskit();

            let mut last_update = None;
            for _ in 0..2 {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ui| {
                        let _ = show_top_bar(
                            ui.ctx(),
                            &mut state.sim,
                            &mut state.chrome,
                            &state.runtime,
                            &mut state.filters,
                            &state.analytics_sim,
                            &layout,
                            crate::studio::SelectionCounts::default(),
                        );
                        let _ = show_tool_rail(
                            ui.ctx(),
                            &mut state.tool,
                            &state.chrome,
                            &state.sim,
                            &layout,
                        );
                        let _ = show_camera_pill(ui.ctx(), &state, &layout, false);
                    },
                );
                out.textures_delta.clear();
                last_update = out.platform_output.accesskit_update;
            }
            let update = last_update.expect("dock accesskit update");

            let slider_names: Vec<Option<String>> = update
                .nodes
                .iter()
                .filter(|(_, n)| n.role() == egui::Role::Slider)
                .map(|(_, n)| theme::accesskit_resolved_name(&update, n))
                .collect();
            assert!(
                slider_names.iter().all(|n| n.is_some()),
                "{lang:?}: unlabeled Slider in dock: {slider_names:?}"
            );
            let resolved: Vec<&str> = slider_names.iter().filter_map(|n| n.as_deref()).collect();
            for msg in [Msg::Passes, Msg::Radius, Msg::Strength2] {
                let expected = lang.tr(msg);
                assert!(
                    resolved.contains(&expected),
                    "{lang:?}: missing dock slider `{expected}` in {resolved:?}"
                );
            }

            let ortho_label = lang.tr(Msg::Ortho);
            let (_, ortho_node) = update
                .nodes
                .iter()
                .find(|(_, n)| n.role() == egui::Role::Button && n.label() == Some(ortho_label))
                .unwrap_or_else(|| panic!("{lang:?}: missing Ortho button `{ortho_label}`"));
            let expected_toggled = if ortho {
                egui::accesskit::Toggled::True
            } else {
                egui::accesskit::Toggled::False
            };
            assert_eq!(
                ortho_node.toggled(),
                Some(expected_toggled),
                "{lang:?}: Ortho button toggled state mismatch for ortho={ortho}"
            );
        }
    }
}

#[test]
fn layout_menu_dock_and_rail_selectables_emit_unique_labels_and_toggled_state() {
    use crate::ui::panels::RailSide;

    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1400.0, 900.0));
    let dock_sides = [
        (DockSide::Left, Msg::Left),
        (DockSide::Right, Msg::Right),
        (DockSide::Top, Msg::PositionTop),
        (DockSide::Bottom, Msg::PositionBottom),
        (DockSide::Float, Msg::Float),
    ];

    for lang in UiLang::ALL {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
        let mut state = test_state(lang);
        state.chrome.panels.get_mut(PanelId::Workbench).side = DockSide::Left;
        state.chrome.panels.get_mut(PanelId::Inspector).side = DockSide::Bottom;
        state.chrome.panels.rail = RailSide::Right;

        let trigger = lang.tr(Msg::LayoutMenu);
        let update = run_open_popup(&ctx, screen, trigger, |ctx| {
            egui::Area::new(Id::unique("test_layout_menu_selectables"))
                .fixed_pos(Pos2::new(20.0, 20.0))
                .show(ctx, |ui| {
                    let mut action = StudioAction::None;
                    layout_menu(ui, &mut state.chrome, &mut action);
                });
        });

        let mut seen = HashSet::new();
        for panel_id in PanelId::ALL {
            let active_side = state.chrome.panels.get(panel_id).side;
            for (side, msg) in dock_sides {
                let short = lang.tr(msg);
                let expected_label = format!("{}: {short}", panel_id.label(lang));
                assert!(
                    expected_label.contains(short),
                    "{lang:?}: Label in Name violated for {expected_label:?}"
                );
                assert!(seen.insert(expected_label.clone()));
                let matches: Vec<_> = update
                    .nodes
                    .iter()
                    .filter(|(_, n)| n.label() == Some(expected_label.as_str()))
                    .collect();
                assert_eq!(
                    matches.len(),
                    1,
                    "{lang:?}: expected 1 dock selectable labeled {expected_label:?}, found {}",
                    matches.len()
                );
                assert_eq!(
                    matches[0].1.toggled(),
                    Some(if side == active_side {
                        egui::accesskit::Toggled::True
                    } else {
                        egui::accesskit::Toggled::False
                    })
                );
            }
        }

        for (rail_side, msg) in [(RailSide::Left, Msg::Left), (RailSide::Right, Msg::Right)] {
            let short = lang.tr(msg);
            let expected_label = format!("{}: {short}", lang.tr(Msg::ToolRail));
            assert!(
                expected_label.contains(short),
                "{lang:?}: Label in Name violated for {expected_label:?}"
            );
            assert!(seen.insert(expected_label.clone()));
            let matches: Vec<_> = update
                .nodes
                .iter()
                .filter(|(_, n)| n.label() == Some(expected_label.as_str()))
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "{lang:?}: expected 1 rail selectable labeled {expected_label:?}, found {}",
                matches.len()
            );
            assert_eq!(
                matches[0].1.toggled(),
                Some(if rail_side == RailSide::Right {
                    egui::accesskit::Toggled::True
                } else {
                    egui::accesskit::Toggled::False
                })
            );
        }
    }
}
