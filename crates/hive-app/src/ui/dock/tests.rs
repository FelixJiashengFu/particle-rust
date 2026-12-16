use egui::{Pos2, Rect, Vec2};
use hive_core::builtin_presets;

use crate::actions::{CameraAction, StudioAction};
use crate::app_state::{InteractiveTool, StudioState};
use crate::history::PlaybackMode;
use crate::ui::i18n::UiLang;
use crate::ui::panels::DockLayout;

use super::{
    show_camera_pill, show_status_bar, show_tool_rail, show_top_bar, Telemetry, TimelineInfo,
};

fn test_state(lang: UiLang) -> StudioState {
    let preset = &builtin_presets()[0];
    StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap()
}

fn test_screen() -> Rect {
    Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))
}

fn test_layout(state: &StudioState, screen: Rect) -> DockLayout {
    DockLayout::compute(screen, &state.chrome.panels, [1.0, 1.0], None)
}

fn run_frame(
    ctx: &egui::Context,
    screen: Rect,
    events: Vec<egui::Event>,
    mut f: impl FnMut(&egui::Context),
) -> egui::FullOutput {
    let input = egui::RawInput {
        screen_rect: Some(screen),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| f(ui.ctx()));
    out.textures_delta.clear();
    out
}

use crate::ui::test_support::click_events;

fn button_center(out: &egui::FullOutput, label_contains: &str) -> Option<Pos2> {
    let update = out.platform_output.accesskit_update.as_ref()?;
    update.nodes.iter().find_map(|(_, node)| {
        let label = node.label()?;
        if label.contains(label_contains) {
            let b = node.bounds()?;
            Some(Pos2::new(
                ((b.x0 + b.x1) * 0.5) as f32,
                ((b.y0 + b.y1) * 0.5) as f32,
            ))
        } else {
            None
        }
    })
}

#[test]
fn top_bar_dispatches_play_language_and_palette_actions() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let mut state = test_state(UiLang::En);
    state.sim.paused = true;
    let layout = test_layout(&state, screen);

    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_top_bar(
            c,
            &mut state.sim,
            &mut state.chrome,
            &state.runtime,
            &mut state.filters,
            &state.analytics_sim,
            &layout,
            crate::studio::SelectionCounts::default(),
        );
    });
    let out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_top_bar(
            c,
            &mut state.sim,
            &mut state.chrome,
            &state.runtime,
            &mut state.filters,
            &state.analytics_sim,
            &layout,
            crate::studio::SelectionCounts::default(),
        );
    });

    let play_pos = button_center(&out, "Play").expect("Play button bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(play_pos), |c| {
        action = show_top_bar(
            c,
            &mut state.sim,
            &mut state.chrome,
            &state.runtime,
            &mut state.filters,
            &state.analytics_sim,
            &layout,
            crate::studio::SelectionCounts::default(),
        );
    });
    assert!(matches!(action, StudioAction::TogglePlay));

    let lang_pos = button_center(&out, "EN").expect("English language switch");
    let _ = run_frame(&ctx, screen, click_events(lang_pos), |c| {
        action = show_top_bar(
            c,
            &mut state.sim,
            &mut state.chrome,
            &state.runtime,
            &mut state.filters,
            &state.analytics_sim,
            &layout,
            crate::studio::SelectionCounts::default(),
        );
    });
    assert!(matches!(action, StudioAction::ToggleLanguage));

    let search_pos = button_center(&out, "Search").expect("Search button bounds");
    let _ = run_frame(&ctx, screen, click_events(search_pos), |c| {
        action = show_top_bar(
            c,
            &mut state.sim,
            &mut state.chrome,
            &state.runtime,
            &mut state.filters,
            &state.analytics_sim,
            &layout,
            crate::studio::SelectionCounts::default(),
        );
    });
    assert!(matches!(action, StudioAction::OpenPalette));
}

#[test]
fn top_bar_capsules_stay_separate_at_each_supported_layout_width() {
    use crate::ui::i18n::{preset_text, Msg};
    use crate::ui::theme::{apply_palette, install_fonts};
    use crate::ui::themes::{InterfaceFont, Palette};

    for lang in UiLang::ALL {
        let reported_preset = builtin_presets()
            .iter()
            .find(|preset| preset.id == "18_oled_host_guest")
            .expect("reported preset");
        let longest_preset = builtin_presets()
            .iter()
            .max_by_key(|preset| {
                preset_text(lang, preset.id, preset.name, preset.summary)
                    .0
                    .chars()
                    .count()
            })
            .expect("long preset");

        for font in InterfaceFont::ALL {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            install_fonts(&ctx, font);
            apply_palette(&ctx, &Palette::default());
            let mut state = test_state(lang);
            state
                .sim
                .effective_config_mut_for_test()
                .simulation
                .passes_per_frame = hive_core::MAX_PASSES_PER_FRAME;

            for preset in [Some(reported_preset), Some(longest_preset), None] {
                state.sim.active_preset_id = preset.map(|preset| preset.id.to_owned());
                let title = preset
                    .map(|preset| preset_text(lang, preset.id, preset.name, preset.summary).0)
                    .unwrap_or_else(|| lang.tr(Msg::CustomYaml));
                for width in [1470.0, 960.0, 1379.0, 1380.0] {
                    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 620.0));
                    let layout = test_layout(&state, screen);
                    let render = |c: &egui::Context| {
                        let _ = show_top_bar(
                            c,
                            &mut state.sim,
                            &mut state.chrome,
                            &state.runtime,
                            &mut state.filters,
                            &state.analytics_sim,
                            &layout,
                            crate::studio::SelectionCounts::default(),
                        );
                    };
                    let _ = run_frame(&ctx, screen, vec![], render);
                    let out = run_frame(&ctx, screen, vec![], |c| {
                        let _ = show_top_bar(
                            c,
                            &mut state.sim,
                            &mut state.chrome,
                            &state.runtime,
                            &mut state.filters,
                            &state.analytics_sim,
                            &layout,
                            crate::studio::SelectionCounts::default(),
                        );
                    });
                    let area = |id| {
                        egui::AreaState::load(&ctx, egui::Id::unique(id))
                            .expect("top bar capsule")
                            .rect()
                    };
                    let capsules = [area("dock_left"), area("dock_center"), area("dock_right")];
                    for (i, capsule) in capsules.iter().enumerate() {
                        assert!(
                            screen.contains_rect(*capsule) && capsule.bottom() < layout.area.top(),
                            "{lang:?}/{font:?}/{width}: capsule {i} {capsule:?} outside header"
                        );
                        assert!(
                            capsules[i + 1..]
                                .iter()
                                .all(|other| !capsule.expand(3.0).intersects(*other)),
                            "{lang:?}/{font:?}/{width}: capsules must have at least 3 points of clearance: {capsules:?}"
                        );
                    }
                    let expected_name = format!("{}: {title}", lang.tr(Msg::Preset));
                    let nodes = out
                        .platform_output
                        .accesskit_update
                        .expect("AccessKit tree")
                        .nodes;
                    assert!(
                        nodes.iter().any(|(_, node)| {
                            node.role() == egui::Role::ComboBox
                                && node.label() == Some(&expected_name)
                                && node.value() == Some(title)
                                && node.description() == Some(title)
                        }),
                        "{lang:?}/{font:?}/{width}: full preset name must remain accessible"
                    );
                }
            }
        }
    }
}

#[test]
fn camera_and_replay_capsules_clear_panels_at_minimum_and_default_width() {
    use crate::ui::i18n::Msg;
    use crate::ui::panels::{PanelId, RailSide};
    use crate::ui::theme::{apply_palette, install_fonts};
    use crate::ui::themes::{InterfaceFont, Palette};

    for lang in UiLang::ALL {
        for rail in [RailSide::Left, RailSide::Right] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            install_fonts(&ctx, InterfaceFont::default());
            apply_palette(&ctx, &Palette::default());
            let mut state = test_state(lang);
            state.chrome.panels.rail = rail;
            state.sim.paused = true;
            for width in [960.0, 1470.0] {
                let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 620.0));
                let layout = test_layout(&state, screen);
                let telemetry = Telemetry {
                    step: 12_345_678,
                    time: 12_345.6,
                    count: 1_000_000,
                    visible_count: None,
                    temperature: Some(1.25),
                    energy_drift: Some(0.010),
                    timeline: TimelineInfo {
                        mode: PlaybackMode::Replay,
                        frame_index: 25,
                        frame_count: 120,
                        ..Default::default()
                    },
                };
                let mut status_rect = Rect::NOTHING;
                let mut rail_rect = Rect::NOTHING;
                let mut render = |c: &egui::Context| {
                    let _ = show_camera_pill(c, &state, &layout, true);
                    rail_rect =
                        show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout).1;
                    status_rect = show_status_bar(c, &state, &layout, telemetry).1;
                };
                let _ = run_frame(&ctx, screen, vec![], &mut render);
                let out = run_frame(&ctx, screen, vec![], render);
                let camera_rect = egui::AreaState::load(&ctx, egui::Id::unique("camera_pill"))
                    .expect("camera capsule")
                    .rect();

                assert!(
                    layout.free.contains_rect(camera_rect),
                    "{lang:?}/{rail:?}/{width}: camera {camera_rect:?} exceeds scene {:?}",
                    layout.free
                );
                assert!(!camera_rect.intersects(rail_rect));
                assert!(screen.contains_rect(status_rect));
                assert_eq!(layout.status_rail_anchor.is_some(), width == 960.0);
                for id in PanelId::ALL {
                    let panel = layout.frame(id).rect;
                    assert!(!camera_rect.intersects(panel));
                    assert!(!status_rect.intersects(panel), "{lang:?}/{rail:?}/{width}: status {status_rect:?} intersects {id:?} {panel:?}");
                }

                let frame_label = lang.tr(Msg::TimelineFrame);
                let frame = button_center(&out, frame_label).expect("timeline slider");
                let action = drag_timeline(&ctx, screen, &state, &layout, telemetry, frame);
                assert!(
                    matches!(action, StudioAction::SeekFrame(_)),
                    "scrubber remains usable"
                );
            }
        }
    }
}

fn drag_timeline(
    ctx: &egui::Context,
    screen: Rect,
    state: &StudioState,
    layout: &DockLayout,
    telemetry: Telemetry,
    frame: Pos2,
) -> StudioAction {
    let mut action = StudioAction::None;
    let mut drag_events = click_events(frame);
    let release = drag_events.pop().expect("pointer release");
    for events in [
        drag_events,
        vec![egui::Event::PointerMoved(frame + Vec2::new(20.0, 0.0))],
        vec![release],
    ] {
        let _ = run_frame(ctx, screen, events, |c| {
            action = action.or(show_status_bar(c, state, layout, telemetry).0);
        });
    }
    action
}

#[test]
fn tool_rail_dispatches_tool_change_and_shows_brush_popover() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let mut state = test_state(UiLang::En);
    state.tool.active_tool = InteractiveTool::Spawn;
    let layout = test_layout(&state, screen);

    let mut rail_rect = Rect::NOTHING;
    let _ = run_frame(&ctx, screen, vec![], |c| {
        let (_, r) = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
        rail_rect = r;
    });
    let out = run_frame(&ctx, screen, vec![], |c| {
        let (_, r) = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
        rail_rect = r;
    });
    assert!(rail_rect.width() > 0.0 && rail_rect.height() > 0.0);

    // Click a different tool (e.g. Attract) via its accessible button center.
    let attract_pos = button_center(&out, "Attract").expect("Attract tool bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(attract_pos), |c| {
        let (a, _) = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
        action = a;
    });
    assert!(matches!(
        action,
        StudioAction::SetTool(InteractiveTool::Attract)
    ));
}

#[test]
fn camera_pill_dispatches_view_and_ortho_actions() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let state = test_state(UiLang::En);
    let layout = test_layout(&state, screen);

    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_camera_pill(c, &state, &layout, true);
    });
    let out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_camera_pill(c, &state, &layout, true);
    });

    let xy_pos = button_center(&out, "XY").expect("XY camera button bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(xy_pos), |c| {
        action = show_camera_pill(c, &state, &layout, true);
    });
    assert!(matches!(action, StudioAction::Camera(CameraAction::Xy)));

    let ortho_pos = button_center(&out, "Ortho").expect("Ortho button bounds");
    let _ = run_frame(&ctx, screen, click_events(ortho_pos), |c| {
        action = show_camera_pill(c, &state, &layout, true);
    });
    assert!(matches!(
        action,
        StudioAction::Camera(CameraAction::ToggleOrthographic)
    ));
}

#[test]
fn status_bar_renders_replay_timeline_and_dispatches_resume_live() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let state = test_state(UiLang::En);
    let layout = test_layout(&state, screen);
    let telemetry = Telemetry {
        step: 120,
        time: 1.25,
        count: 512,
        visible_count: None,
        temperature: Some(0.85),
        energy_drift: Some(0.002),
        timeline: TimelineInfo {
            mode: PlaybackMode::Replay,
            frame_index: 2,
            frame_count: 10,
            bytes_used: 2 * 1024 * 1024,
            max_bytes: 64 * 1024 * 1024,
            capture_stride: 50,
        },
    };

    let mut bar_rect = Rect::NOTHING;
    let _ = run_frame(&ctx, screen, vec![], |c| {
        let (_, r) = show_status_bar(c, &state, &layout, telemetry);
        bar_rect = r;
    });
    let out = run_frame(&ctx, screen, vec![], |c| {
        let (_, r) = show_status_bar(c, &state, &layout, telemetry);
        bar_rect = r;
    });
    assert!(bar_rect.width() > 0.0 && bar_rect.height() > 0.0);

    let resume_pos = button_center(&out, "Resume Live").expect("Resume Live button bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(resume_pos), |c| {
        let (a, _) = show_status_bar(c, &state, &layout, telemetry);
        action = a;
    });
    assert!(matches!(action, StudioAction::ReturnToLive));
}

#[test]
fn status_bar_timeline_settings_popover_opens_and_emits_actions() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(700.0, 600.0));
    let state = test_state(UiLang::En);
    let layout = test_layout(&state, screen);
    let telemetry = Telemetry {
        step: 100,
        time: 1.0,
        count: 128,
        visible_count: None,
        temperature: Some(1.0),
        energy_drift: None,
        timeline: TimelineInfo {
            mode: PlaybackMode::Live,
            frame_index: 1,
            frame_count: 5,
            bytes_used: 4 * 1024 * 1024,
            max_bytes: 256 * 1024 * 1024,
            capture_stride: 50,
        },
    };

    // Narrow viewport (free width < 760) stays compact without expanding horizontally.
    let mut bar_rect = Rect::NOTHING;
    let _ = run_frame(&ctx, screen, vec![], |c| {
        bar_rect = show_status_bar(c, &state, &layout, telemetry).1;
    });
    let out = run_frame(&ctx, screen, vec![], |c| {
        bar_rect = show_status_bar(c, &state, &layout, telemetry).1;
    });
    assert!(
        bar_rect.width() < screen.width(),
        "narrow status bar should remain compact: {bar_rect:?}"
    );

    // Click the Timeline settings button to open the popover.
    let settings_pos =
        button_center(&out, "Timeline settings").expect("Timeline settings button bounds");
    let _ = run_frame(&ctx, screen, click_events(settings_pos), |c| {
        let _ = show_status_bar(c, &state, &layout, telemetry);
    });
    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_status_bar(c, &state, &layout, telemetry);
    });
    let popup_out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_status_bar(c, &state, &layout, telemetry);
    });

    // Click 2× speed preset inside the popover.
    let speed_pos = button_center(&popup_out, "2×").expect("2× speed button bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(speed_pos), |c| {
        action = show_status_bar(c, &state, &layout, telemetry).0;
    });
    assert!(matches!(action, StudioAction::SetReplaySpeed(s) if (s - 2.0).abs() < 1e-4));

    // Click 128M budget preset inside the still-open popover.
    let budget_pos = button_center(&popup_out, "128M").expect("128M budget button bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(budget_pos), |c| {
        action = show_status_bar(c, &state, &layout, telemetry).0;
    });
    assert!(matches!(
        action,
        StudioAction::SetHistoryMaxBytes(b) if b == 128 * 1024 * 1024
    ));
}

#[test]
fn camera_nav_popup_dispatches_roll_steps_and_reset_in_3d() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let preset_3d = hive_core::find_preset("06_stillinger_weber_3d").unwrap();
    let state = StudioState::from_yaml(
        preset_3d.yaml,
        Some(preset_3d.id.into()),
        None,
        1,
        UiLang::En,
    )
    .unwrap();
    let layout = test_layout(&state, screen);

    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_camera_pill(c, &state, &layout, true);
    });
    let out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_camera_pill(c, &state, &layout, true);
    });

    // Open the camera navigation popup.
    let nav_pos = button_center(&out, "Navigate").expect("Navigate button bounds");
    let _ = run_frame(&ctx, screen, click_events(nav_pos), |c| {
        let _ = show_camera_pill(c, &state, &layout, true);
    });
    let popup_out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_camera_pill(c, &state, &layout, true);
    });

    let ccw_pos =
        button_center(&popup_out, "Roll counter-clockwise").expect("Roll CCW button bounds");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(ccw_pos), |c| {
        action = show_camera_pill(c, &state, &layout, true);
    });
    assert!(matches!(
        action,
        StudioAction::Camera(CameraAction::RollStep(-1))
    ));

    let cw_pos = button_center(&popup_out, "Roll clockwise").expect("Roll CW button bounds");
    let _ = run_frame(&ctx, screen, click_events(cw_pos), |c| {
        action = show_camera_pill(c, &state, &layout, true);
    });
    assert!(matches!(
        action,
        StudioAction::Camera(CameraAction::RollStep(1))
    ));

    let reset_pos = button_center(&popup_out, "Reset camera roll").expect("Reset roll button");
    let _ = run_frame(&ctx, screen, click_events(reset_pos), |c| {
        action = show_camera_pill(c, &state, &layout, true);
    });
    assert!(matches!(
        action,
        StudioAction::Camera(CameraAction::ResetRoll)
    ));
}

#[test]
fn brush_popover_dispatches_reticle_nudge_center_apply_hold_and_spawn() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let mut state = test_state(UiLang::En);
    state.tool.active_tool = InteractiveTool::Attract;
    let layout = test_layout(&state, screen);

    // Advance several frames so the brush popover spring opens fully.
    let mut out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
    });
    for _ in 0..8 {
        out = run_frame(&ctx, screen, vec![], |c| {
            let _ = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
        });
    }

    let left_pos = button_center(&out, "Move brush reticle left").expect("reticle left button");
    let mut action = StudioAction::None;
    let _ = run_frame(&ctx, screen, click_events(left_pos), |c| {
        action = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout).0;
    });
    assert!(matches!(action, StudioAction::MoveBrushReticle(-1, 0)));

    let apply_pos = button_center(&out, "Apply brush pulse").expect("apply brush button");
    let _ = run_frame(&ctx, screen, click_events(apply_pos), |c| {
        action = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout).0;
    });
    assert!(matches!(action, StudioAction::ApplyBrushOnce));

    let hold_pos = button_center(&out, "Hold brush").expect("hold brush button");
    let _ = run_frame(&ctx, screen, click_events(hold_pos), |c| {
        action = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout).0;
    });
    assert!(matches!(action, StudioAction::ToggleBrushLatch));

    let center_pos = button_center(&out, "Center brush reticle").expect("center reticle button");
    let _ = run_frame(&ctx, screen, click_events(center_pos), |c| {
        action = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout).0;
    });
    assert!(matches!(action, StudioAction::CenterBrushReticle));

    // Switch to Spawn: Spawn button dispatches ApplyBrushOnce and Hold brush is omitted.
    state.tool.active_tool = InteractiveTool::Spawn;
    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
    });
    let spawn_out = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout);
    });
    assert!(button_center(&spawn_out, "Hold brush").is_none());
    let spawn_pos =
        button_center(&spawn_out, "Spawn particle at reticle").expect("spawn reticle button");
    let _ = run_frame(&ctx, screen, click_events(spawn_pos), |c| {
        action = show_tool_rail(c, &mut state.tool, &state.chrome, &state.sim, &layout).0;
    });
    assert!(matches!(action, StudioAction::ApplyBrushOnce));
}

#[test]
fn status_bar_shows_visible_over_total_only_when_filtered() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = test_screen();
    let state = test_state(UiLang::En);
    let layout = test_layout(&state, screen);

    let unfiltered = Telemetry {
        step: 10,
        time: 0.5,
        count: 100,
        visible_count: None,
        temperature: Some(1.0),
        energy_drift: None,
        timeline: TimelineInfo::default(),
    };
    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_status_bar(c, &state, &layout, unfiltered);
    });
    let out_unfiltered = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_status_bar(c, &state, &layout, unfiltered);
    });
    let up_unfiltered = out_unfiltered
        .platform_output
        .accesskit_update
        .expect("unfiltered update");
    assert!(
        !up_unfiltered.nodes.iter().any(|(_, n)| {
            n.value()
                .or_else(|| n.label())
                .is_some_and(|t| t.contains("/ 100"))
        }),
        "unfiltered status bar must not show `visible / total`"
    );

    let filtered = Telemetry {
        visible_count: Some(25),
        ..unfiltered
    };
    let _ = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_status_bar(c, &state, &layout, filtered);
    });
    let out_filtered = run_frame(&ctx, screen, vec![], |c| {
        let _ = show_status_bar(c, &state, &layout, filtered);
    });
    let up_filtered = out_filtered
        .platform_output
        .accesskit_update
        .expect("filtered update");
    assert!(
        up_filtered.nodes.iter().any(|(_, n)| {
            n.value()
                .or_else(|| n.label())
                .is_some_and(|t| t.contains("25 / 100"))
        }),
        "filtered status bar must show `25 / 100`"
    );
}
