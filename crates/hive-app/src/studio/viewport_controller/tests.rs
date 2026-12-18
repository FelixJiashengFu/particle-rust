use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Vec2};
use hive_gpu::{BrushMode, BrushState};

use super::gestures::{handle_viewport_gestures, CameraDrag, ViewportMotion};
use super::*;
use crate::app_state::InteractiveTool;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;

fn wheel(unit: MouseWheelUnit, source: MouseWheelSource, delta: Vec2) -> Event {
    Event::MouseWheel {
        unit,
        delta,
        source,
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::NONE,
    }
}

#[test]
fn native_gestures_only_move_the_uncovered_viewport() {
    use crate::ui::i18n::UiLang;
    use egui::{pos2, vec2, Area, Context, Pos2, RawInput, Rect, Sense};

    let ctx = Context::default();
    let size = vec2(640.0, 480.0);
    let screen = Rect::from_min_size(Pos2::ZERO, size);
    let mut state = StudioState::from_yaml(
        hive_core::builtin_presets()[0].yaml,
        None,
        None,
        1,
        UiLang::En,
    )
    .unwrap();
    state.tool.active_tool = InteractiveTool::Attract;
    state.runtime.follow_selected = true;
    let mut camera = CameraController::new([50.0, 50.0, 0.0], false);
    let mut viewport = ViewportController::new(None, 1.0);
    let mut frame =
        |events, modal: bool, camera: &mut CameraController, state: &mut StudioState| {
            let input = RawInput {
                events,
                screen_rect: Some(screen),
                ..Default::default()
            };
            let mut accepts_input = false;
            let mut output = ctx.run_ui(input, |ui| {
                Area::new(egui::Id::unique("controls"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(pos2(20.0, 20.0))
                    .show(ui.ctx(), |panel| {
                        panel.allocate_exact_size(vec2(200.0, 200.0), Sense::click_and_drag());
                    });
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    if let Some(response) = viewport.input_response(ui, modal) {
                        accepts_input = true;
                        handle_viewport_gestures(
                            &response,
                            camera,
                            &mut state.runtime,
                            &mut state.tool,
                            size,
                        );
                    }
                });
            });
            output.textures_delta.clear();
            accepts_input
        };
    let covered = Event::PointerMoved(pos2(50.0, 50.0));
    frame(vec![covered.clone()], false, &mut camera, &mut state);
    frame(vec![covered.clone()], false, &mut camera, &mut state);
    let before = camera.camera;
    let radius = state.tool.brush_radius;
    let pan = wheel(
        MouseWheelUnit::Point,
        MouseWheelSource::Trackpad,
        vec2(12.0, -7.0),
    );
    frame(
        vec![covered, Event::Zoom(2.0), Event::Rotate(0.3), pan.clone()],
        false,
        &mut camera,
        &mut state,
    );
    assert_eq!(camera.camera, before);

    let free = Event::PointerMoved(pos2(400.0, 300.0));
    let button = |pressed| Event::PointerButton {
        pos: pos2(400.0, 300.0),
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    // The pointer is outside the card. A modal still owns the entire window,
    // including a held drag and release after it closes.
    assert!(!frame(
        vec![
            free.clone(),
            button(true),
            Event::Zoom(2.0),
            Event::Rotate(0.3),
            pan.clone()
        ],
        true,
        &mut camera,
        &mut state
    ));
    assert!(!frame(
        vec![Event::PointerMoved(pos2(425.0, 300.0))],
        false,
        &mut camera,
        &mut state
    ));
    assert!(!frame(vec![button(false)], false, &mut camera, &mut state));
    assert_eq!(camera.camera, before);

    frame(vec![free.clone()], false, &mut camera, &mut state);
    frame(
        vec![free, Event::Zoom(2.0), Event::Rotate(0.3), pan],
        false,
        &mut camera,
        &mut state,
    );
    let mut expected = before;
    expected.zoom(0.5);
    expected.roll = 0.3;
    expected.pan_screen(12.0 / size.x, -7.0 / size.y, size.x / size.y);
    assert_eq!(camera.camera, expected);
    assert!(!state.runtime.follow_selected);
    assert_eq!(state.tool.brush_radius, radius);
}

#[test]
fn wheel_and_drag_keep_brush_and_camera_controls_distinct() {
    let scroll = egui::vec2(0.0, 1.0);
    let wheel_tick = wheel(MouseWheelUnit::Line, MouseWheelSource::Unknown, scroll);
    assert!(
        matches!(ViewportMotion::from_gesture(&wheel_tick, 500.0, true), Some(ViewportMotion::ResizeBrush(f)) if f < 1.0)
    );
    assert!(
        matches!(ViewportMotion::from_gesture(&wheel_tick, 500.0, false), Some(ViewportMotion::Zoom(f)) if f < 1.0)
    );
    assert_eq!(
        ViewportMotion::from_gesture(
            &wheel(MouseWheelUnit::Point, MouseWheelSource::Unknown, scroll),
            500.0,
            false
        ),
        Some(ViewportMotion::Pan(scroll))
    );

    let primary = PointerButton::Primary;
    let orbit = InteractiveTool::Orbit;
    let brush = InteractiveTool::Spawn;
    assert_eq!(
        CameraDrag::from_button(primary, orbit, true, None),
        Some(CameraDrag::Orbit)
    );
    assert_eq!(
        CameraDrag::from_button(primary, orbit, false, None),
        Some(CameraDrag::Pan)
    );
    assert_eq!(CameraDrag::from_button(primary, brush, true, None), None);
    assert_eq!(
        CameraDrag::from_button(PointerButton::Secondary, brush, true, None),
        Some(CameraDrag::Orbit)
    );
    assert_eq!(
        CameraDrag::from_button(PointerButton::Middle, brush, true, None),
        Some(CameraDrag::Pan)
    );
    for (modifiers, mode) in [
        (Modifiers::SHIFT, CameraDrag::Pan),
        (Modifiers::ALT, CameraDrag::Zoom),
        (Modifiers::SHIFT | Modifiers::ALT, CameraDrag::Roll),
    ] {
        let drag = CameraDrag::from_modifiers(modifiers);
        assert_eq!(
            CameraDrag::from_button(primary, brush, false, drag),
            Some(mode)
        );
    }
}

#[test]
fn build_visual_options_preserves_cluster_and_scalar_filters_across_all_color_modes() {
    use crate::choices::ColorModeChoice;
    use crate::ui::i18n::UiLang;
    use hive_gpu::{ColorMode, ScalarFilterMode};

    let mut state = StudioState::from_yaml(
        hive_core::builtin_presets()[0].yaml,
        None,
        None,
        1,
        UiLang::En,
    )
    .unwrap();
    state.filters.range_lock = false;
    state.filters.hide_cluster_noise = true;
    state.filters.isolate_cluster_id = Some(3);
    state.filters.scalar_filter_mode = ScalarFilterMode::Hide;
    state.filters.scalar_filter_metric = ColorModeChoice::Energy;
    state.filters.scalar_filter_min = -4.0;
    state.filters.scalar_filter_max = 1.25;
    state.filters.species_visibility_mask = 0b101;

    let viewport = ViewportController::new(None, 1.0);
    for mode in ColorModeChoice::ALL {
        state.visuals.color_mode = mode;
        let vis = viewport.build_visual_options(&state, None, None);
        assert_eq!(vis.color_mode, mode.to_gpu());
        assert_eq!(vis.species_visibility_mask, 0b101);
        assert!(vis.hide_cluster_noise, "mode={mode:?}");
        assert_eq!(vis.isolate_cluster_id, Some(3), "mode={mode:?}");
        assert_eq!(
            vis.scalar_filter_mode,
            ScalarFilterMode::Hide,
            "mode={mode:?}"
        );
        assert_eq!(
            vis.scalar_filter_metric,
            ColorMode::PotentialEnergy,
            "mode={mode:?}"
        );
        assert_eq!(vis.scalar_filter_min, -4.0, "mode={mode:?}");
        assert_eq!(vis.scalar_filter_max, 1.25, "mode={mode:?}");
    }
}

#[test]
fn resolve_plot_brush_maps_cluster_sizes_to_contiguous_cid_range() {
    use crate::app_state::ActivePlotBrush;
    use hive_gpu::PlotBrushMode;

    let cl = hive_analytics::ClusterResult {
        sparse_assignments: None,
        assignments_by_orig_id: vec![],
        sizes: vec![50, 50, 20, 12, 12, 5, 3],
        num_clusters: 7,
        noise_count: 0,
        size_histogram: vec![(3, 1), (5, 1), (12, 2), (20, 1), (50, 2)],
        mean_size: 21.7,
        largest_cluster: 50,
    };
    assert_eq!(
        resolve_plot_brush(
            Some(ActivePlotBrush::ClusterSize {
                min_size: 11.5,
                max_size: 12.5,
            }),
            Some(&cl),
        ),
        (PlotBrushMode::ClusterIdRange, 3.0, 4.0)
    );
    assert_eq!(
        resolve_plot_brush(
            Some(ActivePlotBrush::ClusterSize {
                min_size: 10.0,
                max_size: 25.0,
            }),
            Some(&cl),
        ),
        (PlotBrushMode::ClusterIdRange, 2.0, 4.0)
    );
    // Empty size range returns inverted bounds so all particles dim cleanly.
    assert_eq!(
        resolve_plot_brush(
            Some(ActivePlotBrush::ClusterSize {
                min_size: 30.0,
                max_size: 40.0,
            }),
            Some(&cl),
        ),
        (PlotBrushMode::ClusterIdRange, 1.0, 0.0)
    );
    assert_eq!(
        resolve_plot_brush(Some(ActivePlotBrush::Velocity { min: 2.5, max: 1.0 }), None,),
        (PlotBrushMode::Speed, 1.0, 2.5)
    );
    assert_eq!(
        resolve_plot_brush(
            Some(ActivePlotBrush::Density {
                axis: 2,
                min: 10.0,
                max: 20.0,
            }),
            None,
        ),
        (PlotBrushMode::PosZ, 10.0, 20.0)
    );
}

#[test]
fn species_visibility_toggle_and_isolate_roundtrip() {
    let mut vis = crate::app_state::VisualFilterState::default();
    assert!(!vis.any_species_hidden(3));
    vis.toggle_species(1);
    assert!(vis.is_species_visible(0));
    assert!(!vis.is_species_visible(1));
    assert!(vis.is_species_visible(2));
    assert!(vis.any_species_hidden(3));

    // Alt-click isolate species 2
    vis.isolate_species(2, 3);
    assert!(!vis.is_species_visible(0));
    assert!(!vis.is_species_visible(1));
    assert!(vis.is_species_visible(2));

    // Alt-click species 2 again restores all
    vis.isolate_species(2, 3);
    assert!(!vis.any_species_hidden(3));
}

#[test]
fn brush_reticle_previews_spawns_and_latches_without_pointer_hover() {
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;
    use egui::{pos2, vec2, Context, Pos2, RawInput, Rect};
    use hive_gpu::GpuStatsOut;

    let ctx = Context::default();
    let size = vec2(640.0, 480.0);
    let screen = Rect::from_min_size(Pos2::ZERO, size);
    let preset_3d = hive_core::find_preset("06_stillinger_weber_3d").unwrap();
    let mut state =
        StudioState::from_yaml(preset_3d.yaml, None, None, 1, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
    let sim = MockSimBackend::new(snap.clone());
    let box_arr = state.sim.effective_config().simulation.size.as_array(true);
    let mut camera = CameraController::new(box_arr, true);
    let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    let mut viewport = ViewportController::new(None, 1.0);
    let expected_hit = camera
        .camera
        .brush_plane_hit([0.65, 0.35], size.x / size.y, true)
        .expect("brush plane hit");

    let mut run_interact = |events: Vec<Event>, state: &mut StudioState| {
        let input = RawInput {
            events,
            screen_rect: Some(screen),
            ..Default::default()
        };
        let mut result = (None, BrushState::default());
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                if let Some(resp) = viewport.input_response(ui, false) {
                    result = viewport.interact(&resp, state, &sim, &mut camera, &mut analytics);
                }
            });
        });
        out.textures_delta.clear();
        result
    };

    // All six brush tools render BrushPreview at brush_cursor_uv with no pointer events.
    state.tool.brush_cursor_uv = [0.65, 0.35];
    for tool in [
        InteractiveTool::Attract,
        InteractiveTool::Repel,
        InteractiveTool::Vortex,
        InteractiveTool::Heat,
        InteractiveTool::Freeze,
        InteractiveTool::Spawn,
    ] {
        state.tool.active_tool = tool;
        let (preview, active) = run_interact(vec![], &mut state);
        let preview = preview.expect("BrushPreview should render without hover");
        assert!(preview.active);
        for k in 0..3 {
            assert!((preview.position[k] - expected_hit[k]).abs() < 1e-3);
        }
        assert_eq!(active.mode, BrushMode::Off);
    }

    // Stationary pointer over the viewport does not overwrite a keyboard reticle nudge.
    state.tool.active_tool = InteractiveTool::Attract;
    let _ = run_interact(vec![Event::PointerMoved(pos2(100.0, 100.0))], &mut state);
    assert!((state.tool.brush_cursor_uv[0] - 100.0 / 640.0).abs() < 1e-3);
    // Simulate keyboard nudge while pointer stays stationary.
    state.tool.brush_cursor_uv = [0.75, 0.25];
    let _ = run_interact(vec![], &mut state);
    assert_eq!(state.tool.brush_cursor_uv, [0.75, 0.25]);

    // Force brush single pulse activates BrushState and counts down to Off.
    state.tool.brush_pulse_frames = 2;
    let (_, b1) = run_interact(vec![], &mut state);
    assert_eq!(b1.mode, BrushMode::Attract);
    assert_eq!(state.tool.brush_pulse_frames, 1);
    let (_, b2) = run_interact(vec![], &mut state);
    assert_eq!(b2.mode, BrushMode::Attract);
    assert_eq!(state.tool.brush_pulse_frames, 0);
    let (_, b3) = run_interact(vec![], &mut state);
    assert_eq!(b3.mode, BrushMode::Off);

    // Latched force brush stays active across frames until cleared.
    state.tool.brush_latched = true;
    let (_, bl1) = run_interact(vec![], &mut state);
    assert_eq!(bl1.mode, BrushMode::Attract);
    let (_, bl2) = run_interact(vec![], &mut state);
    assert_eq!(bl2.mode, BrushMode::Attract);
    state.tool.clear_brush_actuation();
    let (_, bl3) = run_interact(vec![], &mut state);
    assert_eq!(bl3.mode, BrushMode::Off);

    // Spawn tool spawns a single particle at the reticle when pulsed, without hover.
    state.tool.active_tool = InteractiveTool::Spawn;
    state.tool.brush_cursor_uv = [0.5, 0.5];
    state.tool.brush_pulse_frames = 1;
    let (_, b_spawn) = run_interact(vec![], &mut state);
    assert_eq!(b_spawn.mode, BrushMode::Off);
    assert_eq!(state.tool.brush_pulse_frames, 0);
    assert_eq!(sim.spawn_positions().len(), 1);
    // Next frame without pulse does not spawn again.
    let _ = run_interact(vec![], &mut state);
    assert_eq!(sim.spawn_positions().len(), 1);
}
