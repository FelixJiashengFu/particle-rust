use hive_gpu::ScalarFilterMode;

use super::filters::active_filter_count;
use super::*;
use crate::app_state::StudioState;
use crate::ui::test_support::click_events;

fn test_state() -> StudioState {
    let yaml = r#"
simulation:
  size: { width: 20, height: 20, depth: 20 }
  threeDimensions: true
particles:
  Host:
    count: 10
    mass: 1.0
    radius: 0.5
  Guest:
    count: 10
    mass: 1.0
    radius: 0.5
"#;
    StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap()
}

fn run_visuals_frame(
    ctx: &egui::Context,
    state: &mut StudioState,
    legend: LegendRange,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(420.0, 900.0),
        )),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            show_visuals_tab(
                ui,
                &mut state.visuals,
                &mut state.filters,
                &mut state.chrome,
                &mut state.timing,
                VisualsTabCtx {
                    sim: &state.sim,
                    legend,
                    clusters: None,
                    selection: SelectionCounts::default(),
                },
            );
        });
    });
    out.textures_delta.clear();
    out
}

fn find_node_center(out: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
    let update = out.platform_output.accesskit_update.as_ref()?;
    let ppp = out.pixels_per_point;
    for (_, node) in &update.nodes {
        if node.label().is_some_and(|l| l == label) {
            if let Some(b) = node.bounds() {
                return Some(egui::pos2(
                    ((b.x0 + b.x1) * 0.5) as f32 / ppp,
                    ((b.y0 + b.y1) * 0.5) as f32 / ppp,
                ));
            }
        }
    }
    None
}

#[test]
fn headless_locking_color_range_captures_auto_bounds_and_clamps_inversion() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut state = test_state();
    assert!(!state.filters.range_lock);

    let _ = run_visuals_frame(&ctx, &mut state, LegendRange::Auto(0.25, 4.75), vec![]);
    let out = run_visuals_frame(&ctx, &mut state, LegendRange::Auto(0.25, 4.75), vec![]);
    let lock_pos =
        find_node_center(&out, "Lock the color range").expect("Lock the color range checkbox");

    let _ = run_visuals_frame(
        &ctx,
        &mut state,
        LegendRange::Auto(0.25, 4.75),
        click_events(lock_pos),
    );
    assert!(state.filters.range_lock);
    assert!((state.filters.range_min - 0.25).abs() < 1e-6);
    assert!((state.filters.range_max - 4.75).abs() < 1e-6);

    // Inverted bounds are automatically repaired on the next frame.
    state.filters.range_min = 5.0;
    state.filters.range_max = 2.0;
    let _ = run_visuals_frame(&ctx, &mut state, LegendRange::Locked(5.0, 2.0), vec![]);
    assert!(state.filters.range_max > state.filters.range_min);
}

#[test]
fn headless_visuals_tab_renders_all_legend_variants() {
    let ctx = egui::Context::default();
    let mut state = test_state();
    state.visuals.show_bonds = true;
    state.visuals.show_trails = true;
    state.chrome.auto_rotate = true;

    for legend in [
        LegendRange::Species,
        LegendRange::Discrete,
        LegendRange::Auto(0.0, 10.0),
        LegendRange::Locked(1.0, 5.0),
        LegendRange::Unknown,
    ] {
        let out = run_visuals_frame(&ctx, &mut state, legend, vec![]);
        assert!(!out.shapes.is_empty());
    }
}

#[test]
fn visuals_combo_boxes_and_sliders_link_accesskit_labels() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut out = ctx.run_ui(Default::default(), |ui| {
        show_visuals_tab(
            ui,
            &mut state.visuals,
            &mut state.filters,
            &mut state.chrome,
            &mut state.timing,
            VisualsTabCtx {
                sim: &state.sim,
                legend: LegendRange::Auto(0.0, 1.0),
                clusters: None,
                selection: SelectionCounts::default(),
            },
        );
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let label_for = |node: &egui::accesskit::Node| -> Option<String> {
        node.labelled_by().iter().find_map(|id| {
            update
                .nodes
                .iter()
                .find(|(nid, _)| nid == id)
                .and_then(|(_, l)| l.value().or_else(|| l.label()))
                .map(ToOwned::to_owned)
        })
    };

    let combo_labels: Vec<String> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .filter_map(|(_, n)| label_for(n))
        .collect();
    for expected in ["Color mode", "Colormap"] {
        assert!(
            combo_labels.iter().any(|l| l == expected),
            "missing ComboBox label `{expected}` in {combo_labels:?}"
        );
    }

    let slider_labels: Vec<String> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::Slider)
        .filter_map(|(_, n)| label_for(n))
        .collect();
    for expected in [
        "Sphere scale",
        "Ambient light",
        "Distance fog",
        "Target FPS",
    ] {
        assert!(
            slider_labels.iter().any(|l| l == expected),
            "missing Slider label `{expected}` in {slider_labels:?}"
        );
    }
}

#[test]
fn visuals_drag_values_and_sliders_expose_accesskit_names_in_all_locales() {
    for lang in UiLang::ALL {
        let preset = &hive_core::builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
        state.filters.isolate_cluster_id = Some(2);
        state.filters.scalar_filter_mode = ScalarFilterMode::Hide;
        state.filters.range_lock = true;
        state.filters.range_min = 1.0;
        state.filters.range_max = 5.0;

        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        // 1. Discrete mode -> isolate_cluster_id DragValue
        let mut out_disc = ctx.run_ui(Default::default(), |ui| {
            show_visuals_tab(
                ui,
                &mut state.visuals,
                &mut state.filters,
                &mut state.chrome,
                &mut state.timing,
                VisualsTabCtx {
                    sim: &state.sim,
                    legend: LegendRange::Discrete,
                    clusters: None,
                    selection: SelectionCounts::default(),
                },
            );
        });
        out_disc.textures_delta.clear();
        let update_disc = out_disc
            .platform_output
            .accesskit_update
            .expect("discrete accesskit update");
        let expected_iso = format!("{} #", lang.tr(Msg::IsolateCluster));
        let spin_names_disc: Vec<Option<String>> = update_disc
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::SpinButton)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update_disc, n))
            .collect();
        assert!(
            spin_names_disc.contains(&Some(expected_iso.clone())),
            "{lang:?}: missing isolate_cluster_id label `{expected_iso}` in {spin_names_disc:?}"
        );
        assert!(
            spin_names_disc.iter().all(|n| n.is_some()),
            "{lang:?}: unlabeled SpinButton in Discrete mode: {spin_names_disc:?}"
        );

        // 2. Locked range mode -> range_min & range_max DragValues + all Sliders
        let mut out_locked = ctx.run_ui(Default::default(), |ui| {
            show_visuals_tab(
                ui,
                &mut state.visuals,
                &mut state.filters,
                &mut state.chrome,
                &mut state.timing,
                VisualsTabCtx {
                    sim: &state.sim,
                    legend: LegendRange::Locked(1.0, 5.0),
                    clusters: None,
                    selection: SelectionCounts::default(),
                },
            );
        });
        out_locked.textures_delta.clear();
        let update_locked = out_locked
            .platform_output
            .accesskit_update
            .expect("locked accesskit update");
        let spin_names_locked: Vec<Option<String>> = update_locked
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::SpinButton)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update_locked, n))
            .collect();
        for expected in [lang.tr(Msg::StatMin), lang.tr(Msg::StatMax)] {
            assert!(
                spin_names_locked.contains(&Some(expected.to_string())),
                "{lang:?}: missing locked range DragValue `{expected}` in {spin_names_locked:?}"
            );
        }
        assert!(
            spin_names_locked.iter().all(|n| n.is_some()),
            "{lang:?}: unlabeled SpinButton in Locked mode: {spin_names_locked:?}"
        );
        for (_, node) in update_locked
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Slider)
        {
            assert!(
                crate::ui::theme::accesskit_resolved_name(&update_locked, node).is_some(),
                "{lang:?}: unlabeled Slider in visuals_tab"
            );
        }
    }
}

#[test]
fn headless_filters_render_in_type_cluster_and_scalar_modes_including_range_lock() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    for (mode, legend, range_lock) in [
        (ColorModeChoice::Type, LegendRange::Species, false),
        (ColorModeChoice::Type, LegendRange::Species, true),
        (ColorModeChoice::Cluster, LegendRange::Discrete, false),
        (ColorModeChoice::Cluster, LegendRange::Discrete, true),
        (ColorModeChoice::Speed, LegendRange::Auto(0.0, 5.0), false),
        (ColorModeChoice::Speed, LegendRange::Locked(1.0, 4.0), true),
    ] {
        let mut state = test_state();
        state.visuals.color_mode = mode;
        state.filters.range_lock = range_lock;
        state.filters.scalar_filter_mode = ScalarFilterMode::Hide;
        let _ = run_visuals_frame(&ctx, &mut state, legend, vec![]);
        let out = run_visuals_frame(&ctx, &mut state, legend, vec![]);

        for expected in [
            "Host",
            "Guest",
            "Hide noise",
            "Isolate cluster",
            "Filter outside range",
        ] {
            assert!(
                find_node_center(&out, expected).is_some(),
                "missing `{expected}` in mode={mode:?} legend={legend:?} range_lock={range_lock}"
            );
        }
    }
}

#[test]
fn active_filter_count_includes_slab_and_reset_all_clears_slab() {
    let mut state = test_state();
    assert_eq!(active_filter_count(&state.sim, &state.filters), 0);

    state.filters.slab_enabled[0] = true;
    assert_eq!(active_filter_count(&state.sim, &state.filters), 1);
    state.filters.slab_enabled[1] = true;
    assert_eq!(active_filter_count(&state.sim, &state.filters), 2);

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let counts = SelectionCounts {
        visible: 42,
        brushed: 42,
        selected: 42,
        total: 100,
    };
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(360.0, 1200.0),
            )),
            ..Default::default()
        },
        |ui| {
            show_visuals_tab(
                ui,
                &mut state.visuals,
                &mut state.filters,
                &mut state.chrome,
                &mut state.timing,
                VisualsTabCtx {
                    sim: &state.sim,
                    legend: LegendRange::Auto(0.0, 5.0),
                    clusters: None,
                    selection: counts,
                },
            );
        },
    );
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    let has_count = update.nodes.iter().any(|(_, n)| {
        n.value()
            .or_else(|| n.label())
            .is_some_and(|t| t.contains("42 / 100"))
    });
    assert!(
        has_count,
        "expected matched count `42 / 100` in visuals tab"
    );
}

#[test]
fn motion_trails_cap_notice_and_disabled_slider_when_over_max_particles() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let assert_cap_state = |lang: UiLang, total: usize, expect_over: bool| {
        let mut state = test_state();
        state.chrome.lang = lang;
        state.visuals.show_trails = true;
        let counts = SelectionCounts {
            visible: total,
            brushed: total,
            selected: total,
            total,
        };
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(420.0, 1200.0),
                )),
                ..Default::default()
            },
            |ui| {
                show_visuals_tab(
                    ui,
                    &mut state.visuals,
                    &mut state.filters,
                    &mut state.chrome,
                    &mut state.timing,
                    VisualsTabCtx {
                        sim: &state.sim,
                        legend: LegendRange::Species,
                        clusters: None,
                        selection: counts,
                    },
                );
            },
        );
        out.textures_delta.clear();
        let update = out.platform_output.accesskit_update.expect("accesskit");
        let notice = lang.tr(Msg::MotionTrailsParticleCapNotice);
        let has_notice = update.nodes.iter().any(|(_, n)| {
            n.value()
                .or_else(|| n.label())
                .is_some_and(|t| t.contains(notice))
        });
        assert_eq!(has_notice, expect_over, "{lang:?}: cap notice mismatch");
        let slider_label = lang.tr(Msg::TrailLength);
        let slider = update
            .nodes
            .iter()
            .find(|(_, n)| {
                n.role() == egui::Role::Slider
                    && crate::ui::theme::accesskit_resolved_name(&update, n).as_deref()
                        == Some(slider_label)
            })
            .map(|(_, n)| n)
            .expect("Trail Length slider");
        assert_eq!(
            slider.is_disabled(),
            expect_over,
            "{lang:?}: slider disabled mismatch"
        );
    };
    for lang in UiLang::ALL {
        assert_cap_state(lang, MAX_TRAIL_PARTICLES as usize + 1, true);
        assert_cap_state(lang, MAX_TRAIL_PARTICLES as usize, false);
    }
}
