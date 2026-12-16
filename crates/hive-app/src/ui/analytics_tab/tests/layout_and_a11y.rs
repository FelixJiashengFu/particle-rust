#[allow(unused_imports)]
use super::*;

#[test]
fn headless_analytics_plotting_sections_render_all_plots_and_buffers() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    state.analytics_sim.rdf_show_pairs = true;
    state.analytics_sim.active_brush = Some(ActivePlotBrush::Velocity { min: 0.5, max: 2.0 });
    let mut cache = populated_analytics_cache();

    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(420.0, 2200.0));
    let mut action = AnalyticsAction::None;
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            action = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                crate::studio::SelectionCounts::default(),
            );
        },
    );
    out.textures_delta.clear();

    assert_eq!(action, AnalyticsAction::None);
    assert_eq!(cache.plot_buffers.get(("thermo", 0)).len(), 32);
    assert_eq!(cache.plot_buffers.get(("rdf_total", 0)).len(), 6);
    assert_eq!(cache.plot_buffers.get(("rdf_pair", 0)).len(), 6);
}

#[test]
fn headless_density_axis_mismatch_clears_stale_brush_and_heavy_notice_renders() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    state.analytics_sim.density_axis = 1;
    state.analytics_sim.materials.axis = 1;
    state.analytics_sim.active_brush = Some(ActivePlotBrush::Density {
        axis: 0,
        min: 1.0,
        max: 5.0,
    });
    let mut cache = populated_analytics_cache();
    cache.n_particles = HEAVY_ANALYTICS_LIMIT + 1;

    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(420.0, 2200.0));
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                crate::studio::SelectionCounts::default(),
            );
        },
    );
    out.textures_delta.clear();
    assert!(
        state.analytics_sim.active_brush.is_none(),
        "stale density brush from another axis should clear on render"
    );
}

#[test]
fn dbscan_species_combo_links_accesskit_label() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let cache = AnalyticsCache::default();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut action = AnalyticsAction::None;
    let mut out = ctx.run_ui(Default::default(), |ui| {
        clusters_section(
            ui,
            &mut state.analytics_sim,
            &state.sim,
            state.chrome.lang,
            &cache,
            crate::studio::SelectionCounts::default(),
            &mut action,
        );
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let combo_labels: Vec<String> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .filter_map(|(_, n)| {
            n.labelled_by().iter().find_map(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, l)| l.value().or_else(|| l.label()))
                    .map(ToOwned::to_owned)
            })
        })
        .collect();
    assert_eq!(combo_labels, vec!["Species".to_string()]);
}

#[test]
fn analytics_sliders_link_accesskit_labels_in_all_locales() {
    for lang in UiLang::ALL {
        let preset = &hive_core::builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
        let mut cache = populated_analytics_cache();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(480.0, 3600.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                crate::studio::SelectionCounts::default(),
            );
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let slider_names: Vec<Option<String>> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Slider)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
            .collect();

        assert!(
            slider_names.len() >= 8,
            "{lang:?}: expected at least 8 analytics sliders, got {}: {slider_names:?}",
            slider_names.len()
        );
        assert!(
            slider_names.iter().all(|n| n.is_some()),
            "{lang:?}: unlabeled Slider in analytics_tab: {slider_names:?}"
        );

        let resolved: Vec<&str> = slider_names.iter().filter_map(|n| n.as_deref()).collect();
        for msg in [
            Msg::ClusterRadius,
            Msg::MinPoints,
            Msg::Bins,
            Msg::CutoffRadius,
            Msg::FitSkipsFirst,
            Msg::StatisticsDiscardFirst,
            Msg::SlabsUnit,
        ] {
            let expected = lang.tr(msg);
            assert!(
                resolved.contains(&expected),
                "{lang:?}: missing analytics slider label `{expected}` in {resolved:?}"
            );
        }
        // Bins appears twice (velocity + RDF).
        let bins_count = resolved
            .iter()
            .filter(|&&n| n == lang.tr(Msg::Bins))
            .count();
        assert!(
            bins_count >= 2,
            "{lang:?}: expected at least 2 Bins sliders, got {bins_count} in {resolved:?}"
        );
    }
}

#[test]
fn analytics_content_stays_inside_narrow_viewports_in_all_languages() {
    for lang in UiLang::ALL {
        for width in [260.0, 280.0, 320.0, 420.0] {
            let preset = hive_core::find_preset("18_oled_host_guest").unwrap();
            let mut state =
                StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap();
            let mut cache = populated_analytics_cache();
            let snapshot =
                hive_core::CpuSimulation::new(state.sim.effective_config(), 42).snapshot();
            cache.materials = Some(
                hive_analytics::materials_morphology(&snapshot, state.analytics_sim.materials)
                    .unwrap(),
            );
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let mut csv_buttons = 0;
            for _ in 0..3 {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, 2400.0),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        show_analytics_tab(
                            ui,
                            &mut state.analytics,
                            &mut state.analytics_sim,
                            &state.sim,
                            &mut state.chrome,
                            &mut cache,
                            crate::studio::SelectionCounts::default(),
                        );
                    },
                );
                if let Some(update) = &out.platform_output.accesskit_update {
                    for (_, node) in &update.nodes {
                        if node.role() == egui::Role::Button
                            && node.label().is_some_and(|l| {
                                l.starts_with(lang.tr(crate::ui::i18n::Msg::SaveCsv))
                            })
                        {
                            csv_buttons += 1;
                            let bounds = node.bounds().expect("CSV action bounds");
                            assert!(
                                bounds.x0 >= 0.0 && bounds.x1 <= width as f64 + 1.0,
                                "CSV clipped: {bounds:?} at {width}"
                            );
                        }
                    }
                }
                let (content, viewport) = ctx.data(|data| {
                    data.get_temp::<(egui::Rect, egui::Rect)>(egui::Id::unique(
                        "analytics_layout_bounds",
                    ))
                    .unwrap()
                });
                assert!(
                    content.width() <= viewport.width() + 1.0,
                    "{lang:?}/{width}: content {content:?} exceeds viewport {viewport:?}"
                );
                out.textures_delta.clear();
            }
            assert!(
                csv_buttons >= 2,
                "CSV controls must be exposed for layout checks"
            );
        }
    }
}

#[test]
fn thermo_plot_click_emits_seek_time_and_drag_is_ignored() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let mut cache = populated_analytics_cache();
    cache.active_sim_time = Some(2.5);
    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(420.0, 900.0));

    let run = |events: Vec<egui::Event>,
               state: &mut StudioState,
               cache: &mut AnalyticsCache|
     -> (AnalyticsAction, egui::Rect) {
        let mut action = AnalyticsAction::None;
        let mut plot_rect = egui::Rect::NOTHING;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                let start_y = ui.cursor().top();
                action = show_analytics_tab(
                    ui,
                    &mut state.analytics,
                    &mut state.analytics_sim,
                    &state.sim,
                    &mut state.chrome,
                    cache,
                    crate::studio::SelectionCounts::default(),
                );
                // The thermo plot sits near the top of the Analytics tab.
                plot_rect = egui::Rect::from_min_max(
                    egui::pos2(20.0, start_y + 150.0),
                    egui::pos2(380.0, start_y + 260.0),
                );
            },
        );
        out.textures_delta.clear();
        (action, plot_rect)
    };

    // Warm up plot layout bounds.
    let (_, plot_rect) = run(vec![], &mut state, &mut cache);
    let _ = run(vec![], &mut state, &mut cache);

    // Primary click inside thermo_plot emits SeekTime with a finite time.
    let click_pos = plot_rect.center();
    let _ = run(
        vec![egui::Event::PointerMoved(click_pos)],
        &mut state,
        &mut cache,
    );
    let _ = run(
        vec![egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    let (click_action, _) = run(
        vec![egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    assert!(
        matches!(click_action, AnalyticsAction::SeekTime(t) if t.is_finite()),
        "expected SeekTime on plot primary click, got {click_action:?}"
    );

    // Dragging across thermo_plot (pan gesture) must not emit SeekTime.
    let drag_start = plot_rect.center() - egui::vec2(40.0, 0.0);
    let drag_end = plot_rect.center() + egui::vec2(40.0, 0.0);
    let _ = run(
        vec![egui::Event::PointerMoved(drag_start)],
        &mut state,
        &mut cache,
    );
    let _ = run(
        vec![egui::Event::PointerButton {
            pos: drag_start,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    let _ = run(
        vec![egui::Event::PointerMoved(drag_end)],
        &mut state,
        &mut cache,
    );
    let (drag_action, _) = run(
        vec![egui::Event::PointerButton {
            pos: drag_end,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    assert_eq!(
        drag_action,
        AnalyticsAction::None,
        "dragging to pan must not trigger SeekTime"
    );
}

#[test]
fn csv_export_buttons_meet_24px_target_size_and_unique_accesskit_labels_in_all_languages() {
    use std::collections::HashSet;

    let preset = &hive_core::builtin_presets()[0];
    for lang in UiLang::ALL {
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("valid preset");
        let mut cache = AnalyticsCache::new();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::ui::theme::install_fonts(&ctx, Default::default());
        crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());

        let mut last_update = None;
        for _ in 0..2 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(320.0, 4000.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    show_analytics_tab(
                        ui,
                        &mut state.analytics,
                        &mut state.analytics_sim,
                        &state.sim,
                        &mut state.chrome,
                        &mut cache,
                        crate::studio::SelectionCounts::default(),
                    );
                },
            );
            last_update = out.platform_output.accesskit_update.take();
            out.textures_delta.clear();
        }

        let update = last_update.expect("accesskit update");
        let save_csv = lang.tr(Msg::SaveCsv);
        let order_csv = lang.tr(Msg::OrderCsv);

        // No bare generic Save CSV or Order CSV labels may remain.
        for (_, node) in &update.nodes {
            if node.role() == egui::Role::Button {
                assert_ne!(node.label(), Some(save_csv), "{lang:?}: bare Save CSV");
                assert_ne!(node.label(), Some(order_csv), "{lang:?}: bare Order CSV");
            }
        }

        let expected: Vec<(String, &str)> = vec![
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N1ThermodynamicsTimeSeries)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N2VelocityMaxwellBoltzmann)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N3RadialDistribution)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N4OrderParametersAndMsd)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::OrderCsv, lang.tr(Msg::N4OrderParametersAndMsd)),
                order_csv,
            ),
            (
                csv_export_label(
                    lang,
                    Msg::SaveCsv,
                    lang.tr(Msg::N5UniversalDbscanClustering),
                ),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N6StaticStructureFactor)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N7DensityProfile)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N8MaterialMorphology)),
                save_csv,
            ),
        ];

        let mut seen = HashSet::new();
        for (expected_label, visible) in &expected {
            assert!(
                expected_label.contains(visible),
                "{lang:?}: Label in Name violated for {expected_label:?} (visible {visible:?})"
            );
            assert!(seen.insert(expected_label.clone()));
            let matches: Vec<_> = update
                .nodes
                .iter()
                .filter(|(_, n)| {
                    n.role() == egui::Role::Button && n.label() == Some(expected_label.as_str())
                })
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "{lang:?}: expected exactly one CSV button labeled {expected_label:?}, found {}",
                matches.len()
            );
            let node = &matches[0].1;
            assert!(
                node.is_disabled(),
                "{lang:?}: empty-cache CSV button {expected_label:?} should report disabled state"
            );
            let bounds = node.bounds().expect("CSV button bounds");
            let w = bounds.x1 - bounds.x0;
            let h = bounds.y1 - bounds.y0;
            assert!(
                w >= 24.0 && h >= 24.0,
                "{lang:?}: CSV button {expected_label:?} too small: {w:.1}x{h:.1}"
            );
        }
    }
}

#[test]
fn density_and_materials_axis_selectables_emit_unique_labels_and_toggled_state() {
    let preset = &hive_core::builtin_presets()[0];
    for lang in UiLang::ALL {
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("valid preset");
        state
            .sim
            .effective_config_mut_for_test()
            .simulation
            .three_dimensions = true;
        state.analytics_sim.density_axis = 0; // x
        state.analytics_sim.materials.axis = 2; // z
        let mut cache = AnalyticsCache::new();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());

        let run_and_get = |state: &mut StudioState, cache: &mut AnalyticsCache| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(320.0, 4000.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    show_analytics_tab(
                        ui,
                        &mut state.analytics,
                        &mut state.analytics_sim,
                        &state.sim,
                        &mut state.chrome,
                        cache,
                        crate::studio::SelectionCounts::default(),
                    );
                },
            );
            let update = out
                .platform_output
                .accesskit_update
                .take()
                .expect("accesskit update");
            out.textures_delta.clear();
            update
        };

        let _ = run_and_get(&mut state, &mut cache);
        let update = run_and_get(&mut state, &mut cache);

        for (k, axis) in ["x", "y", "z"].iter().enumerate() {
            let density_label = axis_selectable_label(lang, Msg::N7DensityProfile, Msg::Axis, axis);
            let materials_label =
                axis_selectable_label(lang, Msg::N8MaterialMorphology, Msg::ProfileAxis, axis);
            assert!(density_label.contains(axis));
            assert!(materials_label.contains(axis));
            assert_ne!(density_label, materials_label);

            let (_, d_node) = update
                .nodes
                .iter()
                .find(|(_, n)| n.label() == Some(density_label.as_str()))
                .unwrap_or_else(|| panic!("{lang:?}: missing density axis {density_label:?}"));
            assert_eq!(
                d_node.toggled(),
                Some(if k == 0 {
                    egui::accesskit::Toggled::True
                } else {
                    egui::accesskit::Toggled::False
                })
            );

            let (_, m_node) = update
                .nodes
                .iter()
                .find(|(_, n)| n.label() == Some(materials_label.as_str()))
                .unwrap_or_else(|| panic!("{lang:?}: missing materials axis {materials_label:?}"));
            assert_eq!(
                m_node.toggled(),
                Some(if k == 2 {
                    egui::accesskit::Toggled::True
                } else {
                    egui::accesskit::Toggled::False
                })
            );
        }

        // Toggle both axes and confirm AccessKit Toggled state updates accordingly.
        state.analytics_sim.density_axis = 1;
        state.analytics_sim.materials.axis = 0;
        let updated = run_and_get(&mut state, &mut cache);
        let d_y = axis_selectable_label(lang, Msg::N7DensityProfile, Msg::Axis, "y");
        let m_x = axis_selectable_label(lang, Msg::N8MaterialMorphology, Msg::ProfileAxis, "x");
        assert!(updated.nodes.iter().any(|(_, n)| {
            n.label() == Some(d_y.as_str()) && n.toggled() == Some(egui::accesskit::Toggled::True)
        }));
        assert!(updated.nodes.iter().any(|(_, n)| {
            n.label() == Some(m_x.as_str()) && n.toggled() == Some(egui::accesskit::Toggled::True)
        }));
    }
}
