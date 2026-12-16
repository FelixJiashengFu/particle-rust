use super::*;
use crate::app_state::StudioState;
use crate::ui::analytics_tab::{show_analytics_tab, AnalyticsCache};
use crate::ui::i18n::UiLang;
use hive_analytics::materials_morphology;
use hive_core::{find_preset, CpuSimulation};

#[test]
fn materials_section_keeps_stale_plot_visible_and_inline_with_other_sections() {
    let preset = find_preset("18_oled_host_guest").expect("oled preset");
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .expect("studio state");
    let mut cfg = state.sim.effective_config().clone();
    cfg.simulation.count = 32;
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();

    let mut cache = AnalyticsCache::new();
    let initial_opts = state.analytics_sim.materials;
    cache.materials = Some(materials_morphology(&snap, initial_opts).expect("materials"));

    // Edit cutoff so cached result becomes stale; section 8 must keep the previous result visible.
    state.analytics_sim.materials.cutoff += 0.5;
    state.analytics_sim.jump_to = Some(8);

    let ctx = egui::Context::default();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                SelectionCounts::default(),
            );
        });
    });
    out.textures_delta.clear();

    // Jump anchor was consumed inside the unified analytics ScrollArea.
    assert_eq!(state.analytics_sim.jump_to, None);
    assert!(cache.materials.is_some());
}

#[test]
fn materials_brush_is_preserved_across_analytics_tab_render() {
    let preset = find_preset("18_oled_host_guest").expect("oled preset");
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .expect("studio state");
    let mut cfg = state.sim.effective_config().clone();
    cfg.simulation.count = 32;
    let sim = CpuSimulation::new(&cfg, 42);
    let snap = sim.snapshot();

    let mut cache = AnalyticsCache::new();
    cache.set_density(&snap, 0, 20);
    cache.materials =
        Some(materials_morphology(&snap, state.analytics_sim.materials).expect("materials"));

    // Materials uses axis 1 (Y) while density_section uses axis 0 (X); brushing on Y must survive.
    state.analytics_sim.density_axis = 0;
    state.analytics_sim.materials.axis = 1;
    state.analytics_sim.active_brush = Some(ActivePlotBrush::Density {
        axis: 1,
        min: 2.0,
        max: 6.0,
    });

    let ctx = egui::Context::default();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                SelectionCounts::default(),
            );
        });
    });
    out.textures_delta.clear();

    assert_eq!(
        state.analytics_sim.active_brush,
        Some(ActivePlotBrush::Density {
            axis: 1,
            min: 2.0,
            max: 6.0,
        })
    );
}

#[test]
fn species_pickers_and_materials_error_emit_accesskit_metadata() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let mut cache = AnalyticsCache::default();
    cache.materials_error = Some("No snapshot available".to_string());
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut action = AnalyticsAction::None;
    let mut out = ctx.run_ui(Default::default(), |ui| {
        materials_section(
            ui,
            &mut state.analytics_sim,
            &state.sim,
            &mut state.chrome,
            &cache,
            SelectionCounts::default(),
            &mut action,
        );
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let combos: Vec<_> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .collect();
    assert_eq!(combos.len(), 2, "expected A and B species ComboBoxes");
    let mut combo_labels: Vec<_> = combos
        .iter()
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
    combo_labels.sort();
    assert_eq!(combo_labels, vec!["A".to_string(), "B".to_string()]);

    let (_, alert_node) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Alert)
        .expect("materials_error alert live region");
    assert_eq!(alert_node.live(), Some(egui::accesskit::Live::Assertive));
    assert!(alert_node.is_live_atomic());
    assert_eq!(alert_node.label(), Some("No snapshot available"));
}

mod interaction_tests {
    use super::*;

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
  Solvent:
    count: 10
    mass: 1.0
    radius: 0.5
"#;
        StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap()
    }

    fn run_materials_frame(
        ctx: &egui::Context,
        state: &mut StudioState,
        cache: &AnalyticsCache,
        events: Vec<egui::Event>,
    ) -> (AnalyticsAction, egui::FullOutput) {
        let mut action = AnalyticsAction::None;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(420.0, 700.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                materials_section(
                    ui,
                    &mut state.analytics_sim,
                    &state.sim,
                    &mut state.chrome,
                    cache,
                    SelectionCounts::default(),
                    &mut action,
                );
            });
        });
        out.textures_delta.clear();
        (action, out)
    }

    fn find_node_center(out: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        let ppp = out.pixels_per_point;
        for (_, node) in &update.nodes {
            let matches = node.label().is_some_and(|l| l == label)
                || node.value().is_some_and(|v| v == label);
            if matches {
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

    use crate::ui::test_support::click_events;

    #[test]
    fn mixing_follows_the_current_step_and_options_and_clears_with_distributions() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let snap = hive_core::CpuSimulation::new(state.sim.effective_config(), 42).snapshot();
        let mut cache = AnalyticsCache::new();
        let readout =
            crate::analytics_worker::analyze_materials(&snap, state.analytics_sim.materials)
                .unwrap();
        let frame = &readout.mixing.as_ref().unwrap().as_ref().unwrap().frame;
        assert_eq!(frame.pairs.len(), 6);
        assert_eq!(
            frame.pairs.iter().map(|p| p.contacts).sum::<u64>(),
            frame.contacts
        );
        cache.mixing = readout.mixing;
        cache.materials = Some(readout.morphology);
        let label = UiLang::En.tr(Msg::MixingCopyPairs);
        let (_, out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        assert!(find_node_center(&out, label).is_some());
        cache.materials.as_mut().unwrap().step += 1;
        let (_, out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        assert!(find_node_center(&out, label).is_none());
        cache.materials.as_mut().unwrap().step -= 1;
        state.analytics_sim.materials.cutoff += 0.1;
        let (_, out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        assert!(find_node_center(&out, label).is_none());
        cache.clear_stale_distributions(false, false);
        assert!(cache.mixing.is_none());
    }

    #[test]
    fn headless_species_selection_and_analyze_action() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let cache = AnalyticsCache::new();
        assert_eq!(state.analytics_sim.materials.species_a, 0);
        assert_eq!(state.analytics_sim.materials.species_b, 1);

        // Open species B combobox ("Guest") and select "Solvent" (index 2).
        let _ = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        let (_, out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        let guest_combo = find_node_center(&out, "Guest").expect("Species B combobox");
        let _ = run_materials_frame(&ctx, &mut state, &cache, click_events(guest_combo));
        let (_, popup_out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        let solvent_opt = find_node_center(&popup_out, "Solvent").expect("Solvent option");
        let _ = run_materials_frame(&ctx, &mut state, &cache, click_events(solvent_opt));
        assert_eq!(state.analytics_sim.materials.species_b, 2);

        // Click "Analyze latest snapshot" and verify AnalyticsAction::ComputeMaterials.
        let (_, out2) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        let analyze_btn =
            find_node_center(&out2, "Analyze latest snapshot").expect("Analyze button");
        let (action, _) = run_materials_frame(&ctx, &mut state, &cache, click_events(analyze_btn));
        assert_eq!(action, AnalyticsAction::ComputeMaterials);
    }

    #[test]
    fn headless_materials_summary_and_profile_render_for_distinct_and_same_species() {
        let ctx = egui::Context::default();
        let mut state = test_state();
        let mut cache = AnalyticsCache::new();

        // Distinct species (A != B)
        state.analytics_sim.materials.species_a = 0;
        state.analytics_sim.materials.species_b = 1;
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 500,
            sim_time: 2.5,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Guest".into(),
            count_a: 60,
            count_b: 40,
            pair_count: 180,
            coordination_a: Some(3.0),
            coordination_b: Some(4.5),
            aggregate_count: None,
            largest_aggregate: None,
            overlap: Some(0.75),
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![15, 20, 15, 10],
            bins_b: vec![5, 15, 15, 5],
        });
        let (_, out_distinct) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        assert!(!out_distinct.shapes.is_empty());

        // Same species (A == B) with aggregates
        state.analytics_sim.materials.species_b = 0;
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 600,
            sim_time: 3.0,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Host".into(),
            count_a: 60,
            count_b: 60,
            pair_count: 120,
            coordination_a: Some(4.0),
            coordination_b: Some(4.0),
            aggregate_count: Some(3),
            largest_aggregate: Some(42),
            overlap: None,
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![15, 20, 15, 10],
            bins_b: vec![15, 20, 15, 10],
        });
        let (_, out_same) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        assert!(!out_same.shapes.is_empty());
    }

    #[test]
    fn materials_computing_and_stale_emit_polite_live_status() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut state = test_state();
        let mut cache = AnalyticsCache::new();
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 100,
            sim_time: 1.0,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Guest".into(),
            count_a: 10,
            count_b: 10,
            pair_count: 20,
            coordination_a: Some(2.0),
            coordination_b: Some(2.0),
            aggregate_count: None,
            largest_aggregate: None,
            overlap: Some(0.5),
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![5, 5],
            bins_b: vec![5, 5],
        });

        // Mark pending computation AND make cached options stale.
        cache.materials_pending = Some(1);
        state.analytics_sim.materials.cutoff += 0.5;

        let (_, out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let has_polite_status = |expected: &str| {
            update.nodes.iter().any(|(_, n)| {
                n.role() == egui::accesskit::Role::Status
                    && n.live() == Some(egui::accesskit::Live::Polite)
                    && n.is_live_atomic()
                    && n.label() == Some(expected)
            })
        };
        assert!(
            has_polite_status(UiLang::En.tr(Msg::Computing)),
            "Computing status must emit polite live region"
        );
        assert!(
            has_polite_status(UiLang::En.tr(Msg::StaleUpdating)),
            "StaleUpdating pill_badge must emit polite live region"
        );
    }

    #[test]
    fn materials_scientific_popovers_support_focus_ring_hover_popup_persistence_and_escape() {
        let mut state = test_state();
        state.analytics_sim.materials.species_a = 0;
        state.analytics_sim.materials.species_b = 1;
        let mut cache = AnalyticsCache::new();
        cache.materials = Some(MaterialMorphology {
            options: state.analytics_sim.materials,
            step: 200,
            sim_time: 2.0,
            dimensions: 3,
            boundary: hive_core::BoundaryMode::Periodic,
            species_a_name: "Host".into(),
            species_b_name: "Guest".into(),
            count_a: 60,
            count_b: 40,
            pair_count: 180,
            coordination_a: Some(3.0),
            coordination_b: Some(4.5),
            aggregate_count: None,
            largest_aggregate: None,
            overlap: Some(0.75),
            axis_min: 0.0,
            axis_length: 20.0,
            bins_a: vec![15, 20, 15, 10],
            bins_b: vec![5, 15, 15, 5],
        });

        let targets = [
            ("Z_(AB)=3.000", UiLang::En.tr(Msg::BNeighborsPerAParticle)),
            ("Z_(BA)=4.500", UiLang::En.tr(Msg::ANeighborsPerBParticle)),
            ("O=0.750", "min"),
        ];

        for (trigger_substr, popup_substr) in targets {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();

            // Baseline frame: find trigger widget id and center.
            let (_, base_out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
            let base_shapes = base_out.shapes.len();
            let update = base_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("accesskit update");
            let (trigger_ak_id, trigger_node) = update
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.label()
                        .or_else(|| n.value())
                        .is_some_and(|l| l.contains(trigger_substr))
                })
                .unwrap_or_else(|| panic!("missing trigger containing `{trigger_substr}`"));
            let b = trigger_node.bounds().expect("trigger bounds");
            let trigger_center = egui::pos2(
                ((b.x0 + b.x1) * 0.5) as f32 / base_out.pixels_per_point,
                ((b.y0 + b.y1) * 0.5) as f32 / base_out.pixels_per_point,
            );

            // Hover trigger -> popover opens and shows expected content.
            let hover_ev = vec![egui::Event::PointerMoved(trigger_center)];
            let _ = run_materials_frame(&ctx, &mut state, &cache, hover_ev.clone());
            let (_, hover_out) = run_materials_frame(&ctx, &mut state, &cache, hover_ev);
            let hover_up = hover_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("hover update");
            let popup_node = hover_up
                .nodes
                .iter()
                .find(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                })
                .map(|(_, n)| n)
                .unwrap_or_else(|| panic!("popover `{popup_substr}` did not open on hover"));
            let pb = popup_node.bounds().expect("popup bounds");
            let popup_center = egui::pos2(
                ((pb.x0 + pb.x1) * 0.5) as f32 / hover_out.pixels_per_point,
                ((pb.y0 + pb.y1) * 0.5) as f32 / hover_out.pixels_per_point,
            );

            // Move pointer onto popup rect -> stays open (SCR39 / F95).
            let (_, over_popup_out) = run_materials_frame(
                &ctx,
                &mut state,
                &cache,
                vec![egui::Event::PointerMoved(popup_center)],
            );
            let over_up = over_popup_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("over popup update");
            assert!(
                over_up.nodes.iter().any(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                }),
                "popover `{popup_substr}` must stay open while pointer is over popup"
            );

            // Move pointer away -> closes.
            let _ = run_materials_frame(
                &ctx,
                &mut state,
                &cache,
                vec![egui::Event::PointerMoved(egui::pos2(5.0, 5.0))],
            );

            // Tab through controls until this trigger receives keyboard focus.
            let mut focused_trigger = None;
            for _ in 0..40 {
                let _ = run_materials_frame(
                    &ctx,
                    &mut state,
                    &cache,
                    vec![egui::Event::Key {
                        key: egui::Key::Tab,
                        physical_key: None,
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    }],
                );
                if let Some(fid) = ctx.memory(|m| m.focused()) {
                    if fid.accesskit_id() == *trigger_ak_id {
                        focused_trigger = Some(fid);
                        break;
                    }
                }
            }
            let focused_id = focused_trigger
                .unwrap_or_else(|| panic!("trigger `{trigger_substr}` was not reachable by Tab"));

            // Next frame with focus: focus ring painted and popover open.
            let (_, focused_out) = run_materials_frame(&ctx, &mut state, &cache, vec![]);
            assert!(
                focused_out.shapes.len() > base_shapes,
                "focused `{trigger_substr}` should paint focus ring and popover"
            );
            let focused_up = focused_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("focused update");
            assert!(
                focused_up.nodes.iter().any(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                }),
                "popover `{popup_substr}` must open on keyboard focus"
            );

            // Press Escape -> dismisses popover without moving keyboard focus.
            let (_, esc_out) = run_materials_frame(
                &ctx,
                &mut state,
                &cache,
                vec![egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
            );
            assert_eq!(
                ctx.memory(|m| m.focused()),
                Some(focused_id),
                "Escape must keep focus on `{trigger_substr}`"
            );
            let esc_up = esc_out
                .platform_output
                .accesskit_update
                .as_ref()
                .expect("esc update");
            assert!(
                !esc_up.nodes.iter().any(|(_, n)| {
                    n.label().is_some_and(|l| l.contains(popup_substr))
                        || n.value().is_some_and(|v| v.contains(popup_substr))
                }),
                "Escape must dismiss popover `{popup_substr}`"
            );
        }
    }
}
