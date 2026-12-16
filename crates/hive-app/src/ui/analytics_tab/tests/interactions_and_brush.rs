#[allow(unused_imports)]
use super::*;

#[test]
fn brush_range_normalization_handles_swapped_and_cluster_integer_bounds() {
    use super::brush::{
        apply_brush_draft, cluster_brush_from_bounds, normalize_brush_range,
        normalize_cluster_brush_range,
    };

    assert_eq!(normalize_brush_range(3.0, 1.5), (1.5, 3.0));
    assert_eq!(normalize_brush_range(-4.0, -9.5), (-9.5, -4.0));
    assert_eq!(normalize_brush_range(f64::NAN, 2.0), (0.0, 2.0));
    let (min, max) = normalize_brush_range(f64::MIN, f64::MAX);
    assert_eq!((min as f32, max as f32), (f32::MIN, f32::MAX));

    assert_eq!(normalize_cluster_brush_range(5.0, 2.0), (2.0, 5.0));
    assert_eq!(normalize_cluster_brush_range(-3.0, 0.2), (1.0, 1.0));
    assert_eq!(normalize_cluster_brush_range(2.4, 4.6), (2.0, 5.0));

    assert_eq!(
        cluster_brush_from_bounds(3.0, 3.0),
        ActivePlotBrush::ClusterSize {
            min_size: 2.55,
            max_size: 3.45,
        }
    );
    assert_eq!(
        cluster_brush_from_bounds(6.0, 2.0),
        ActivePlotBrush::ClusterSize {
            min_size: 2.0,
            max_size: 6.0,
        }
    );

    let mut vel_draft = (3.0, 1.5);
    let mut active = None;
    apply_brush_draft(BrushKind::Velocity, &mut vel_draft, &mut active);
    assert_eq!(vel_draft, (1.5, 3.0));
    assert_eq!(
        active,
        Some(ActivePlotBrush::Velocity { min: 1.5, max: 3.0 })
    );

    let mut cl_draft = (0.2, 4.4);
    apply_brush_draft(BrushKind::ClusterSize, &mut cl_draft, &mut active);
    assert_eq!(cl_draft, (1.0, 4.0));
    assert_eq!(
        active,
        Some(ActivePlotBrush::ClusterSize {
            min_size: 1.0,
            max_size: 4.0,
        })
    );

    let mut dens_draft = (12.0, 4.0);
    apply_brush_draft(BrushKind::Density { axis: 2 }, &mut dens_draft, &mut active);
    assert_eq!(dens_draft, (4.0, 12.0));
    assert_eq!(
        active,
        Some(ActivePlotBrush::Density {
            axis: 2,
            min: 4.0,
            max: 12.0,
        })
    );
}

#[test]
fn headless_brush_status_row_applies_and_clears_without_dragging() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut draft = (3.0, 1.5);
    let mut active_brush: Option<ActivePlotBrush> = None;

    let run_frame = |events: Vec<egui::Event>,
                     draft: &mut (f64, f64),
                     active_brush: &mut Option<ActivePlotBrush>| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(360.0, 200.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let active_label = match *active_brush {
                    Some(ActivePlotBrush::Velocity { min, max }) => {
                        Some(format!("Speed {min:.2}–{max:.2}"))
                    }
                    _ => None,
                };
                brush_status_row(
                    ui,
                    UiLang::En,
                    BrushBarSpec {
                        id_salt: "test_velocity_brush",
                        kind: BrushKind::Velocity,
                        active_label,
                        matched_count: None,
                    },
                    draft,
                    active_brush,
                );
            });
        });
        out.textures_delta.clear();
        out
    };

    let find_button = |out: &egui::FullOutput, label: &str| -> Option<(egui::Pos2, f32, f32)> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        let ppp = out.pixels_per_point;
        for (_, node) in &update.nodes {
            if node.role() == egui::Role::Button && node.label() == Some(label) {
                if let Some(b) = node.bounds() {
                    let w = (b.x1 - b.x0) as f32 / ppp;
                    let h = (b.y1 - b.y0) as f32 / ppp;
                    let center = egui::pos2(
                        ((b.x0 + b.x1) * 0.5) as f32 / ppp,
                        ((b.y0 + b.y1) * 0.5) as f32 / ppp,
                    );
                    return Some((center, w, h));
                }
            }
        }
        None
    };

    let click_at = |pos: egui::Pos2| {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    };

    // Warmup frames so AccessKit layout bounds settle.
    let _ = run_frame(vec![], &mut draft, &mut active_brush);
    let out = run_frame(vec![], &mut draft, &mut active_brush);
    let (apply_pos, apply_w, apply_h) = find_button(&out, "Apply").expect("Apply button");
    assert!(
        apply_w >= 24.0 && apply_h >= 24.0,
        "Apply button below 24x24 target: {apply_w}x{apply_h}"
    );

    // Activate Apply -> swapped draft (3.0, 1.5) normalizes to (1.5, 3.0) and sets active brush.
    let _ = run_frame(click_at(apply_pos), &mut draft, &mut active_brush);
    assert_eq!(draft, (1.5, 3.0));
    assert_eq!(
        active_brush,
        Some(ActivePlotBrush::Velocity { min: 1.5, max: 3.0 })
    );

    // Next frame exposes Clear brush button (>= 24x24); clicking it clears active_brush.
    let out_active = run_frame(vec![], &mut draft, &mut active_brush);
    let (clear_pos, clear_w, clear_h) =
        find_button(&out_active, "Clear brush").expect("Clear brush button");
    assert!(
        clear_w >= 24.0 && clear_h >= 24.0,
        "Clear brush button below 24x24 target: {clear_w}x{clear_h}"
    );
    let _ = run_frame(click_at(clear_pos), &mut draft, &mut active_brush);
    assert_eq!(active_brush, None);
}

#[test]
fn heavy_analytics_notice_emits_polite_live_status() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let run = |paused: bool| {
        let mut out = ctx.run_ui(Default::default(), |ui| {
            heavy_analytics_notice_slot(
                ui,
                paused,
                UiLang::En,
                Msg::RdfAndStructureFactor,
                Msg::ClickComputeRdfToRefreshManually,
            );
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        update
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
            .map(|(_, n)| n.clone())
            .expect("persistent Status node")
    };

    let idle = run(false);
    assert_eq!(idle.live(), Some(egui::accesskit::Live::Polite));
    assert!(idle.is_live_atomic());
    assert_eq!(idle.label(), Some(""));

    let paused = run(true);
    let expected = heavy_analytics_notice_text(
        UiLang::En,
        Msg::RdfAndStructureFactor,
        Msg::ClickComputeRdfToRefreshManually,
    );
    assert_eq!(paused.live(), Some(egui::accesskit::Live::Polite));
    assert!(paused.is_live_atomic());
    assert_eq!(paused.label(), Some(expected.as_str()));
}

#[test]
fn drift_readout_shows_non_color_cue_and_accesskit_significance_only_above_three_sigma() {
    let significant_stats = hive_analytics::SeriesStats {
        mean: 1.0,
        std: 0.1,
        sem: 0.01,
        inefficiency: 1.0,
        drift: 0.05,
        drift_err: Some(0.01), // |0.05| > 3 * 0.01
        min: 0.8,
        max: 1.2,
        span: 10.0,
        n: 40,
    };
    let noise_stats = hive_analytics::SeriesStats {
        drift: 0.01,
        drift_err: Some(0.01), // |0.01| <= 3 * 0.01
        ..significant_stats
    };

    for lang in UiLang::ALL {
        let badge = lang.tr(Msg::SignificantDriftBadge);
        let ctx_sig = egui::Context::default();
        ctx_sig.enable_accesskit();
        let mut out_sig = ctx_sig.run_ui(Default::default(), |ui| {
            super::statistics::drift_readout(ui, lang, &significant_stats, "0.0500");
        });
        out_sig.textures_delta.clear();
        let up_sig = out_sig
            .platform_output
            .accesskit_update
            .expect("significant update");
        assert!(
            up_sig.nodes.iter().any(|(_, n)| {
                n.value()
                    .or_else(|| n.label())
                    .is_some_and(|t| t.contains('⚠') && t.contains(badge))
            }),
            "{lang:?}: expected inline warning icon and localized significance cue"
        );
        assert!(
            up_sig.nodes.iter().any(|(_, n)| {
                n.label()
                    .is_some_and(|l| l.contains(badge) && l.contains("0.0500"))
            }),
            "{lang:?}: expected significance text in drift readout AccessKit label"
        );

        let ctx_noise = egui::Context::default();
        ctx_noise.enable_accesskit();
        let mut out_noise = ctx_noise.run_ui(Default::default(), |ui| {
            super::statistics::drift_readout(ui, lang, &noise_stats, "0.0100");
        });
        out_noise.textures_delta.clear();
        let up_noise = out_noise
            .platform_output
            .accesskit_update
            .expect("noise update");
        assert!(
            !up_noise.nodes.iter().any(|(_, n)| {
                n.value()
                    .or_else(|| n.label())
                    .is_some_and(|t| t.contains('⚠') || t.contains(badge))
            }),
            "{lang:?}: non-significant drift must omit warning cue and significance text"
        );
    }
}

#[test]
fn all_seven_analytics_scientific_popovers_support_focus_ring_hover_popup_persistence_and_escape() {
    let preset = hive_core::find_preset("18_oled_host_guest").unwrap();
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let mut cache = populated_analytics_cache();
    cache.structure = Some(hive_analytics::StructureFactor {
        q: vec![1.0, 2.0, 3.0],
        s: vec![0.8, 2.9, 1.1],
        peak: Some((2.0, 2.9)),
    });
    // Ensure a significant drift so the drift readout renders with its significance label.
    for i in 0..32 {
        let mut p = sample_thermo_point(32 + i, false);
        p.temperature += i as f32 * 0.25;
        cache.push_thermo(p);
    }

    let run_analytics = |ctx: &egui::Context,
                         width: f32,
                         state: &mut StudioState,
                         cache: &mut AnalyticsCache,
                         events: Vec<egui::Event>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 3600.0),
                )),
                events,
                ..Default::default()
            },
            |ui| {
                let _ = show_analytics_tab(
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
        out.textures_delta.clear();
        out
    };

    // 7 analytics popover targets (300px width triggers narrow statistics_grid so Mean±SEM is also rendered).
    let targets: [(&str, &str, f32); 7] = [
        (
            "First coordination shell r_peak",
            UiLang::En.tr(Msg::MeanNeighbourCountInsideTheFirstMinimum),
            420.0,
        ),
        (
            "q* =",
            UiLang::En.tr(Msg::LorchWindowedFourierTransformHansenVerlet),
            420.0,
        ),
        (
            "Linear fit D =",
            UiLang::En.tr(Msg::EinsteinRelationAndLogLogSlope),
            420.0,
        ),
        (
            "C_V / (N k_B)",
            UiLang::En.tr(Msg::TheBerendsenThermostatDampsEnergy),
            420.0,
        ),
        (
            "n_eff",
            UiLang::En.tr(Msg::TheStandardErrorOfTheMeanUsesFlyvbjerg),
            420.0,
        ),
        ("±", UiLang::En.tr(Msg::MeanSem), 300.0),
        (
            "— Significant:",
            UiLang::En.tr(Msg::SignificantDriftSuggestsTheSystemMayStill),
            420.0,
        ),
    ];

    for (trigger_substr, popup_substr, width) in targets {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let _ = run_analytics(&ctx, width, &mut state, &mut cache, vec![]);
        let base_out = run_analytics(&ctx, width, &mut state, &mut cache, vec![]);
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
            .unwrap_or_else(|| panic!("missing analytics trigger `{trigger_substr}`"));
        let b = trigger_node.bounds().expect("trigger bounds");
        let trigger_center = egui::pos2(
            ((b.x0 + b.x1) * 0.5) as f32 / base_out.pixels_per_point,
            ((b.y0 + b.y1) * 0.5) as f32 / base_out.pixels_per_point,
        );

        // 1. Hover trigger -> popover opens.
        let hover_ev = vec![egui::Event::PointerMoved(trigger_center)];
        let _ = run_analytics(&ctx, width, &mut state, &mut cache, hover_ev.clone());
        let hover_out = run_analytics(&ctx, width, &mut state, &mut cache, hover_ev);
        let hover_up = hover_out
            .platform_output
            .accesskit_update
            .as_ref()
            .expect("hover update");
        let is_popup_node = |(id, n): &(egui::accesskit::NodeId, egui::accesskit::Node)| {
            id != trigger_ak_id && n.value().is_some_and(|v| v.contains(popup_substr))
        };
        let popup_node = hover_up
            .nodes
            .iter()
            .find(|entry| is_popup_node(entry))
            .map(|(_, n)| n)
            .unwrap_or_else(|| {
                panic!("analytics popover `{popup_substr}` did not open on hover of `{trigger_substr}`")
            });
        let pb = popup_node.bounds().expect("popup bounds");
        let popup_center = egui::pos2(
            ((pb.x0 + pb.x1) * 0.5) as f32 / hover_out.pixels_per_point,
            ((pb.y0 + pb.y1) * 0.5) as f32 / hover_out.pixels_per_point,
        );

        // 2. Move pointer onto popup rect -> stays open.
        let over_out = run_analytics(
            &ctx,
            width,
            &mut state,
            &mut cache,
            vec![egui::Event::PointerMoved(popup_center)],
        );
        let over_up = over_out
            .platform_output
            .accesskit_update
            .as_ref()
            .expect("over popup update");
        assert!(
            over_up.nodes.iter().any(&is_popup_node),
            "analytics popover `{popup_substr}` must stay open while pointer is over popup"
        );

        // 3. Move pointer away -> closes.
        let _ = run_analytics(
            &ctx,
            width,
            &mut state,
            &mut cache,
            vec![egui::Event::PointerMoved(egui::pos2(2.0, 2.0))],
        );

        // 4. Tab to trigger -> accepts keyboard focus, paints focus ring, opens popover.
        let mut focused_trigger = None;
        // Use a complete traversal of the rendered tree, including the new brush controls.
        for _ in 0..=update.nodes.len() {
            let _ = run_analytics(
                &ctx,
                width,
                &mut state,
                &mut cache,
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
        let focused_id = focused_trigger.unwrap_or_else(|| {
            panic!("analytics trigger `{trigger_substr}` was not reachable by Tab")
        });

        let focused_out = run_analytics(&ctx, width, &mut state, &mut cache, vec![]);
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
            focused_up.nodes.iter().any(&is_popup_node),
            "analytics popover `{popup_substr}` must open on keyboard focus"
        );

        // 5. Press Escape -> dismisses popover without moving focus.
        let esc_out = run_analytics(
            &ctx,
            width,
            &mut state,
            &mut cache,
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
            !esc_up.nodes.iter().any(&is_popup_node),
            "Escape must dismiss analytics popover `{popup_substr}`"
        );
    }
}

#[test]
fn brush_status_row_displays_matched_count_when_provided() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut draft = (0.5, 2.0);
    let mut active_brush = Some(ActivePlotBrush::Velocity { min: 0.5, max: 2.0 });

    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(360.0, 200.0),
            )),
            ..Default::default()
        },
        |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                brush_status_row(
                    ui,
                    UiLang::En,
                    BrushBarSpec {
                        id_salt: "matched_count_brush",
                        kind: BrushKind::Velocity,
                        active_label: Some("Speed 0.50–2.00".to_string()),
                        matched_count: Some((12, 50)),
                    },
                    &mut draft,
                    &mut active_brush,
                );
            });
        },
    );
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.value()
                .or_else(|| n.label())
                .is_some_and(|t| t.contains("(12 / 50)"))
        }),
        "expected `(12 / 50)` matched count in brush status row"
    );
}
