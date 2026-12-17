use super::*;

#[test]
fn order_lookup_uses_ids_not_indices() {
    let order = OrderMetrics {
        per_particle_psi4: vec![0.1, 0.2, 0.3],
        per_particle_psi6: vec![0.4, 0.5, 0.6],
        ..Default::default()
    };
    // Computed on a snapshot holding particles 0, 1 and 5 (2..=4 were spawned later).
    let ids = [0, 1, 5];
    assert_eq!(order_for(&order, &ids, 5, false), Some((0.3, 0.6)));
    assert_eq!(order_for(&order, &ids, 2, false), None);
}

#[test]
fn inspector_follow_status_emits_polite_accesskit_live_region() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let sim = hive_core::CpuSimulation::new(state.sim.effective_config(), 1);
    let snap = sim.snapshot();
    state.tool.selected_orig_id = Some(snap.orig_ids[0]);
    state.runtime.follow_selected = false;

    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let run_frame = |state: &StudioState| {
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_inspector(
                ui.ctx(),
                Pos2::new(20.0, 20.0),
                292.0,
                state,
                None,
                Some(&snap),
                None,
                &[],
                None,
            );
        });
        out.textures_delta.clear();
        out.platform_output
            .accesskit_update
            .expect("accesskit update")
    };

    // Warm up Area sizing pass + verify persistent Status node is mounted empty first.
    let _ = run_frame(&state);
    let up_idle = run_frame(&state);
    let idle_status = up_idle
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .map(|(_, n)| n)
        .expect("persistent Status node when follow is off");
    assert_eq!(idle_status.live(), Some(egui::accesskit::Live::Polite));
    assert!(idle_status.is_live_atomic());
    assert_eq!(idle_status.label(), Some(""));

    // Enable camera follow -> updates polite live region without stealing focus.
    state.runtime.follow_selected = true;
    let up_follow = run_frame(&state);
    let follow_status = up_follow
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .map(|(_, n)| n)
        .expect("Status node when follow is on");
    assert_eq!(follow_status.live(), Some(egui::accesskit::Live::Polite));
    assert!(follow_status.is_live_atomic());
    assert_eq!(
        follow_status.label(),
        Some(UiLang::En.tr(Msg::CameraIsFollowing))
    );
}

#[test]
fn clicking_cluster_isolate_button_returns_isolate_action() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    state.tool.selected_orig_id = Some(0);
    state.visuals.color_mode = crate::choices::ColorModeChoice::Speed;
    let snap = crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        4,
        0,
    );
    let clusters = ClusterResult {
        sparse_assignments: None,
        assignments_by_orig_id: vec![2, 0, -1, 1],
        sizes: vec![1, 1, 1],
        num_clusters: 3,
        noise_count: 1,
        size_histogram: vec![(1, 3)],
        mean_size: 1.0,
        largest_cluster: 1,
    };

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let run = |events: Vec<egui::Event>| -> (egui::FullOutput, InspectAction) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(640.0, 480.0),
            )),
            events,
            ..Default::default()
        };
        let mut act = InspectAction::None;
        let mut out = ctx.run_ui(input, |_ui| {
            act = show_inspector(
                &ctx,
                Pos2::new(16.0, 16.0),
                292.0,
                &state,
                None,
                Some(&snap),
                None,
                &[],
                Some(&clusters),
            );
        });
        out.textures_delta.clear();
        (out, act)
    };

    // Warmup frames so floating Area settles and populates AccessKit nodes.
    let _ = run(vec![]);
    let (out, _) = run(vec![]);
    let ppp = out.pixels_per_point;
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    let (_, btn) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::Role::Button && n.label() == Some("Isolate"))
        .expect("missing Isolate button");
    let b = btn.bounds().expect("Isolate button bounds");
    let pos = Pos2::new(
        ((b.x0 + b.x1) * 0.5) as f32 / ppp,
        ((b.y0 + b.y1) * 0.5) as f32 / ppp,
    );
    let (_, act) = run(vec![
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
    ]);
    assert_eq!(act, InspectAction::IsolateCluster(2));
    assert_eq!(
        state.visuals.color_mode,
        crate::choices::ColorModeChoice::Speed
    );
}
