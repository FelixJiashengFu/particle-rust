use super::super::*;
use super::workflow::synthetic_observation;
use crate::ui::palette::ModalFocusState;
use egui::accesskit::{Live, Node, NodeId, Role, Toggled};
use std::sync::{Arc, Barrier};

fn run_lab_frame(
    ctx: &egui::Context,
    lab: &mut Laboratory,
    lang: &mut UiLang,
    dirty: bool,
    focus_initial: bool,
    events: Vec<egui::Event>,
) -> (Action, egui::FullOutput) {
    let mut action = Action::Stay;
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1480., 900.),
        )),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        action = lab.show(ui, lang, dirty, focus_initial);
    });
    out.textures_delta.clear();
    (action, out)
}

fn labelled_by_resolves_to(nodes: &[(NodeId, Node)], node: &Node, expected: &str) -> bool {
    node.labelled_by().iter().any(|target_id| {
        nodes
            .iter()
            .find(|(id, _)| id == target_id)
            .is_some_and(|(_, target)| {
                target.value() == Some(expected) || target.label() == Some(expected)
            })
    })
}

fn find_by_label<'a>(nodes: &'a [(NodeId, Node)], text: &str) -> &'a Node {
    nodes
        .iter()
        .find(|(_, n)| n.label() == Some(text))
        .map(|(_, n)| n)
        .unwrap_or_else(|| panic!("missing AccessKit node with label {text:?}"))
}

#[test]
fn cutoff_angle_plane_range_and_language_toggle_expose_accesskit_names_across_locales() {
    for lang_init in [UiLang::En, UiLang::Zh, UiLang::Uk] {
        // 3D periodic preset exposes cutoff, angle, and XY/XZ/YZ plane controls.
        let cfg_3d = parse_yaml_config(hive_core::find_preset("28").unwrap().yaml).unwrap();
        let mut lab_3d = Laboratory::new(cfg_3d, Some("28_diamond".into()), None, None, 42);
        lab_3d.plan.axes = [0, 2]; // XZ selected
        let ctx_3d = egui::Context::default();
        ctx_3d.enable_accesskit();
        let mut lang = lang_init;
        let _ = run_lab_frame(&ctx_3d, &mut lab_3d, &mut lang, false, false, vec![]);
        let (_, out_3d) = run_lab_frame(&ctx_3d, &mut lab_3d, &mut lang, false, false, vec![]);
        let nodes = &out_3d
            .platform_output
            .accesskit_update
            .expect("accesskit update")
            .nodes;

        for msg in [Msg::LabCutoff, Msg::LabAngle] {
            let label_text = lang.tr(msg);
            let input_node = nodes
                .iter()
                .find(|(_, n)| {
                    n.numeric_value().is_some() && labelled_by_resolves_to(nodes, n, label_text)
                })
                .map(|(_, n)| n)
                .unwrap_or_else(|| {
                    panic!(
                        "missing numeric DragValue labelled_by({label_text:?}) for {msg:?} in {lang:?}"
                    )
                });
            assert!(input_node.numeric_value().is_some());
        }

        let plane_text = lang.tr(Msg::LabPlane);
        for (axis_name, expected_selected) in [("XY", false), ("XZ", true), ("YZ", false)] {
            let expected_name = format!("{plane_text} {axis_name}");
            let node = find_by_label(nodes, &expected_name);
            assert!(
                labelled_by_resolves_to(nodes, node, plane_text),
                "plane button {axis_name} must reference LabPlane label {plane_text:?} in labelled_by={:?}",
                node.labelled_by()
            );
            let expected_toggled = if expected_selected {
                Toggled::True
            } else {
                Toggled::False
            };
            assert_eq!(
                node.toggled(),
                Some(expected_toggled),
                "plane button {axis_name} must preserve selected state"
            );
        }

        let expected_lang = format!("{} ({})", UiLang::SWITCH_HINT, lang.toggle_label());
        let lang_node = find_by_label(nodes, &expected_lang);
        assert_eq!(lang_node.role(), Role::Button);

        // Scan view on preset with live_params exposes distinct min/max sweep range DragValues.
        let cfg_scan = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab_scan = Laboratory::new(cfg_scan, Some("21_graphene".into()), None, None, 42);
        lab_scan.scan = true;
        assert!(lab_scan.sweep_axis.is_some());
        let ctx_scan = egui::Context::default();
        ctx_scan.enable_accesskit();
        let mut scan_lang = lang_init;
        let _ = run_lab_frame(
            &ctx_scan,
            &mut lab_scan,
            &mut scan_lang,
            false,
            false,
            vec![],
        );
        let (_, out_scan) = run_lab_frame(
            &ctx_scan,
            &mut lab_scan,
            &mut scan_lang,
            false,
            false,
            vec![],
        );
        let scan_nodes = &out_scan
            .platform_output
            .accesskit_update
            .expect("scan accesskit update")
            .nodes;

        let min_name = format!(
            "{} {}",
            scan_lang.tr(Msg::LabRange),
            scan_lang.tr(Msg::StatMin)
        );
        let max_name = format!(
            "{} {}",
            scan_lang.tr(Msg::LabRange),
            scan_lang.tr(Msg::StatMax)
        );
        assert_ne!(min_name, max_name);
        for name in [&min_name, &max_name] {
            let node = find_by_label(scan_nodes, name);
            assert!(
                node.numeric_value().is_some(),
                "sweep range {name:?} must keep numeric value"
            );
            assert!(
                node.min_numeric_value().is_some() && node.max_numeric_value().is_some(),
                "sweep range {name:?} must keep numeric bounds"
            );
        }
    }
}

#[test]
fn progress_bucket_percent_rounds_down_to_ten_percent_steps() {
    assert_eq!(controls::progress_bucket_percent(0.0), 0);
    assert_eq!(controls::progress_bucket_percent(0.09), 0);
    assert_eq!(controls::progress_bucket_percent(0.10), 10);
    assert_eq!(controls::progress_bucket_percent(0.29), 20);
    assert_eq!(controls::progress_bucket_percent(0.50), 50);
    assert_eq!(controls::progress_bucket_percent(0.99), 90);
    assert_eq!(controls::progress_bucket_percent(1.0), 100);
    assert_eq!(controls::progress_bucket_percent(1.5), 100);
    assert_eq!(controls::progress_bucket_percent(-0.2), 0);
    assert_eq!(controls::progress_bucket_percent(f32::NAN), 0);
}

#[test]
fn dynamic_banners_emit_live_regions_without_moving_focus() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    lab.plan.steps = 4;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.seeds = vec![17];
    lab.plan.order = 5;
    lab.plan.probe.target = Some(99); // Guaranteed mismatch for LabShellWarning.
    let plan = lab.scan_plan().unwrap();
    let Output::Run(study) = worker::experiment(
        &lab.cfg,
        plan,
        crate::lab::provenance::ProvenanceInput::default(),
        &|_, _| true,
    )
    .unwrap() else {
        panic!("expected study run");
    };
    assert!(study.peak_mismatch().is_some());
    lab.last = Some(study);
    lab.frame = Some(synthetic_observation(12, 3, 6));
    lab.show_example = true;
    lab.model_changed = true;
    lab.analysis_changed = true;
    lab.error = Some("Synthetic error".into());
    lab.status = "Saved archive".into();

    // Hold an active job at 25% so the ProgressBar live region is rendered at 20%.
    let reached = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let reached_bg = Arc::clone(&reached);
    let release_bg = Arc::clone(&release);
    let job = Job::spawn(&ctx, move |progress| {
        let _ = progress(25, 100);
        reached_bg.wait();
        release_bg.wait();
        Ok(Output::Saved(None))
    })
    .unwrap();
    reached.wait();
    lab.job = Some((Work::Study, job));

    // Map view checks: progress, error (assertive), status, LabChanged, LabModelOverride, LabDirty.
    let mut lang = UiLang::En;
    let (_, out_map) = run_lab_frame(&ctx, &mut lab, &mut lang, true, false, vec![]);
    assert!(
        ctx.memory(|m| m.focused()).is_none(),
        "live regions must not steal keyboard focus"
    );
    let map_nodes = &out_map
        .platform_output
        .accesskit_update
        .expect("map accesskit update")
        .nodes;

    let progress_label = format!("{} 20%", lang.tr(Msg::LabBusy));
    let progress_node = find_by_label(map_nodes, &progress_label);
    assert_eq!(progress_node.role(), Role::Status);
    assert_eq!(progress_node.live(), Some(Live::Polite));
    assert!(progress_node.is_live_atomic());

    let error_node = find_by_label(map_nodes, "Synthetic error");
    assert_eq!(error_node.role(), Role::Alert);
    assert_eq!(error_node.live(), Some(Live::Assertive));
    assert!(error_node.is_live_atomic());

    for polite_text in [
        "Saved archive",
        lang.tr(Msg::LabChanged),
        lang.tr(Msg::LabModelOverride),
        lang.tr(Msg::LabDirty),
    ] {
        let node = find_by_label(map_nodes, polite_text);
        assert_eq!(
            node.role(),
            Role::Status,
            "expected Role::Status for {polite_text:?}"
        );
        assert_eq!(
            node.live(),
            Some(Live::Polite),
            "expected Live::Polite for {polite_text:?}"
        );
        assert!(node.is_live_atomic());
    }

    // Release background job cleanly before checking Scan view & non-dirty state.
    release.wait();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while lab.busy() && std::time::Instant::now() < deadline {
        let _ = run_lab_frame(&ctx, &mut lab, &mut lang, false, false, vec![]);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!lab.busy());

    // When dirty == false, Msg::LabRebuild is a static hint (not a live region).
    let (_, out_clean) = run_lab_frame(&ctx, &mut lab, &mut lang, false, false, vec![]);
    let clean_nodes = &out_clean
        .platform_output
        .accesskit_update
        .expect("clean accesskit update")
        .nodes;
    let rebuild_live = clean_nodes
        .iter()
        .any(|(_, n)| n.label() == Some(lang.tr(Msg::LabRebuild)) && n.live().is_some());
    assert!(
        !rebuild_live,
        "static LabRebuild hint must not be a live region"
    );

    // Scan view checks: LabShellWarning and active LabDirty emit polite live regions.
    lab.scan = true;
    let (_, out_scan) = run_lab_frame(&ctx, &mut lab, &mut lang, true, false, vec![]);
    let scan_nodes = &out_scan
        .platform_output
        .accesskit_update
        .expect("scan accesskit update")
        .nodes;
    let shell_warn_node = scan_nodes
        .iter()
        .find(|(_, n)| {
            n.label()
                .is_some_and(|l| l.starts_with(lang.tr(Msg::LabShellWarning)))
        })
        .map(|(_, n)| n)
        .expect("missing LabShellWarning live region");
    assert_eq!(shell_warn_node.role(), Role::Status);
    assert_eq!(shell_warn_node.live(), Some(Live::Polite));
    assert!(shell_warn_node.is_live_atomic());

    let scan_dirty = find_by_label(scan_nodes, lang.tr(Msg::LabDirty));
    assert_eq!(scan_dirty.role(), Role::Status);
    assert_eq!(scan_dirty.live(), Some(Live::Polite));
    assert!(scan_dirty.is_live_atomic());
}

fn click_accesskit_button(
    ctx: &egui::Context,
    lab: &mut Laboratory,
    lang: &mut UiLang,
    label: &str,
) -> Action {
    let (_, out) = run_lab_frame(ctx, lab, lang, false, false, vec![]);
    let update = out.platform_output.accesskit_update.unwrap();
    let node = find_by_label(&update.nodes, label);
    let b = node.bounds().unwrap();
    let pos = egui::pos2((b.x0 + b.x1) as f32, (b.y0 + b.y1) as f32) / (2. * out.pixels_per_point);
    let mut action = Action::Stay;
    for pressed in [true, false] {
        let events = vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            },
        ];
        action = run_lab_frame(ctx, lab, lang, false, false, events).0;
    }
    action
}

#[test]
fn focus_handoff_saves_studio_widget_focuses_lab_header_and_restores_on_exit() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();

    for exit_mode in ["escape", "back_button", "load"] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut focus = ModalFocusState::default();
        let mut trigger_id = None;

        // Frame 1 (Studio): render and focus the Studio trigger button.
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let resp = ui.button("Open Materials Lab");
            resp.request_focus();
            trigger_id = Some(resp.id);
        });
        out.textures_delta.clear();
        let trigger_id = trigger_id.unwrap();
        assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));

        // Frame 2 (Enter Lab): save Studio focus and pass focus_initial to Lab.
        focus.on_open(&ctx);
        let mut lab = Laboratory::new(cfg.clone(), Some("21_graphene".into()), None, None, 42);
        let mut lang = UiLang::En;
        let (_, lab_out) = run_lab_frame(
            &ctx,
            &mut lab,
            &mut lang,
            false,
            focus.take_pending(),
            vec![],
        );
        assert!(!focus.take_pending());

        // Frame 3 (Lab active): LabMap header control must hold focus.
        let focused_in_lab = ctx
            .memory(|m| m.focused())
            .expect("Lab header should be focused");
        assert_ne!(focused_in_lab, trigger_id);
        let nodes = &lab_out
            .platform_output
            .accesskit_update
            .expect("lab accesskit update")
            .nodes;
        let map_node = find_by_label(nodes, lang.tr(Msg::LabMap));
        assert_eq!(map_node.role(), Role::Button);

        // Frame 4 (Exit Lab): trigger exit via Escape, Msg::LabBack, or Action::Load.
        let action = match exit_mode {
            "escape" => {
                let esc = egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: Some(egui::Key::Escape),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                };
                run_lab_frame(&ctx, &mut lab, &mut lang, false, false, vec![esc]).0
            }
            "back_button" => {
                let label = lang.tr(Msg::LabBack);
                click_accesskit_button(&ctx, &mut lab, &mut lang, label)
            }
            "load" => {
                let label = lang.tr(Msg::LabApply);
                click_accesskit_button(&ctx, &mut lab, &mut lang, label)
            }
            _ => unreachable!(),
        };
        assert!(
            !matches!(action, Action::Stay),
            "expected Lab exit for mode {exit_mode}"
        );
        focus.on_close(&ctx);

        // Frame 5 (Back in Studio): prior Studio widget regains focus.
        let mut back_out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = ui.button("Open Materials Lab");
        });
        back_out.textures_delta.clear();
        assert_eq!(
            ctx.memory(|m| m.focused()),
            Some(trigger_id),
            "focus must return to Studio trigger after {exit_mode}"
        );
    }

    // CLI --lab edge case: opening with no prior focused widget safely surrenders focus on close.
    let ctx = egui::Context::default();
    let mut focus = ModalFocusState::default();
    assert_eq!(ctx.memory(|m| m.focused()), None);
    focus.on_open(&ctx);
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    let mut lang = UiLang::En;
    let _ = run_lab_frame(
        &ctx,
        &mut lab,
        &mut lang,
        false,
        focus.take_pending(),
        vec![],
    );
    assert!(ctx.memory(|m| m.focused()).is_some());
    focus.on_close(&ctx);
    assert_eq!(ctx.memory(|m| m.focused()), None);
}
