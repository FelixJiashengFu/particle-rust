#[allow(unused_imports)]
use super::super::*;

#[test]
fn lab_is_usable_at_minimum_and_wide_sizes_in_all_locales() {
    for width in [960., 1480.] {
        for mut lang in UiLang::ALL {
            let ctx = egui::Context::default();
            let preset = hive_core::find_preset("21").unwrap();
            let mut lab = Laboratory::new(
                parse_yaml_config(preset.yaml).unwrap(),
                Some(preset.id.into()),
                None,
                42,
            );
            let Output::Frame(frame) =
                worker::preview(&lab.cfg, &lab.plan, 42, 0, &|_, _| true).unwrap()
            else {
                panic!()
            };
            lab.frame = Some(frame);
            lab.edit.edits = 1;
            lab.plan.steps = 4;
            lab.plan.discard = 2;
            lab.plan.samples = 2;
            lab.plan.seeds = vec![17, 42];
            lab.plan.order = 6;
            let p = lab.scan_plan().unwrap();
            let Output::Run(study) = worker::experiment(
                &lab.cfg,
                p,
                crate::lab::provenance::ProvenanceInput::default(),
                &|_, _| true,
            )
            .unwrap() else {
                panic!()
            };
            lab.last = Some(study);
            for scan in [false, false, true, true] {
                lab.scan = scan;
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 720.),
                    )),
                    ..Default::default()
                };
                let mut out = ctx.run_ui(input, |ui| {
                    lab.show(ui, &mut lang, false, false);
                });
                out.textures_delta.clear();
            }
        }
    }
}

fn draw(
    ctx: &egui::Context,
    lab: &mut Laboratory,
    events: Vec<egui::Event>,
    dirty: bool,
) -> (Action, egui::FullOutput) {
    let mut lang = UiLang::Zh;
    let mut action = Action::Stay;
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440., 1060.),
        )),
        events,
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| action = lab.show(ui, &mut lang, dirty, false));
    output.textures_delta.clear();
    (action, output)
}
fn click(ctx: &egui::Context, lab: &mut Laboratory, msg: Msg, dirty: bool) -> Action {
    let label = UiLang::Zh.tr(msg);
    draw(ctx, lab, vec![], dirty);
    let (_, out) = draw(ctx, lab, vec![], dirty);
    let tree = out.platform_output.accesskit_update.unwrap();
    let (_, node) = tree
        .nodes
        .iter()
        .find(|(_, node)| node.label() == Some(label))
        .unwrap_or_else(|| panic!("Missing {label}"));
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
        action = draw(ctx, lab, events, dirty).0;
    }
    action
}
#[test]
fn pointer_run_select_and_load_respects_unapplied_yaml() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
    lab.plan.steps = 4;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.order = 5;
    lab.points = 2;
    lab.seeds = "13,27".into();
    click(&ctx, &mut lab, Msg::LabScan, false);
    assert!(lab.scan);
    click(&ctx, &mut lab, Msg::LabRun, false);
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::Zh);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    assert!(lab.error.is_none(), "{:?}", lab.error);
    assert_eq!(lab.last.as_ref().unwrap().conditions.len(), 2);
    lab.case = 1;
    click(&ctx, &mut lab, Msg::LabExample, false);
    assert!(lab.show_example && !lab.scan);
    assert!(matches!(
        click(&ctx, &mut lab, Msg::LabApply, true),
        Action::Stay
    ));
    let Action::Load(text, seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
        panic!("expected load")
    };
    assert_eq!(seed, 13);
    assert_eq!(text, lab.last.as_ref().unwrap().conditions[1].yaml);
}

fn wait_job(lab: &mut Laboratory) {
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::Zh);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    assert!(lab.error.is_none(), "{:?}", lab.error);
}

fn has_label(out: &egui::FullOutput, msg: Msg) -> bool {
    let label = UiLang::Zh.tr(msg);
    out.platform_output
        .accesskit_update
        .as_ref()
        .expect("accesskit enabled")
        .nodes
        .iter()
        .any(|(_, node)| node.label() == Some(label) || node.value() == Some(label))
}

fn non_periodic_initial_cell_config(boundary: BoundaryMode) -> SimulationConfig {
    let mut cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    assert!(cfg.simulation.initial_cell.is_some());
    cfg.simulation.boundary = boundary;
    hive_core::ensure_valid_config(&cfg).unwrap();
    cfg
}

#[test]
fn non_periodic_initial_cell_supports_full_lab_workflow_and_hides_crystal_controls() {
    for boundary in [BoundaryMode::Reflect, BoundaryMode::SoftWall] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let cfg = non_periodic_initial_cell_config(boundary);
        let mut lab = Laboratory::new(cfg.clone(), None, None, 42);
        assert!(!lab.can_edit_crystal());

        // Entry via Laboratory::prepare succeeds without CrystalEdit::apply error.
        lab.prepare(&ctx, UiLang::Zh, false);
        wait_job(&mut lab);
        assert!(lab.frame.is_some(), "{boundary:?}: missing initial preview");

        // Left sidebar hides Msg::LabEdit header and crystal edit inputs.
        draw(&ctx, &mut lab, vec![], false);
        let (_, out) = draw(&ctx, &mut lab, vec![], false);
        for hidden in [Msg::LabEdit, Msg::LabTiles, Msg::LabStrain, Msg::LabCount] {
            assert!(
                !has_label(&out, hidden),
                "{boundary:?}: expected {hidden:?} to be hidden"
            );
        }

        // Preview button succeeds and preserves configuration.
        click(&ctx, &mut lab, Msg::LabPreview, false);
        wait_job(&mut lab);
        assert!(lab.frame.is_some());

        // YAML export path (model_for_output) and Apply to Studio succeed and preserve config.
        let (exported_yaml, exported_seed) = lab.model_for_output().unwrap();
        assert_eq!(exported_seed, 42);
        assert_eq!(parse_yaml_config(&exported_yaml).unwrap(), cfg);

        let Action::Load(applied_yaml, applied_seed) = click(&ctx, &mut lab, Msg::LabApply, false)
        else {
            panic!("{boundary:?}: expected Action::Load from Apply to Studio");
        };
        assert_eq!(applied_seed, 42);
        assert_eq!(parse_yaml_config(&applied_yaml).unwrap(), cfg);

        // Reset succeeds without error.
        click(&ctx, &mut lab, Msg::LabReset, false);
        wait_job(&mut lab);
        assert!(lab.frame.is_some());

        // Run Scan succeeds without error.
        lab.plan.steps = 4;
        lab.plan.discard = 2;
        lab.plan.samples = 2;
        lab.points = 2;
        lab.seeds = "13,27".into();
        click(&ctx, &mut lab, Msg::LabScan, false);
        assert!(lab.scan);
        click(&ctx, &mut lab, Msg::LabRun, false);
        wait_job(&mut lab);
        assert_eq!(lab.last.as_ref().unwrap().conditions.len(), 2);
    }
}

#[test]
fn periodic_initial_cell_keeps_crystal_controls_and_edits_and_switches_cleanly() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let periodic = parse_yaml_config(hive_core::find_preset("22").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(periodic.clone(), Some("22_mos2".into()), None, 42);
    assert!(lab.can_edit_crystal());

    // Periodic model displays crystal edit controls.
    draw(&ctx, &mut lab, vec![], false);
    let (_, out) = draw(&ctx, &mut lab, vec![], false);
    for shown in [Msg::LabEdit, Msg::LabTiles, Msg::LabStrain, Msg::LabCount] {
        assert!(
            has_label(&out, shown),
            "expected {shown:?} to be visible for periodic initialCell"
        );
    }

    // Tiling, strain, vacancy, and substitution edits still apply via prepared().
    lab.edit = CrystalEdit {
        tiles: [2, 1, 1],
        strain_percent: [2., -1., 0.],
        edits: 5,
        from: Some("S".into()),
        to: None,
        seed: 42,
    };
    let edited_vacancy = lab.prepared().unwrap();
    assert_eq!(
        edited_vacancy.simulation.count,
        periodic.simulation.count * 2 - 5
    );

    lab.edit.to = Some("Mo".into());
    let edited_sub = lab.prepared().unwrap();
    assert_eq!(edited_sub.simulation.count, periodic.simulation.count * 2);

    // Switching to a non-periodic initialCell model hides crystal controls and avoids stale edit errors.
    let non_periodic = non_periodic_initial_cell_config(BoundaryMode::Reflect);
    lab.cfg = non_periodic.clone();
    assert!(!lab.can_edit_crystal());
    assert_eq!(lab.prepared().unwrap(), non_periodic);

    draw(&ctx, &mut lab, vec![], false);
    let (_, out) = draw(&ctx, &mut lab, vec![], false);
    assert!(!has_label(&out, Msg::LabEdit));
}

fn drag_control(ctx: &egui::Context, lab: &mut Laboratory, msg: Msg, dx: f32) {
    let label = UiLang::Zh.tr(msg);
    draw(ctx, lab, vec![], false);
    let (_, out) = draw(ctx, lab, vec![], false);
    let tree = out.platform_output.accesskit_update.unwrap();
    let (label_id, label_node) = tree
        .nodes
        .iter()
        .find(|(_, node)| node.label() == Some(label) || node.value() == Some(label))
        .unwrap_or_else(|| panic!("Missing {label}"));
    let target = tree
        .nodes
        .iter()
        .find(|(_, node)| node.labelled_by().contains(label_id))
        .map(|(_, node)| node)
        .unwrap_or(label_node);
    let b = target.bounds().unwrap();
    let start =
        egui::pos2((b.x0 + b.x1) as f32, (b.y0 + b.y1) as f32) / (2. * out.pixels_per_point);
    let end = egui::pos2(start.x + dx, start.y);
    draw(
        ctx,
        lab,
        vec![
            egui::Event::PointerMoved(start),
            egui::Event::PointerButton {
                pos: start,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        false,
    );
    draw(ctx, lab, vec![egui::Event::PointerMoved(end)], false);
    draw(
        ctx,
        lab,
        vec![
            egui::Event::PointerMoved(end),
            egui::Event::PointerButton {
                pos: end,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        false,
    );
}

fn lab_with_scan_example(ctx: &egui::Context) -> Laboratory {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
    lab.plan.steps = 4;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.order = 5;
    lab.points = 2;
    lab.seeds = "13,27".into();
    let p = lab.scan_plan().unwrap();
    let Output::Run(study) = worker::experiment(
        &lab.cfg,
        p,
        crate::lab::provenance::ProvenanceInput::default(),
        &|_, _| true,
    )
    .unwrap() else {
        panic!("expected study")
    };
    lab.last = Some(study);
    lab.case = 1;
    lab.scan = true;
    click(ctx, &mut lab, Msg::LabExample, false);
    assert!(lab.show_example && !lab.scan);
    assert!(!lab.model_changed && !lab.analysis_changed);
    lab
}

#[test]
fn probe_and_preview_step_edits_preserve_scan_condition_output() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut lab = lab_with_scan_example(&ctx);
    let expected_yaml = lab.last.as_ref().unwrap().conditions[1].yaml.clone();
    let expected_seed = lab.last.as_ref().unwrap().conditions[1].trials[0].seed;

    // Open the Neighbor shell collapsing header if it was initialized while on the scan tab.
    let (_, out) = draw(&ctx, &mut lab, vec![], false);
    if !has_label(&out, Msg::LabTarget) {
        click(&ctx, &mut lab, Msg::LabShell, false);
    }

    // Edit a probe control (target coordination) via the UI.
    drag_control(&ctx, &mut lab, Msg::LabTarget, 40.);
    assert!(lab.analysis_changed);
    assert!(!lab.model_changed);

    // Also edit preview_steps via the UI.
    drag_control(&ctx, &mut lab, Msg::LabSteps, 40.);
    assert!(lab.analysis_changed);
    assert!(!lab.model_changed);

    let (_, out) = draw(&ctx, &mut lab, vec![], false);
    assert!(has_label(&out, Msg::LabChanged));
    assert!(!has_label(&out, Msg::LabModelOverride));

    // Save YAML path uses model_for_output().
    let (yaml, seed) = lab.model_for_output().unwrap();
    assert_eq!(yaml, expected_yaml);
    assert_eq!(seed, expected_seed);

    // Load into Studio emits the selected scan condition YAML and first trial seed.
    let Action::Load(load_yaml, load_seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
        panic!("expected Action::Load")
    };
    assert_eq!(load_yaml, expected_yaml);
    assert_eq!(load_seed, expected_seed);
}

#[test]
fn model_and_seed_edits_override_scan_condition_and_show_notice() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    // Crystal edit path.
    let mut lab = lab_with_scan_example(&ctx);
    let scan_yaml = lab.last.as_ref().unwrap().conditions[1].yaml.clone();
    drag_control(&ctx, &mut lab, Msg::LabCount, 40.);
    assert!(lab.model_changed);
    assert!(!lab.analysis_changed);

    let (_, out) = draw(&ctx, &mut lab, vec![], false);
    assert!(has_label(&out, Msg::LabChanged));
    assert!(has_label(&out, Msg::LabModelOverride));

    let expected_yaml = serialize_yaml_config(&lab.prepared().unwrap()).unwrap();
    assert_ne!(expected_yaml, scan_yaml);
    let (yaml, seed) = lab.model_for_output().unwrap();
    assert_eq!(yaml, expected_yaml);
    assert_eq!(seed, lab.seed);

    let Action::Load(load_yaml, load_seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
        panic!("expected Action::Load")
    };
    assert_eq!(load_yaml, expected_yaml);
    assert_eq!(load_seed, lab.seed);

    // Base seed edit path.
    let mut lab = lab_with_scan_example(&ctx);
    drag_control(&ctx, &mut lab, Msg::LabSeed, 40.);
    assert!(lab.model_changed);
    assert!(!lab.analysis_changed);

    let (_, out) = draw(&ctx, &mut lab, vec![], false);
    assert!(has_label(&out, Msg::LabChanged));
    assert!(has_label(&out, Msg::LabModelOverride));

    let expected_yaml = serialize_yaml_config(&lab.prepared().unwrap()).unwrap();
    let Action::Load(load_yaml, load_seed) = click(&ctx, &mut lab, Msg::LabApply, false) else {
        panic!("expected Action::Load")
    };
    assert_eq!(load_yaml, expected_yaml);
    assert_eq!(load_seed, lab.seed);
}

#[test]
fn jobs_and_example_button_clear_both_dirty_flags() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut lab = lab_with_scan_example(&ctx);
    let live = Arc::new(
        hive_core::CpuSimulation::try_new(&lab.cfg, 42)
            .unwrap()
            .snapshot(),
    );
    lab.live = Some(live);

    // Msg::LabExample resets both flags.
    lab.model_changed = true;
    lab.analysis_changed = true;
    lab.scan = true;
    click(&ctx, &mut lab, Msg::LabExample, false);
    assert!(!lab.model_changed && !lab.analysis_changed);

    // Work::Preview clears both flags.
    lab.model_changed = true;
    lab.analysis_changed = true;
    lab.start(&ctx, Work::Preview, UiLang::En).unwrap();
    wait_job(&mut lab);
    assert!(!lab.model_changed && !lab.analysis_changed);

    // Work::Capture clears both flags.
    lab.model_changed = true;
    lab.analysis_changed = true;
    lab.start(&ctx, Work::Capture, UiLang::En).unwrap();
    wait_job(&mut lab);
    assert!(!lab.model_changed && !lab.analysis_changed);

    // Work::Study clears both flags.
    lab.model_changed = true;
    lab.analysis_changed = true;
    lab.start(&ctx, Work::Study, UiLang::En).unwrap();
    wait_job(&mut lab);
    assert!(!lab.model_changed && !lab.analysis_changed);
}

#[test]
fn model_override_notice_renders_at_minimum_and_wide_sizes_in_all_locales() {
    for width in [960., 1480.] {
        for mut lang in UiLang::ALL {
            let ctx = egui::Context::default();
            let preset = hive_core::find_preset("21").unwrap();
            let mut lab = Laboratory::new(
                parse_yaml_config(preset.yaml).unwrap(),
                Some(preset.id.into()),
                None,
                42,
            );
            lab.plan.steps = 4;
            lab.plan.discard = 2;
            lab.plan.samples = 2;
            lab.plan.seeds = vec![17, 42];
            lab.plan.order = 6;
            let p = lab.scan_plan().unwrap();
            let Output::Run(study) = worker::experiment(
                &lab.cfg,
                p,
                crate::lab::provenance::ProvenanceInput::default(),
                &|_, _| true,
            )
            .unwrap() else {
                panic!()
            };
            lab.last = Some(study);
            lab.show_example = true;
            lab.model_changed = true;
            lab.analysis_changed = true;
            lab.scan = false;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 720.),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                lab.show(ui, &mut lang, false, false);
            });
            out.textures_delta.clear();
        }
    }
}

pub(super) fn synthetic_observation(n: usize, z: usize, order: i32) -> Box<Observation> {
    use hive_analytics::{
        local::{LocalMap, Probe, ShellStats, Site},
        scattering::{ReciprocalPlane, ReciprocalPoint},
    };
    let side = (n as f32).cbrt().ceil() as usize;
    let len = side as f32 * 2.0;
    let mut sites = Vec::with_capacity(n);
    for i in 0..n {
        let ix = i % side;
        let iy = (i / side) % side;
        let iz = i / (side * side);
        let mut neighbors = Vec::with_capacity(z);
        for k in 1..=z {
            let j = (i + k) % n;
            if j != i {
                neighbors.push(j);
            }
        }
        sites.push(Site {
            id: i as u32,
            kind: (i % 2) as u32,
            position: [
                (ix as f32 + 0.25) * 2.0,
                (iy as f32 + 0.25) * 2.0,
                (iz as f32 + 0.25) * 2.0,
            ],
            neighbors: Some(neighbors),
            mean_distance: Some(2.0),
            shift: Some((i % 17) as f64 * 0.05),
            d2_min: Some((i % 13) as f64 * 0.02),
            dilation: Some(0.01),
            lost: Some(0),
        });
    }
    let mut points = Vec::with_capacity(2 * order as usize * (order as usize + 1));
    for h in 0..=order {
        for k in -order..=order {
            if h == 0 && k <= 0 {
                continue;
            }
            let r2 = (h * h + k * k) as f64;
            let intensity = if (h % 6 == 0) && (k % 6 == 0) {
                100.0 / (1.0 + r2 * 0.01)
            } else {
                1.0 / (1.0 + r2 * 0.05)
            };
            points.push(ReciprocalPoint {
                index: [h, k],
                intensity,
            });
        }
    }
    let map = LocalMap {
        step: 100,
        reference_step: Some(0),
        lengths: [len, len, len],
        is_3d: true,
        periodic: true,
        species: vec!["A".into(), "B".into()],
        probe: Probe {
            center: None,
            neighbor: None,
            cutoff: 2.5,
            target: Some(z as u32),
            angle_deg: Some(109.5),
        },
        sites,
        stats: ShellStats {
            centers: n,
            mean_coordination: z as f64,
            mismatches: Some(0),
            mean_distance: Some(2.0),
            distance_sd: Some(0.05),
            angle_rms_deg: Some(1.2),
            rms_shift: Some(0.1),
            fitted: n,
            mean_d2_min: Some(0.02),
            histogram: vec![0; z + 1],
        },
    };
    let plane = ReciprocalPlane {
        axes: [0, 1],
        spacing: [0.2, 0.2],
        particles: n,
        order,
        points,
    };
    Box::new(Observation {
        map,
        plane: Some(plane),
    })
}

pub(super) fn count_shapes(shapes: &[egui::epaint::ClippedShape]) -> usize {
    fn count_shape(s: &egui::epaint::Shape) -> usize {
        match s {
            egui::epaint::Shape::Vec(v) => v.iter().map(count_shape).sum(),
            egui::epaint::Shape::Noop => 0,
            _ => 1,
        }
    }
    shapes.iter().map(|cs| count_shape(&cs.shape)).sum()
}
