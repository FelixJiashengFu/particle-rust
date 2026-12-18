use super::*;
use egui::Pos2;

fn key_event(key: Key, modifiers: Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

fn has_focus_ring_rect(shapes: &[egui::epaint::ClippedShape]) -> bool {
    let (core, halo) = glass::focus_ring_colors();
    let mut saw_core = false;
    let mut saw_halo = false;
    fn scan(
        shape: &egui::epaint::Shape,
        core: Color32,
        halo: Color32,
        sc: &mut bool,
        sh: &mut bool,
    ) {
        match shape {
            egui::epaint::Shape::Rect(r) => {
                if r.stroke.color == core {
                    *sc = true;
                }
                if r.stroke.color == halo {
                    *sh = true;
                }
            }
            egui::epaint::Shape::Vec(v) => {
                for s in v {
                    scan(s, core, halo, sc, sh);
                }
            }
            _ => {}
        }
    }
    for cs in shapes {
        scan(&cs.shape, core, halo, &mut saw_core, &mut saw_halo);
    }
    saw_core && saw_halo
}

fn sample_obs_and_study() -> (Box<Observation>, Arc<Study>, SimulationConfig) {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut plan = Plan::new(&cfg);
    plan.steps = 4;
    plan.discard = 2;
    plan.samples = 2;
    plan.order = 5;
    plan.seeds = vec![13, 27];
    plan.parameter = Some(cfg.live_params[0].path.clone());
    plan.values = vec![
        cfg.live_params[0].min,
        (cfg.live_params[0].min + cfg.live_params[0].max) * 0.5,
        cfg.live_params[0].max,
    ];
    let Output::Frame(obs) = worker::preview(&cfg, &plan, 42, 0, &|_, _| true).unwrap() else {
        panic!("expected frame")
    };
    let Output::Run(study) =
        worker::experiment(&cfg, plan, Default::default(), &|_, _| true).unwrap()
    else {
        panic!("expected study")
    };
    (obs, study, cfg)
}

#[test]
fn tab_focus_paints_focus_rings_and_exposes_accesskit_labels_on_all_three_plots() {
    let (obs, study, _) = sample_obs_and_study();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut ruler = ruler::Ruler::default();
    let mut map_cursor = None;
    let mut peak_cursor = None;
    let mut case = 0usize;
    let mut cache = cache::ViewCache::default();
    let colors = vec![Palette::default().accent];
    let obs_key = cache::ObsKey::new(1, &obs, false, 0);
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(600., 900.));

    let mut map_vp = viewport::Viewport2D::default();
    let mut diff_vp = viewport::Viewport2D::default();
    let mut run = |events: Vec<egui::Event>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    MapView {
                        lang: UiLang::En,
                        map: &obs.map,
                        axes: [0, 1],
                        colors: &colors,
                        mode: Paint::Species,
                        ruler: &mut ruler,
                        cursor: &mut map_cursor,
                        cache: &mut cache,
                        obs_key,
                        viewport: &mut map_vp,
                    }
                    .draw(ui, 240.);
                    if let Some(plane) = &obs.plane {
                        diffraction(
                            ui,
                            UiLang::En,
                            plane,
                            240.,
                            &mut peak_cursor,
                            &mut cache,
                            obs_key,
                            &mut diff_vp,
                        );
                    }
                    response(ui, UiLang::En, &study, Metric::Coordination, &mut case);
                });
            },
        );
        out.textures_delta.clear();
        out
    };

    let first = run(vec![]);
    let update = first
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    for expected in [
        UiLang::En.tr(Msg::LabReal),
        UiLang::En.tr(Msg::LabDiffraction),
        UiLang::En.tr(Msg::LabCurve),
    ] {
        assert!(
            update
                .nodes
                .iter()
                .any(|(_, n)| n.role() == Role::Canvas && n.label() == Some(expected)),
            "missing Role::Canvas AccessKit node labeled {expected:?}"
        );
    }

    for step in 0..3 {
        let out = run(vec![key_event(Key::Tab, Modifiers::NONE)]);
        assert!(
            has_focus_ring_rect(&out.shapes),
            "expected focus ring on Tab step {step}"
        );
    }
}

#[test]
fn keyboard_map_navigation_picking_backspace_and_escape_without_returning() {
    let (obs, _, cfg) = sample_obs_and_study();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    lab.frame = Some(obs);
    let mut lang = UiLang::En;
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(1280., 900.));

    let mut run = |lab: &mut Laboratory, events: Vec<egui::Event>| {
        let mut action = Action::Stay;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                action = lab.show(ui, &mut lang, false, false);
            },
        );
        out.textures_delta.clear();
        (action, out)
    };

    run(&mut lab, vec![]);
    let mut focused = false;
    for _ in 0..40 {
        let (action, _) = run(&mut lab, vec![key_event(Key::Tab, Modifiers::NONE)]);
        assert!(matches!(action, Action::Stay));
        if lab.map_cursor.is_some() {
            focused = true;
            break;
        }
    }
    assert!(
        focused,
        "Tab should reach MapView and initialize map_cursor"
    );
    assert_eq!(lab.map_cursor, Some(0));
    run(&mut lab, vec![]);

    run(&mut lab, vec![key_event(Key::ArrowRight, Modifiers::NONE)]);
    assert_eq!(lab.map_cursor, Some(1));
    run(&mut lab, vec![key_event(Key::Enter, Modifiers::NONE)]);
    assert_eq!(lab.ruler.0, vec![1]);

    run(&mut lab, vec![key_event(Key::ArrowRight, Modifiers::SHIFT)]);
    assert_eq!(lab.map_cursor, Some(11));
    let (_, out) = run(&mut lab, vec![key_event(Key::Space, Modifiers::NONE)]);
    assert_eq!(lab.ruler.0, vec![1, 11]);
    let update = out.platform_output.accesskit_update.unwrap();
    assert!(
        update
            .nodes
            .iter()
            .any(|(_, n)| n.role() == Role::Status && n.label().is_some_and(|s| s.contains("AB "))),
        "live status should announce ruler bond length after picking two sites"
    );

    run(&mut lab, vec![key_event(Key::Backspace, Modifiers::NONE)]);
    assert_eq!(lab.ruler.0, vec![1]);

    let (action, _) = run(&mut lab, vec![key_event(Key::Escape, Modifiers::NONE)]);
    assert!(matches!(action, Action::Stay));
    assert!(lab.ruler.0.is_empty());

    lab.map_cursor = Some(5);
    lab.peak_cursor = Some(3);
    lab.obs_version = lab.obs_version.wrapping_add(1);
    run(&mut lab, vec![]);
    assert_eq!(lab.map_cursor, None);
    assert_eq!(lab.peak_cursor, None);
}

#[test]
fn keyboard_arrows_step_diffraction_peaks_and_response_conditions() {
    let (obs, study, _) = sample_obs_and_study();
    let plane = obs.plane.as_ref().expect("periodic preset has plane");
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut cache = cache::ViewCache::default();
    let obs_key = cache::ObsKey::new(1, &obs, false, 0);
    let mut peak_cursor = None;
    let mut case = 0usize;
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(600., 600.));

    let mut diff_vp = viewport::Viewport2D::default();
    let mut run_diff = |events: Vec<egui::Event>, cursor: &mut Option<usize>| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    diffraction(
                        ui,
                        UiLang::En,
                        plane,
                        240.,
                        cursor,
                        &mut cache,
                        obs_key,
                        &mut diff_vp,
                    );
                });
            },
        );
        out.textures_delta.clear();
        out
    };

    run_diff(vec![], &mut peak_cursor);
    run_diff(vec![key_event(Key::Tab, Modifiers::NONE)], &mut peak_cursor);
    assert_eq!(peak_cursor, Some(0));
    let out = run_diff(
        vec![key_event(Key::ArrowRight, Modifiers::NONE)],
        &mut peak_cursor,
    );
    assert_eq!(peak_cursor, Some(1));
    let update = out.platform_output.accesskit_update.unwrap();
    assert!(
        update
            .nodes
            .iter()
            .any(|(_, n)| n.role() == Role::Status && n.label().is_some_and(|s| s.contains("S="))),
        "diffraction live status should announce active Bragg peak"
    );
    run_diff(vec![key_event(Key::End, Modifiers::NONE)], &mut peak_cursor);
    assert_eq!(peak_cursor, Some(plane.points.len() - 1));
    run_diff(
        vec![key_event(Key::Home, Modifiers::NONE)],
        &mut peak_cursor,
    );
    assert_eq!(peak_cursor, Some(0));

    let ctx_resp = egui::Context::default();
    ctx_resp.enable_accesskit();
    let run_resp = |events: Vec<egui::Event>, case: &mut usize| {
        let mut out = ctx_resp.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    response(ui, UiLang::En, &study, Metric::Coordination, case);
                });
            },
        );
        out.textures_delta.clear();
        out
    };

    run_resp(vec![], &mut case);
    run_resp(vec![key_event(Key::Tab, Modifiers::NONE)], &mut case);
    run_resp(vec![key_event(Key::ArrowRight, Modifiers::NONE)], &mut case);
    assert_eq!(case, 1);
    run_resp(vec![key_event(Key::End, Modifiers::NONE)], &mut case);
    assert_eq!(case, study.conditions.len() - 1);
    run_resp(vec![key_event(Key::ArrowLeft, Modifiers::NONE)], &mut case);
    assert_eq!(case, study.conditions.len() - 2);
}
