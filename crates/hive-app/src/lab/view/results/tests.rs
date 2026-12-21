use super::*;

#[test]
fn caption_covers_all_metrics_and_uncertainty_formats_estimates() {
    let labels: Vec<_> = Metric::ALL
        .iter()
        .map(|&m| UiLang::En.tr(metric_caption(m)))
        .collect();
    assert_eq!(labels.len(), Metric::ALL.len());
    assert!(labels.iter().all(|s| !s.is_empty()));

    assert_eq!(uncertainty(None), "—");
    assert_eq!(
        uncertainty(Some(Estimate {
            mean: 3.0,
            sem: None,
            seeds: 1,
            valid_seeds: 1,
            total_seeds: 1,
            valid_frames: 1,
            total_frames: 1,
        })),
        "3 ± —"
    );
    assert_eq!(
        uncertainty(Some(Estimate {
            mean: 1.5,
            sem: Some(0.25),
            seeds: 2,
            valid_seeds: 2,
            total_seeds: 2,
            valid_frames: 2,
            total_frames: 2,
        })),
        "1.5 ± 0.25"
    );
}

#[test]
fn headless_structure_and_results_render_empty_and_populated_states() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let run_results = |lab: &mut Laboratory, dirty: bool| {
        let mut action = Action::Stay;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1024., 768.),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                action = lab.results(ui, UiLang::En, dirty);
            });
        });
        out.textures_delta.clear();
        (action, out)
    };

    // Empty study state falls back cleanly without panicking.
    let (action, out) = run_results(&mut lab, false);
    assert!(matches!(action, Action::Stay));
    let empty_label = UiLang::En.tr(Msg::LabEmpty);
    assert!(out
        .platform_output
        .accesskit_update
        .as_ref()
        .unwrap()
        .nodes
        .iter()
        .any(|(_, n)| n.label() == Some(empty_label) || n.value() == Some(empty_label)));

    // Populate frame + study and render both structure (with ruler pick) and results.
    lab.plan.steps = 4;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.order = 5;
    lab.points = 2;
    lab.seeds = "13,27".into();
    let Output::Frame(frame) = worker::preview(&lab.cfg, &lab.plan, 42, 0, &|_, _| true).unwrap()
    else {
        panic!("expected frame")
    };
    let p = lab.scan_plan().unwrap();
    let Output::Run(study) =
        worker::experiment(&lab.cfg, p, Default::default(), &|_, _| true).unwrap()
    else {
        panic!("expected study")
    };
    lab.frame = Some(frame);
    lab.last = Some(study);
    lab.ruler.pick(Some(0));

    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1024., 768.),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        egui::CentralPanel::no_frame().show(ui, |ui| {
            lab.structure(ui, UiLang::En);
        });
    });
    out.textures_delta.clear();

    let (_, out) = run_results(&mut lab, true);
    let dirty_hint = UiLang::En.tr(Msg::LabDirty);
    assert!(out
        .platform_output
        .accesskit_update
        .as_ref()
        .unwrap()
        .nodes
        .iter()
        .any(|(_, n)| n.label() == Some(dirty_hint) || n.value() == Some(dirty_hint)));
}

#[test]
fn selecting_non_default_seed_and_step_replays_caches_and_binds_load_seed() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    let ctx = egui::Context::default();
    lab.plan.steps = 6;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.order = 5;
    lab.points = 2;
    lab.seeds = "13,27".into();
    let p = lab.scan_plan().unwrap();
    let Output::Run(study) =
        worker::experiment(&lab.cfg, p, Default::default(), &|_, _| true).unwrap()
    else {
        panic!("expected study")
    };
    lab.last = Some(study.clone());
    lab.study_gen = 1;

    // Select second seed (27) at first sample (index 0, step 4) of condition 1.
    lab.select_study_frame(&ctx, 1, 27, 0);
    assert!(lab.show_example && !lab.scan);
    assert!(lab.busy(), "should spawn background replay job");
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::En);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    assert!(lab.error.is_none(), "{:?}", lab.error);

    let cond = &study.conditions[1];
    let obs = lab
        .active_study_observation(cond)
        .expect("replayed observation should be cached");
    assert_eq!(obs.map.step, cond.trials[1].readings[0].step);

    // model_for_output emits the selected seed (27) instead of trials[0].seed (13).
    let (yaml, seed) = lab.model_for_output().unwrap();
    assert_eq!(seed, 27);
    assert_eq!(yaml, cond.yaml);
}

#[test]
fn num_handles_non_finite_values_without_nan_output() {
    assert_eq!(num(Some(f64::NAN)), "—");
    assert_eq!(num(Some(f64::INFINITY)), "—");
    assert_eq!(num(Some(f64::NEG_INFINITY)), "—");
    assert_eq!(num(Some(0.0)), "0");
}
