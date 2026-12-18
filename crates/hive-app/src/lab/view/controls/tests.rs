use super::*;

fn run_controls(ctx: &egui::Context, lab: &mut Laboratory, dirty: bool) -> Action {
    let mut action = Action::Stay;
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(340., 900.),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        egui::CentralPanel::no_frame().show(ui, |ui| {
            action = lab.controls(ui, UiLang::En, dirty);
        });
    });
    out.textures_delta.clear();
    action
}

#[test]
fn scan_controls_clamp_discard_and_samples_and_cell_controls_init_species() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    let ctx = egui::Context::default();

    // Scan mode clamps discard < steps and samples <= (steps - discard).min(64).
    lab.scan = true;
    lab.plan.steps = 10;
    lab.plan.discard = 25;
    lab.plan.samples = 99;
    assert!(matches!(run_controls(&ctx, &mut lab, false), Action::Stay));
    assert_eq!(lab.plan.discard, 9);
    assert_eq!(lab.plan.samples, 1);

    // Structure mode initializes edit.from when edit.edits > 0 and clears matching edit.to.
    lab.scan = false;
    lab.edit.edits = 2;
    lab.edit.from = None;
    lab.edit.to = Some(lab.cfg.species_names()[0].clone());
    assert!(matches!(run_controls(&ctx, &mut lab, false), Action::Stay));
    assert_eq!(
        lab.edit.from.as_deref(),
        Some(lab.cfg.species_names()[0].as_str())
    );
    assert_eq!(lab.edit.to, None);
    assert!(lab.model_changed);
}

#[test]
fn model_for_output_handles_prepared_and_missing_example_states() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 77);

    let (yaml, seed) = lab.model_for_output().unwrap();
    assert_eq!(seed, 77);
    assert!(yaml.len() <= hive_core::MAX_YAML_BYTES);

    // When show_example is set without a backing study, model_for_output returns an error.
    lab.show_example = true;
    lab.model_changed = false;
    assert!(lab.model_for_output().is_err());

    // Overriding the model falls back to prepared() with lab.seed.
    lab.model_changed = true;
    let (_, seed) = lab.model_for_output().unwrap();
    assert_eq!(seed, 77);
}

#[test]
fn crystal_sweep_axes_build_valid_strain_and_defect_plans_in_ui() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg.clone(), Some("21_graphene".into()), None, None, 42);
    let ctx = egui::Context::default();
    lab.scan = true;
    lab.points = 3;

    // Strain X sweep produces valid plan and passes validation.
    lab.sweep_axis = Some(SweepAxis::StrainAxis(0));
    lab.range = [-2.0, 2.0];
    assert!(matches!(run_controls(&ctx, &mut lab, false), Action::Stay));
    let strain_plan = lab.scan_plan().unwrap();
    assert_eq!(strain_plan.sweep_axis, Some(SweepAxis::StrainAxis(0)));
    assert_eq!(strain_plan.values, vec![-2.0, 0.0, 2.0]);
    assert!(strain_plan.base_edit.is_some());
    strain_plan.validate(&cfg).unwrap();

    // DefectCount sweep rounds values to integers and initializes base_edit.from.
    lab.sweep_axis = Some(SweepAxis::DefectCount);
    lab.range = [0.0, 2.0];
    assert!(matches!(run_controls(&ctx, &mut lab, false), Action::Stay));
    let defect_plan = lab.scan_plan().unwrap();
    assert_eq!(defect_plan.sweep_axis, Some(SweepAxis::DefectCount));
    assert_eq!(defect_plan.values, vec![0.0, 1.0, 2.0]);
    assert_eq!(
        defect_plan
            .base_edit
            .as_ref()
            .and_then(|e| e.from.as_deref()),
        Some("C")
    );
    defect_plan.validate(&cfg).unwrap();
}
