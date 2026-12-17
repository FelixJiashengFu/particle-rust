use hive_core::BoundaryMode;

use super::a11y::{force_field_param_a11y_name, live_param_a11y_name, param_reset_label};
use super::*;
use crate::app_state::StudioState;
use crate::ui::test_support::click_events;

fn test_state() -> StudioState {
    let yaml = r#"
simulation:
  boundary: soft_wall
  size: { width: 20, height: 20, depth: 20 }
  threeDimensions: true
particles:
  A:
    count: 10
    mass: 1.0
    radius: 0.5
"#;
    let mut state = StudioState::from_yaml(yaml, None, None, 42, UiLang::En).unwrap();
    state
        .sim
        .base_config_mut_for_test()
        .live_params
        .push(hive_core::LiveParamSpec {
            path: "pairwise[0].lj.epsilon".into(),
            label: "lj.epsilon".into(),
            default: 1.0,
            min: 0.1,
            max: 5.0,
        });
    state
}

fn run_params_frame(
    ctx: &egui::Context,
    sim: &mut SimConfigState,
    chrome: &mut UiChromeState,
    events: Vec<egui::Event>,
) -> (bool, egui::FullOutput) {
    let mut changed = false;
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
            changed = show_params_tab(ui, sim, chrome);
        });
    });
    out.textures_delta.clear();
    (changed, out)
}

fn find_topmost_node_center(out: &egui::FullOutput, label: &str) -> Option<egui::Pos2> {
    let update = out.platform_output.accesskit_update.as_ref()?;
    let ppp = out.pixels_per_point;
    update
        .nodes
        .iter()
        .filter(|(_, node)| node.label().is_some_and(|l| l == label))
        .filter_map(|(_, node)| {
            let b = node.bounds()?;
            Some(egui::pos2(
                ((b.x0 + b.x1) * 0.5) as f32 / ppp,
                ((b.y0 + b.y1) * 0.5) as f32 / ppp,
            ))
        })
        .min_by(|a, b| a.y.total_cmp(&b.y))
}

#[test]
fn headless_reset_all_button_clears_param_and_sim_overrides() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut state = test_state();
    let param_path = state.sim.base_config().live_params[0].path.clone();
    state.set_param_override(&param_path, 2.5);
    state.update_sim_overrides(|s| s.dt = Some(0.005));
    assert!(!state.sim.overrides().is_empty());

    let _ = run_params_frame(&ctx, &mut state.sim, &mut state.chrome, vec![]);
    let (_, out) = run_params_frame(&ctx, &mut state.sim, &mut state.chrome, vec![]);
    let reset_all_pos = find_topmost_node_center(&out, "Reset All").expect("Reset All button");

    let (changed, _) = run_params_frame(
        &ctx,
        &mut state.sim,
        &mut state.chrome,
        click_events(reset_all_pos),
    );
    assert!(changed);
    assert!(state.sim.overrides().is_empty());
    assert!((state.current_param_value(&param_path, 1.0) - 1.0).abs() < 1e-6);
}

#[test]
fn headless_single_param_reset_button_restores_yaml_default() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut state = test_state();
    let param_path = state.sim.base_config().live_params[0].path.clone();
    state.sim.insert_param_override_for_test(&param_path, 3.0);
    state.update_sim_overrides(|s| s.max_velocity = Some(42.0));
    assert!(state.has_param_override(&param_path));

    let _ = run_params_frame(&ctx, &mut state.sim, &mut state.chrome, vec![]);
    let (_, out) = run_params_frame(&ctx, &mut state.sim, &mut state.chrome, vec![]);
    let reset_pos =
        find_topmost_node_center(&out, "Reset lj.epsilon").expect("per-param Reset button");

    let (changed, _) = run_params_frame(
        &ctx,
        &mut state.sim,
        &mut state.chrome,
        click_events(reset_pos),
    );
    assert!(changed);
    assert!(!state.has_param_override(&param_path));
    // Unrelated sim override must remain intact.
    assert_eq!(state.sim.overrides().sim.max_velocity, Some(42.0));
}

#[test]
fn params_combo_boxes_link_accesskit_labels() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut out = ctx.run_ui(Default::default(), |ui| {
        let _ = show_params_tab(ui, &mut state.sim, &mut state.chrome);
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

    for expected in ["Boundary", "Integrator", "Thermostat"] {
        assert!(
            combo_labels.iter().any(|l| l == expected),
            "missing labelled_by `{expected}` in {combo_labels:?}"
        );
    }
}

#[test]
fn params_controls_and_dynamic_sliders_expose_accesskit_names_in_all_locales() {
    for lang in UiLang::ALL {
        let preset = &hive_core::builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
        // Ensure SoftWall section renders (all 9 sim_field_row controls).
        state.update_sim_overrides(|s| s.boundary = Some(BoundaryMode::SoftWall));
        // Add a live_params slider with canonical symbol so live_params_section renders.
        state
            .sim
            .base_config_mut_for_test()
            .live_params
            .push(hive_core::LiveParamSpec {
                path: "pairwise[0].lj.epsilon".into(),
                label: "lj.epsilon".into(),
                default: 1.0,
                min: 0.1,
                max: 5.0,
            });
        // Override first editable force-field param so its CollapsingHeader defaults open.
        let editable =
            crate::ui::param_metadata::list_editable_force_params(state.sim.base_config());
        if let Some(first) = editable.first() {
            state.set_param_override(&first.path, first.value + 0.1);
        }

        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(500.0, 2400.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            let _ = show_params_tab(ui, &mut state.sim, &mut state.chrome);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let controls: Vec<(egui::Role, Option<String>)> = update
            .nodes
            .iter()
            .filter(|(_, n)| matches!(n.role(), egui::Role::Slider | egui::Role::SpinButton))
            .map(|(_, n)| {
                (
                    n.role(),
                    crate::ui::theme::accesskit_resolved_name(&update, n),
                )
            })
            .collect();

        assert!(
            controls.len() >= 10,
            "{lang:?}: expected at least 10 sliders/dragvalues in params_tab, got {}",
            controls.len()
        );
        for (role, name) in &controls {
            assert!(
                name.as_deref().is_some_and(|s| !s.is_empty()),
                "{lang:?}: unlabeled {role:?} in params_tab: {controls:?}"
            );
        }

        let names: Vec<&str> = controls.iter().filter_map(|(_, n)| n.as_deref()).collect();
        for msg in [
            Msg::TimeStep,
            Msg::PassesFrame,
            Msg::TargetMeanSquaredSpeed,
            Msg::ThermoCoupling,
            Msg::Maxvelocity,
            Msg::Maxforce,
            Msg::LangevinFriction,
            Msg::WallLengthScale,
            Msg::WallEnergyScale,
        ] {
            let expected = lang.tr(msg);
            assert!(
                names.contains(&expected),
                "{lang:?}: missing sim_field_row name `{expected}` in {names:?}"
            );
        }
        let expected_live = live_param_a11y_name(lang, "lj.epsilon", "pairwise[0].lj.epsilon");
        assert!(
            names.contains(&expected_live.as_str()),
            "{lang:?}: missing live_params slider `{expected_live}` in {names:?}"
        );
        if let Some(first) = editable.first() {
            let expected_ff = force_field_param_a11y_name(lang, &first.group, &first.label);
            assert!(
                names.contains(&expected_ff.as_str()),
                "{lang:?}: missing force_field slider `{expected_ff}` in {names:?}"
            );
        }
    }
}

#[test]
fn overridden_param_reset_buttons_emit_unique_localized_accesskit_labels() {
    let preset = &hive_core::builtin_presets()[0];
    for lang in UiLang::ALL {
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
        state
            .sim
            .base_config_mut_for_test()
            .live_params
            .push(hive_core::LiveParamSpec {
                path: "pairwise[0].lj.epsilon".into(),
                label: "lj.epsilon".into(),
                default: 1.0,
                min: 0.1,
                max: 5.0,
            });
        state
            .sim
            .insert_param_override_for_test("pairwise[0].lj.epsilon", 2.5);
        state.update_sim_overrides(|s| {
            s.dt = Some(0.005);
            s.boundary = Some(BoundaryMode::Reflect);
        });
        let editable =
            crate::ui::param_metadata::list_editable_force_params(state.sim.base_config());
        let force_item = editable
            .iter()
            .find(|it| it.path != "pairwise[0].lj.epsilon")
            .expect("at least one editable force param");
        let force_target = format!("{}: {}", force_item.group, force_item.label);
        state.set_param_override(&force_item.path, force_item.value + 0.25);

        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
        let _ = run_params_frame(&ctx, &mut state.sim, &mut state.chrome, vec![]);
        let (_, out) = run_params_frame(&ctx, &mut state.sim, &mut state.chrome, vec![]);
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let reset_word = lang.tr(Msg::Reset);
        for (_, node) in &update.nodes {
            if node.role() == egui::Role::Button {
                assert_ne!(
                    node.label(),
                    Some(reset_word),
                    "{lang:?}: bare Reset button found"
                );
            }
        }

        let expected = [
            param_reset_label(lang, "lj.epsilon"),
            param_reset_label(lang, lang.tr(Msg::TimeStep)),
            param_reset_label(lang, lang.tr(Msg::Boundary)),
            param_reset_label(lang, &force_target),
        ];
        for label in &expected {
            assert!(
                label.contains(reset_word),
                "{lang:?}: Label in Name violated for {label:?}"
            );
            let matches: Vec<_> = update
                .nodes
                .iter()
                .filter(|(_, n)| {
                    n.role() == egui::Role::Button && n.label() == Some(label.as_str())
                })
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "{lang:?}: expected exactly one Reset button labeled {label:?}, found {}",
                matches.len()
            );
            let b = matches[0].1.bounds().expect("reset bounds");
            assert!(
                b.x1 - b.x0 >= 24.0 && b.y1 - b.y0 >= 24.0,
                "{lang:?}: Reset button {label:?} too small: {b:?}"
            );
        }
    }
}
