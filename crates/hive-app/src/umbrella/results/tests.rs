use super::*;
use serde_json::json;

fn profile() -> Value {
    json!({
        "unit":"nm","min":0.0,"max":3.0,"iterations":14,"residual":1e-10,
        "warnings":["internal_sampling_gap","weak_peak_support"],
        "bins":[
            {"center":0.5,"count":2,"contributing_windows":1,"free_energy_kbt":0.0,"probability":0.6},
            {"center":1.5,"count":0,"contributing_windows":0,"free_energy_kbt":null,"probability":0.0},
            {"center":2.5,"count":40,"contributing_windows":2,"free_energy_kbt":0.405465,"probability":0.4}
        ],
        "bootstrap":{"reference_bin":2,"requested":100,"solved_with_reference":94,"block_size":3,
            "intervals":[{"lower_kbt":-0.15,"upper_kbt":0.2},{},{}]},
        "windows":[{"label":"w00","center":1.0,"count":20,"kappa":3.0,"offset_kbt":0.4},
            {"label":"w01","center":2.0,"count":22,"kappa":3.0,"offset_kbt":0.7}],
        "adjacent_overlap":[{"coefficient":0.32}],"sampling":[{"stride":10},{"stride":10}]
    })
}

#[test]
fn gaps_stay_empty_and_reference_uses_the_wham_gauge() {
    let input = profile();
    let reference = json!({"subtracted_offset_kbt":0.25,"bins":[
        {"center_nm":1.5,"reference_kbt":0.8},{"center_nm":2.5,"reference_kbt":0.1}]});
    let bins = collect_bins(&input, &input, &reference);
    assert_eq!(bins[1].probability, None);
    assert_eq!(bins[1].analytic, None);
    assert_eq!(bins[2].analytic, Some(0.35));
    let mut results = Results::new();
    results.initialize(&bins, &input);
    assert_eq!(results.anchor, Some(2));
    assert_eq!(results.cursor, 0);
    assert_eq!(results.limits(&bins), (-0.15, 0.405465));
    results.probability = true;
    assert_eq!(results.limits(&bins), (0., 0.6));
}

#[test]
fn renders_both_scales_with_and_without_overlays_in_every_language() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let input = profile();
    let mb = json!({"bins":input["bins"],"comparison":{"passed":false,"rmse_kbt":0.4,"total_variation":0.1}});
    let reference = json!({"passed":true,"subtracted_offset_kbt":0.25,"bins":[{"center_nm":2.5,"reference_kbt":0.1}]});
    let mut panel = Results::new();
    for l in UiLang::ALL {
        for (width, probability) in [(350., false), (960., true), (1400., false)] {
            panel.probability = probability;
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width, 920.),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(raw, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    panel.show(
                        ui,
                        l,
                        &input,
                        (width > 350.).then_some(&mb),
                        (width > 350.).then_some(&reference),
                    );
                });
            });
            output.textures_delta.clear();
            assert!(!output.shapes.is_empty());
            assert!(output.platform_output.accesskit_update.is_some());
        }
    }
}
