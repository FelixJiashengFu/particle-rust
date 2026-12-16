use super::*;

#[test]
fn math_face_covers_variables_and_nested_fraction_has_separate_baselines() {
    let ctx = egui::Context::default();
    let mut fonts = FontDefinitions::default();
    install_font(&mut fonts);
    ctx.set_fonts(fonts);
    let mut frame = ctx.run_ui(egui::RawInput::default(), |ui| {
        let family = FontFamily::Name(FONT.into());
        let id = FontId::new(16.0, family.clone());
        ui.fonts_mut(|f| assert!(f.has_glyphs(&id, "𝑣ℎ𝛼𝜌𝜓⟨⟩×±∫√")));
        let expr = Parser(r"\frac{C_V}{N k_{\mathrm{B}}}".chars().peekable()).row(false);
        assert_eq!(expr.plain(), "(C_(V)) / (N k_(B))");
        let laid = expr.layout(ui, &family, 16.0, Color32::WHITE);
        let mut numerator_bottom = f32::NEG_INFINITY;
        let mut denominator_top = f32::INFINITY;
        let rule_y = laid
            .marks
            .iter()
            .find(|(_, m)| matches!(m, Mark::Line(..)))
            .unwrap()
            .0
            .y;
        for (offset, mark) in &laid.marks {
            if let Mark::Text(g) = mark {
                let top = offset.y + g.mesh_bounds.top();
                let bottom = offset.y + g.mesh_bounds.bottom();
                if top < rule_y {
                    numerator_bottom = numerator_bottom.max(bottom);
                } else {
                    denominator_top = denominator_top.min(top);
                }
            }
        }
        assert!(numerator_bottom.is_finite() && numerator_bottom < rule_y - 1.0);
        assert!(denominator_top.is_finite() && denominator_top > rule_y + 1.0);

        let scientific = Parser(r"q_6^* = 2.5 × 10^{-4}".chars().peekable()).row(false);
        let layout = scientific.layout(ui, &family, 16.0, Color32::WHITE);
        let baseline = |text: &str| {
            layout
                .marks
                .iter()
                .find_map(|(offset, mark)| {
                    let Mark::Text(g) = mark else {
                        return None;
                    };
                    (g.text() == text)
                        .then(|| offset.y + g.rows[0].pos.y + g.rows[0].glyphs[0].pos.y)
                })
                .unwrap()
        };
        assert!(baseline("6") > baseline("𝑞"));
        assert!(baseline("*") < baseline("𝑞"));
        assert!(baseline("−4") < baseline("0"));
    });
    frame.textures_delta.clear();
}
