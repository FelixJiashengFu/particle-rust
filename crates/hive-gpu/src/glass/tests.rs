use super::*;

#[test]
fn gpu_layout_matches_wgsl_struct() {
    assert_eq!(std::mem::size_of::<GlassShapeGpu>(), 11 * 16);
    assert_eq!(std::mem::size_of::<GlassGlobalsGpu>(), 4 * 16);
    // The uniform array of shapes must fit the WebGPU default uniform binding limit.
    assert!(std::mem::size_of::<GlassShapeGpu>() * MAX_GLASS_SHAPES <= 16 * 1024);
}

#[test]
fn unit_is_bounded_for_pills_and_panels() {
    let pill = GlassShape::new([0.0, 0.0, 200.0, 40.0], 20.0, GlassMaterial::lens());
    assert!((pill.unit(1.0) - 40.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
    let panel = GlassShape::new([0.0, 0.0, 360.0, 800.0], 24.0, GlassMaterial::panel_dark());
    assert!((panel.unit(1.0) - 96.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
    assert!((panel.unit(2.0) - 192.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
    let tiny = GlassShape::new([0.0, 0.0, 4.0, 4.0], 2.0, GlassMaterial::default());
    assert!((tiny.unit(1.0) - 16.0 / GLASS_DESIGN_HEIGHT).abs() < 1e-6);
}

#[test]
fn packing_orders_rect_and_clamps_radius() {
    let shape = GlassShape::new([300.0, 140.0, 100.0, 40.0], 500.0, GlassMaterial::lens());
    let g = shape.to_gpu(1.0);
    assert_eq!(g.rect, [200.0, 90.0, 100.0, 50.0]);
    assert_eq!(g.form[0], 50.0, "radius is clamped to a pill");
    assert!(g.form[3] > 16.0, "a shadow needs room past the shape");
}

#[test]
fn packing_sanitises_non_finite_input() {
    let material = GlassMaterial {
        refraction: f32::NAN,
        tint_cover: f32::INFINITY,
        frost_px: -3.0,
        shadow: f32::NAN,
        ..GlassMaterial::panel_dark()
    };
    let mut shape = GlassShape::new([0.0, 0.0, f32::NAN, 50.0], f32::NAN, material);
    shape.opacity = f32::NAN;
    let g = shape.to_gpu(f32::NAN);
    let all: Vec<f32> = bytemuck::cast_slice::<GlassShapeGpu, f32>(&[g]).to_vec();
    assert!(all.iter().all(|v| v.is_finite()), "{g:?}");
    assert_eq!(g.optics[3], 0.0);
    assert_eq!(g.misc[2], 1.0);
}

#[test]
fn kit_constants_are_carried_into_the_uniforms() {
    let g = GlassShape::new([0.0, 0.0, 120.0, 120.0], 60.0, GlassMaterial::default()).to_gpu(1.0);
    assert!((g.look[0] - 0.55).abs() < 1e-6, "uRim = 0.55 × strength");
    assert!((g.look[1] - 0.02).abs() < 1e-6, "uFresnel = 0.02");
    assert!((g.look[2] - 0.1).abs() < 1e-6, "uInner = 0.1 × strength");
    assert!((g.look[3] - 0.3).abs() < 1e-6, "uTopRefl = 0.3 × strength");
    assert!(
        (g.look2[0] - 0.08).abs() < 1e-6,
        "uCaustic = 0.08 × strength"
    );
    assert!(
        (g.look2[2] - 0.35).abs() < 1e-6,
        "uEdgeBand = 0.35 × bendDepth"
    );
    assert!((g.look2[3] - 1.6).abs() < 1e-6, "uBendCurve = 1.6");
    assert!(
        (g.extra[3] - 0.02).abs() < 1e-6,
        "uTopBase = 0.02 × strength"
    );
}

#[test]
fn opaque_material_hides_the_scene() {
    let m = GlassMaterial::panel_dark().opaque();
    assert!(m.tint_cover >= 0.94);
    assert_eq!(m.mirror, 0.0);
    assert_eq!(m.frost_px, 0.0, "no frost work under an opaque tint");
}
