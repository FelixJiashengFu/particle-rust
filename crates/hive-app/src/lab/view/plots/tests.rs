use super::*;
use crate::ui::themes::{luminance, AppearanceState, THEMES};
use egui::Pos2;

fn contrast_ratio(a: f32, b: f32) -> f32 {
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

fn rgb_array(c: Color32) -> [f32; 3] {
    [
        c.r() as f32 / 255.0,
        c.g() as f32 / 255.0,
        c.b() as f32 / 255.0,
    ]
}

fn composite_over(fg: Color32, bg: [f32; 3]) -> [f32; 3] {
    let a = fg.a() as f32 / 255.0;
    let inv = 1.0 - a;
    [
        (fg.r() as f32 / 255.0 + bg[0] * inv).clamp(0.0, 1.0),
        (fg.g() as f32 / 255.0 + bg[1] * inv).clamp(0.0, 1.0),
        (fg.b() as f32 / 255.0 + bg[2] * inv).clamp(0.0, 1.0),
    ]
}

#[test]
fn plot_theme_and_surface_meet_wcag_contrast_across_all_thirty_themes() {
    assert_eq!(THEMES.len(), 30);
    for t in THEMES {
        let p = AppearanceState {
            theme_id: t.id.into(),
            ..Default::default()
        }
        .palette();
        let surface_lum = luminance(rgb_array(surface_fill(&p)));
        assert!(
            contrast_ratio(luminance(rgb_array(p.text)), surface_lum) >= 7.0,
            "{}: panel text contrast",
            t.id
        );

        let theme = PlotTheme::from_palette(&p);
        let canvas_rgb = rgb_array(theme.canvas);
        let canvas_lum = luminance(canvas_rgb);

        let hi_cr = contrast_ratio(luminance(rgb_array(theme.highlight)), canvas_lum);
        assert!(hi_cr >= 7.0, "{}: highlight {hi_cr:.2} < 7.0", t.id);

        for (name, color) in [
            ("label", theme.label),
            ("primary", theme.primary),
            ("alert", theme.alert),
            ("heat_low", theme.heat_low),
            ("peak_high", theme.peak_high),
        ] {
            let cr = contrast_ratio(luminance(rgb_array(color)), canvas_lum);
            assert!(cr >= 4.5, "{}: {name} {cr:.2} < 4.5", t.id);
        }

        let peak_low_cr = contrast_ratio(luminance(rgb_array(theme.peak_low)), canvas_lum);
        assert!(
            peak_low_cr >= 3.0,
            "{}: peak_low {peak_low_cr:.2} < 3.0",
            t.id
        );

        for (name, stroke) in [("grid", theme.grid), ("link", theme.link)] {
            let composited = composite_over(stroke, canvas_rgb);
            let cr = contrast_ratio(luminance(composited), canvas_lum);
            assert!(cr >= 3.0, "{}: {name} {cr:.2} < 3.0", t.id);
        }
    }
}

#[test]
fn aspect_and_projection_handle_periodic_and_non_periodic_maps() {
    let fitted = aspect(Rect::from_min_size(Pos2::ZERO, vec2(400., 200.)), 1.0);
    assert!((fitted.width() - 200.).abs() < 1e-4);
    assert!((fitted.height() - 200.).abs() < 1e-4);
    assert_eq!(fitted.center(), pos2(200., 100.));

    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let snap = hive_core::CpuSimulation::new(&cfg, 7).snapshot();
    let mut map = hive_analytics::local::local_map(&snap, None, defaults(&cfg).0).unwrap();

    let periodic_proj = MapProjection::new(&map, [0, 1]);
    let p0 = periodic_proj.normalize([0.0, 0.0, 0.0]);
    let p_wrap = periodic_proj.normalize([map.lengths[0], map.lengths[1], 0.0]);
    assert!((p0[0] - p_wrap[0]).abs() < 1e-3);
    assert!((p0[1] - p_wrap[1]).abs() < 1e-3);

    map.periodic = false;
    map.sites[0].position = [-5.0, map.lengths[1] + 5.0, 0.0];
    let open_proj = MapProjection::new(&map, [0, 1]);
    let top_left = open_proj.normalize(map.sites[0].position);
    assert!((top_left[0]).abs() < 1e-3);
    assert!((top_left[1] - 1.0).abs() < 1e-3);
}

#[test]
fn spot_modes_and_heat_clamping_behave_as_expected() {
    let site = Site {
        id: 1,
        kind: 0,
        position: [0.0; 3],
        neighbors: Some(vec![1, 2, 3]),
        mean_distance: None,
        shift: Some(0.25),
        d2_min: Some(0.5),
        dilation: None,
        lost: None,
    };
    assert_eq!(spot(Paint::Species, &site, Some(3)), None);
    assert_eq!(spot(Paint::Coordination, &site, None), Some(3.0));
    assert_eq!(spot(Paint::Coordination, &site, Some(5)), Some(2.0));
    assert_eq!(spot(Paint::Displacement, &site, None), Some(0.25));
    assert_eq!(spot(Paint::Nonaffinity, &site, None), Some(0.5));

    let theme = PlotTheme::from_palette(&Palette::default());
    assert_eq!(theme.heat(-1.0), theme.heat_low);
    assert_eq!(theme.heat(0.5), theme.primary);
    assert_eq!(theme.heat(2.0), theme.alert);
}

#[test]
fn headless_map_diffraction_and_response_render_and_pick() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut plan = Plan::new(&cfg);
    plan.steps = 4;
    plan.discard = 2;
    plan.samples = 2;
    plan.order = 5;
    plan.seeds = vec![13, 27];
    plan.parameter = Some(cfg.live_params[0].path.clone());
    plan.values = vec![cfg.live_params[0].min, cfg.live_params[0].max];

    let Output::Frame(obs) = worker::preview(&cfg, &plan, 42, 0, &|_, _| true).unwrap() else {
        panic!("expected frame")
    };
    let Output::Run(study) =
        worker::experiment(&cfg, plan, Default::default(), &|_, _| true).unwrap()
    else {
        panic!("expected study")
    };

    let ctx = egui::Context::default();
    let mut ruler = ruler::Ruler::default();
    let colors = vec![Palette::default().accent];
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(400., 300.));
    let projection = MapProjection::new(&obs.map, [0, 1]);
    let rect = aspect(screen.shrink(23.), projection.ratio);
    let [x, y] = projection.normalize(obs.map.sites[0].position);
    let target_pos = pos2(
        rect.left() + x * rect.width(),
        rect.bottom() - y * rect.height(),
    );
    let obs_key = cache::ObsKey::new(1, &obs, false, 0);
    let mut cache = cache::ViewCache::default();
    let mut map_vp = viewport::Viewport2D::default();
    let mut diff_vp = viewport::Viewport2D::default();
    let mut map_cursor = None;
    let mut peak_cursor = None;

    let mut run_map =
        |events: Vec<egui::Event>, ruler: &mut ruler::Ruler, cursor: &mut Option<usize>| {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    MapView {
                        lang: UiLang::En,
                        map: &obs.map,
                        axes: [0, 1],
                        colors: &colors,
                        mode: Paint::Species,
                        ruler,
                        cursor,
                        cache: &mut cache,
                        obs_key,
                        viewport: &mut map_vp,
                    }
                    .draw(ui, 300.);
                });
            });
            out.textures_delta.clear();
        };

    run_map(vec![], &mut ruler, &mut map_cursor);
    for pressed in [true, false] {
        run_map(
            vec![
                egui::Event::PointerMoved(target_pos),
                egui::Event::PointerButton {
                    pos: target_pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            &mut ruler,
            &mut map_cursor,
        );
    }
    assert_eq!(ruler.0.len(), 1);

    let mut case = 0usize;
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(500., 600.))),
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        egui::CentralPanel::no_frame().show(ui, |ui| {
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
            ui.push_id("angle-metric", |ui| {
                response(ui, UiLang::En, &study, Metric::AngleRms, &mut case);
            });
        });
    });
    out.textures_delta.clear();
    assert_eq!(case, 0);
}

#[test]
fn wavevector_metrics_and_diffraction_readout_compute_k_and_d_spacing() {
    let spacing = [0.5, 1.0];
    let (k_mag, d_spacing) = wavevector_metrics(6, 4, spacing);
    // (6 * 0.5).hypot(4 * 1.0) = 3.hypot(4) = 5.0
    assert!((k_mag - 5.0).abs() < 1e-12);
    assert!((d_spacing.unwrap() - std::f64::consts::TAU / 5.0).abs() < 1e-12);

    let (zero_k, zero_d) = wavevector_metrics(0, 0, spacing);
    assert_eq!(zero_k, 0.0);
    assert!(zero_d.is_none());

    let text = format_diffraction_readout(6, 4, 42.5, spacing);
    assert!(text.contains("(6, 4)"), "missing (h,k) in {text}");
    assert!(text.contains("S ="), "missing S in {text}");
    assert!(text.contains("|k| = 5"), "missing |k| in {text}");
    assert!(text.contains("d ="), "missing d in {text}");
}

#[test]
fn map_scroll_zooms_and_drag_pans_without_triggering_ruler_pick() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let plan = Plan::new(&cfg);
    let Output::Frame(obs) = worker::preview(&cfg, &plan, 42, 0, &|_, _| true).unwrap() else {
        panic!("expected frame")
    };
    let ctx = egui::Context::default();
    let mut ruler = ruler::Ruler::default();
    let colors = vec![Palette::default().accent];
    let screen = Rect::from_min_size(Pos2::ZERO, vec2(400., 300.));
    let obs_key = cache::ObsKey::new(1, &obs, false, 0);
    let mut cache = cache::ViewCache::default();
    let mut map_vp = viewport::Viewport2D::default();
    let mut map_cursor = None;

    let mut run_map =
        |events: Vec<egui::Event>, ruler: &mut ruler::Ruler, vp: &mut viewport::Viewport2D| {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    MapView {
                        lang: UiLang::En,
                        map: &obs.map,
                        axes: [0, 1],
                        colors: &colors,
                        mode: Paint::Species,
                        ruler,
                        cursor: &mut map_cursor,
                        cache: &mut cache,
                        obs_key,
                        viewport: vp,
                    }
                    .draw(ui, 300.);
                });
            });
            out.textures_delta.clear();
        };

    let center = pos2(200., 150.);
    run_map(
        vec![egui::Event::PointerMoved(center)],
        &mut ruler,
        &mut map_vp,
    );
    // Scroll wheel zooms in.
    run_map(
        vec![
            egui::Event::PointerMoved(center),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, 200.0),
                source: egui::MouseWheelSource::Wheel,
                phase: egui::TouchPhase::Move,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        &mut ruler,
        &mut map_vp,
    );
    assert!(map_vp.zoom > 1.1, "scroll should zoom in: {}", map_vp.zoom);

    // Dragging beyond threshold pans the viewport and does NOT pick a Ruler atom.
    let pan_before = map_vp.pan;
    run_map(
        vec![
            egui::Event::PointerMoved(center),
            egui::Event::PointerButton {
                pos: center,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        &mut ruler,
        &mut map_vp,
    );
    let dragged = center + vec2(30.0, 20.0);
    run_map(
        vec![egui::Event::PointerMoved(dragged)],
        &mut ruler,
        &mut map_vp,
    );
    run_map(
        vec![
            egui::Event::PointerMoved(dragged),
            egui::Event::PointerButton {
                pos: dragged,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ],
        &mut ruler,
        &mut map_vp,
    );
    assert_ne!(map_vp.pan, pan_before, "drag should pan zoomed viewport");
    assert!(
        ruler.0.is_empty(),
        "drag pan must not trigger Ruler selection"
    );
}

#[test]
fn num_handles_non_finite_values_without_nan_output() {
    assert_eq!(num(Some(f64::NAN)), "—");
    assert_eq!(num(Some(f64::INFINITY)), "—");
    assert_eq!(num(Some(f64::NEG_INFINITY)), "—");
    assert_eq!(num(Some(0.0)), "0");
}
