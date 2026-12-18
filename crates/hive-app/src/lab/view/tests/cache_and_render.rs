#[allow(unused_imports)]
use super::super::*;
use super::workflow::{count_shapes, synthetic_observation};

#[test]
fn benchmark_structure_view_100_frames() {
    let cfg = parse_yaml_config(hive_core::find_preset("28").unwrap().yaml).unwrap();
    for n in [2048usize, 8192usize] {
        let ctx = egui::Context::default();
        let mut lab = Laboratory::new(cfg.clone(), Some("28_diamond".into()), None, None, 42);
        lab.frame = Some(synthetic_observation(n, 12, 48));
        let mut lang = UiLang::En;
        // Warmup frame
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440., 900.),
            )),
            ..Default::default()
        };
        let mut warm = ctx.run_ui(input, |ui| {
            lab.show(ui, &mut lang, false, false);
        });
        warm.textures_delta.clear();

        let start = std::time::Instant::now();
        let mut last_shapes = 0usize;
        for f in 0..100 {
            let hover = egui::pos2(600. + (f % 20) as f32 * 4., 320. + (f / 20) as f32 * 4.);
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1440., 900.),
                )),
                events: vec![egui::Event::PointerMoved(hover)],
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                lab.show(ui, &mut lang, false, false);
            });
            last_shapes = count_shapes(&out.shapes);
            out.textures_delta.clear();
        }
        let elapsed = start.elapsed();
        assert_eq!(
            lab.cache.stats,
            cache::CacheStats {
                map_geometry_rebuilds: 1,
                map_paint_rebuilds: 1,
                map_texture_rebuilds: 1,
                diffraction_data_rebuilds: 1,
                diffraction_texture_rebuilds: 1,
            },
            "steady-state frames must not rebuild caches"
        );
        assert!(
            last_shapes < 500,
            "expected static plot geometry to collapse to 2 textured quads, got {last_shapes} shapes"
        );
        eprintln!(
            "[BENCH] N={n} z=12 order=48: 100 frames in {:.2} ms ({:.3} ms/frame), shapes={last_shapes}",
            elapsed.as_secs_f64() * 1000.0,
            elapsed.as_secs_f64() * 10.0,
        );
    }
}

#[test]
fn cache_stays_warm_across_hover_clicks_and_repaints() {
    let ctx = egui::Context::default();
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    lab.edit.edits = 2;
    lab.edit.from = Some(lab.cfg.species_names()[0].clone());
    let prepared = lab.prepared().unwrap();
    let Output::Frame(frame) = worker::preview(&prepared, &lab.plan, 42, 0, &|_, _| true).unwrap()
    else {
        panic!("expected preview frame");
    };
    lab.frame = Some(frame);

    let mut lang = UiLang::En;
    let mut run_frame = |lab: &mut Laboratory, events: Vec<egui::Event>| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1440., 900.),
            )),
            events,
            ..Default::default()
        };
        ctx.run_ui(input, |ui| {
            lab.show(ui, &mut lang, false, false);
        })
    };

    // Frame 1 populates all caches and uploads both plot textures.
    let mut first = run_frame(&mut lab, vec![]);
    let initial_user_uploads = first
        .textures_delta
        .set
        .iter()
        .filter(|(id, _)| matches!(id, egui::TextureId::Managed(n) if *n > 0))
        .count();
    assert!(
        initial_user_uploads >= 2,
        "expected map and diffraction textures to upload on first frame"
    );
    first.textures_delta.clear();
    assert_eq!(
        lab.cache.stats,
        cache::CacheStats {
            map_geometry_rebuilds: 1,
            map_paint_rebuilds: 1,
            map_texture_rebuilds: 1,
            diffraction_data_rebuilds: 1,
            diffraction_texture_rebuilds: 1,
        }
    );

    // Repeated hover, click, and steady-state repaints must perform zero rebuilds or texture uploads.
    for step in 0..5 {
        let pos = egui::pos2(540. + step as f32 * 25., 320. + step as f32 * 10.);
        let mut events = vec![egui::Event::PointerMoved(pos)];
        if step == 2 {
            events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            });
        } else if step == 3 {
            events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            });
        }
        let mut out = run_frame(&mut lab, events);
        let steady_user_uploads = out
            .textures_delta
            .set
            .iter()
            .filter(|(id, _)| matches!(id, egui::TextureId::Managed(n) if *n > 0))
            .count();
        assert_eq!(
            steady_user_uploads, 0,
            "steady-state frame {step} should not re-upload plot textures"
        );
        out.textures_delta.clear();
    }

    assert_eq!(
        lab.cache.stats,
        cache::CacheStats {
            map_geometry_rebuilds: 1,
            map_paint_rebuilds: 1,
            map_texture_rebuilds: 1,
            diffraction_data_rebuilds: 1,
            diffraction_texture_rebuilds: 1,
        }
    );
}

#[test]
fn cache_invalidates_on_mode_axes_viewport_dpi_and_observation_changes() {
    let ctx = egui::Context::default();
    let cfg = parse_yaml_config(hive_core::find_preset("28").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("28_diamond".into()), None, None, 42);
    let mut obs = synthetic_observation(64, 4, 8);
    obs.plane = None; // Without plane, axes follows self.plan.axes in 3D.
    lab.frame = Some(obs);

    let mut lang = UiLang::En;
    let mut run_sized = |lab: &mut Laboratory, width: f32, ppp: f32| {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width, 900.),
            )),
            ..Default::default()
        };
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(ppp);
        let mut out = ctx.run_ui(input, |ui| {
            lab.show(ui, &mut lang, false, false);
        });
        out.textures_delta.clear();
    };

    // Initial frame
    run_sized(&mut lab, 1440., 1.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 1);
    assert_eq!(lab.cache.stats.map_paint_rebuilds, 1);
    assert_eq!(lab.cache.stats.map_texture_rebuilds, 1);

    // Changing paint mode rebuilds paint + texture only (geometry untouched).
    lab.mode = Paint::Coordination;
    run_sized(&mut lab, 1440., 1.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 1);
    assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_texture_rebuilds, 2);

    // Changing projection axes rebuilds geometry + texture only (paint untouched).
    lab.plan.axes = [0, 2];
    run_sized(&mut lab, 1440., 1.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_texture_rebuilds, 3);

    // Resizing window width rebuilds texture only.
    run_sized(&mut lab, 1100., 1.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_texture_rebuilds, 4);

    // Changing pixels_per_point rebuilds texture only.
    run_sized(&mut lab, 1100., 2.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_paint_rebuilds, 2);
    assert_eq!(lab.cache.stats.map_texture_rebuilds, 5);

    // Replacing frame observation with a plane invalidates everything and builds diffraction.
    lab.frame = Some(synthetic_observation(64, 4, 8));
    lab.obs_version = lab.obs_version.wrapping_add(1);
    run_sized(&mut lab, 1100., 2.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 3);
    assert_eq!(lab.cache.stats.map_paint_rebuilds, 3);
    assert_eq!(lab.cache.stats.map_texture_rebuilds, 6);
    assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 1);
    assert_eq!(lab.cache.stats.diffraction_texture_rebuilds, 1);

    // Switching to a scan study example and changing case invalidates caches.
    let cfg2 = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut study_lab = Laboratory::new(cfg2, Some("21_graphene".into()), None, None, 42);
    study_lab.plan.steps = 4;
    study_lab.plan.discard = 2;
    study_lab.plan.samples = 2;
    study_lab.plan.order = 5;
    study_lab.points = 2;
    study_lab.seeds = "13,27".into();
    let p = study_lab.scan_plan().unwrap();
    let Output::Run(study) =
        worker::experiment(&study_lab.cfg, p, Default::default(), &|_, _| true).unwrap()
    else {
        panic!("expected study");
    };
    lab.last = Some(study);
    lab.show_example = true;
    lab.case = 0;
    run_sized(&mut lab, 1100., 2.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 4);
    assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 2);

    lab.case = 1;
    run_sized(&mut lab, 1100., 2.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 5);
    assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 3);

    lab.show_example = false;
    run_sized(&mut lab, 1100., 2.0);
    assert_eq!(lab.cache.stats.map_geometry_rebuilds, 6);
    assert_eq!(lab.cache.stats.diffraction_data_rebuilds, 4);

    // A theme change refreshes colors and textures without reprojecting the particles.
    let old = crate::ui::themes::pal();
    let mut other = old;
    other.accent = Color32::from_rgb(210, 14, 22);
    let before = lab.cache.stats;
    crate::ui::themes::set_pal(other);
    run_sized(&mut lab, 1100., 2.0);
    crate::ui::themes::set_pal(old);
    assert_eq!(
        lab.cache.stats.map_geometry_rebuilds,
        before.map_geometry_rebuilds
    );
    assert_eq!(
        lab.cache.stats.map_texture_rebuilds,
        before.map_texture_rebuilds + 1
    );
    assert_eq!(
        lab.cache.stats.diffraction_texture_rebuilds,
        before.diffraction_texture_rebuilds + 1
    );
}

#[test]
fn top_three_peaks_matches_full_sort() {
    use hive_analytics::scattering::ReciprocalPoint;

    // Edge cases: empty, 1, 2, 3, and larger planes.
    let empty: Vec<ReciprocalPoint> = vec![];
    assert_eq!(cache::top_three_peaks(&empty).1, 0);

    let one = vec![ReciprocalPoint {
        index: [1, 0],
        intensity: 4.5,
    }];
    let (top1, len1) = cache::top_three_peaks(&one);
    assert_eq!(len1, 1);
    assert_eq!(top1[0].index, [1, 0]);

    let two = vec![
        ReciprocalPoint {
            index: [1, 0],
            intensity: 2.0,
        },
        ReciprocalPoint {
            index: [0, 1],
            intensity: 9.0,
        },
    ];
    let (top2, len2) = cache::top_three_peaks(&two);
    assert_eq!(len2, 2);
    assert_eq!(top2[0].index, [0, 1]);
    assert_eq!(top2[1].index, [1, 0]);

    // Realistic graphene diffraction plane.
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let plan = Plan::new(&cfg);
    let Output::Frame(obs) = worker::preview(&cfg, &plan, 42, 0, &|_, _| true).unwrap() else {
        panic!("expected frame");
    };
    let plane = obs.plane.as_ref().unwrap();
    let (linear_top, linear_len) = cache::top_three_peaks(&plane.points);
    let mut sorted = plane.points.to_vec();
    sorted.sort_unstable_by(|a, b| b.intensity.total_cmp(&a.intensity));
    assert_eq!(linear_len, 3);
    for i in 0..3 {
        assert_eq!(linear_top[i].intensity, sorted[i].intensity);
        assert!(plane
            .points
            .iter()
            .any(|p| p.index == linear_top[i].index && p.intensity == linear_top[i].intensity));
    }
}

#[test]
fn diffraction_inverse_grid_hit_test_matches_bruteforce() {
    let obs = synthetic_observation(128, 4, 16);
    let plane = obs.plane.as_ref().unwrap();
    let mut view_cache = cache::ViewCache::default();
    let key = cache::ObsKey::new(0, &obs, false, 0);
    let data = view_cache.ensure_diffraction_data(key, plane);

    let rect = egui::Rect::from_min_size(egui::pos2(100., 100.), egui::vec2(320., 320.));
    let mid = rect.center();
    let scale = rect.size() / (2.0 * plane.order as f32);

    let brute = |mouse: egui::Pos2| {
        let mut nearest = 10.0_f32;
        let mut info = None;
        for pt in &plane.points {
            let [h, k] = pt.index;
            for sign in [-1, 1] {
                let xy = mid + egui::vec2((h * sign) as f32, -(k * sign) as f32) * scale;
                let dist = xy.distance(mouse);
                if dist < nearest {
                    nearest = dist;
                    info = Some((xy, sign * h, sign * k, pt.intensity));
                }
            }
        }
        info
    };

    // Probe exact spots (both +k and -k), near-origin, offsets, and outside points.
    let samples = [
        mid,
        mid + egui::vec2(3.0, -4.0) * scale + egui::vec2(1.2, -0.8),
        mid + egui::vec2(-6.0, 6.0) * scale + egui::vec2(-0.5, 0.7),
        mid + egui::vec2(0.0, -5.0) * scale,
        mid + egui::vec2(0.0, 5.0) * scale,
        egui::pos2(10.0, 10.0),
    ];
    for mouse in samples {
        let expected = brute(mouse);
        let actual = data.hit_test(plane, rect, mouse);
        match (expected, actual) {
            (None, None) => {}
            (Some((ep, eh, ek, ev)), Some((ap, ah, ak, av))) => {
                assert_eq!((ah, ak), (eh, ek), "mismatch at {mouse:?}");
                assert_eq!(av, ev);
                assert!(ap.distance(ep) < 1e-4);
            }
            _ => {
                panic!("hit-test mismatch at {mouse:?}: expected {expected:?}, got {actual:?}")
            }
        }
    }
}

#[test]
fn rasterization_matches_palette_at_1x_and_2x_dpi() {
    let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
    lab.edit.edits = 3;
    lab.edit.from = Some(lab.cfg.species_names()[0].clone());
    let prepared = lab.prepared().unwrap();
    let Output::Frame(obs) = worker::preview(&prepared, &lab.plan, 42, 0, &|_, _| true).unwrap()
    else {
        panic!("expected preview frame");
    };
    let colors: Vec<_> = lab
        .cfg
        .particles
        .iter()
        .map(|sp| {
            let [r, g, b, _] = sp.def.color_rgba();
            Color32::from_rgb((255. * r) as u8, (255. * g) as u8, (255. * b) as u8)
        })
        .collect();
    let plane = obs.plane.as_ref().unwrap();
    let key = cache::ObsKey::new(0, &obs, false, 0);
    let outer = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(480.0, 360.0));

    for ppp in [1.0_f32, 2.0_f32] {
        let ctx = egui::Context::default();
        let mut input = egui::RawInput::default();
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(ppp);
        let mut view_cache = cache::ViewCache::default();
        let vp = viewport::Viewport2D::default();
        let req = |outer_rect| cache::MapCacheRequest {
            obs_key: key,
            map: &obs.map,
            axes: [0, 1],
            colors: &colors,
            mode: Paint::Species,
            outer_rect,
            viewport: vp,
        };
        let mut out = ctx.run_ui(input, |ui| {
            let c = ui.ctx();
            let _ = view_cache.ensure_map(c, req(outer));
            let _ = view_cache.ensure_diffraction(c, key, plane, outer, vp);
        });
        out.textures_delta.clear();
        let px = [
            (outer.width() * ppp).round() as usize,
            (outer.height() * ppp).round() as usize,
        ];
        let (geom, paint, _) = view_cache.ensure_map(&ctx, req(outer));
        let map_img = cache::rasterize_map(geom, paint, outer, px, ppp, vp);
        assert_eq!(map_img.resolution(), px);
        // Corner pixel is masked transparent by rounded corners.
        assert_eq!(map_img.pixels()[0], Color32::TRANSPARENT);
        let theme = plots::PlotTheme::from_palette(&crate::ui::themes::pal());
        assert!(map_img.pixels().contains(&theme.canvas));
        assert!(map_img.pixels().contains(&colors[0]));
        assert!(map_img.pixels().contains(&theme.alert));

        let diff_data = view_cache.ensure_diffraction_data(key, plane);
        let diff_img = cache::rasterize_diffraction(diff_data, plane, outer, px, ppp, vp);
        assert_eq!(diff_img.resolution(), px);
        assert_eq!(diff_img.pixels()[0], Color32::TRANSPARENT);
        assert!(diff_img.pixels().contains(&theme.canvas));
        // Grid strokes are translucent. Match their composite over the current canvas.
        let grid = theme.grid;
        let expected = |coverage: f32| {
            let blend = |fg: u8, bg: u8| {
                (fg as f32 * coverage + bg as f32 * (1.0 - grid.a() as f32 / 255.0 * coverage))
                    .round() as u8
            };
            Color32::from_rgb(
                blend(grid.r(), theme.canvas.r()),
                blend(grid.g(), theme.canvas.g()),
                blend(grid.b(), theme.canvas.b()),
            )
        };
        assert!(diff_img
            .pixels()
            .iter()
            .any(|c| *c == expected(1.0) || *c == expected(0.5)));

        if std::env::var_os("HIVE_DUMP_LAB_PLOTS").is_some() {
            let tag = if ppp > 1.5 { "2x" } else { "1x" };
            crate::studio::io_worker::save_color_image_png(
                std::path::Path::new(&format!("/tmp/lab_map_{tag}.png")),
                &map_img,
            )
            .unwrap();
            crate::studio::io_worker::save_color_image_png(
                std::path::Path::new(&format!("/tmp/lab_diff_{tag}.png")),
                &diff_img,
            )
            .unwrap();
        }
    }
}
