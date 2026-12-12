use egui::Color32;
use hive_gpu::BackdropPattern;

use super::palette::mix3;
use super::*;

#[test]
fn thirty_unique_themes_with_yejian_groups_of_six() {
    assert_eq!(THEMES.len(), 30);
    let mut ids: Vec<&str> = THEMES.iter().map(|t| t.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 30, "ids are unique");
    for g in ThemeGroup::ALL {
        assert_eq!(THEMES.iter().filter(|t| t.group == g).count(), 6, "{g:?}");
    }
    assert!(find_theme(CUSTOM_THEME_ID).is_none());
}

#[test]
fn declared_polarity_matches_the_colours() {
    for t in THEMES {
        let dark = luminance(rgb(t.stops[1])) < 0.35;
        assert_eq!(
            dark,
            t.dark,
            "{} is declared {}",
            t.id,
            if t.dark { "dark" } else { "light" }
        );
    }
}

#[test]
fn text_keeps_contrast_on_its_panels() {
    use crate::ui::glass::{GlassKind, GlassPrefs};
    use crate::ui::theme::{apply_palette, card_frame};

    let ratio = |a: f32, b: f32| (a.max(b) + 0.05) / (a.min(b) + 0.05);
    let lum = |c: Color32| {
        luminance([
            c.r() as f32 / 255.0,
            c.g() as f32 / 255.0,
            c.b() as f32 / 255.0,
        ])
    };
    let composite_over = |fg: Color32, bg: [f32; 3]| -> [f32; 3] {
        let a = fg.a() as f32 / 255.0;
        let inv = 1.0 - a;
        [
            (fg.r() as f32 / 255.0 + bg[0] * inv).clamp(0.0, 1.0),
            (fg.g() as f32 / 255.0 + bg[1] * inv).clamp(0.0, 1.0),
            (fg.b() as f32 / 255.0 + bg[2] * inv).clamp(0.0, 1.0),
        ]
    };

    let explicit_accents = [
        ("accent_blue", Accent::Blue),
        ("accent_vermilion", Accent::Vermilion),
        ("accent_jade", Accent::Jade),
        ("accent_amber", Accent::Amber),
        ("accent_violet", Accent::Violet),
        ("accent_rose", Accent::Rose),
        ("accent_graphite", Accent::Graphite),
    ];
    let glass_prefs = GlassPrefs::default();
    let ctx = egui::Context::default();

    for t in THEMES {
        let a = AppearanceState {
            theme_id: t.id.into(),
            ..Default::default()
        };
        let p = a.palette();
        let panel = luminance(p.panel_tint);

        // 1. All 13 foreground tokens (6 palette + 7 accents) >= 4.5:1 (and text >= 7.0:1).
        assert!(
            ratio(lum(p.text), panel) >= 7.0,
            "{}: text {:.2}",
            t.id,
            ratio(lum(p.text), panel)
        );
        for (name, color) in [
            ("text2", p.text2),
            ("muted", p.muted),
            ("amber", p.amber),
            ("emerald", p.emerald),
            ("rose", p.rose),
        ] {
            let cr = ratio(lum(color), panel);
            assert!(cr >= 4.5, "{}: {name} {:.2} < 4.5", t.id, cr);
        }
        for (name, acc) in explicit_accents {
            let cr = ratio(lum(acc.color(p.dark)), panel);
            assert!(cr >= 4.5, "{}: {name} {:.2} < 4.5", t.id, cr);
        }

        // 1b. Polarity-aware brush & plot series tokens:
        // brush_fg >= 4.5:1 on panel_tint and on composited brush_fill (also >= 3.0:1 stroke),
        // and all 6 plot_series entries >= 3.0:1 on panel_tint.
        let brush_on_panel = ratio(lum(p.brush_fg), panel);
        assert!(
            brush_on_panel >= 4.5,
            "{}: brush_fg on panel_tint {:.2} < 4.5",
            t.id,
            brush_on_panel
        );
        assert!(
            brush_on_panel >= 3.0,
            "{}: brush_fg stroke on panel_tint {:.2} < 3.0",
            t.id,
            brush_on_panel
        );
        let brush_fill_surface = luminance(composite_over(p.brush_fill, p.panel_tint));
        let brush_on_fill = ratio(lum(p.brush_fg), brush_fill_surface);
        assert!(
            brush_on_fill >= 4.5,
            "{}: brush_fg on composited brush_fill {:.2} < 4.5",
            t.id,
            brush_on_fill
        );
        for (idx, series_color) in p.plot_series.iter().copied().enumerate() {
            let cr = ratio(lum(series_color), panel);
            assert!(cr >= 3.0, "{}: plot_series[{idx}] {:.2} < 3.0", t.id, cr);
        }

        // 2. Interactive widget strokes in apply_palette and card_frame >= 3.0:1 against panel_tint.
        apply_palette(&ctx, &p);
        let egui_theme = if p.dark {
            egui::Theme::Dark
        } else {
            egui::Theme::Light
        };
        let style = ctx.style_of(egui_theme);
        let widgets = &style.visuals.widgets;
        for (name, stroke_color) in [
            (
                "widgets.inactive.bg_stroke",
                widgets.inactive.bg_stroke.color,
            ),
            ("widgets.hovered.bg_stroke", widgets.hovered.bg_stroke.color),
            ("widgets.open.bg_stroke", widgets.open.bg_stroke.color),
            ("widgets.active.bg_stroke", widgets.active.bg_stroke.color),
            ("card_frame(false).stroke", card_frame(false).stroke.color),
            ("card_frame(true).stroke", card_frame(true).stroke.color),
        ] {
            let composited = composite_over(stroke_color, p.panel_tint);
            let cr = ratio(luminance(composited), panel);
            assert!(cr >= 3.0, "{}: {name} {:.2} < 3.0", t.id, cr);
        }

        // 3. Default translucent glass composited over pure white and pure black scenes >= 4.5:1.
        for (kind_name, kind) in [
            ("panel", GlassKind::Panel),
            ("dock", GlassKind::Dock),
            ("toast", GlassKind::Toast),
        ] {
            let mat = glass_prefs.material_in(kind, &p);
            for (scene_name, scene) in [("white", [1.0, 1.0, 1.0]), ("black", [0.0, 0.0, 0.0])] {
                let surface = mix3(scene, mat.tint, mat.tint_cover.clamp(0.0, 1.0));
                let surface_lum = luminance(surface);
                let text_cr = ratio(lum(p.text), surface_lum);
                let text2_cr = ratio(lum(p.text2), surface_lum);
                assert!(
                    text_cr >= 4.5,
                    "{}: {kind_name} over {scene_name} text {:.2} < 4.5 (cover={:.2})",
                    t.id,
                    text_cr,
                    mat.tint_cover
                );
                assert!(
                    text2_cr >= 4.5,
                    "{}: {kind_name} over {scene_name} text2 {:.2} < 4.5 (cover={:.2})",
                    t.id,
                    text2_cr,
                    mat.tint_cover
                );
            }
        }
    }
}

#[test]
fn custom_theme_starts_from_the_current_one_and_tone_overrides() {
    let mut a = AppearanceState {
        theme_id: "sunset".into(),
        ..Default::default()
    };
    a.begin_custom();
    assert_eq!(a.theme_id, CUSTOM_THEME_ID);
    assert_eq!(a.custom.pattern_kind(), BackdropPattern::Sunset);
    assert!(a.is_dark());
    a.tone = UiTone::Light;
    assert!(!a.is_dark());
    let garbage = AppearanceState {
        theme_id: "nope".into(),
        pattern_strength: f32::NAN,
        ..Default::default()
    }
    .sanitized();
    assert_eq!(garbage.theme_id, THEMES[0].id);
    assert_eq!(garbage.pattern_strength, 1.0);
}

#[test]
fn palette_is_per_thread_and_defaults_to_the_studio_theme() {
    let light = AppearanceState {
        theme_id: "rice_paper".into(),
        ..Default::default()
    }
    .palette();
    assert!(!light.dark);
    std::thread::spawn(|| assert!(pal().dark)).join().unwrap();
    set_pal(light);
    assert!(!pal().dark);
}
