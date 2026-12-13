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
    use crate::ui::theme::{apply_palette, border, border_strong, card_frame};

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
        for tone in [UiTone::Auto, UiTone::Dark, UiTone::Light] {
            let a = AppearanceState {
                theme_id: t.id.into(),
                tone,
                ..Default::default()
            };
            let p = a.palette();
            let panel = luminance(p.panel_tint);
            let ctx_label = format!("{}/{tone:?}", t.id);

            // 1. All 13 foreground tokens (6 palette + 7 accents) >= 4.5:1 (and text >= 7.0:1).
            assert!(
                ratio(lum(p.text), panel) >= 7.0,
                "{ctx_label}: text {:.2}",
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
                assert!(cr >= 4.5, "{ctx_label}: {name} {:.2} < 4.5", cr);
            }
            for (name, acc) in explicit_accents {
                let cr = ratio(lum(acc.color(p.dark)), panel);
                assert!(cr >= 4.5, "{ctx_label}: {name} {:.2} < 4.5", cr);
            }

            // 1b. Polarity-aware brush & plot series tokens:
            // brush_fg >= 4.5:1 on panel_tint and on composited brush_fill (also >= 3.0:1 stroke),
            // and all 6 plot_series entries >= 3.0:1 on panel_tint.
            let brush_on_panel = ratio(lum(p.brush_fg), panel);
            assert!(
                brush_on_panel >= 4.5,
                "{ctx_label}: brush_fg on panel_tint {:.2} < 4.5",
                brush_on_panel
            );
            assert!(
                brush_on_panel >= 3.0,
                "{ctx_label}: brush_fg stroke on panel_tint {:.2} < 3.0",
                brush_on_panel
            );
            let brush_fill_surface = luminance(composite_over(p.brush_fill, p.panel_tint));
            let brush_on_fill = ratio(lum(p.brush_fg), brush_fill_surface);
            assert!(
                brush_on_fill >= 4.5,
                "{ctx_label}: brush_fg on composited brush_fill {:.2} < 4.5",
                brush_on_fill
            );
            for (idx, series_color) in p.plot_series.iter().copied().enumerate() {
                let cr = ratio(lum(series_color), panel);
                assert!(cr >= 3.0, "{ctx_label}: plot_series[{idx}] {:.2} < 3.0", cr);
            }

            // 2. Interactive widget strokes, border(), border_strong(), and progress_bar track >= 3.0:1.
            apply_palette(&ctx, &p);
            let egui_theme = if p.dark {
                egui::Theme::Dark
            } else {
                egui::Theme::Light
            };
            let style = ctx.style_of(egui_theme);
            let widgets = &style.visuals.widgets;
            for (name, stroke_color) in [
                ("border()", border()),
                ("border_strong()", border_strong()),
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
                assert!(cr >= 3.0, "{ctx_label}: {name} {:.2} < 3.0", cr);
            }

            // 3. Derived card_frame(false)/(true) surfaces: muted, progress_bar readout & track,
            //    and semantic pill_badge pairs >= 4.5:1 (track/accent >= 3.0:1).
            let card_resting = composite_over(card_frame(false).fill, p.panel_tint);
            let card_selected = composite_over(card_frame(true).fill, p.panel_tint);
            for (surface_name, surface) in [
                ("panel_tint", p.panel_tint),
                ("card_frame(false)", card_resting),
                ("card_frame(true)", card_selected),
            ] {
                let surface_lum = luminance(surface);
                let muted_cr = ratio(lum(p.muted), surface_lum);
                assert!(
                    muted_cr >= 4.5,
                    "{ctx_label}: muted on {surface_name} {:.2} < 4.5",
                    muted_cr
                );
                let progress_text_cr = ratio(lum(p.text), surface_lum);
                assert!(
                    progress_text_cr >= 4.5,
                    "{ctx_label}: progress_bar text on {surface_name} {:.2} < 4.5",
                    progress_text_cr
                );
                let track_stroke_lum = luminance(composite_over(border(), surface));
                let track_cr = ratio(track_stroke_lum, surface_lum);
                assert!(
                    track_cr >= 3.0,
                    "{ctx_label}: progress_bar track border on {surface_name} {:.2} < 3.0",
                    track_cr
                );

                for (badge_name, fg, bg) in [
                    ("amber_dim", p.amber, p.amber_dim),
                    ("emerald_dim", p.emerald, p.emerald_dim),
                    ("rose_dim", p.rose, p.rose_dim),
                ] {
                    let badge_bg = luminance(composite_over(bg, surface));
                    let cr = ratio(lum(fg), badge_bg);
                    assert!(
                        cr >= 4.5,
                        "{ctx_label}: pill_badge {badge_name} on {surface_name} {:.2} < 4.5",
                        cr
                    );
                }

                // All 7 explicit accents: accent_dim pill_badge, preset metadata, and progress fill.
                for (acc_name, acc) in explicit_accents {
                    let pa = AppearanceState {
                        theme_id: t.id.into(),
                        tone,
                        accent: acc,
                        ..Default::default()
                    }
                    .palette();
                    let badge_bg = luminance(composite_over(pa.accent_dim, surface));
                    let badge_cr = ratio(lum(pa.accent), badge_bg);
                    assert!(
                        badge_cr >= 4.5,
                        "{ctx_label}/{acc_name}: pill_badge accent_dim on {surface_name} {:.2} < 4.5",
                        badge_cr
                    );
                    let meta_cr = ratio(lum(pa.accent), surface_lum);
                    assert!(
                        meta_cr >= 4.5,
                        "{ctx_label}/{acc_name}: preset metadata on {surface_name} {:.2} < 4.5",
                        meta_cr
                    );
                    let fill_cr = ratio(lum(pa.accent), surface_lum);
                    assert!(
                        fill_cr >= 3.0,
                        "{ctx_label}/{acc_name}: progress_bar accent fill on {surface_name} {:.2} < 3.0",
                        fill_cr
                    );
                }
            }

            // 4. Default translucent glass composited over pure white and pure black scenes >= 4.5:1.
            for (kind_name, kind) in [
                ("panel", GlassKind::Panel),
                ("dock", GlassKind::Dock),
                ("toast", GlassKind::Toast),
            ] {
                let mat = glass_prefs.material_in(kind, &p);
                for (scene_name, scene) in [("white", [1.0, 1.0, 1.0]), ("black", [0.0, 0.0, 0.0])]
                {
                    let surface = mix3(scene, mat.tint, mat.tint_cover.clamp(0.0, 1.0));
                    let surface_lum = luminance(surface);
                    for (tok_name, tok_col) in
                        [("text", p.text), ("text2", p.text2), ("muted", p.muted)]
                    {
                        let cr = ratio(lum(tok_col), surface_lum);
                        assert!(
                            cr >= 4.5,
                            "{ctx_label}: {kind_name} over {scene_name} {tok_name} {:.2} < 4.5 (cover={:.2})",
                            cr,
                            mat.tint_cover
                        );
                    }
                }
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
