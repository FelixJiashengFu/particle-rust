use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect, Vec2};
use hive_core::builtin_presets;

use crate::app_state::StudioState;
use crate::history::PlaybackMode;
use crate::studio::SelectionCounts;
use crate::ui::analytics_tab::{show_analytics_tab, AnalyticsCache};
use crate::ui::dock::{show_status_bar, StudioLayout, Telemetry, TimelineInfo};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::params_tab::show_params_tab;
use crate::ui::theme::apply_palette;
use crate::ui::themes::Palette;

fn key_event(key: Key) -> Event {
    Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    }
}

fn accesskit_match_count(out: &egui::FullOutput, needle: &str, exact: bool) -> usize {
    out.platform_output
        .accesskit_update
        .as_ref()
        .map_or(0, |upd| {
            upd.nodes
                .iter()
                .filter(|(_, n)| {
                    let m = |s: &str| {
                        if exact {
                            s == needle
                        } else {
                            s.contains(needle)
                        }
                    };
                    n.value().is_some_and(m) || n.label().is_some_and(m)
                })
                .count()
        })
}

fn tab_until_popover_opens<F>(
    ctx: &egui::Context,
    screen: Rect,
    expected_popover_text: &str,
    exact: bool,
    max_tabs: usize,
    mut render: F,
) -> egui::Id
where
    F: FnMut(&mut egui::Ui),
{
    let mut run = |events: Vec<Event>| {
        let mut out = ctx.run_ui(
            RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            &mut render,
        );
        out.textures_delta.clear();
        out
    };

    // Warmup frames so layout & AccessKit initialize.
    let _ = run(vec![]);
    let base = run(vec![]);
    let base_count = accesskit_match_count(&base, expected_popover_text, exact);

    for _ in 0..max_tabs {
        let _ = run(vec![key_event(Key::Tab)]);
        let _ = run(vec![]);
        let out = run(vec![]);
        if accesskit_match_count(&out, expected_popover_text, exact) > base_count {
            let focused = ctx
                .memory(|m| m.focused())
                .expect("focused widget when popover opened");
            // Escape must dismiss the popover without moving focus.
            let out_esc = run(vec![key_event(Key::Escape)]);
            assert_eq!(
                accesskit_match_count(&out_esc, expected_popover_text, exact),
                base_count,
                "Escape must dismiss popover containing {expected_popover_text:?}"
            );
            assert_eq!(
                ctx.memory(|m| m.focused()),
                Some(focused),
                "Escape must keep keyboard focus on trigger for {expected_popover_text:?}"
            );
            return focused;
        }
    }
    panic!(
        "Tab navigation did not open popover containing {expected_popover_text:?} within {max_tabs} steps"
    );
}

#[test]
fn tab_reaches_params_tab_yaml_path_readout_and_escape_dismisses() {
    let preset = builtin_presets()
        .iter()
        .find(|p| !p.yaml.is_empty() && p.yaml.contains("!param"))
        .unwrap_or(&builtin_presets()[0]);
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let expected_path = state
        .sim
        .base_config()
        .live_params
        .first()
        .expect("preset with !param live_params")
        .path
        .clone();

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    apply_palette(&ctx, &Palette::default());
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(420.0, 900.0));

    let _ = tab_until_popover_opens(&ctx, screen, &expected_path, true, 40, |ui| {
        let _ = show_params_tab(ui, &mut state.sim, &mut state.chrome);
    });
}

#[test]
fn tab_reaches_status_bar_energy_drift_and_memory_readouts_and_escape_dismisses() {
    let preset = &builtin_presets()[0];
    let state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 900.0));
    let layout = StudioLayout::compute(screen, &state.chrome.panels, [1.0, 1.0], None);
    let telemetry = Telemetry {
        step: 42,
        time: 1.25,
        count: 100,
        visible_count: None,
        temperature: Some(1.0),
        energy_drift: Some(0.002),
        timeline: TimelineInfo {
            mode: PlaybackMode::Live,
            frame_index: 0,
            frame_count: 10,
            bytes_used: 4 * 1024 * 1024,
            max_bytes: 256 * 1024 * 1024,
            capture_stride: 10,
        },
    };

    for expected in [
        UiLang::En.tr(Msg::RelativeDriftOfTheTotalEnergySinceThe),
        UiLang::En.tr(Msg::SnapshotRingBufferMemoryUsedCap),
    ] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        apply_palette(&ctx, &Palette::default());

        let _ = tab_until_popover_opens(&ctx, screen, expected, false, 30, |ui| {
            let _ = show_status_bar(ui.ctx(), &state, &layout, telemetry);
        });
    }
}

#[test]
fn tab_reaches_analytics_thermo_and_order_msd_formula_popovers_and_escape_dismisses() {
    let preset = &builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let mut cache = AnalyticsCache::default();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(460.0, 2600.0));

    // Thermo section: Tab reaches kinetic energy series checkbox and opens formula popover ("K").
    // Order & MSD section: Tab reaches FitSkipsFirst slider and opens ballistic regime formula popover.
    for (expected, exact) in [
        ("K", true),
        (
            UiLang::En.tr(Msg::SkipTheInitialBallisticRegimeAndFitThe),
            false,
        ),
    ] {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        apply_palette(&ctx, &Palette::default());
        let _ = tab_until_popover_opens(&ctx, screen, expected, exact, 80, |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                SelectionCounts::default(),
            );
        });
    }
}
