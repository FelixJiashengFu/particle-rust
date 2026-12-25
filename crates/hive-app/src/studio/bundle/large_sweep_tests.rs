//! Sweeps with many conditions, with failed runs, and with values fixed by `--set`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use hive_analytics::sweep::{FailedRun, SweepManifest, MAX_JSON_BYTES, SWEEP_SUMMARY_FILENAME};
use hive_analytics::ConfigMismatchPolicy;
use hive_core::{find_preset, SimulationConfig};
use serde_json::json;
use tempfile::TempDir;

use super::fixtures::build_sweep_bundle;
use crate::studio::bundle::{
    prepare_bundle_run, read_manifest_v2, BundleLoadResult, BundleRunContext, BundleRunSelection,
    PreparedAnalyticsBundle,
};
use crate::study_bundle::{write_manifest_json, StudyManifestV2, DIAGNOSTICS_FILENAME};
use crate::ui::analytics_tab::bundle_panel::show_bundle_summary;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::UiLang;

fn load(dir: &Path, condition_index: usize) -> Result<PreparedAnalyticsBundle, String> {
    let selection = BundleRunSelection {
        condition_index,
        run_index: 0,
    };
    let loaded = prepare_bundle_run(
        dir,
        Some(selection),
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )?;
    match loaded {
        BundleLoadResult::AnalyticsOnly(prepared) => Ok(*prepared),
        _ => panic!("expected a sweep without trajectories"),
    }
}

fn edit_manifest(dir: &Path, edit: impl FnOnce(&mut StudyManifestV2)) {
    let mut manifest = read_manifest_v2(dir).unwrap();
    edit(&mut manifest);
    write_manifest_json(dir, &manifest).unwrap();
}

fn edit_summary(dir: &Path, edit: impl FnOnce(&mut SweepManifest)) {
    let path = dir.join(SWEEP_SUMMARY_FILENAME);
    let mut summary = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    edit(&mut summary);
    fs::write(&path, serde_json::to_vec(&summary).unwrap()).unwrap();
}

/// The configuration a sweep simulates for `--set` values and one condition.
fn simulated(params: &[(&str, f32)]) -> SimulationConfig {
    let preset = find_preset("01_morse_liquids").unwrap();
    let overrides = hive_core::RuntimeOverrides {
        params: params.iter().map(|&(k, v)| (k.to_string(), v)).collect(),
        ..Default::default()
    };
    hive_core::parse_yaml_config(preset.yaml)
        .unwrap()
        .apply_overrides(&overrides)
}

#[test]
fn a_condition_opens_with_the_fixed_overrides_of_its_sweep() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    edit_summary(tmp.path(), |summary| {
        summary.fixed_overrides = BTreeMap::from([
            ("simulation.count".to_string(), json!(500.0)),
            // The second condition sweeps this value, so its own 1.5 wins.
            ("simulation.targetVelocity".to_string(), json!(9.0)),
        ]);
    });
    let expected = simulated(&[
        ("simulation.count", 500.0),
        ("simulation.targetVelocity", 1.5),
    ]);
    assert_ne!(expected.simulation.count, simulated(&[]).simulation.count);

    let from_preset = load(tmp.path(), 1).unwrap().config.unwrap();
    assert_eq!(from_preset, expected);

    let preset = find_preset("01_morse_liquids").unwrap();
    fs::write(tmp.path().join("config.yml"), preset.yaml).unwrap();
    edit_manifest(tmp.path(), |manifest| {
        manifest.preset = None;
        for condition in &mut manifest.conditions {
            condition.config_file = Some("config.yml".to_string());
        }
    });
    let from_file = load(tmp.path(), 1).unwrap().config.unwrap();
    assert_eq!(from_file, expected);
}

#[test]
fn a_sweep_without_a_failed_condition_opens_by_index() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let failed = FailedRun {
        condition_index: 1,
        seed: 2,
        error: "particles overlap".to_string(),
    };
    edit_manifest(tmp.path(), |manifest| {
        manifest.conditions[1].condition_index = 2;
        manifest.failed_runs.push(failed.clone());
    });
    edit_summary(tmp.path(), |summary| {
        summary.conditions[1].condition_index = 2;
        summary.failed_runs.push(failed);
    });

    let last = load(tmp.path(), 2).unwrap().bundle;
    assert_eq!(last.params["simulation.targetVelocity"], 1.5);
    let indices: Vec<_> = last.sweep_rows.iter().map(|r| r.condition_index).collect();
    assert_eq!(indices, [0, 2]);
    assert_eq!(
        last.sweep_rows[1].metrics["potential_energy"].mean,
        Some(-35.0)
    );

    assert!(load(tmp.path(), 1).is_err());
    let (texts, _) = draw(&last, |_, _| Vec::new());
    let note = "⚠ Left out, runs failed: #1";
    assert!(texts.iter().any(|t| t == note), "{texts:?}");
}

/// The former limits were 2 MiB, 4 MiB and 16 MiB, below what the sweep command writes.
#[test]
fn study_files_may_be_larger_than_a_run_summary() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    for name in [
        "manifest.json",
        DIAGNOSTICS_FILENAME,
        SWEEP_SUMMARY_FILENAME,
    ] {
        let mut file = File::options()
            .append(true)
            .open(tmp.path().join(name))
            .unwrap();
        file.write_all(&vec![b' '; MAX_JSON_BYTES + 1]).unwrap();
    }
    let bundle = load(tmp.path(), 0).unwrap().bundle;
    assert_eq!(bundle.sweep_rows.len(), 2);
    assert_eq!(bundle.condition_diagnostics.len(), 2);
}

/// Texts on the screen with their positions.
type Texts = Vec<(String, egui::Pos2)>;

/// Draws the panel for 60 frames, which is enough to come to rest. `input` gives the events of a
/// frame from its number and the texts of the frame before. Returns the texts and the number of
/// widgets, also of those outside the visible area.
fn draw(
    bundle: &BundleRunContext,
    input: impl Fn(usize, &Texts) -> Vec<egui::Event>,
) -> (Vec<String>, usize) {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut texts = Texts::new();
    let mut widgets = 0;
    for frame in 0..60 {
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(360.0, 600.0));
        let input = egui::RawInput {
            screen_rect: Some(screen),
            events: input(frame, &texts),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            let mut action = AnalyticsAction::None;
            show_bundle_summary(ui, UiLang::En, bundle, &mut action);
        });
        out.textures_delta.clear();
        widgets = out.platform_output.accesskit_update.unwrap().nodes.len();
        texts = out
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::epaint::Shape::Text(text) => Some((text.galley.text().to_string(), text.pos)),
                _ => None,
            })
            .collect();
    }
    (texts.into_iter().map(|(text, _)| text).collect(), widgets)
}

fn position(texts: &Texts, start: &str) -> egui::Pos2 {
    let found = texts.iter().find(|(text, _)| text.starts_with(start));
    found
        .unwrap_or_else(|| panic!("no `{start}` in {texts:?}"))
        .1
}

fn scroll_to_the_end() -> egui::Event {
    egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, -1e7),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: egui::Modifiers::NONE,
    }
}

/// A click at the position of a text, spread over the frames 1 to 3.
fn click(frame: usize, at: egui::Pos2) -> Vec<egui::Event> {
    let button = |pressed| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    match frame {
        1 => vec![egui::Event::PointerMoved(at)],
        2 => vec![button(true)],
        3 => vec![button(false)],
        _ => Vec::new(),
    }
}

fn large_sweep(dir: &Path, conditions: usize) -> BundleRunContext {
    build_sweep_bundle(dir, false, true, true);
    let mut bundle = *load(dir, 0).unwrap().bundle;
    bundle.sweep_rows = vec![bundle.sweep_rows[0].clone(); conditions];
    bundle.conditions = vec![bundle.conditions[0].clone(); conditions];
    for index in 0..conditions {
        bundle.sweep_rows[index].condition_index = index;
        bundle.conditions[index].condition_index = index;
    }
    bundle.parameter_axes[0].values = (0..conditions).map(|v| v as f64).collect();
    bundle
}

#[test]
fn the_panel_draws_only_the_visible_part_of_a_large_sweep() {
    let tmp = TempDir::new().unwrap();
    let bundle = large_sweep(tmp.path(), 10_000);

    let (top, widgets) = draw(&bundle, |_, _| Vec::new());
    assert!(widgets < 300, "{widgets} widgets");
    assert!(top.iter().any(|t| t == "R-hat"), "{top:?}");
    assert!(top.iter().any(|t| t.starts_with("#0 ")), "{top:?}");
    assert!(
        top.iter().any(|t| t.ends_with("…, 9999] (10000)")),
        "{top:?}"
    );

    let (bottom, widgets) = draw(&bundle, |frame, texts| match frame {
        1 => vec![egui::Event::PointerMoved(position(texts, "#2 "))],
        2 => vec![scroll_to_the_end()],
        _ => Vec::new(),
    });
    assert!(widgets < 300, "{widgets} widgets");
    assert!(bottom.iter().any(|t| t.starts_with("#9999 ")), "{bottom:?}");
}

#[test]
fn the_condition_list_draws_only_its_visible_part() {
    let tmp = TempDir::new().unwrap();
    let bundle = large_sweep(tmp.path(), 10_000);
    let open = |frame: usize, texts: &Texts| match frame {
        1..=3 => click(frame, position(texts, "#0 (")),
        _ => Vec::new(),
    };
    let (top, widgets) = draw(&bundle, open);
    assert!(widgets < 300, "{widgets} widgets");
    assert!(top.iter().any(|t| t.starts_with("#3 (")), "{top:?}");

    let (bottom, widgets) = draw(&bundle, |frame, texts| match frame {
        20 => vec![egui::Event::PointerMoved(position(texts, "#3 ("))],
        21 => vec![scroll_to_the_end()],
        _ => open(frame, texts),
    });
    assert!(widgets < 300, "{widgets} widgets");
    let last = |t: &String| t.starts_with("#9999 (");
    assert!(bottom.iter().any(last), "{bottom:?}");
}
