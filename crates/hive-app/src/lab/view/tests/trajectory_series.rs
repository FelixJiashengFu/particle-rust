//! Tests for background per-frame summary scans, generation guarding,
//! clickable time-series plot & frame table navigation, and structure-mode export.
use super::super::*;
use crate::lab::load::load_trajectory_file;
use hive_analytics::write_extended_xyz_trajectory;
use hive_core::{find_preset, CpuSimulation};

fn build_trajectory(
    frame_count: usize,
    stride: u32,
) -> (tempfile::TempDir, std::path::PathBuf, SimulationConfig) {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 7);
    let mut snaps = Vec::with_capacity(frame_count);
    for i in 0..frame_count {
        if i > 0 {
            sim.step(stride);
        }
        snaps.push(sim.snapshot());
    }
    let refs: Vec<_> = snaps.iter().collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("traj.xyz");
    write_extended_xyz_trajectory(&path, &refs, &cfg).unwrap();
    (dir, path, cfg)
}

fn load_lab(path: &std::path::Path, cfg: &SimulationConfig) -> Laboratory {
    let mut lab = Laboratory::new(cfg.clone(), Some("21_graphene".into()), None, None, 42);
    let loaded = load_trajectory_file(path).unwrap();
    lab.apply_loaded_trajectory(loaded);
    lab
}

fn wait_summary_scan(lab: &mut Laboratory, ctx: &egui::Context) {
    let start = std::time::Instant::now();
    lab.poll_trajectory_summary(ctx);
    while lab.trajectory.summary_scan.is_some() {
        lab.poll_trajectory_summary(ctx);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
}

fn wait_job(lab: &mut Laboratory) {
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::En);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    assert!(lab.error.is_none(), "{:?}", lab.error);
}

fn has_accesskit_text(out: &egui::FullOutput, needle: &str) -> bool {
    out.platform_output
        .accesskit_update
        .as_ref()
        .unwrap()
        .nodes
        .iter()
        .any(|(_, n)| {
            n.label().is_some_and(|s| s.contains(needle))
                || n.value().is_some_and(|s| s.contains(needle))
        })
}

fn find_accesskit_bounds(out: &egui::FullOutput, label: &str) -> Option<egui::Rect> {
    let tree = out.platform_output.accesskit_update.as_ref()?;
    tree.nodes.iter().find_map(|(_, n)| {
        if n.label() == Some(label) {
            let b = n.bounds()?;
            Some(egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            ))
        } else {
            None
        }
    })
}

#[test]
fn background_summary_scan_populates_all_frames_without_evicting_lru_cache() {
    let (_dir, path, cfg) = build_trajectory(20, 2);
    let ctx = egui::Context::default();
    let mut lab = load_lab(&path, &cfg);

    assert_eq!(lab.trajectory.frames.len(), 20);
    assert_eq!(lab.trajectory.thermo_history.points().len(), 20);
    assert_eq!(lab.trajectory.cache.len(), 1);
    assert_eq!(lab.trajectory.summary_done, 1);

    wait_summary_scan(&mut lab, &ctx);

    assert_eq!(lab.trajectory.summary_done, 20);
    assert!(lab.trajectory.summaries.iter().all(Option::is_some));
    assert_eq!(
        lab.trajectory.cache.len(),
        1,
        "summary scan must not evict or pollute the 16-entry Observation LRU cache"
    );
    for (idx, reading) in lab.trajectory.summaries.iter().enumerate() {
        let r = reading.as_ref().unwrap();
        assert_eq!(r.step, lab.trajectory.frames[idx].step);
        assert!(r.temperature.is_finite());
        assert!(r.potential_per_site.is_finite());
    }
}

#[test]
fn probe_and_reference_changes_cancel_and_restart_summary_scan() {
    let (_dir, path, cfg) = build_trajectory(5, 8);
    let ctx = egui::Context::default();
    let mut lab = load_lab(&path, &cfg);
    wait_summary_scan(&mut lab, &ctx);

    let gen1 = lab.trajectory.gen;
    let orig_last_shift = lab.trajectory.summaries[4]
        .as_ref()
        .unwrap()
        .shell
        .rms_shift;

    // Pinning reference frame to index 2 invalidates summaries and restarts scan.
    lab.set_trajectory_reference(&ctx, 2);
    assert_ne!(lab.trajectory.gen, gen1);
    assert_eq!(lab.trajectory.summary_done, 0);
    assert!(lab.trajectory.summaries.iter().all(Option::is_none));
    wait_job(&mut lab);
    wait_summary_scan(&mut lab, &ctx);
    assert_eq!(lab.trajectory.summary_done, 5);
    let new_last_shift = lab.trajectory.summaries[4]
        .as_ref()
        .unwrap()
        .shell
        .rms_shift;
    assert_ne!(
        orig_last_shift, new_last_shift,
        "changing reference frame must update deformation summaries"
    );

    // Changing probe cutoff invalidates summaries and restarts scan with updated cutoff.
    let gen2 = lab.trajectory.gen;
    let orig_coord = lab.trajectory.summaries[4]
        .as_ref()
        .unwrap()
        .shell
        .mean_coordination;
    lab.plan.probe.cutoff *= 1.6;
    lab.invalidate_trajectory_and_recompute(&ctx);
    assert_ne!(lab.trajectory.gen, gen2);
    assert_eq!(lab.trajectory.summary_done, 0);
    wait_job(&mut lab);
    wait_summary_scan(&mut lab, &ctx);
    assert_eq!(lab.trajectory.summary_done, 5);
    let new_coord = lab.trajectory.summaries[4]
        .as_ref()
        .unwrap()
        .shell
        .mean_coordination;
    assert!(
        (new_coord - orig_coord).abs() > 1e-6,
        "changing probe cutoff must recompute shell summaries"
    );
}

#[test]
fn clicking_time_series_plot_navigates_and_renders_accessible_labels_in_all_locales() {
    let (_dir, path, cfg) = build_trajectory(5, 5);
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut lab = load_lab(&path, &cfg);
    wait_summary_scan(&mut lab, &ctx);

    let input_1280 = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1280., 900.),
        )),
        ..Default::default()
    };

    for mut lang in UiLang::ALL {
        let mut out = ctx.run_ui(input_1280(), |ui| {
            lab.show(ui, &mut lang, false, false);
        });
        out.textures_delta.clear();
        assert!(
            has_accesskit_text(&out, lang.tr(Msg::LabTrajectorySeries)),
            "missing series plot label for {lang:?}"
        );
        assert!(
            has_accesskit_text(&out, lang.tr(Msg::LabFrameTable)),
            "missing frame table label for {lang:?}"
        );
        assert!(
            has_accesskit_text(&out, lang.tr(Msg::LabExportObservables)),
            "missing export observables button label for {lang:?}"
        );
    }

    // Locate the plot canvas bounds and click near the left side (frame 0).
    let mut lang = UiLang::En;
    let mut out = ctx.run_ui(input_1280(), |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
    let bounds = find_accesskit_bounds(&out, UiLang::En.tr(Msg::LabTrajectorySeries))
        .expect("plot canvas bounds");
    let click_pos = egui::pos2(bounds.left() + 86., bounds.center().y);

    let mut click_input = input_1280();
    click_input
        .events
        .push(egui::Event::PointerMoved(click_pos));
    click_input.events.push(egui::Event::PointerButton {
        pos: click_pos,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    let mut out = ctx.run_ui(click_input, |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();

    let mut release_input = input_1280();
    release_input.events.push(egui::Event::PointerButton {
        pos: click_pos,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    let mut out = ctx.run_ui(release_input, |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();

    assert_eq!(
        lab.trajectory.active_idx, 0,
        "clicking near left edge of time-series plot should jump to frame 0"
    );
    wait_job(&mut lab);
    assert_eq!(lab.trajectory.active_or_last_obs().unwrap().map.step, 0);
}

#[test]
fn structure_mode_observable_export_dialog_writes_complete_bundle() {
    let (_dir, path, cfg) = build_trajectory(4, 5);
    let ctx = egui::Context::default();
    let mut lab = load_lab(&path, &cfg);
    wait_summary_scan(&mut lab, &ctx);

    // Cancellation clears pending payload.
    let input = lab.build_observable_export_input().unwrap();
    lab.pending_observable_export = Some(Box::new(input));
    lab.dialogs.mark_active(LabDialog::ExportObservables);
    lab.dialogs
        .inject_result(DialogResult::Cancelled(LabDialog::ExportObservables));
    lab.poll_dialogs(&ctx);
    assert!(lab.pending_observable_export.is_none());
    assert!(!lab.busy());

    // Selecting a destination directory spawns Work::Save and publishes bundle files.
    let export_root = tempfile::tempdir().unwrap();
    let input = lab.build_observable_export_input().unwrap();
    lab.pending_observable_export = Some(Box::new(input));
    lab.dialogs.mark_active(LabDialog::ExportObservables);
    lab.dialogs.inject_result(DialogResult::Selected {
        key: LabDialog::ExportObservables,
        path: export_root.path().to_path_buf(),
    });
    lab.poll_dialogs(&ctx);
    assert!(matches!(lab.job, Some((Work::Save, _))));
    wait_job(&mut lab);
    assert!(lab.status.contains("Particle-Dance-observables-"));

    let entries: Vec<_> = std::fs::read_dir(export_root.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(entries.len(), 1);
    let bundle_dir = &entries[0];
    for expected in [
        "frames.csv",
        "thermo_trace.csv",
        "sites.csv",
        "modes.csv",
        "trajectory.json",
        "crystal.yml",
    ] {
        assert!(bundle_dir.join(expected).is_file(), "missing {expected}");
    }
}
