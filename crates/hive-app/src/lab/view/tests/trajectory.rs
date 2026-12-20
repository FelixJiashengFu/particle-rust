//! Tests for multi-frame trajectory scrubbing, LRU observation caching,
//! reference-frame pinning, probe invalidation, keyboard shortcuts, and cleanup.
use super::super::trajectory::{TrajectoryCache, TrajectoryKey};
use super::super::*;
use crate::lab::load::{load_trajectory_file, load_yaml_file};
use hive_analytics::write_extended_xyz_trajectory;
use hive_core::{find_preset, CpuSimulation};

fn wait_job(lab: &mut Laboratory) {
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::En);
        assert!(start.elapsed() < std::time::Duration::from_secs(30));
        std::thread::yield_now();
    }
    assert!(lab.error.is_none(), "{:?}", lab.error);
}

fn build_multi_frame_trajectory(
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

fn load_lab_with_trajectory(path: &std::path::Path, cfg: &SimulationConfig) -> Laboratory {
    let mut lab = Laboratory::new(cfg.clone(), Some("21_graphene".into()), None, None, 42);
    let loaded = load_trajectory_file(path).unwrap();
    lab.apply_loaded_trajectory(loaded);
    lab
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

#[test]
fn trajectory_cache_evicts_lru_and_invalidates_cleanly() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let plan = Plan::new(&cfg);
    let snap = CpuSimulation::new(&cfg, 7).snapshot();
    let obs = Arc::new(Observation::from_snapshot(&snap, None, &plan).unwrap());

    let mut cache = TrajectoryCache::new(2);
    let k0 = TrajectoryKey {
        gen: 1,
        frame_idx: 0,
        reference_idx: Some(0),
    };
    let k1 = TrajectoryKey {
        gen: 1,
        frame_idx: 1,
        reference_idx: Some(0),
    };
    let k2 = TrajectoryKey {
        gen: 1,
        frame_idx: 2,
        reference_idx: Some(0),
    };

    cache.insert(k0, Arc::clone(&obs));
    cache.insert(k1, Arc::clone(&obs));
    assert_eq!(cache.len(), 2);
    // Touch k0 so k1 becomes least-recently-used.
    assert!(cache.get_arc(k0).is_some());
    cache.insert(k2, Arc::clone(&obs));
    assert_eq!(cache.len(), 2);
    assert!(cache.peek(k0).is_some());
    assert!(cache.peek(k1).is_none(), "LRU entry k1 should be evicted");
    assert!(cache.peek(k2).is_some());

    cache.clear();
    assert_eq!(cache.len(), 0);
}

#[test]
fn scrubbing_caches_revisited_frames_cancels_stale_jobs_and_clamps_indices() {
    let (_dir, path, cfg) = build_multi_frame_trajectory(4, 5);
    let ctx = egui::Context::default();
    let mut lab = load_lab_with_trajectory(&path, &cfg);

    assert_eq!(lab.trajectory.frames.len(), 4);
    assert_eq!(lab.trajectory.active_idx, 3);
    assert_eq!(lab.trajectory.reference_idx, Some(0));
    assert!(!lab.busy());

    // Clamping out-of-range index stays on final frame without spawning a job.
    lab.select_trajectory_frame(&ctx, 999);
    assert_eq!(lab.trajectory.active_idx, 3);
    assert!(!lab.busy());

    // Scrubbing to uncached frame 1 spawns a background job.
    lab.select_trajectory_frame(&ctx, 1);
    assert_eq!(lab.trajectory.active_idx, 1);
    assert!(lab.busy(), "uncached frame must spawn background worker");
    wait_job(&mut lab);
    let obs1 = lab.trajectory.active_or_last_obs().unwrap();
    assert_eq!(obs1.map.step, 5);
    assert_eq!(obs1.map.reference_step, Some(0));

    // Revisiting frame 3 (initial cached frame) serves immediately without a worker job.
    lab.select_trajectory_frame(&ctx, 3);
    assert_eq!(lab.trajectory.active_idx, 3);
    assert!(!lab.busy(), "cached frame must not spawn a new worker job");
    assert_eq!(lab.trajectory.active_or_last_obs().unwrap().map.step, 15);

    // Rapid scrubbing from uncached frame 2 to uncached frame 0 cancels stale frame 2 job.
    lab.select_trajectory_frame(&ctx, 2);
    assert!(matches!(
        lab.job,
        Some((Work::Trajectory(k), _)) if k.frame_idx == 2
    ));
    lab.select_trajectory_frame(&ctx, 0);
    assert!(matches!(
        lab.job,
        Some((Work::Trajectory(k), _)) if k.frame_idx == 0
    ));
    wait_job(&mut lab);
    assert_eq!(lab.trajectory.active_idx, 0);
    assert_eq!(lab.trajectory.active_or_last_obs().unwrap().map.step, 0);

    // Single-frame trajectory clamps to index 0 and has no reference frame.
    let (_single_dir, single_path, _) = build_multi_frame_trajectory(1, 5);
    let mut single_lab = load_lab_with_trajectory(&single_path, &cfg);
    assert!(!single_lab.trajectory.is_multi_frame());
    assert_eq!(single_lab.trajectory.reference_idx, None);
    single_lab.select_trajectory_frame(&ctx, 10);
    assert_eq!(single_lab.trajectory.active_idx, 0);
    assert!(!single_lab.busy());
}

#[test]
fn reference_pinning_and_probe_updates_recompute_and_preserve_frame_index() {
    let (_dir, path, cfg) = build_multi_frame_trajectory(4, 10);
    let ctx = egui::Context::default();
    let mut lab = load_lab_with_trajectory(&path, &cfg);

    let ref0_shift: f64 = lab
        .trajectory
        .active_or_last_obs()
        .unwrap()
        .map
        .sites
        .iter()
        .filter_map(|s| s.shift)
        .sum();

    // Navigate to frame 1 (step 10), pin it as reference, and scrub to frame 3 (step 30).
    lab.select_trajectory_frame(&ctx, 1);
    wait_job(&mut lab);
    let gen_before_pin = lab.trajectory.gen;
    lab.set_trajectory_reference(&ctx, 1);
    assert_eq!(lab.trajectory.active_idx, 1);
    assert_eq!(lab.trajectory.reference_idx, Some(1));
    assert_ne!(lab.trajectory.gen, gen_before_pin);
    assert_eq!(lab.trajectory.cache.len(), 0);
    wait_job(&mut lab);
    assert_eq!(
        lab.trajectory
            .active_or_last_obs()
            .unwrap()
            .map
            .reference_step,
        Some(10)
    );

    lab.select_trajectory_frame(&ctx, 3);
    wait_job(&mut lab);
    let obs_ref1 = lab.trajectory.active_or_last_obs().unwrap();
    assert_eq!(obs_ref1.map.step, 30);
    assert_eq!(obs_ref1.map.reference_step, Some(10));
    let ref1_shift: f64 = obs_ref1.map.sites.iter().filter_map(|s| s.shift).sum();
    assert!(
        (ref1_shift - ref0_shift).abs() > 1e-6,
        "displacement relative to step 10 should differ from step 0"
    );

    // Reset reference back to frame 0 while staying on frame 3.
    lab.set_trajectory_reference(&ctx, 0);
    wait_job(&mut lab);
    assert_eq!(lab.trajectory.active_idx, 3);
    assert_eq!(lab.trajectory.reference_idx, Some(0));
    assert_eq!(
        lab.trajectory
            .active_or_last_obs()
            .unwrap()
            .map
            .reference_step,
        Some(0)
    );

    // Updating probe cutoff on intermediate frame invalidates cache and preserves frame index.
    lab.select_trajectory_frame(&ctx, 2);
    wait_job(&mut lab);
    let new_cutoff = lab.plan.probe.cutoff * 1.25;
    lab.plan.probe.cutoff = new_cutoff;
    lab.invalidate_trajectory_and_recompute(&ctx);
    assert_eq!(lab.trajectory.active_idx, 2);
    assert_eq!(lab.trajectory.cache.len(), 0);
    wait_job(&mut lab);
    let updated = lab.trajectory.active_or_last_obs().unwrap();
    assert_eq!(updated.map.step, 20);
    assert!((updated.map.probe.cutoff - new_cutoff).abs() < 1e-5);
}

#[test]
fn switching_to_yaml_capture_preview_or_study_clears_trajectory_buffer() {
    let (dir, path, cfg) = build_multi_frame_trajectory(3, 5);
    let ctx = egui::Context::default();

    // 1. Switching to Preview clears trajectory.
    let mut lab = load_lab_with_trajectory(&path, &cfg);
    assert!(lab.trajectory.is_active());
    lab.preview(&ctx, UiLang::En);
    wait_job(&mut lab);
    assert!(!lab.trajectory.is_active());

    // 2. Switching to Studio Capture clears trajectory.
    let mut lab = load_lab_with_trajectory(&path, &cfg);
    let snap = Arc::new(CpuSimulation::new(&cfg, 9).snapshot());
    lab.sync_from_studio(cfg.clone(), None, Some(snap), None, 9);
    lab.start(&ctx, Work::Capture, UiLang::En).unwrap();
    wait_job(&mut lab);
    assert!(!lab.trajectory.is_active());

    // 3. Loading a YAML file clears trajectory.
    let mut lab = load_lab_with_trajectory(&path, &cfg);
    let yaml_path = dir.path().join("model.yml");
    std::fs::write(&yaml_path, find_preset("21").unwrap().yaml).unwrap();
    let loaded_yaml = load_yaml_file(&yaml_path, 42, &|_, _| true).unwrap();
    lab.apply_loaded_yaml(loaded_yaml);
    assert!(!lab.trajectory.is_active());

    // 4. Loading a Study clears trajectory.
    let mut lab = load_lab_with_trajectory(&path, &cfg);
    let mut plan = Plan::new(&cfg);
    plan.steps = 4;
    plan.discard = 2;
    plan.samples = 2;
    plan.seeds = vec![17];
    plan.order = 5;
    let study = crate::lab::study::run_with_provenance(
        &cfg,
        plan,
        crate::lab::provenance::ProvenanceInput::default(),
        &|_, _| true,
    )
    .unwrap();
    lab.apply_loaded_study(crate::lab::load::LoadedStudy {
        cfg: Box::new(cfg),
        study: Arc::new(study),
    });
    assert!(!lab.trajectory.is_active());
}

#[test]
fn scrubber_visibility_locales_and_keyboard_shortcuts() {
    let (_dir, path, cfg) = build_multi_frame_trajectory(3, 5);
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut lab = load_lab_with_trajectory(&path, &cfg);
    let input_960 = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(960., 720.),
        )),
        ..Default::default()
    };

    // Multi-frame trajectory renders scrubber across all 5 locales.
    for mut lang in UiLang::ALL {
        let mut out = ctx.run_ui(input_960(), |ui| {
            lab.show(ui, &mut lang, false, false);
        });
        out.textures_delta.clear();
        assert!(
            has_accesskit_text(&out, lang.tr(Msg::LabPinReference)),
            "scrubber pin button missing for {lang:?}"
        );
    }

    // Left arrow steps backward from frame 2 to frame 1, Right arrow steps back to frame 2.
    let key_event = |key: egui::Key| {
        let mut input = input_960();
        input.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        input
    };
    let mut lang = UiLang::En;
    let mut out = ctx.run_ui(key_event(egui::Key::ArrowLeft), |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
    assert_eq!(lab.trajectory.active_idx, 1);
    wait_job(&mut lab);

    let mut out = ctx.run_ui(key_event(egui::Key::ArrowRight), |ui| {
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
    assert_eq!(lab.trajectory.active_idx, 2);

    // Arrow shortcuts stay disabled while a text input has focus.
    let mut text = String::from("abc");
    let mut out = ctx.run_ui(input_960(), |ui| {
        let resp = ui.text_edit_singleline(&mut text);
        resp.request_focus();
    });
    out.textures_delta.clear();
    let mut out = ctx.run_ui(key_event(egui::Key::ArrowLeft), |ui| {
        ui.text_edit_singleline(&mut text);
        lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
    assert_eq!(
        lab.trajectory.active_idx, 2,
        "ArrowLeft must not scrub while a text input has focus"
    );

    // Single-frame trajectory hides scrubber controls.
    let (_single_dir, single_path, _) = build_multi_frame_trajectory(1, 5);
    let mut single_lab = load_lab_with_trajectory(&single_path, &cfg);
    let mut out = ctx.run_ui(input_960(), |ui| {
        single_lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
    assert!(
        !has_accesskit_text(&out, UiLang::En.tr(Msg::LabPinReference)),
        "single-frame trajectory must hide scrubber controls"
    );
}
