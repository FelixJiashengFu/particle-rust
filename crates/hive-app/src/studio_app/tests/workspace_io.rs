use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use hive_core::builtin_presets;

use super::super::*;
use super::write_test_trajectory;
use crate::app_state::{LeftTab, StudioState};
use crate::studio::io_worker::{
    DialogKind, DialogOutcome, LoadedStudioData, TrajectoryLoadOutcome,
};
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::SelectionCounts;
use crate::ui::file_dialog::DialogResult;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::visuals_tab::LegendRange;

fn make_mock_session(preset_idx: usize, seed: u64) -> StudioSession<MockSimBackend> {
    let preset = &builtin_presets()[preset_idx];
    let state = StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, seed, UiLang::En)
        .unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 0);
    let sim = MockSimBackend::new(snap.clone());
    let camera = CameraController::new([20.0, 20.0, 1.0], false);
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    StudioSession {
        state,
        sim,
        camera,
        analytics,
        io: IoWorker::new(),
        panels: Default::default(),
        palette: Default::default(),
        help_focus: Default::default(),
    }
}

#[test]
fn background_io_is_deferred_while_a_workspace_is_open_and_applies_on_studio_return() {
    let ctx = egui::Context::default();
    let tmp = tempfile::tempdir().expect("create temp dir");
    let yaml_path = tmp.path().join("deferred_open.yml");
    let traj_path = tmp.path().join("deferred_traj.xyz");

    for (lab_open, zao_open, umbrella_open) in [
        (true, false, false),
        (false, true, false),
        (false, false, false),
        (false, false, true),
    ] {
        let mut session = make_mock_session(0, 7);
        let alt_preset = &builtin_presets()[1];
        std::fs::write(&yaml_path, alt_preset.yaml).unwrap();
        write_test_trajectory(&traj_path, session.state.sim.effective_config(), 4);

        // 1. OpenYaml dialog resolves while the workspace is open.
        session.state.runtime.lab_open = lab_open;
        session.state.runtime.zao_open = zao_open;
        session.state.runtime.umbrella_open = umbrella_open;
        session.state.runtime.energy_open = !lab_open && !zao_open && !umbrella_open;
        session.io.inject_dialog_result(DialogResult::Selected {
            key: DialogKind::OpenYaml,
            path: yaml_path.clone(),
        });

        assert!(
            !poll_background_io_if_studio_active(&mut session, &ctx, |_, _, _, _| Ok(Vec::new())),
            "background I/O must not poll in an active workspace"
        );
        assert_eq!(session.state.runtime.lab_open, lab_open);
        assert_eq!(session.state.runtime.zao_open, zao_open);
        assert_eq!(session.state.sim.active_file_path, None);

        // First frame back in Studio applies the queued OpenYaml outcome.
        session.state.runtime.lab_open = false;
        session.state.runtime.zao_open = false;
        session.state.runtime.energy_open = false;
        session.state.runtime.umbrella_open = false;
        assert!(poll_background_io_if_studio_active(
            &mut session,
            &ctx,
            |_, _, _, _| Ok(Vec::new())
        ));
        assert_eq!(
            session.state.sim.active_file_path.as_deref(),
            Some(yaml_path.as_path())
        );

        // 2. TrajectoryLoadOutcome resolves while the workspace is open.
        let prepared = replay::prepare_trajectory_from_path(
            &traj_path,
            session.analytics.history.max_bytes(),
            session.analytics.cache.thermo_history.capacity(),
            None,
            hive_analytics::ConfigMismatchPolicy::FallbackToSynthesized,
        )
        .unwrap();
        let gen = session.io.invalidate_trajectory_loads();
        session.state.runtime.lab_open = lab_open;
        session.state.runtime.zao_open = zao_open;
        session.state.runtime.umbrella_open = umbrella_open;
        session.state.runtime.energy_open = !lab_open && !zao_open && !umbrella_open;
        session
            .io
            .trajectory_tx
            .send(TrajectoryLoadOutcome {
                generation: gen,
                result: Ok(LoadedStudioData::Trajectory(Box::new(prepared))),
            })
            .unwrap();

        assert!(!poll_background_io_if_studio_active(
            &mut session,
            &ctx,
            |_, _, _, _| Ok(Vec::new())
        ));
        assert_eq!(session.state.runtime.lab_open, lab_open);
        assert_eq!(session.state.runtime.zao_open, zao_open);
        assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Live);

        // First frame back in Studio commits the queued trajectory.
        session.state.runtime.lab_open = false;
        session.state.runtime.zao_open = false;
        session.state.runtime.energy_open = false;
        session.state.runtime.umbrella_open = false;
        assert!(poll_background_io_if_studio_active(
            &mut session,
            &ctx,
            |_, _, _, _| Ok(Vec::new())
        ));
        assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Replay);
        assert_eq!(
            session.state.sim.active_file_path.as_deref(),
            Some(traj_path.as_path())
        );
        assert_eq!(session.analytics.history.len(), 4);
    }
}

#[test]
fn clearing_lab_open_keeps_laboratory_cancels_job_and_queues_studio_sync() {
    let ctx = egui::Context::default();
    let mut session = make_mock_session(0, 11);
    let mut laboratory = None;
    let mut lab_demo = false;

    // Open Materials Lab from preset 0 / seed 11.
    session.state.runtime.lab_open = true;
    let lab = ensure_laboratory(&mut laboratory, &mut session, &ctx, &mut lab_demo);
    assert_eq!(lab.test_seed(), 11);
    assert_eq!(lab.test_preset_id(), Some(builtin_presets()[0].id));

    // Attach an active long-running lab::worker::Job that observes cancellation on Drop.
    let cancelled = Arc::new(AtomicBool::new(false));
    lab.test_spawn_cancellable_job(&ctx, Arc::clone(&cancelled));
    assert!(lab.busy());

    // Clearing lab_open keeps the Lab session but cancels its job.
    session.state.runtime.lab_open = false;
    sync_laboratory_lifecycle(&mut laboratory, session.state.runtime.lab_open);
    let kept = laboratory
        .as_ref()
        .expect("Laboratory session persists when lab_open is false");
    assert!(!kept.busy(), "closing Lab must drop its active job");

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && !cancelled.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        cancelled.load(Ordering::Acquire),
        "closing Lab must cancel its active lab::worker::Job"
    );

    // Change StudioState (new preset and seed) and reopen Materials Lab.
    let next_preset = &builtin_presets()[1];
    session.state.sim.seed = 99;
    assert!(crate::studio::input::reload_simulation_from_yaml(
        &mut session,
        next_preset.yaml,
        Some(next_preset.id.into()),
        None,
        true,
    ));
    session.state.runtime.lab_open = true;
    crate::lab::view::open_or_sync_from_studio(&mut laboratory, &mut session, &ctx, false);
    let resumed = laboratory.as_ref().unwrap();
    // The persisted session is untouched until the user chooses to sync with Studio.
    assert_eq!(resumed.test_seed(), 11);
    assert_eq!(resumed.test_preset_id(), Some(builtin_presets()[0].id));
    assert!(resumed.test_has_pending_studio_sync());
}

fn find_button_center(output: &egui::FullOutput, label_contains: &str) -> Option<Pos2> {
    let update = output.platform_output.accesskit_update.as_ref()?;
    for (_, node) in &update.nodes {
        if node.role() == egui::accesskit::Role::Button
            && node
                .label()
                .is_some_and(|label| label.contains(label_contains))
        {
            let b = node.bounds()?;
            return Some(Pos2::new(
                ((b.x0 + b.x1) * 0.5) as f32,
                ((b.y0 + b.y1) * 0.5) as f32,
            ));
        }
    }
    None
}

#[test]
fn workbench_workspace_buttons_stop_active_recording_before_entering_workspace() {
    let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1480.0, 920.0));
    let cases = [
        (UiLang::En.tr(Msg::LabName), true, false),
        (UiLang::En.tr(Msg::ZaoOpen), false, true),
        (UiLang::En.tr(Msg::EnergyLab), false, false),
        (UiLang::En.tr(Msg::DeepmdLab), false, false),
        (UiLang::En.tr(Msg::UmbrellaLab), false, false),
    ];

    for (button_label, expect_lab, expect_zao) in cases {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut session = make_mock_session(0, 7);
        session.state.chrome.panels.workbench.open = true;
        session.state.chrome.panels.inspector.open = false;
        session.state.chrome.left_tab = LeftTab::Presets;

        // Start an active recording via PickRecordingDir while in Studio.
        let rec_dir = tempfile::tempdir().expect("create recording dir");
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::PickRecordingDir,
                path: rec_dir.path().to_path_buf(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert!(session.state.runtime.is_recording());
        assert!(session.io.has_recording_worker());

        let run_panel_frame = |session: &mut StudioSession<MockSimBackend>,
                               events: Vec<Event>,
                               time: f64|
         -> egui::FullOutput {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    time: Some(time),
                    events,
                    ..Default::default()
                },
                |ui| {
                    glass::begin_frame(ui.ctx(), session.state.chrome.glass);
                    let layout =
                        session
                            .panels
                            .compute_layout(ui.ctx(), &session.state.chrome, screen);
                    let frame = PanelFrame {
                        layout: &layout,
                        counters: (0, 0.0, 0),
                        dt: 1.0 / 60.0,
                        legend: LegendRange::Unknown,
                        selection: SelectionCounts::default(),
                    };
                    let panel_events = session.panels.show_panels(
                        ui.ctx(),
                        &mut session.state,
                        &mut session.analytics,
                        frame,
                    );
                    apply_panel_events(ui.ctx(), panel_events, session);
                },
            );
            out.textures_delta.clear();
            out
        };

        // Warmup frames so the Workbench spring settles open and AccessKit bounds exist.
        let mut last_out = run_panel_frame(&mut session, vec![], 0.1);
        for step in 1..=3 {
            last_out = run_panel_frame(&mut session, vec![], 0.1 + step as f64 * 0.1);
        }
        let pos = find_button_center(&last_out, button_label)
            .unwrap_or_else(|| panic!("expected Workbench button containing `{button_label}`"));

        let click_events = vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
            Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ];
        let _ = run_panel_frame(&mut session, click_events, 0.6);

        assert_eq!(session.state.runtime.lab_open, expect_lab);
        assert_eq!(session.state.runtime.zao_open, expect_zao);
        assert_eq!(
            session.state.runtime.energy_open,
            button_label == UiLang::En.tr(Msg::EnergyLab)
        );
        assert_eq!(
            session.state.runtime.deepmd_open,
            button_label == UiLang::En.tr(Msg::DeepmdLab)
        );
        assert_eq!(
            session.state.runtime.umbrella_open,
            button_label == UiLang::En.tr(Msg::UmbrellaLab)
        );
        assert!(
            !session.state.runtime.is_recording(),
            "clicking `{button_label}` must stop active recording"
        );
        assert!(
            !session.io.has_recording_worker(),
            "clicking `{button_label}` must finalize and drop PngEncodeWorker"
        );
    }
}

#[test]
fn umbrella_startup_and_palette_restore_studio_focus() {
    use crate::actions::StudioAction;
    use crate::ui::palette::{entries, help_rows, search};

    let ctx = egui::Context::default();
    let mut session = make_mock_session(0, 7);
    let original = egui::Id::unique("studio_focus");
    ctx.memory_mut(|m| m.request_focus(original));
    let gui = GuiArgs {
        umbrella: true,
        ..Default::default()
    };
    assert!(workspaces::startup_panels(&gui, &mut session.state, &ctx).is_none());
    assert!(session.state.runtime.workspace_open());
    assert!(session.state.runtime.umbrella_focus.take_pending());
    ctx.memory_mut(|m| m.request_focus(egui::Id::unique("umbrella_content")));
    session.state.runtime.close_umbrella(&ctx);
    assert_eq!(ctx.memory(|m| m.focused()), Some(original));
    assert!(!session.state.runtime.workspace_open());

    for lang in UiLang::ALL {
        session.state.chrome.lang = lang;
        let all = entries(&session.state);
        let results = search(&all, "WHAM");
        let command = results
            .iter()
            .find(|e| matches!(e.action, StudioAction::OpenUmbrella))
            .expect("WHAM should find Free Energy in every Studio language");
        assert_eq!(command.title, lang.tr(Msg::UmbrellaLab));
        assert_eq!(command.keys, crate::umbrella::SHORTCUT);
        let rows = help_rows(session.state.chrome.single_key_shortcuts, lang);
        assert!(rows.iter().any(|(key, msg)| {
            key == crate::umbrella::SHORTCUT && matches!(msg, Msg::UmbrellaLab)
        }));
        apply_action(&ctx, command.action, &mut session);
        assert!(session.state.runtime.umbrella_open);
        assert!(session.state.runtime.umbrella_focus.take_pending());
        session.state.runtime.close_umbrella(&ctx);
        assert!(!session.state.runtime.workspace_open());
    }
}
