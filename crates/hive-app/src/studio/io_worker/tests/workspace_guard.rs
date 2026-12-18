use super::*;

#[test]
fn pick_recording_dir_is_ignored_while_lab_or_zao_is_open() {
    let preset = &builtin_presets()[0];
    for (lab_open, zao_open) in [(true, false), (false, true)] {
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.sim.paused = true;
        state.runtime.lab_open = lab_open;
        state.runtime.zao_open = zao_open;
        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
        let sim = MockSimBackend::new(snap.clone());
        let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let mut session = make_session(state, sim, analytics);
        let ctx = egui::Context::default();
        let tmp_dir = tempfile::tempdir().expect("create temp dir");

        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::PickRecordingDir,
                path: tmp_dir.path().to_path_buf(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );

        assert!(
            !session.io.has_recording_worker(),
            "PngEncodeWorker must not spawn when lab_open={lab_open}, zao_open={zao_open}"
        );
        assert!(
            !session.state.runtime.is_recording(),
            "state.runtime.recording must stay None when lab_open={lab_open}, zao_open={zao_open}"
        );
        assert!(
            session.state.sim.paused,
            "state.sim.paused must stay true when lab_open={lab_open}, zao_open={zao_open}"
        );
        assert!(
            session.state.chrome.toasts.is_empty(),
            "must not emit a recording-started toast when blocked by modal workspace"
        );
    }
}
