//! Deterministic tests for active-dialog busy gating, poll ordering, and payload preservation.
use super::super::*;
use crate::lab::export::ExportTarget;
use std::sync::mpsc;

fn make_lab_with_study() -> (Laboratory, Arc<Study>) {
    let preset = hive_core::find_preset("21").unwrap();
    let cfg = parse_yaml_config(preset.yaml).unwrap();
    let mut lab = Laboratory::new(cfg, Some(preset.id.into()), None, None, 42);
    lab.plan.steps = 4;
    lab.plan.discard = 2;
    lab.plan.samples = 2;
    lab.plan.order = 5;
    lab.points = 2;
    lab.seeds = "13,27".into();
    let plan = lab.scan_plan().unwrap();
    let Output::Run(study) = worker::experiment(
        &lab.cfg,
        plan,
        crate::lab::provenance::ProvenanceInput::default(),
        &|_, _| true,
    )
    .unwrap() else {
        panic!("expected study")
    };
    lab.last = Some(Arc::clone(&study));
    lab.scan = true;
    (lab, study)
}

fn run_frame(
    ctx: &egui::Context,
    lab: &mut Laboratory,
    events: Vec<egui::Event>,
) -> (Action, egui::FullOutput) {
    let mut lang = UiLang::En;
    let mut action = Action::Stay;
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440., 960.),
        )),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        action = lab.show(ui, &mut lang, false, false);
    });
    out.textures_delta.clear();
    (action, out)
}

fn escape_event() -> egui::Event {
    egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }
}

fn wait_for_idle(lab: &mut Laboratory) {
    let start = std::time::Instant::now();
    while lab.busy() {
        lab.poll(UiLang::En);
        assert!(start.elapsed() < std::time::Duration::from_secs(10));
        std::thread::yield_now();
    }
}

#[test]
fn active_dialog_sets_busy_gates_entry_points_and_blocks_escape_exit() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let (mut lab, _study) = make_lab_with_study();

    assert!(!lab.busy());
    lab.dialogs.mark_active(LabDialog::SaveYaml);
    assert!(lab.busy());

    // Starting jobs or opening other dialogs is blocked while a dialog is active.
    assert!(lab.start(&ctx, Work::Preview, UiLang::En).is_err());
    lab.open_yaml_dialog(&ctx);
    lab.open_trajectory_dialog(&ctx);
    lab.open_study_dialog(&ctx);
    assert!(!lab.dialogs.is_active(LabDialog::OpenYaml));
    assert!(!lab.dialogs.is_active(LabDialog::OpenTrajectory));
    assert!(!lab.dialogs.is_active(LabDialog::OpenStudy));

    // Frame replay does not spawn a background job while a dialog is active.
    lab.show_example = true;
    lab.selected_seed = Some(27);
    lab.selected_sample = Some(0);
    lab.ensure_selected_replayed(&ctx);
    assert!(lab.job.is_none());

    // Escape exit is blocked while a dialog is active, and Export/Apply buttons are disabled.
    let (action, out) = run_frame(&ctx, &mut lab, vec![escape_event()]);
    assert!(matches!(action, Action::Stay));
    let tree = out.platform_output.accesskit_update.unwrap();
    for msg in [Msg::LabExport, Msg::LabApply] {
        let label = UiLang::En.tr(msg);
        let node = tree
            .nodes
            .iter()
            .find_map(|(_, n)| (n.label() == Some(label)).then_some(n))
            .unwrap_or_else(|| panic!("missing button {label}"));
        assert!(
            node.is_disabled(),
            "expected {label} to be disabled while dialog is active"
        );
    }

    // Cancelling the dialog restores busy() == false and re-enables Escape exit.
    lab.dialogs
        .inject_result(DialogResult::Cancelled(LabDialog::SaveYaml));
    let (action, _) = run_frame(&ctx, &mut lab, vec![escape_event()]);
    assert!(!lab.busy());
    assert!(matches!(action, Action::Return));
}

#[test]
fn dialog_cancellation_clears_pending_payloads_and_unlocks() {
    let ctx = egui::Context::default();
    let (mut lab, study) = make_lab_with_study();

    lab.pending_study_export = Some((study, ExportTarget::default()));
    lab.dialogs.mark_active(LabDialog::ExportStudy);
    assert!(lab.busy());
    lab.dialogs
        .inject_result(DialogResult::Cancelled(LabDialog::ExportStudy));
    lab.poll_dialogs(&ctx);
    assert!(lab.pending_study_export.is_none());
    assert!(!lab.busy());
    assert!(lab.error.is_none());

    lab.pending_yaml_save = Some("name: test\n".into());
    lab.dialogs.mark_active(LabDialog::SaveYaml);
    assert!(lab.busy());
    lab.dialogs
        .inject_result(DialogResult::Cancelled(LabDialog::SaveYaml));
    lab.poll_dialogs(&ctx);
    assert!(lab.pending_yaml_save.is_none());
    assert!(!lab.busy());
    assert!(lab.error.is_none());
}

#[test]
fn same_frame_job_and_dialog_completion_drains_job_before_spawning_save() {
    let ctx = egui::Context::default();
    let (mut lab, _study) = make_lab_with_study();
    let tmp = tempfile::tempdir().unwrap();
    let yaml_path = tmp.path().join("crystal.yml");

    lab.job = Some((Work::Preview, Job::from_ready(Ok(Output::Saved(None)))));
    lab.pending_yaml_save = Some("name: saved-on-same-frame\n".into());
    lab.dialogs.mark_active(LabDialog::SaveYaml);
    lab.dialogs.inject_result(DialogResult::Selected {
        key: LabDialog::SaveYaml,
        path: yaml_path.clone(),
    });

    // show() polls completed jobs before dialogs, so the save job spawns on this frame.
    let (action, _) = run_frame(&ctx, &mut lab, vec![]);
    assert!(matches!(action, Action::Stay));
    assert!(lab.pending_yaml_save.is_none());
    assert!(lab.error.is_none());
    assert!(matches!(lab.job, Some((Work::Save, _))) || lab.status.contains("crystal.yml"));

    wait_for_idle(&mut lab);
    assert!(lab.error.is_none(), "{:?}", lab.error);
    assert!(lab.status.contains("crystal.yml"), "status: {}", lab.status);
    assert_eq!(
        std::fs::read_to_string(&yaml_path).unwrap(),
        "name: saved-on-same-frame\n"
    );
}

#[test]
fn active_job_rejection_preserves_pending_export_and_yaml_payloads() {
    let ctx = egui::Context::default();
    let (mut lab, study) = make_lab_with_study();
    let tmp = tempfile::tempdir().unwrap();
    let (_tx, rx) = mpsc::channel();
    lab.job = Some((Work::Study, Job::from_receiver(rx)));

    lab.pending_study_export = Some((Arc::clone(&study), ExportTarget::default()));
    lab.dialogs.mark_active(LabDialog::ExportStudy);
    lab.dialogs.inject_result(DialogResult::Selected {
        key: LabDialog::ExportStudy,
        path: tmp.path().to_path_buf(),
    });
    lab.poll_dialogs(&ctx);
    assert_eq!(lab.error.as_deref(), Some("A job is already active"));
    assert!(lab.pending_study_export.is_some());

    lab.error = None;
    lab.pending_yaml_save = Some("name: preserved\n".into());
    lab.dialogs.mark_active(LabDialog::SaveYaml);
    lab.dialogs.inject_result(DialogResult::Selected {
        key: LabDialog::SaveYaml,
        path: tmp.path().join("crystal.yml"),
    });
    lab.poll_dialogs(&ctx);
    assert_eq!(lab.error.as_deref(), Some("A job is already active"));
    assert_eq!(lab.pending_yaml_save.as_deref(), Some("name: preserved\n"));
}
