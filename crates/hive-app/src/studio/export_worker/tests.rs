use std::time::{Duration, Instant};

use hive_core::builtin_presets;
use hive_gpu::GpuStatsOut;

use super::*;
use crate::app_state::{ActivePlotBrush, ExportScope};
use crate::choices::ColorModeChoice;
use crate::export_helpers::{selection_requirements, SelectionRequirements};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::io_worker::{DialogKind, DialogOutcome, IoWorker};
use crate::studio::panel_controller::PanelController;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::UiLang;
use crate::ui::palette::{ModalFocusState, PaletteState};

fn make_session(
    state: StudioState,
    sim: MockSimBackend,
    analytics: AnalyticsController,
) -> StudioSession<MockSimBackend> {
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
    StudioSession {
        sim,
        state,
        camera: CameraController::new(box_arr, is_3d),
        panels: PanelController::default(),
        analytics,
        io: IoWorker::new(),
        palette: PaletteState::default(),
        help_focus: ModalFocusState::default(),
    }
}

fn default_session(step: u64) -> StudioSession<MockSimBackend> {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, step);
    let sim = MockSimBackend::new(snap.clone());
    let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    make_session(state, sim, analytics)
}

pub(crate) fn complete_async_snapshot_readback(sim: &MockSimBackend) {
    use hive_core::{AuxParticleGpu, ParticleGpu};
    let (snap, stats, buffer_generation) = sim.snapshot_and_stats();
    let particles = (0..snap.len())
        .map(|i| {
            let (p, v, f, ty) = (
                snap.positions[i],
                snap.velocities[i],
                snap.forces[i],
                snap.types[i],
            );
            let radius = snap.species_radii.get(ty as usize).copied().unwrap_or(0.5);
            let mass = snap.species_masses.get(ty as usize).copied().unwrap_or(1.0);
            let cid = snap
                .cluster_ids
                .as_ref()
                .and_then(|c| c.get(i).copied())
                .unwrap_or(u32::MAX);
            ParticleGpu {
                pos_radius: [p[0], p[1], p[2], radius],
                vel_inv_mass: [v[0], v[1], v[2], if mass > 0.0 { 1.0 / mass } else { 0.0 }],
                force_pot: [f[0], f[1], f[2], snap.potential_energies[i]],
                meta: [ty, snap.orig_ids[i], cid, 0],
            }
        })
        .collect();
    let aux = (0..snap.len())
        .map(|i| {
            let u = snap.unwrapped_positions[i];
            AuxParticleGpu {
                unwrapped_local: [u[0], u[1], u[2], snap.local_counts[i]],
            }
        })
        .collect();
    sim.enqueue_async_snapshot(RawSnapshotReadback {
        buffer_generation,
        step: snap.step,
        sim_time: snap.sim_time,
        stats,
        particles,
        aux,
    });
}

fn poll_until_idle(session: &mut StudioSession<MockSimBackend>, ctx: &egui::Context) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && session.io.exports.has_pending_exports() {
        ExportWorker::poll_background_exports(session, ctx);
        if session.io.exports.has_pending_exports() {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    assert!(
        !session.io.exports.has_pending_exports(),
        "export worker did not finish before timeout"
    );
}

#[test]
fn snapshot_exports_use_async_readback_without_blocking_ui_thread() {
    let mut session = default_session(12);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    let cases = [
        (DialogKind::ExportXyz, dir.path().join("snap.xyz")),
        (DialogKind::ExportTrajectoryXyz, dir.path().join("traj.xyz")),
        (DialogKind::ExportJson, dir.path().join("summary.json")),
        (DialogKind::ExportBundle, dir.path().join("bundle")),
    ];

    for (kind, path) in &cases {
        session.state.chrome.toasts.clear();
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: *kind,
                path: path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert_eq!(
            session.sim.sync_snapshot_readbacks(),
            0,
            "{kind:?} must not call blocking readback_snapshot"
        );
        assert!(session.io.has_staged_snapshot_exports());
        assert!(
            session
                .state
                .chrome
                .toasts
                .iter()
                .any(|t| t.kind == ToastKind::Info),
            "{kind:?} should emit an immediate info toast"
        );
        complete_async_snapshot_readback(&session.sim);
        poll_until_idle(&mut session, &ctx);
        assert_eq!(session.sim.sync_snapshot_readbacks(), 0);
        assert!(path.exists(), "{kind:?} should write {}", path.display());
        assert!(
            session
                .state
                .chrome
                .toasts
                .iter()
                .any(|t| t.kind == ToastKind::Success),
            "{kind:?} should emit a success toast"
        );
    }
    assert!(dir.path().join("bundle").join("summary.json").exists());
}

#[test]
fn save_png_encodes_rgba_in_background_and_recovers_from_render_errors() {
    let mut session = default_session(0);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scene.png");

    // Failed capture reports error and releases active path so retry works.
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SavePng,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| anyhow::bail!("gpu unavailable"),
    );
    assert!(!session.io.exports.has_pending_exports());
    assert!(session
        .state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));

    // Successful RGBA capture encodes PNG on the background worker.
    session.state.chrome.toasts.clear();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SavePng,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, sz| Ok(vec![128u8; (sz[0] * sz[1] * 4) as usize]),
    );
    poll_until_idle(&mut session, &ctx);
    let img = image::open(&path).expect("open saved png").to_rgba8();
    assert_eq!(img.dimensions(), (1920, 1080));
}

#[test]
fn duplicate_path_and_queue_bound_prevent_overlapping_exports() {
    let mut session = default_session(5);
    session.io.exports = ExportWorker::with_capacity(2);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    let p1 = dir.path().join("a.xyz");
    let p2 = dir.path().join("b.xyz");
    let p3 = dir.path().join("c.xyz");

    // First export to p1 stages cleanly.
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: p1.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.io.exports.staged.len(), 1);

    // Duplicate concurrent export to p1 is rejected with an info toast.
    session.state.chrome.toasts.clear();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: p1.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.io.exports.staged.len(), 1);
    assert!(session
        .state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Info));

    // Second distinct path fills the capacity=2 bound.
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: p2.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.io.exports.staged.len(), 2);

    // Third distinct path exceeds the queue bound and reports an error.
    session.state.chrome.toasts.clear();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: p3.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.io.exports.staged.len(), 2);
    assert!(session
        .state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));

    // Completing the readback drains both staged exports.
    complete_async_snapshot_readback(&session.sim);
    poll_until_idle(&mut session, &ctx);
    assert!(p1.exists());
    assert!(p2.exists());
    assert!(!p3.exists());
}

#[test]
fn bundle_cache_sync_respects_epoch_step_and_active_selection() {
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    // 1. Live full-system export with matching epoch & step syncs cache.
    let mut session = default_session(20);
    session.analytics.cache.last_heavy_step = None;
    session.analytics.cache.order = None;
    let p_ok = dir.path().join("sync_ok.json");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: p_ok.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    complete_async_snapshot_readback(&session.sim);
    poll_until_idle(&mut session, &ctx);
    assert!(p_ok.exists());
    assert_eq!(session.analytics.cache.last_heavy_step, Some(20));
    assert!(session.analytics.cache.order.is_some());

    // 2. Active selection export must NOT overwrite live full-system cache.
    let mut session = default_session(20);
    session.state.filters.export_scope = ExportScope::ActiveSelection;
    session.state.filters.slab_enabled[0] = true;
    session.state.filters.slab_min[0] = 0.0;
    session.state.filters.slab_max[0] = 5.0;
    session.analytics.cache.last_heavy_step = None;
    session.analytics.cache.order = None;
    let p_sel = dir.path().join("sync_sel.json");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: p_sel.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    complete_async_snapshot_readback(&session.sim);
    poll_until_idle(&mut session, &ctx);
    assert!(p_sel.exists());
    assert_eq!(session.analytics.cache.last_heavy_step, None);
    assert!(session.analytics.cache.order.is_none());

    // 3. Advancing step while export runs prevents stale cache overwrite.
    let mut session = default_session(20);
    session.analytics.cache.last_heavy_step = None;
    let p_step = dir.path().join("sync_step.json");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: p_step.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    complete_async_snapshot_readback(&session.sim);
    ExportWorker::poll_staged_readbacks(&mut session);
    session.sim.step(1).unwrap();
    poll_until_idle(&mut session, &ctx);
    assert!(p_step.exists());
    assert_eq!(session.analytics.cache.last_heavy_step, None);

    // 4. Reloading simulation (bumping sim_epoch) while export runs prevents stale cache overwrite.
    let mut session = default_session(20);
    session.analytics.cache.last_heavy_step = None;
    let p_epoch = dir.path().join("sync_epoch.json");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: p_epoch.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    complete_async_snapshot_readback(&session.sim);
    ExportWorker::poll_staged_readbacks(&mut session);
    let cfg = session.state.sim.effective_config().clone();
    let overrides = session.state.sim.overrides().clone();
    let _ = session.sim.reload_config(&cfg, &overrides, 2).unwrap();
    poll_until_idle(&mut session, &ctx);
    assert!(p_epoch.exists());
    assert_eq!(session.analytics.cache.last_heavy_step, None);
}

#[test]
fn csv_error_reporting_and_clean_shutdown_work_asynchronously() {
    let mut session = default_session(0);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    // Attempting to write CSV over a directory path surfaces an error toast on poll.
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportCsv,
            path: dir.path().to_path_buf(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    poll_until_idle(&mut session, &ctx);
    assert!(session
        .state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));

    // Shutdown drains queued background writes cleanly before returning.
    let yaml_path = dir.path().join("shutdown_save.yml");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SaveYaml,
            path: yaml_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    session.io.shutdown();
    assert!(yaml_path.exists());
}

#[test]
fn selection_requirements_helper_detects_order_and_cluster_filters() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    assert_eq!(
        selection_requirements(&state),
        SelectionRequirements {
            need_order: false,
            need_clusters: false,
        }
    );

    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Hide;
    state.filters.scalar_filter_metric = ColorModeChoice::Order;
    assert_eq!(
        selection_requirements(&state),
        SelectionRequirements {
            need_order: true,
            need_clusters: false,
        }
    );

    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Off;
    state.analytics_sim.active_brush = Some(ActivePlotBrush::ClusterSize {
        min_size: 2.0,
        max_size: 5.0,
    });
    assert_eq!(
        selection_requirements(&state),
        SelectionRequirements {
            need_order: false,
            need_clusters: true,
        }
    );
}
