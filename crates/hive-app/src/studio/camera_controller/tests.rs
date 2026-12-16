use super::*;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::UiLang;

#[test]
fn apply_camera_step_updates_camera_and_follow_flag() {
    let mut cam = Camera3D::for_box([100.0, 100.0, 100.0], true);
    let initial = cam;
    let mut follow = true;

    assert!(!apply_camera_step(
        &mut cam,
        CameraAction::Fit,
        true,
        1.5,
        &mut follow
    ));
    assert!(follow);

    // Orbit in 3D changes yaw/pitch and preserves follow_selected.
    assert!(apply_camera_step(
        &mut cam,
        CameraAction::OrbitStep(1, 1),
        true,
        1.5,
        &mut follow
    ));
    assert!((cam.yaw - (initial.yaw + CAMERA_ORBIT_STEP_RAD)).abs() < 1e-5);
    assert!((cam.pitch - (initial.pitch + CAMERA_ORBIT_STEP_RAD)).abs() < 1e-5);
    assert!(follow);

    // Orbit in 2D is a no-op so the 2D plane never tilts.
    let mut cam_2d = Camera3D::for_box([100.0, 100.0, 0.0], false);
    let yaw_2d = cam_2d.yaw;
    let pitch_2d = cam_2d.pitch;
    assert!(apply_camera_step(
        &mut cam_2d,
        CameraAction::OrbitStep(2, 2),
        false,
        1.5,
        &mut follow
    ));
    assert_eq!(cam_2d.yaw, yaw_2d);
    assert_eq!(cam_2d.pitch, pitch_2d);

    // Zoom in decreases distance, zoom out restores it, and preserves follow_selected.
    let dist_before = cam.distance;
    assert!(apply_camera_step(
        &mut cam,
        CameraAction::ZoomStep(1),
        true,
        1.5,
        &mut follow
    ));
    assert!(cam.distance < dist_before);
    assert!(follow);
    assert!(apply_camera_step(
        &mut cam,
        CameraAction::ZoomStep(-1),
        true,
        1.5,
        &mut follow
    ));
    assert!((cam.distance - dist_before).abs() < 1e-3);

    // Pan moves target and clears follow_selected.
    let target_before = cam.target;
    assert!(apply_camera_step(
        &mut cam,
        CameraAction::PanStep(1, 1),
        true,
        1.5,
        &mut follow
    ));
    assert_ne!(cam.target, target_before);
    assert!(!follow);
}

#[test]
fn animate_camera_glides_rotates_and_follows_particle() {
    let preset_3d = hive_core::find_preset("06_stillinger_weber_3d").unwrap();
    let mut state =
        StudioState::from_yaml(preset_3d.yaml, None, None, 1, UiLang::En).expect("state");
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
    let mut ctrl = CameraController::new(box_arr, is_3d);

    // Trigger a glide to TopXY with motion enabled.
    state.chrome.glass.motion = true;
    ctrl.handle_camera_action(&mut state, None, CameraAction::Xy);
    assert!(ctrl.is_gliding());

    // Fast-forward glide completion.
    if let Some(ref mut g) = ctrl.camera_glide {
        g.start = Instant::now() - CAMERA_GLIDE - Duration::from_millis(10);
    }
    ctrl.animate_camera(
        &state.sim,
        &state.chrome,
        &state.tool,
        &mut state.runtime,
        None,
        None,
        0.016,
    );
    assert!(!ctrl.is_gliding());

    // Auto-rotate orbits the camera yaw in 3D.
    let yaw_before = ctrl.camera.yaw;
    state.chrome.auto_rotate = true;
    state.chrome.auto_rotate_speed = 30.0;
    ctrl.animate_camera(
        &state.sim,
        &state.chrome,
        &state.tool,
        &mut state.runtime,
        None,
        None,
        0.5,
    );
    assert!((ctrl.camera.yaw - yaw_before).abs() > 1e-3);

    // Follow selected particle smoothly tracks position and snaps on periodic wrap.
    let mut snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 4, 1);
    snap.positions[1] = [10.0, 12.0, 5.0];
    state.tool.selected_orig_id = Some(snap.orig_ids[1]);
    state.runtime.follow_selected = true;
    ctrl.camera.target = glam::Vec3::new(9.0, 12.0, 5.0);
    ctrl.animate_camera(
        &state.sim,
        &state.chrome,
        &state.tool,
        &mut state.runtime,
        Some(&snap),
        None,
        0.1,
    );
    assert!(ctrl.camera.target.x > 9.0 && ctrl.camera.target.x < 10.0);

    // Periodic wrap jump snaps directly.
    snap.positions[1] = [100.0, 100.0, 5.0];
    ctrl.animate_camera(
        &state.sim,
        &state.chrome,
        &state.tool,
        &mut state.runtime,
        Some(&snap),
        None,
        0.1,
    );
    assert_eq!(ctrl.camera.target, glam::Vec3::new(100.0, 100.0, 5.0));
}

#[test]
fn roll_step_and_reset_roll_respect_3d_follow_and_cancel_glide() {
    let mut cam = Camera3D::for_box([100.0, 100.0, 100.0], true);
    let mut follow = true;

    assert!(apply_camera_step(
        &mut cam,
        CameraAction::RollStep(1),
        true,
        1.5,
        &mut follow
    ));
    assert!((cam.roll - CAMERA_ORBIT_STEP_RAD).abs() < 1e-5);
    assert!(follow);

    assert!(apply_camera_step(
        &mut cam,
        CameraAction::RollStep(-1),
        true,
        1.5,
        &mut follow
    ));
    assert!(cam.roll.abs() < 1e-5);
    assert!(follow);

    assert!(apply_camera_step(
        &mut cam,
        CameraAction::RollStep(2),
        true,
        1.5,
        &mut follow
    ));
    assert!((cam.roll - 2.0 * CAMERA_ORBIT_STEP_RAD).abs() < 1e-5);

    assert!(apply_camera_step(
        &mut cam,
        CameraAction::ResetRoll,
        true,
        1.5,
        &mut follow
    ));
    assert_eq!(cam.roll, 0.0);
    assert!(follow);

    // 2D scenes ignore RollStep, while ResetRoll still clears any non-zero roll.
    let mut cam_2d = Camera3D::for_box([100.0, 100.0, 0.0], false);
    assert!(apply_camera_step(
        &mut cam_2d,
        CameraAction::RollStep(1),
        false,
        1.5,
        &mut follow
    ));
    assert_eq!(cam_2d.roll, 0.0);
    cam_2d.roll = 0.45;
    assert!(apply_camera_step(
        &mut cam_2d,
        CameraAction::ResetRoll,
        false,
        1.5,
        &mut follow
    ));
    assert_eq!(cam_2d.roll, 0.0);
    assert!(follow);

    // RollStep and ResetRoll cancel an active camera glide via handle_camera_action.
    let preset_3d = hive_core::find_preset("06_stillinger_weber_3d").unwrap();
    let mut state =
        StudioState::from_yaml(preset_3d.yaml, None, None, 1, UiLang::En).expect("state");
    let box_arr = state.sim.effective_config().simulation.size.as_array(true);
    let mut ctrl = CameraController::new(box_arr, true);
    state.chrome.glass.motion = true;
    state.runtime.follow_selected = true;

    ctrl.handle_camera_action(&mut state, None, CameraAction::Xy);
    assert!(ctrl.is_gliding());
    state.runtime.follow_selected = true;
    ctrl.handle_camera_action(&mut state, None, CameraAction::RollStep(1));
    assert!(!ctrl.is_gliding());
    assert!((ctrl.camera.roll - CAMERA_ORBIT_STEP_RAD).abs() < 1e-5);
    assert!(state.runtime.follow_selected);

    ctrl.handle_camera_action(&mut state, None, CameraAction::Xy);
    assert!(ctrl.is_gliding());
    ctrl.camera.roll = CAMERA_ORBIT_STEP_RAD;
    ctrl.handle_camera_action(&mut state, None, CameraAction::ResetRoll);
    assert!(!ctrl.is_gliding());
    assert_eq!(ctrl.camera.roll, 0.0);
}
