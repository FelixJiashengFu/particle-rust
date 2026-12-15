use std::time::{Duration, Instant};

use egui::Rect;
use hive_core::ParticleSnapshot;
use hive_gpu::{Camera3D, CameraPreset, InspectedParticle};

use crate::actions::CameraAction;
use crate::app_state::{
    RuntimeStatusState, SimConfigState, StudioState, ToolState, UiChromeState, VisualSettingsState,
};
use crate::ui::dock::StudioLayout;
use crate::ui::panels::PanelId;

/// How long a camera move (fit, view presets) glides.
const CAMERA_GLIDE: Duration = Duration::from_millis(480);

#[derive(Debug, Clone, Copy)]
struct CameraGlide {
    from: Camera3D,
    to: Camera3D,
    start: Instant,
}

/// Where the follow camera can read the selected particle's position from.
#[derive(Clone, Copy, Default)]
pub struct FollowSources<'a> {
    pub snapshot: Option<&'a ParticleSnapshot>,
    /// Live targeted readback; preferred over the (older) cached snapshot.
    pub live_particle: Option<&'a InspectedParticle>,
}

/// Owns the 3D camera, smooth view glides, auto-fit, and free-region tracking.
pub struct CameraController {
    pub camera: Camera3D,
    camera_glide: Option<CameraGlide>,
    /// Frame the camera into the free space once the layout is known (startup, new preset).
    pub pending_fit: bool,
    /// The free region the panels settle on (normalised centre and size): when it changes,
    /// the camera glides so the scene keeps its place in it.
    settled_free: Option<([f32; 2], [f32; 2])>,
}

impl CameraController {
    pub fn new(box_arr: [f32; 3], is_3d: bool) -> Self {
        let mut camera = Camera3D::for_box(box_arr, is_3d);
        camera.apply_preset(CameraPreset::AutoFit, box_arr, is_3d);
        Self {
            camera,
            camera_glide: None,
            pending_fit: true,
            settled_free: None,
        }
    }

    pub fn is_gliding(&self) -> bool {
        self.camera_glide.is_some()
    }

    pub fn cancel_glide(&mut self) {
        self.camera_glide = None;
    }

    /// The camera for images of the scene alone (PNG export, recordings): the view is framed
    /// into the space the panels leave free, which a picture without panels does not need.
    pub fn export_camera(&self, layout: Option<&StudioLayout>) -> Camera3D {
        let mut cam = self.camera;
        if let (Some(free), Some(layout)) = (self.settled_free, layout) {
            let aspect = layout.screen.width() / layout.screen.height().max(1.0);
            cam.reframe_region(free, ([0.5, 0.5], [1.0, 1.0]), aspect);
        }
        cam
    }

    /// Points the camera at a view preset, framed into the space the glass cards leave free.
    pub fn frame_camera(
        &mut self,
        state: &StudioState,
        layout: Option<&StudioLayout>,
        preset: CameraPreset,
        glide: bool,
    ) {
        let is_3d = state.sim.effective_config().simulation.three_dimensions;
        let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
        let mut target = self.camera;
        target.apply_preset(preset, box_arr, is_3d);
        if let Some(layout) = layout {
            let (center, size) = Self::settled_free_region(&state.chrome, layout.screen);
            let aspect = layout.screen.width() / layout.screen.height().max(1.0);
            target.frame_in_region(center, size, aspect);
            self.settled_free = Some((center, size));
        }
        if glide && state.chrome.glass.motion {
            self.camera_glide = Some(CameraGlide {
                from: self.camera,
                to: target,
                start: Instant::now(),
            });
        } else {
            self.camera = target;
            self.camera_glide = None;
        }
    }

    /// The free region once the panels have finished moving (normalised centre and size).
    pub fn settled_free_region(chrome: &UiChromeState, screen: Rect) -> ([f32; 2], [f32; 2]) {
        let target_shown =
            PanelId::ALL.map(|id| if chrome.panels.get(id).open { 1.0 } else { 0.0 });
        StudioLayout::compute(screen, &chrome.panels, target_shown, None).free_region_normalized()
    }

    /// When panels dock, undock, hide or the window resizes, the free part of the scene
    /// moves: carry the view along (gliding) so what was centred stays centred.
    pub fn follow_free_region(
        &mut self,
        chrome: &UiChromeState,
        screen: Rect,
        dragging_panel: bool,
    ) {
        if dragging_panel {
            return;
        }
        let settled = Self::settled_free_region(chrome, screen);
        let Some(prev) = self.settled_free.replace(settled) else {
            return;
        };
        let moved = (0..2).any(|k| {
            (prev.0[k] - settled.0[k]).abs() > 1e-3 || (prev.1[k] - settled.1[k]).abs() > 1e-3
        });
        if !moved {
            return;
        }
        let aspect = screen.width() / screen.height().max(1.0);
        let from_cam = self.camera;
        // Mid-glide, aim from where the glide was going.
        let mut to = self.camera_glide.as_ref().map_or(self.camera, |g| g.to);
        to.reframe_region(prev, settled, aspect);
        if chrome.glass.motion {
            self.camera_glide = Some(CameraGlide {
                from: from_cam,
                to,
                start: Instant::now(),
            });
        } else {
            self.camera = to;
            self.camera_glide = None;
        }
    }

    /// Mirrors `visuals.orthographic` onto the camera, seeding the ortho extent from the
    /// current perspective view so the toggle does not jump.
    pub fn sync_projection(&mut self, visuals: &VisualSettingsState) {
        if self.camera.orthographic == visuals.orthographic {
            return;
        }
        if visuals.orthographic {
            self.camera.ortho_half_height =
                (self.camera.distance * (self.camera.fov_y_rad * 0.5).tan()).max(0.5);
        }
        self.camera.orthographic = visuals.orthographic;
    }

    pub fn handle_camera_action(
        &mut self,
        state: &mut StudioState,
        layout: Option<&StudioLayout>,
        action: CameraAction,
    ) {
        if action == CameraAction::ToggleOrthographic {
            let visuals = &mut state.visuals;
            visuals.orthographic = !visuals.orthographic;
            self.sync_projection(visuals);
            return;
        }
        let is_3d = state.sim.effective_config().simulation.three_dimensions;
        let aspect = layout.map_or(16.0 / 9.0, |l| {
            (l.screen.width() / l.screen.height().max(1.0)).max(1e-3)
        });
        if apply_camera_step(
            &mut self.camera,
            action,
            is_3d,
            aspect,
            &mut state.runtime.follow_selected,
        ) {
            self.camera_glide = None;
            return;
        }
        let preset = match action {
            CameraAction::Iso => CameraPreset::Iso,
            CameraAction::Xy => CameraPreset::TopXY,
            CameraAction::Xz => CameraPreset::FrontXZ,
            CameraAction::Yz => CameraPreset::SideYZ,
            CameraAction::Fit => CameraPreset::AutoFit,
            CameraAction::OrbitStep(..)
            | CameraAction::PanStep(..)
            | CameraAction::ZoomStep(..)
            | CameraAction::RollStep(..)
            | CameraAction::ResetRoll
            | CameraAction::ToggleOrthographic => unreachable!(),
        };
        let runtime = &mut state.runtime;
        runtime.follow_selected = false;
        self.frame_camera(state, layout, preset, true);
    }

    pub fn update_for_frame(
        &mut self,
        ctx: &egui::Context,
        state: &mut StudioState,
        layout: &StudioLayout,
        dragging_panel: bool,
        follow: FollowSources<'_>,
        dt: f32,
    ) {
        if self.pending_fit {
            self.pending_fit = false;
            self.frame_camera(state, Some(layout), CameraPreset::AutoFit, false);
        }
        self.follow_free_region(&state.chrome, layout.screen, dragging_panel);
        self.sync_projection(&state.visuals);
        self.animate_camera(
            &state.sim,
            &state.chrome,
            &state.tool,
            &mut state.runtime,
            follow.snapshot,
            follow.live_particle,
            dt,
        );
        if state.chrome.auto_rotate || state.runtime.follow_selected || self.is_gliding() {
            ctx.request_repaint();
        }
    }

    /// Glides, turns (auto-rotate) and follows, once per frame.
    #[allow(clippy::too_many_arguments)]
    pub fn animate_camera(
        &mut self,
        sim: &SimConfigState,
        chrome: &UiChromeState,
        tool: &ToolState,
        runtime: &mut RuntimeStatusState,
        cached_snapshot: Option<&ParticleSnapshot>,
        live_particle: Option<&InspectedParticle>,
        dt: f32,
    ) {
        if let Some(g) = self.camera_glide {
            let t = (g.start.elapsed().as_secs_f32() / CAMERA_GLIDE.as_secs_f32()).clamp(0.0, 1.0);
            let eased = 1.0 - (1.0 - t).powi(3);
            self.camera = Camera3D::lerp(&g.from, &g.to, eased);
            if t >= 1.0 {
                self.camera_glide = None;
            }
        }
        let is_3d = sim.effective_config().simulation.three_dimensions;
        if chrome.auto_rotate && is_3d && self.camera_glide.is_none() {
            self.camera
                .orbit(-chrome.auto_rotate_speed.to_radians() * dt, 0.0);
        }
        if runtime.follow_selected {
            let target = tool.selected_orig_id.and_then(|oid| {
                // Prefer the live targeted readback over the (older) cached snapshot.
                if let Some(lp) = live_particle.filter(|p| p.orig_id == oid) {
                    let p = lp.particle.pos_radius;
                    return Some(glam::Vec3::new(p[0], p[1], p[2]));
                }
                let snap = cached_snapshot?;
                let idx = snap.orig_ids.iter().position(|&o| o == oid)?;
                Some(glam::Vec3::from_array(snap.positions[idx]))
            });
            match target {
                Some(p) => {
                    let box_size = sim.effective_config().simulation.size;
                    let jump = (p - self.camera.target).length();
                    // A particle wrapping through a periodic boundary jumps across the box:
                    // cut to it instead of flying through the whole box.
                    if jump > 0.5 * box_size.width.min(box_size.height) {
                        self.camera.target = p;
                    } else {
                        let k = 1.0 - (-dt * 7.0).exp();
                        self.camera.target += (p - self.camera.target) * k;
                    }
                }
                None => runtime.follow_selected = false,
            }
        }
    }
}

/// Discrete orbit step in radians (15 degrees).
const CAMERA_ORBIT_STEP_RAD: f32 = std::f32::consts::PI / 12.0;
/// Discrete screen-space pan step (fraction of viewport).
const CAMERA_PAN_STEP_NORM: f32 = 0.08;
/// Discrete multiplicative zoom step factor.
const CAMERA_ZOOM_STEP_FACTOR: f32 = 1.15;

/// Applies an incremental camera step (`OrbitStep`, `PanStep`, `ZoomStep`).
/// Returns `true` if `action` was handled as a discrete step, or `false` for view presets.
pub fn apply_camera_step(
    camera: &mut Camera3D,
    action: CameraAction,
    is_3d: bool,
    aspect: f32,
    follow_selected: &mut bool,
) -> bool {
    match action {
        CameraAction::OrbitStep(yaw_steps, pitch_steps) => {
            if is_3d {
                camera.orbit(
                    f32::from(yaw_steps) * CAMERA_ORBIT_STEP_RAD,
                    f32::from(pitch_steps) * CAMERA_ORBIT_STEP_RAD,
                );
            }
            true
        }
        CameraAction::PanStep(right_steps, up_steps) => {
            *follow_selected = false;
            camera.pan_screen(
                -f32::from(right_steps) * CAMERA_PAN_STEP_NORM,
                f32::from(up_steps) * CAMERA_PAN_STEP_NORM,
                aspect,
            );
            true
        }
        CameraAction::ZoomStep(steps) => {
            if steps != 0 {
                camera.zoom(CAMERA_ZOOM_STEP_FACTOR.powi(-i32::from(steps)));
            }
            true
        }
        CameraAction::RollStep(steps) => {
            if is_3d && steps != 0 {
                camera.roll += f32::from(steps) * CAMERA_ORBIT_STEP_RAD;
            }
            true
        }
        CameraAction::ResetRoll => {
            camera.roll = 0.0;
            true
        }
        CameraAction::Iso
        | CameraAction::Xy
        | CameraAction::Xz
        | CameraAction::Yz
        | CameraAction::Fit
        | CameraAction::ToggleOrthographic => false,
    }
}

#[cfg(test)]
mod tests {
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
}
