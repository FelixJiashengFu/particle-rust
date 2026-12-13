use glam::{Mat4, Vec3, Vec4};
use hive_core::ParticleSnapshot;

use crate::types::CameraUniformsGpu;

/// View preset orientations for `Camera3D`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraPreset {
    Iso,
    TopXY,
    FrontXZ,
    SideYZ,
    AutoFit,
}

/// World-space ray returned by `Camera3D::screen_ray`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

/// Smooth 3D orbit/pan/zoom camera supporting perspective and orthographic projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera3D {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    /// Clockwise rotation of the scene about the viewing axis, in radians.
    pub roll: f32,
    pub distance: f32,
    pub fov_y_rad: f32,
    pub orthographic: bool,
    pub ortho_half_height: f32,
}

impl Default for Camera3D {
    fn default() -> Self {
        let distance = 220.0;
        let fov_y_rad = 45.0_f32.to_radians();
        Self {
            target: Vec3::new(80.0, 80.0, 0.0),
            yaw: 0.0,
            pitch: 0.0,
            roll: 0.0,
            distance,
            fov_y_rad,
            orthographic: false,
            ortho_half_height: distance * (fov_y_rad * 0.5).tan(),
        }
    }
}

/// How much farther the camera stands so a full-height fit lands inside a region of the
/// viewport `size` (normalised).
fn region_factor(size: [f32; 2], aspect: f32) -> f32 {
    let sx = size[0].clamp(0.05, 1.0);
    let sy = size[1].clamp(0.05, 1.0);
    // A fit frames the box in the full height; across, it spans about one height.
    let needed_across = (1.0 / aspect).min(1.0);
    (1.0 / sy).max(needed_across / sx).max(1.0)
}

impl Camera3D {
    /// Creates a camera automatically framed for the given simulation box.
    pub fn for_box(box_size: [f32; 3], is_3d: bool) -> Self {
        let mut cam = Self::default();
        cam.apply_preset(CameraPreset::AutoFit, box_size, is_3d);
        cam
    }

    /// Fits camera distance and target to comfortably frame the simulation box.
    pub fn fit_to_box(&mut self, box_size: [f32; 3], is_3d: bool) {
        let w = box_size[0].max(1.0);
        let h = box_size[1].max(1.0);
        let d = if is_3d { box_size[2].max(1.0) } else { 0.0 };
        self.target = Vec3::new(w * 0.5, h * 0.5, d * 0.5);

        let diag = if is_3d {
            (w * w + h * h + d * d).sqrt()
        } else {
            w.max(h)
        };
        let half_fov = (self.fov_y_rad * 0.5).tan().max(0.1);
        let margin = if is_3d { 0.68 } else { 0.60 };
        self.distance = ((diag * margin) / half_fov).max(10.0);
        self.ortho_half_height = if is_3d { diag * 0.62 } else { w.max(h) * 0.58 };
        if !is_3d {
            self.distance = (self.ortho_half_height / half_fov).max(10.0);
        }
    }

    /// Applies one of the standard camera presets (`Iso`, `TopXY`, `FrontXZ`, `SideYZ`, `AutoFit`).
    pub fn apply_preset(&mut self, preset: CameraPreset, box_size: [f32; 3], is_3d: bool) {
        self.roll = 0.0;
        match preset {
            CameraPreset::Iso => {
                self.yaw = 0.65;
                self.pitch = 0.42;
                self.fit_to_box(box_size, is_3d);
            }
            CameraPreset::TopXY => {
                self.yaw = 0.0;
                self.pitch = 0.0;
                self.fit_to_box(box_size, is_3d);
            }
            CameraPreset::FrontXZ => {
                self.yaw = 0.0;
                self.pitch = 1.545;
                self.fit_to_box(box_size, is_3d);
            }
            CameraPreset::SideYZ => {
                self.yaw = std::f32::consts::FRAC_PI_2;
                self.pitch = 0.0;
                self.fit_to_box(box_size, is_3d);
            }
            CameraPreset::AutoFit => {
                if is_3d {
                    self.yaw = 0.65;
                    self.pitch = 0.42;
                } else {
                    self.yaw = 0.0;
                    self.pitch = 0.0;
                }
                self.fit_to_box(box_size, is_3d);
            }
        }
    }

    /// Moves and shrinks the current framing so the scene sits in a sub-rectangle of the
    /// viewport: `center` and `size` in normalised viewport coordinates (0..1, y down). Used
    /// after a fit when floating glass panels cover part of a full-window viewport.
    pub fn frame_in_region(&mut self, center: [f32; 2], size: [f32; 2], aspect: f32) {
        let aspect = aspect.max(1e-3);
        self.zoom(region_factor(size, aspect));
        self.pan_screen(center[0] - 0.5, center[1] - 0.5, aspect);
    }

    /// Carries the current view from one free region to another (a panel docked, undocked or
    /// hidden): whatever sat in the old region sits the same way in the new one, keeping the
    /// user's own orbit, zoom and pan.
    pub fn reframe_region(
        &mut self,
        from: ([f32; 2], [f32; 2]),
        to: ([f32; 2], [f32; 2]),
        aspect: f32,
    ) {
        let aspect = aspect.max(1e-3);
        // Undo the old region (the inverse of `frame_in_region`, in reverse order)...
        self.pan_screen(-(from.0[0] - 0.5), -(from.0[1] - 0.5), aspect);
        self.zoom(1.0 / region_factor(from.1, aspect));
        // ...and frame into the new one.
        self.frame_in_region(to.0, to.1, aspect);
    }

    /// Interpolates between two cameras (`t` in 0..=1), turning the shorter way round.
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        let mix_angle = |start: f32, end: f32| {
            let delta = end - start;
            start + delta.sin().atan2(delta.cos()) * t
        };
        let mix = |x: f32, y: f32| x + (y - x) * t;
        Self {
            target: a.target.lerp(b.target, t),
            yaw: mix_angle(a.yaw, b.yaw),
            roll: mix_angle(a.roll, b.roll),
            pitch: mix(a.pitch, b.pitch),
            // Zoom feels even when the distance moves geometrically.
            distance: (a.distance.max(1e-3).ln()
                + (b.distance.max(1e-3).ln() - a.distance.max(1e-3).ln()) * t)
                .exp(),
            fov_y_rad: mix(a.fov_y_rad, b.fov_y_rad),
            orthographic: if t < 0.5 {
                a.orthographic
            } else {
                b.orthographic
            },
            ortho_half_height: mix(a.ortho_half_height, b.ortho_half_height),
        }
    }

    /// Orbits the camera by `delta_yaw` and `delta_pitch` radians.
    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(-1.55, 1.55);
    }

    /// Pans the camera target in world units along camera right and up axes.
    pub fn pan(&mut self, delta_right: f32, delta_up: f32) {
        let (_, right, up, _) = self.basis();
        self.target += right * delta_right + up * delta_up;
    }

    /// Pans using normalized screen drag deltas (`dx_px / viewport_w`, `dy_px / viewport_h`).
    pub fn pan_screen(&mut self, dx_norm: f32, dy_norm: f32, aspect: f32) {
        let half_h = if self.orthographic {
            self.ortho_half_height
        } else {
            self.distance * (self.fov_y_rad * 0.5).tan()
        };
        let half_w = half_h * aspect.max(1e-3);
        // Dragging mouse right (+dx) moves camera target left (-right); dragging down (+dy) moves target up (+up)
        self.pan(-dx_norm * 2.0 * half_w, dy_norm * 2.0 * half_h);
    }

    /// Zooms by multiplicative factor (`< 1.0` zooms in, `> 1.0` zooms out).
    pub fn zoom(&mut self, factor: f32) {
        let f = factor.clamp(0.1, 10.0);
        self.distance = (self.distance * f).clamp(1.0, 50_000.0);
        self.ortho_half_height = (self.ortho_half_height * f).clamp(0.5, 50_000.0);
    }

    /// Returns orthonormal `(forward_to_target, right, up, eye)` vectors.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3, Vec3) {
        let cp = self.pitch.cos();
        let sp = self.pitch.sin();
        let cy = self.yaw.cos();
        let sy = self.yaw.sin();

        let from_target = Vec3::new(cp * sy, sp, cp * cy).normalize();
        let eye = self.target + from_target * self.distance;
        let view_dir = -from_target;
        let right = Vec3::new(cy, 0.0, -sy).normalize();
        let up = right.cross(view_dir).normalize();
        let (sin, cos) = self.roll.sin_cos();
        (
            view_dir,
            right * cos + up * sin,
            up * cos - right * sin,
            eye,
        )
    }

    pub fn clip_planes(&self) -> (f32, f32) {
        let near = if self.orthographic {
            0.05
        } else {
            (self.distance * 0.002).clamp(0.05, 5.0)
        };
        let far = (self.distance * 12.0 + 2000.0).max(5000.0);
        (near, far)
    }

    pub fn view_matrix(&self) -> Mat4 {
        let (_, _, up, eye) = self.basis();
        look_at_rh(eye, self.target, up)
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let asp = aspect.max(1e-3);
        let (near, far) = self.clip_planes();
        if self.orthographic {
            let hh = self.ortho_half_height.max(0.1);
            let hw = hh * asp;
            orthographic_rh_z01(-hw, hw, -hh, hh, near, far)
        } else {
            perspective_rh_z01(self.fov_y_rad, asp, near, far)
        }
    }

    pub fn to_uniforms(&self, width: u32, height: u32, sphere_scale: f32) -> CameraUniformsGpu {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let aspect = w / h;
        let (view_dir, right, up, eye) = self.basis();
        let (near, far) = self.clip_planes();
        let view = self.view_matrix();
        let proj = self.proj_matrix(aspect);
        let view_proj = proj * view;
        let inv_proj = proj.inverse();

        CameraUniformsGpu {
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            view_proj: view_proj.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            cam_pos: [
                eye.x,
                eye.y,
                eye.z,
                if self.orthographic { 1.0 } else { 0.0 },
            ],
            cam_right: [right.x, right.y, right.z, self.ortho_half_height],
            cam_up: [up.x, up.y, up.z, aspect],
            cam_forward: [view_dir.x, view_dir.y, view_dir.z, sphere_scale],
            viewport: [w, h, near, far],
        }
    }

    /// Computes a world-space ray from normalized screen coordinates `uv in [0, 1]^2`
    /// where `(0, 0)` is top-left and `(1, 1)` is bottom-right.
    pub fn screen_ray(&self, uv: [f32; 2], aspect: f32) -> Ray {
        let asp = aspect.max(1e-3);
        let ndc_x = uv[0] * 2.0 - 1.0;
        let ndc_y = 1.0 - uv[1] * 2.0;
        let (view_dir, right, up, eye) = self.basis();

        if self.orthographic {
            let hh = self.ortho_half_height.max(0.1);
            let hw = hh * asp;
            let origin = eye + right * (ndc_x * hw) + up * (ndc_y * hh);
            Ray {
                origin,
                dir: view_dir,
            }
        } else {
            let hh = (self.fov_y_rad * 0.5).tan();
            let hw = hh * asp;
            let dir = (view_dir + right * (ndc_x * hw) + up * (ndc_y * hh)).normalize();
            Ray { origin: eye, dir }
        }
    }

    /// Intersects the screen ray with the active brush plane (`z = 0` in 2D, or camera-facing plane at `target` in 3D).
    pub fn brush_plane_hit(&self, uv: [f32; 2], aspect: f32, is_3d: bool) -> Option<[f32; 3]> {
        let ray = self.screen_ray(uv, aspect);
        if !is_3d {
            if ray.dir.z.abs() < 1e-6 {
                return None;
            }
            let t = -ray.origin.z / ray.dir.z;
            if t < 0.0 {
                return None;
            }
            let hit = ray.origin + ray.dir * t;
            Some([hit.x, hit.y, 0.0])
        } else {
            let (view_dir, _, _, _) = self.basis();
            let normal = -view_dir;
            let denom = ray.dir.dot(normal);
            if denom.abs() < 1e-6 {
                return None;
            }
            let t = (self.target - ray.origin).dot(normal) / denom;
            if t < 0.0 {
                return None;
            }
            let hit = ray.origin + ray.dir * t;
            Some([hit.x, hit.y, hit.z])
        }
    }

    /// Exact ray-sphere particle picking returning `orig_id` of the nearest visible hit particle.
    /// Skips particles culled by species visibility, slab slice bounds, hidden sites, cluster
    /// filters, or `ScalarFilterMode::Hide`.
    pub fn pick_particle(
        &self,
        uv: [f32; 2],
        aspect: f32,
        snapshot: &ParticleSnapshot,
        visual: &crate::types::VisualOptions,
    ) -> Option<u32> {
        self.pick_particle_with_order(uv, aspect, snapshot, visual, None)
    }

    /// Exact ray-sphere particle picking with optional per-`orig_id` order-parameter lookup
    /// (used when `ScalarFilterMode::Hide` filters by `ColorMode::OrderParam`).
    pub fn pick_particle_with_order(
        &self,
        uv: [f32; 2],
        aspect: f32,
        snapshot: &ParticleSnapshot,
        visual: &crate::types::VisualOptions,
        order_by_orig_id: Option<&[f32]>,
    ) -> Option<u32> {
        self.pick_particle_with_filters(uv, aspect, snapshot, visual, order_by_orig_id, None)
    }

    /// As for order, use the latest assignments uploaded to the GPU for cluster filtering.
    pub fn pick_particle_with_filters(
        &self,
        uv: [f32; 2],
        aspect: f32,
        snapshot: &ParticleSnapshot,
        visual: &crate::types::VisualOptions,
        order_by_orig_id: Option<&[f32]>,
        clusters_by_orig_id: Option<&[i32]>,
    ) -> Option<u32> {
        let ray = self.screen_ray(uv, aspect);
        let mut best_t = f32::INFINITY;
        let mut best_id: Option<u32> = None;
        let sphere_scale = visual.sphere_scale;
        let show_hidden_sites = visual.show_hidden_sites;

        for i in 0..snapshot.positions.len() {
            let oid = snapshot.orig_ids[i];
            let order_val = order_by_orig_id.and_then(|arr| arr.get(oid as usize).copied());
            if !visual.is_particle_visible_with_clusters(
                snapshot,
                i,
                order_val,
                clusters_by_orig_id,
            ) {
                continue;
            }
            let tid = snapshot.types[i] as usize;
            let pos = snapshot.positions[i];
            let raw_r = snapshot.species_radii.get(tid).copied().unwrap_or(1.0);
            let r = if raw_r <= 0.0 {
                if show_hidden_sites {
                    0.35 * sphere_scale
                } else {
                    continue;
                }
            } else {
                raw_r * sphere_scale
            };
            let p = Vec3::from_array(pos);
            let oc = ray.origin - p;
            let b = oc.dot(ray.dir);
            let c = oc.length_squared() - r * r;
            let disc = b * b - c;
            if disc >= 0.0 {
                let t = -b - disc.sqrt();
                if t >= 0.0 && t < best_t {
                    best_t = t;
                    best_id = Some(oid);
                }
            }
        }
        best_id
    }
}

fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = (target - eye).normalize();
    let s = f.cross(up).normalize();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-eye.dot(s), -eye.dot(u), eye.dot(f), 1.0),
    )
}

fn perspective_rh_z01(fov_y_rad: f32, aspect: f32, z_near: f32, z_far: f32) -> Mat4 {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let r = z_far / (z_near - z_far);
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, -1.0),
        Vec4::new(0.0, 0.0, r * z_near, 0.0),
    )
}

fn orthographic_rh_z01(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rcp_w = 1.0 / (right - left);
    let rcp_h = 1.0 / (top - bottom);
    let rcp_d = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rcp_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rcp_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, rcp_d, 0.0),
        Vec4::new(
            -(right + left) * rcp_w,
            -(top + bottom) * rcp_h,
            near * rcp_d,
            1.0,
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_in_region_centres_the_box_in_the_free_space() {
        let box_size = [48.0, 48.0, 48.0];
        let aspect = 1480.0 / 920.0;
        let mut cam = Camera3D::for_box(box_size, true);
        let fitted = cam;
        // Free space between two glass sidebars, below the top dock.
        let center = [0.5 + 0.0068, 0.53];
        let size = [0.48, 0.9];
        cam.frame_in_region(center, size, aspect);
        let vp = cam.proj_matrix(aspect) * cam.view_matrix();
        let clip = vp * glam::Vec4::new(24.0, 24.0, 24.0, 1.0);
        let ndc = clip.truncate() / clip.w;
        let screen = [(ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5];
        assert!((screen[0] - center[0]).abs() < 0.02, "{screen:?}");
        assert!((screen[1] - center[1]).abs() < 0.02, "{screen:?}");
        assert!(
            cam.distance > fitted.distance,
            "zoomed out to fit the smaller region"
        );
    }

    #[test]
    fn reframing_carries_a_view_from_one_region_to_another() {
        let box_size = [48.0, 48.0, 48.0];
        let aspect = 1480.0 / 920.0;
        let classic = ([0.5, 0.53], [0.48, 0.9]);
        let drawer = ([0.62, 0.36], [0.74, 0.55]);
        let mut fitted_then_moved = Camera3D::for_box(box_size, true);
        fitted_then_moved.frame_in_region(classic.0, classic.1, aspect);
        fitted_then_moved.reframe_region(classic, drawer, aspect);
        // Same as fitting straight into the new region.
        let mut direct = Camera3D::for_box(box_size, true);
        direct.frame_in_region(drawer.0, drawer.1, aspect);
        assert!((fitted_then_moved.distance - direct.distance).abs() < 1e-3 * direct.distance);
        assert!((fitted_then_moved.target - direct.target).length() < 1e-3 * direct.distance);
        // And back again is the identity.
        let mut there_and_back = direct;
        there_and_back.reframe_region(drawer, classic, aspect);
        there_and_back.reframe_region(classic, drawer, aspect);
        assert!((there_and_back.target - direct.target).length() < 1e-3 * direct.distance);
    }

    #[test]
    fn lerp_hits_both_ends_and_turns_the_short_way() {
        let mut a = Camera3D::default();
        let mut b = Camera3D::default();
        a.yaw = 3.0;
        b.yaw = -3.0;
        b.distance = 400.0;
        let start = Camera3D::lerp(&a, &b, 0.0);
        let end = Camera3D::lerp(&a, &b, 1.0);
        assert!((start.yaw - 3.0).abs() < 1e-5);
        assert!((end.distance - 400.0).abs() < 1e-2);
        // 3.0 -> -3.0 the short way crosses ±π, so the yaw keeps growing past 3.0.
        let mid = Camera3D::lerp(&a, &b, 0.5);
        assert!(mid.yaw > 3.0, "{}", mid.yaw);
    }

    #[test]
    fn clockwise_twist_keeps_a_2d_scene_flat_and_brush_hits_aligned() {
        let mut cam = Camera3D::for_box([80.0, 80.0, 0.0], false);
        let (view, right, _, eye) = cam.basis();
        let original = cam;
        cam.roll = std::f32::consts::FRAC_PI_2;
        let (turned_view, _, up, turned_eye) = cam.basis();
        assert_eq!(turned_view, view);
        assert_eq!(turned_eye, eye);
        assert!((up + right).length() < 1e-5);
        let before = original.brush_plane_hit([0.75, 0.5], 1.0, false).unwrap();
        let after = cam.brush_plane_hit([0.5, 0.75], 1.0, false).unwrap();
        assert!((Vec3::from(before) - Vec3::from(after)).length() < 1e-4);
        cam.apply_preset(CameraPreset::AutoFit, [80.0, 80.0, 0.0], false);
        assert_eq!(cam.roll, 0.0);
    }

    #[test]
    fn perspective_depth_range_is_zero_to_one() {
        let cam = Camera3D::default();
        let proj = cam.proj_matrix(16.0 / 9.0);
        let (near, far) = cam.clip_planes();
        let z_near = proj.project_point3(Vec3::new(0.0, 0.0, -near)).z;
        let z_far = proj.project_point3(Vec3::new(0.0, 0.0, -far)).z;
        assert!((z_near - 0.0).abs() < 1e-4, "z_near={z_near}");
        assert!((z_far - 1.0).abs() < 1e-4, "z_far={z_far}");
    }

    #[test]
    fn screen_ray_roundtrips_through_view_proj() {
        for ortho in [false, true] {
            let mut cam = Camera3D::for_box([80.0, 80.0, 80.0], true);
            cam.orthographic = ortho;
            cam.roll = 0.8;
            let aspect = 1.6;
            let uv = [0.73, 0.29];
            let ray = cam.screen_ray(uv, aspect);
            let test_pt = ray.origin + ray.dir * 50.0;
            let vp = cam.proj_matrix(aspect) * cam.view_matrix();
            let ndc = vp.project_point3(test_pt);
            let expected_x = uv[0] * 2.0 - 1.0;
            let expected_y = 1.0 - uv[1] * 2.0;
            assert!((ndc.x - expected_x).abs() < 1e-3, "ortho={ortho}");
            assert!((ndc.y - expected_y).abs() < 1e-3, "ortho={ortho}");
        }
    }

    fn make_two_particle_snapshot() -> ParticleSnapshot {
        ParticleSnapshot {
            step: 0,
            sim_time: 0.0,
            box_size: [100.0, 100.0, 100.0],
            is_3d: true,
            boundary: hive_core::BoundaryMode::Periodic,
            positions: vec![[50.0, 50.0, 60.0], [50.0, 50.0, 40.0]],
            unwrapped_positions: vec![[50.0, 50.0, 60.0], [50.0, 50.0, 40.0]],
            velocities: vec![[0.0; 3]; 2],
            forces: vec![[0.0; 3]; 2],
            potential_energies: vec![0.0; 2],
            local_counts: vec![0.0; 2],
            types: vec![0, 1],
            orig_ids: vec![10, 20],
            species_names: vec!["Na".into(), "Cl".into()].into(),
            species_radii: vec![2.0, 2.0].into(),
            species_masses: vec![1.0, 1.0].into(),
            cluster_ids: Some(vec![u32::MAX, 0]),
        }
    }

    #[test]
    fn pick_particle_skips_hidden_species_and_slab_clipped_particles() {
        let snap = make_two_particle_snapshot();
        for ortho in [false, true] {
            let cam = Camera3D {
                target: Vec3::new(50.0, 50.0, 50.0),
                yaw: 0.0,
                pitch: 0.0,
                distance: 60.0,
                ortho_half_height: 25.0,
                orthographic: ortho,
                ..Default::default()
            };

            // Default: front particle (z=60, orig_id=10, species 0) is picked.
            let mut vis = crate::types::VisualOptions::default();
            assert_eq!(cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis), Some(10));

            // Hide species 0 -> picks back particle (z=40, orig_id=20, species 1).
            vis.species_visibility_mask &= !(1u64 << 0);
            assert_eq!(cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis), Some(20));

            // Hide both species -> picks nothing.
            vis.species_visibility_mask &= !(1u64 << 1);
            assert_eq!(cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis), None);

            // Restore species, clip Z slab to [35, 50] -> front particle (z=60) clipped, picks 20.
            vis.species_visibility_mask = u64::MAX;
            vis.slab_axis_mask = 0b100; // Z
            vis.slab_min = [0.0, 0.0, 35.0];
            vis.slab_max = [100.0, 100.0, 50.0];
            assert_eq!(cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis), Some(20));

            // Hide cluster noise (particle 10 has cluster_id = u32::MAX) -> picks 20.
            vis.slab_axis_mask = 0;
            vis.hide_cluster_noise = true;
            assert_eq!(cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis), Some(20));
        }
    }

    #[test]
    fn pick_particle_skips_particles_hidden_by_scalar_hide_across_all_five_metrics() {
        use crate::types::{ColorMode, ScalarFilterMode, VisualOptions};

        let mut snap = make_two_particle_snapshot();
        // Front particle (orig_id=10) has low metric values; back particle (orig_id=20) has high values.
        snap.velocities = vec![[1.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        snap.forces = vec![[0.0, 2.0, 0.0], [0.0, 10.0, 0.0]];
        snap.potential_energies = vec![-5.0, 2.0];
        snap.local_counts = vec![1.0, 8.0];
        let mut order_by_orig_id = vec![0.0; 21];
        order_by_orig_id[10] = 0.1;
        order_by_orig_id[20] = 0.85;

        let cam = Camera3D {
            target: Vec3::new(50.0, 50.0, 50.0),
            yaw: 0.0,
            pitch: 0.0,
            distance: 60.0,
            ..Default::default()
        };

        for (metric, lo, hi) in [
            (ColorMode::Speed, 3.0, 6.0),
            (ColorMode::Force, 6.0, 12.0),
            (ColorMode::PotentialEnergy, 0.0, 4.0),
            (ColorMode::Neighbors, 5.0, 10.0),
            (ColorMode::OrderParam, 0.5, 1.0),
        ] {
            let vis = VisualOptions {
                color_mode: ColorMode::Type,
                scalar_filter_mode: ScalarFilterMode::Hide,
                scalar_filter_metric: metric,
                scalar_filter_min: lo,
                scalar_filter_max: hi,
                ..Default::default()
            };
            if metric == ColorMode::OrderParam {
                // Without order array, both default to 0.0 (outside [0.5, 1.0]) -> None.
                assert_eq!(cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis), None);
                // With order array, front particle (0.1) is hidden -> picks back particle (20, 0.85).
                assert_eq!(
                    cam.pick_particle_with_order(
                        [0.5, 0.5],
                        1.0,
                        &snap,
                        &vis,
                        Some(&order_by_orig_id)
                    ),
                    Some(20),
                    "metric={metric:?}"
                );
            } else {
                assert_eq!(
                    cam.pick_particle([0.5, 0.5], 1.0, &snap, &vis),
                    Some(20),
                    "metric={metric:?}"
                );
            }
        }
    }
}
