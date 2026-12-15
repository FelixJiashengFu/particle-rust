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
                cam.pick_particle_with_order([0.5, 0.5], 1.0, &snap, &vis, Some(&order_by_orig_id)),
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
