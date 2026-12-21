use super::*;

#[test]
fn visual_uniforms_gpu_packs_filters_slab_and_brush_bits() {
    let mask: u64 = (1u64 << 0) | (1u64 << 35);
    let vis = VisualOptions {
        species_visibility_mask: mask,
        scalar_filter_mode: ScalarFilterMode::Dim,
        scalar_filter_metric: ColorMode::OrderParam,
        scalar_filter_min: -5.0,
        scalar_filter_max: 2.5,
        hide_cluster_noise: true,
        isolate_cluster_id: Some(7),
        slab_axis_mask: 0b101,
        slab_min: [1.0, 2.0, 3.0],
        slab_max: [10.0, 20.0, 30.0],
        plot_brush_mode: PlotBrushMode::Speed,
        plot_brush_min: 1.5,
        plot_brush_max: 4.5,
        ..Default::default()
    };
    assert!(vis.is_species_visible(0));
    assert!(!vis.is_species_visible(1));
    assert!(vis.is_species_visible(35));
    assert!(vis.is_species_visible(64));
    assert!(vis.is_in_slab([5.0, 999.0, 15.0]));
    assert!(!vis.is_in_slab([11.0, 5.0, 15.0]));
    assert!(!vis.is_in_slab([5.0, 5.0, 2.0]));

    let u = VisualUniformsGpu::from_options(&vis, 120.0);
    assert_eq!(std::mem::size_of::<VisualUniformsGpu>(), 144);
    assert_eq!(std::mem::align_of::<VisualUniformsGpu>(), 4);
    assert_eq!(u.filter_meta[0], 1u32);
    assert_eq!(u.filter_meta[1], 1u32 << 3);
    let flags = u.filter_meta[2];
    assert_eq!(flags & 0x3, ScalarFilterMode::Dim.as_u32());
    assert_eq!((flags >> 2) & 1, 1);
    assert_eq!((flags >> 3) & 1, 1);
    assert_eq!((flags >> 4) & 0x7, 0b101);
    assert_eq!((flags >> 8) & 0xF, PlotBrushMode::Speed.as_u32());
    assert_eq!((flags >> 12) & 0xF, ColorMode::OrderParam.as_u32());
    assert_eq!(u.filter_meta[3], 7);
    assert_eq!(u.filter_bounds, [-5.0, 2.5, 1.5, 4.5]);
    assert_eq!(u.slab_min, [1.0, 2.0, 3.0, 0.0]);
    assert_eq!(u.slab_max, [10.0, 20.0, 30.0, 0.0]);
}

#[test]
fn is_particle_visible_matches_shader_rules_for_all_filters() {
    let snap = hive_core::ParticleSnapshot {
        step: 0,
        sim_time: 0.0,
        box_size: [100.0, 100.0, 100.0],
        is_3d: true,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[10.0, 20.0, 30.0], [80.0, 20.0, 30.0]],
        unwrapped_positions: vec![[10.0, 20.0, 30.0], [80.0, 20.0, 30.0]],
        velocities: vec![[3.0, 4.0, 0.0], [0.0, 0.0, 0.5]],
        forces: vec![[0.0, 6.0, 8.0], [1.0, 0.0, 0.0]],
        potential_energies: vec![-2.5, 1.5],
        local_counts: vec![12.0, 2.0],
        types: vec![0, 1],
        orig_ids: vec![10, 20],
        species_names: vec!["A".into(), "M".into()].into(),
        species_radii: vec![1.0, 0.0].into(),
        species_masses: vec![1.0, 0.0].into(),
        cluster_ids: Some(vec![2, u32::MAX]),
    };

    let mut vis = VisualOptions::default();
    // Particle 0 is visible; particle 1 has radius 0.0 and is hidden unless show_hidden_sites.
    assert!(vis.is_particle_visible(&snap, 0, None));
    assert!(!vis.is_particle_visible(&snap, 1, None));
    vis.show_hidden_sites = true;
    assert!(vis.is_particle_visible(&snap, 1, None));

    // Species mask.
    vis.species_visibility_mask &= !(1u64 << 0);
    assert!(!vis.is_particle_visible(&snap, 0, None));
    assert!(vis.is_particle_visible(&snap, 1, None));
    vis.species_visibility_mask = u64::MAX;

    // Slab bounds.
    vis.slab_axis_mask = 0b001;
    vis.slab_min = [0.0, 0.0, 0.0];
    vis.slab_max = [50.0, 100.0, 100.0];
    assert!(vis.is_particle_visible(&snap, 0, None));
    assert!(!vis.is_particle_visible(&snap, 1, None));
    vis.slab_axis_mask = 0;

    // Cluster noise and isolation.
    vis.hide_cluster_noise = true;
    assert!(vis.is_particle_visible(&snap, 0, None));
    assert!(!vis.is_particle_visible(&snap, 1, None));
    vis.hide_cluster_noise = false;
    vis.isolate_cluster_id = Some(2);
    assert!(vis.is_particle_visible(&snap, 0, None));
    assert!(!vis.is_particle_visible(&snap, 1, None));
    vis.isolate_cluster_id = None;

    // A cached cluster result overrides older metadata and is indexed by original ID.
    let mut assignments = vec![-1; 21];
    assignments[20] = 4;
    vis.isolate_cluster_id = Some(4);
    assert!(vis.is_particle_visible_with_clusters(&snap, 1, None, Some(&assignments)));
    assert!(!vis.is_particle_visible_with_clusters(&snap, 0, None, Some(&assignments)));
    let mut unknown = snap.clone();
    unknown.cluster_ids = None;
    assert!(!vis.is_particle_visible(&unknown, 0, None));
    vis.isolate_cluster_id = None;

    // ScalarFilterMode::Dim keeps particles visible.
    vis.scalar_filter_mode = ScalarFilterMode::Dim;
    vis.scalar_filter_metric = ColorMode::Speed;
    vis.scalar_filter_min = 100.0;
    vis.scalar_filter_max = 200.0;
    assert!(vis.is_particle_visible(&snap, 0, None));

    // ScalarFilterMode::Hide checks all 5 scalar metrics.
    vis.scalar_filter_mode = ScalarFilterMode::Hide;
    for (metric, lo, hi, order_val, expect_p0) in [
        (ColorMode::Speed, 4.0, 6.0, None, true),
        (ColorMode::Speed, 6.0, 8.0, None, false),
        (ColorMode::Force, 9.0, 11.0, None, true),
        (ColorMode::Force, 0.0, 5.0, None, false),
        (ColorMode::PotentialEnergy, -3.0, -2.0, None, true),
        (ColorMode::PotentialEnergy, 0.0, 2.0, None, false),
        (ColorMode::Neighbors, 10.0, 15.0, None, true),
        (ColorMode::Neighbors, 0.0, 5.0, None, false),
        (ColorMode::OrderParam, 0.5, 0.9, Some(0.75), true),
        (ColorMode::OrderParam, 0.5, 0.9, Some(0.2), false),
        (ColorMode::OrderParam, 0.5, 0.9, None, false),
    ] {
        vis.scalar_filter_metric = metric;
        vis.scalar_filter_min = lo;
        vis.scalar_filter_max = hi;
        assert_eq!(
            vis.is_particle_visible(&snap, 0, order_val),
            expect_p0,
            "metric={metric:?} range=[{lo}, {hi}] order={order_val:?}"
        );
    }
}

#[test]
fn matches_plot_brush_and_active_selection_mirror_wgsl_rules() {
    let snap = hive_core::ParticleSnapshot {
        step: 0,
        sim_time: 0.0,
        box_size: [100.0, 100.0, 100.0],
        is_3d: true,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[10.0, 20.0, 30.0], [80.0, 60.0, 70.0]],
        unwrapped_positions: vec![[10.0, 20.0, 30.0], [80.0, 60.0, 70.0]],
        velocities: vec![[3.0, 4.0, 0.0], [0.0, 0.0, 0.5]],
        forces: vec![[0.0, 6.0, 8.0], [1.0, 0.0, 0.0]],
        potential_energies: vec![-2.5, 1.5],
        local_counts: vec![12.0, 2.0],
        types: vec![0, 1],
        orig_ids: vec![10, 20],
        species_names: vec!["A".into(), "B".into()].into(),
        species_radii: vec![1.0, 1.0].into(),
        species_masses: vec![1.0, 1.0].into(),
        cluster_ids: Some(vec![2, u32::MAX]),
    };

    let mut vis = VisualOptions::default();
    assert!(!vis.matches_plot_brush(&snap, 0, None));
    assert!(vis.matches_active_selection(&snap, 0, None, None));
    assert!(vis.matches_active_selection(&snap, 1, None, None));

    // Speed brush.
    vis.plot_brush_mode = PlotBrushMode::Speed;
    vis.plot_brush_min = 4.5;
    vis.plot_brush_max = 5.5;
    assert!(vis.matches_plot_brush(&snap, 0, None));
    assert!(!vis.matches_plot_brush(&snap, 1, None));
    assert!(vis.matches_active_selection(&snap, 0, None, None));
    assert!(!vis.matches_active_selection(&snap, 1, None, None));

    // Position brushes (PosX / PosY / PosZ).
    for (mode, lo, hi, expect0, expect1) in [
        (PlotBrushMode::PosX, 0.0, 20.0, true, false),
        (PlotBrushMode::PosY, 50.0, 70.0, false, true),
        (PlotBrushMode::PosZ, 25.0, 35.0, true, false),
    ] {
        vis.plot_brush_mode = mode;
        vis.plot_brush_min = lo;
        vis.plot_brush_max = hi;
        assert_eq!(vis.matches_plot_brush(&snap, 0, None), expect0);
        assert_eq!(vis.matches_plot_brush(&snap, 1, None), expect1);
    }

    // ClusterIdRange brush with snapshot clusters, empty range (bmin > bmax), and override.
    vis.plot_brush_mode = PlotBrushMode::ClusterIdRange;
    vis.plot_brush_min = 1.0;
    vis.plot_brush_max = 3.0;
    assert!(vis.matches_plot_brush(&snap, 0, None));
    assert!(!vis.matches_plot_brush(&snap, 1, None));
    vis.plot_brush_min = 3.0;
    vis.plot_brush_max = 1.0;
    assert!(!vis.matches_plot_brush(&snap, 0, None));

    let mut assignments = vec![-1; 21];
    assignments[20] = 5;
    vis.plot_brush_min = 4.0;
    vis.plot_brush_max = 6.0;
    assert!(!vis.matches_plot_brush(&snap, 0, Some(&assignments)));
    assert!(vis.matches_plot_brush(&snap, 1, Some(&assignments)));

    // ScalarFilterMode::Dim keeps particles visible, but excludes out-of-range from selection.
    vis.plot_brush_mode = PlotBrushMode::None;
    vis.scalar_filter_mode = ScalarFilterMode::Dim;
    vis.scalar_filter_metric = ColorMode::PotentialEnergy;
    vis.scalar_filter_min = -3.0;
    vis.scalar_filter_max = 0.0;
    assert!(vis.is_particle_visible(&snap, 1, None));
    assert!(vis.matches_active_selection(&snap, 0, None, None));
    assert!(!vis.matches_active_selection(&snap, 1, None, None));
}
