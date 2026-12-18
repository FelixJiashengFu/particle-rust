use super::*;
use crate::ui::i18n::UiLang;

#[test]
fn selection_counts_visible_only_legend_range_and_telemetry() {
    let yaml = r#"
simulation:
  count: 3
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).expect("state");
    state.visuals.color_mode = ColorModeChoice::Speed;

    let snap = ParticleSnapshot {
        step: 10,
        sim_time: 1.0,
        box_size: [40.0, 40.0, 40.0],
        is_3d: false,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
        unwrapped_positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
        velocities: vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
        forces: vec![[0.0; 3]; 3],
        types: vec![0, 0, 1],
        cluster_ids: None,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.0, 1.0].into(),
        orig_ids: vec![0, 1, 2],
        potential_energies: vec![-1.0, -2.0, -5.0],
        local_counts: vec![1.0, 2.0, 3.0],
    };
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());

    // 1. Unfiltered: visible=3, selected=3, total=3, legend=[1, 20], telemetry.visible_count=None.
    let counts = ctrl.selection_counts(&state);
    assert_eq!(
        counts,
        SelectionCounts {
            visible: 3,
            brushed: 0,
            selected: 3,
            total: 3,
        }
    );
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 20.0));
    let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
    assert_eq!(tel.visible_count, None);

    // 2. Species filter hiding B -> visible=2, selected=2, legend=[1, 3], telemetry shows 2.
    state.filters.toggle_species(1);
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 2);
    assert_eq!(counts.selected, 2);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 3.0));
    let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
    assert_eq!(tel.visible_count, Some(2));
    state.filters.reset_species_visibility();

    // 3. Slab slice x in [0, 20] -> visible=2, selected=2, legend=[1, 3].
    state.filters.slab_enabled[0] = true;
    state.filters.slab_min[0] = 0.0;
    state.filters.slab_max[0] = 20.0;
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 2);
    assert_eq!(counts.selected, 2);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 3.0));
    state.filters.reset_slab([40.0, 40.0, 40.0]);

    // 4. ScalarFilterMode::Dim keeps dimmed outlier visible (visible=3, legend=[1, 20]),
    //    but excludes it from active selection (selected=2).
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Dim;
    state.filters.scalar_filter_metric = ColorModeChoice::Speed;
    state.filters.scalar_filter_min = 0.0;
    state.filters.scalar_filter_max = 5.0;
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 3);
    assert_eq!(counts.selected, 2);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 20.0));
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Off;

    // 5. Plot brush Velocity [0, 5] -> visible=3, brushed=2, selected=2.
    state.analytics_sim.active_brush =
        Some(crate::app_state::ActivePlotBrush::Velocity { min: 0.0, max: 5.0 });
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 3);
    assert_eq!(counts.brushed, 2);
    assert_eq!(counts.selected, 2);
    let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
    assert_eq!(tel.visible_count, Some(3));
    state.analytics_sim.active_brush = None;

    // 6. Zero visible particles -> safe [0.0, 1.0] legend fallback.
    state.filters.species_visibility_mask = 0;
    let counts = ctrl.selection_counts(&state);
    assert_eq!(counts.visible, 0);
    assert_eq!(counts.selected, 0);
    assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(0.0, 1.0));
}
