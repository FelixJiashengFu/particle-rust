use super::*;
use hive_core::{BoundaryMode, IntegratorMode};

fn make_frame(
    step: u64,
    sim_time: f64,
    boundary: BoundaryMode,
    species: &[&str],
    with_order: bool,
) -> ExtendedXyzFrame {
    let n = 8usize;
    let types: Vec<u32> = (0..n).map(|i| (i % species.len()) as u32).collect();
    let positions: Vec<[f32; 3]> = (0..n)
        .map(|i| [i as f32 * 1.5, (i % 3) as f32 * 1.2, 0.0])
        .collect();
    let unwrapped_positions: Vec<[f32; 3]> = positions
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let drift = step as f32 * (0.05 + 0.01 * i as f32);
            [p[0] + drift, p[1] + drift * 0.5, 0.0]
        })
        .collect();
    let velocities = vec![[0.5 + 0.01 * step as f32, -0.3, 0.0]; n];

    let snapshot = ParticleSnapshot {
        positions,
        velocities,
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![-1.0; n],
        unwrapped_positions,
        types,
        orig_ids: (0..n as u32).collect(),
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step,
        sim_time,
        box_size: [20.0, 20.0, 0.0],
        is_3d: false,
        boundary,
        species_names: species.iter().map(|s| (*s).to_string()).collect(),
        species_masses: vec![1.0; species.len()].into(),
        species_radii: vec![1.2; species.len()].into(),
    };

    let order = with_order.then(|| OrderMetrics {
        psi4_global: 0.3 + 0.001 * step as f32,
        psi6_global: 0.5 + 0.002 * step as f32,
        per_particle_psi4: vec![0.3; n],
        per_particle_psi6: vec![0.5; n],
        ..Default::default()
    });

    ExtendedXyzFrame {
        snapshot,
        order,
        order_complete: with_order,
        has_explicit_time: true,
        has_unwrapped_positions: true,
        has_velocities: true,
        has_box: true,
        has_boundary: true,
        has_mixed_boundary: false,
    }
}

#[test]
fn hydrates_periodic_and_non_periodic_frames_with_fallback_config() {
    for boundary in [BoundaryMode::Periodic, BoundaryMode::SoftWall] {
        let frames: Vec<_> = (0..5)
            .map(|i| make_frame(i * 10, i as f64 * 0.5, boundary, &["A", "B"], true))
            .collect();

        let hydrated = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                name: Some("sample.xyz"),
                ..Default::default()
            },
        )
        .expect("hydrate trajectory");

        assert_eq!(hydrated.config.name, "sample.xyz");
        assert_eq!(hydrated.config.simulation.boundary, boundary);
        assert_eq!(hydrated.frames.len(), 5);
        assert_eq!(hydrated.thermo_history.len(), 5);
        assert_eq!(hydrated.kinetic_only_pressure_through_step, Some(40));
        assert_eq!(hydrated.msd_tracker.history().len(), 5);
        assert_eq!(hydrated.msd_tracker.origin_time(), 0.0);
        assert_eq!(hydrated.order_history.len(), 5);
        assert!(hydrated.first_order_complete);
        assert!(hydrated.first_order.is_some());
        assert!(
            (hydrated.first_temperature - hydrated.thermo_history.points()[0].temperature).abs()
                < 1e-6
        );
    }
}

#[test]
fn filters_step_window_and_rejects_empty_or_inverted_windows() {
    let frames: Vec<_> = (0..5)
        .map(|i| make_frame(i * 10, i as f64 * 0.5, BoundaryMode::Periodic, &["A"], true))
        .collect();

    let hydrated = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            start_step: Some(10),
            stop_step: Some(30),
            ..Default::default()
        },
    )
    .expect("windowed hydration");
    assert_eq!(hydrated.frames.len(), 3);
    assert_eq!(hydrated.frames[0].step, 10);
    assert_eq!(hydrated.frames[2].step, 30);
    assert_eq!(hydrated.kinetic_only_pressure_through_step, Some(30));
    assert_eq!(hydrated.msd_tracker.origin_time(), 0.5);

    let err_inverted = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            start_step: Some(30),
            stop_step: Some(10),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err_inverted.to_string().contains("Invalid step window"));

    let err_empty = hydrate_trajectory(
        frames,
        &TrajectoryHydrationOptions {
            start_step: Some(100),
            stop_step: Some(200),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err_empty
        .to_string()
        .contains("No trajectory frames fall within step window"));
}

#[test]
fn config_override_remaps_species_order_and_rejects_mismatches() {
    let frames: Vec<_> = (0..3)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::SoftWall,
                &["Guest", "Host"],
                false,
            )
        })
        .collect();

    let mut cfg = config_from_trajectory_frame(&frames[0].snapshot, "custom.yml".into());
    cfg.simulation.integrator = IntegratorMode::Langevin;
    cfg.simulation.thermostat = ThermostatMode::Langevin;
    cfg.particles = vec![
        SpeciesSpec {
            name: "Host".to_string(),
            def: ParticleDef {
                mass: 2.5,
                radius: 1.4,
                ..ParticleDef::default()
            },
        },
        SpeciesSpec {
            name: "Guest".to_string(),
            def: ParticleDef {
                mass: 1.5,
                radius: 1.1,
                ..ParticleDef::default()
            },
        },
    ];

    let hydrated = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            config: Some(&cfg),
            ..Default::default()
        },
    )
    .expect("config override with reversed species order");

    assert_eq!(
        hydrated.config.simulation.integrator,
        IntegratorMode::Langevin
    );
    assert_eq!(
        hydrated.config.simulation.thermostat,
        ThermostatMode::Langevin
    );
    assert_eq!(
        hydrated.frames[0].species_names.as_ref(),
        vec!["Host".to_string(), "Guest".to_string()]
    );
    assert!(Arc::ptr_eq(
        &hydrated.frames[0].species_names,
        &hydrated.frames[1].species_names
    ));
    assert!(Arc::ptr_eq(
        &hydrated.frames[0].species_masses,
        &hydrated.frames[1].species_masses
    ));
    assert!(Arc::ptr_eq(
        &hydrated.frames[0].species_radii,
        &hydrated.frames[1].species_radii
    ));
    // Particle 0 was Guest (index 0 in trajectory -> index 1 in config).
    assert_eq!(hydrated.frames[0].types[0], 1);
    // Particle 1 was Host (index 1 in trajectory -> index 0 in config).
    assert_eq!(hydrated.frames[0].types[1], 0);
    assert_eq!(hydrated.frames[0].species_masses.as_ref(), vec![2.5, 1.5]);

    // Mismatched species in config must fail with an actionable error.
    let mut bad_cfg = cfg.clone();
    bad_cfg.particles = vec![SpeciesSpec {
        name: "Si".to_string(),
        def: ParticleDef::default(),
    }];
    let err = hydrate_trajectory(
        frames,
        &TrajectoryHydrationOptions {
            config: Some(&bad_cfg),
            ..Default::default()
        },
    )
    .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("Config species mismatch"), "got: {msg}");
    assert!(msg.contains("Guest"), "got: {msg}");
    assert!(msg.contains("Si"), "got: {msg}");
}

#[test]
fn adapt_config_clamps_box_and_relaxes_invalid_grid_size() {
    let mut frame = make_frame(0, 0.0, BoundaryMode::Periodic, &["A"], false);
    frame.snapshot.box_size = [0.2, 5000.0, 0.0];

    let mut cfg = config_from_trajectory_frame(&frame.snapshot, "tiny-grid.yml".into());
    cfg.simulation.count = 999;
    cfg.simulation.three_dimensions = true;
    cfg.simulation.boundary = BoundaryMode::SoftWall;
    cfg.simulation.min_grid_size = 0.0;

    let adapted = adapt_config_to_trajectory_frame(&cfg, &frame.snapshot)
        .expect("config adaptation should clamp box and relax min_grid_size");
    assert_eq!(adapted.simulation.count, frame.snapshot.len() as u32);
    assert!(!adapted.simulation.three_dimensions);
    assert_eq!(adapted.simulation.boundary, BoundaryMode::Periodic);
    assert_eq!(adapted.simulation.size.width, 1.0);
    assert_eq!(adapted.simulation.size.height, 5000.0);
    assert_eq!(adapted.simulation.size.depth, 1.0);
    assert!(adapted.simulation.min_grid_size >= 5000.0 / 32.0);
    ensure_valid_config(&adapted).expect("adapted config must be valid");
}

#[test]
fn order_policy_controls_recomputation_heavy_guard_and_timestamp_tolerance() {
    let mut frames: Vec<_> = (0..3)
        .map(|i| {
            make_frame(
                i * 10,
                i as f64 * 0.5,
                BoundaryMode::Periodic,
                &["A"],
                false,
            )
        })
        .collect();

    let skipped_no_embedded = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("skip hydration without embedded order");
    assert!(skipped_no_embedded.order_history.is_empty());
    assert_eq!(skipped_no_embedded.frame_orders.len(), 3);
    assert!(skipped_no_embedded.frame_orders.iter().all(Option::is_none));

    let embedded_only = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            order_policy: OrderHydrationPolicy::EmbeddedOnly,
            ..Default::default()
        },
    )
    .expect("embedded-only hydration");
    assert!(embedded_only.order_history.is_empty());
    assert_eq!(embedded_only.frame_orders.len(), 3);
    assert!(embedded_only.frame_orders.iter().all(Option::is_none));
    assert!(embedded_only.frame_order_complete.iter().all(|&c| !c));

    let recomputed = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            order_policy: OrderHydrationPolicy::EmbeddedOrRecompute {
                max_heavy_particles: 64,
            },
            ..Default::default()
        },
    )
    .expect("recomputed hydration");
    assert_eq!(recomputed.order_history.len(), 3);

    let guarded = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            order_policy: OrderHydrationPolicy::EmbeddedOrRecompute {
                max_heavy_particles: 4,
            },
            ..Default::default()
        },
    )
    .expect("guarded hydration");
    assert!(guarded.order_history.is_empty());

    // Timestamps within 1e-12 of the previous sample are deduplicated for embedded order too.
    for f in &mut frames {
        f.order = Some(OrderMetrics {
            psi6_global: 0.75,
            ..Default::default()
        });
        f.order_complete = true;
    }
    frames[1].snapshot.sim_time = frames[0].snapshot.sim_time + 5e-13;
    let skipped_with_embedded = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            order_policy: OrderHydrationPolicy::Skip,
            ..Default::default()
        },
    )
    .expect("skip hydration with embedded order");
    assert!(skipped_with_embedded.order_history.is_empty());
    assert_eq!(skipped_with_embedded.frame_orders.len(), 3);
    assert!(skipped_with_embedded
        .frame_order_complete
        .iter()
        .all(|&c| c));

    let deduped = hydrate_trajectory(
        frames,
        &TrajectoryHydrationOptions {
            order_policy: OrderHydrationPolicy::EmbeddedOnly,
            ..Default::default()
        },
    )
    .expect("embedded dedup hydration");
    assert_eq!(deduped.order_history.len(), 2);
    assert_eq!(deduped.frame_orders.len(), 3);
    assert!(deduped.frame_order_complete.iter().all(|&c| c));
}

#[test]
fn truncates_to_max_frame_index_and_reconciles_config_geometry() {
    let frames: Vec<_> = (0..5)
        .map(|i| {
            make_frame(
                i * 5,
                i as f64 * 0.25,
                BoundaryMode::Periodic,
                &["A", "B"],
                true,
            )
        })
        .collect();

    // Truncate to frame 0 -> single-frame series and step-0 pressure metadata.
    let frame0 = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            max_frame_index: Some(0),
            ..Default::default()
        },
    )
    .expect("hydrate frame 0");
    assert_eq!(frame0.frames.len(), 1);
    assert_eq!(frame0.frames[0].step, 0);
    assert_eq!(frame0.thermo_history.len(), 1);
    assert_eq!(frame0.msd_tracker.history().len(), 1);
    assert_eq!(frame0.order_history.len(), 1);
    assert_eq!(frame0.kinetic_only_pressure_through_step, Some(0));
    assert!(frame0.last_order_complete);
    assert!(frame0.last_order.is_some());

    // Truncate to frame 1 with mismatched config geometry -> box size & count reconciled.
    let mut mismatched = config_from_trajectory_frame(&frames[0].snapshot, "big.yml".into());
    mismatched.simulation.count = 500;
    mismatched.simulation.size.width = 120.0;
    mismatched.simulation.size.height = 120.0;
    mismatched.simulation.size.depth = 120.0;
    mismatched.simulation.three_dimensions = true;
    mismatched.simulation.boundary = BoundaryMode::SoftWall;

    let frame1 = hydrate_trajectory(
        frames.clone(),
        &TrajectoryHydrationOptions {
            config: Some(&mismatched),
            max_frame_index: Some(1),
            ..Default::default()
        },
    )
    .expect("hydrate frame 1 with reconciled config");
    assert_eq!(frame1.frames.len(), 2);
    assert_eq!(frame1.frames.last().unwrap().step, 5);
    assert_eq!(frame1.thermo_history.len(), 2);
    assert_eq!(frame1.msd_tracker.history().len(), 2);
    assert_eq!(frame1.order_history.len(), 2);
    assert_eq!(frame1.kinetic_only_pressure_through_step, Some(5));
    assert_eq!(frame1.config.simulation.count, 8);
    assert!(!frame1.config.simulation.three_dimensions);
    assert_eq!(frame1.config.simulation.boundary, BoundaryMode::Periodic);
    assert!((frame1.config.simulation.size.width - 20.0).abs() < 1e-6);
    assert!((frame1.config.simulation.size.height - 20.0).abs() < 1e-6);

    // Out-of-range max_frame_index fails with frame count in message.
    let err = hydrate_trajectory(
        frames,
        &TrajectoryHydrationOptions {
            max_frame_index: Some(10),
            ..Default::default()
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("5"),
        "expected out-of-range error to report frame count 5, got: {err}"
    );
}

#[test]
fn hydrate_trajectory_tracks_fallback_and_respects_mismatch_policy() {
    let parsed = vec![
        make_frame(0, 0.0, BoundaryMode::Periodic, &["A", "B"], false),
        make_frame(10, 0.5, BoundaryMode::Periodic, &["A", "B"], false),
    ];
    let base_cfg = config_from_trajectory_frame(&parsed[0].snapshot, "base.yml".into());

    // No config supplied -> synthesized fallback.
    let no_cfg = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            name: Some("fallback_policy.xyz"),
            ..Default::default()
        },
    )
    .expect("hydrate without config");
    assert!(no_cfg.used_fallback_config);

    // Matching config supplied -> preserved, not fallback.
    let matched = hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            name: Some("fallback_policy.xyz"),
            config: Some(&base_cfg),
            ..Default::default()
        },
    )
    .expect("hydrate with matching config");
    assert!(!matched.used_fallback_config);

    // Mismatched config under default Error policy -> fails fast.
    let mut wrong_cfg = base_cfg.clone();
    wrong_cfg.particles[0].name = "X".to_string();
    wrong_cfg.particles[1].name = "Y".to_string();
    assert!(hydrate_trajectory(
        parsed.clone(),
        &TrajectoryHydrationOptions {
            config: Some(&wrong_cfg),
            ..Default::default()
        },
    )
    .is_err());

    // Mismatched config under FallbackToSynthesized -> falls back cleanly with original species.
    let fallback = hydrate_trajectory(
        parsed,
        &TrajectoryHydrationOptions {
            name: Some("fallback_policy.xyz"),
            config: Some(&wrong_cfg),
            config_mismatch_policy: ConfigMismatchPolicy::FallbackToSynthesized,
            ..Default::default()
        },
    )
    .expect("hydrate with fallback policy");
    assert!(fallback.used_fallback_config);
    assert_eq!(fallback.config.species_names(), vec!["A", "B"]);
}
