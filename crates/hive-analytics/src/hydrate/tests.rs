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
