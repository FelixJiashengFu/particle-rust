use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use hive_core::{
    parse_yaml_config, BoundaryMode, IntegratorMode, ParticleSnapshot, ThermostatMode,
};

use crate::compute::BATCH_UNIFORM_SLOTS;

use super::step::{is_final_substep, substep_stats_schedule};
use hive_core::pack_snapshot_particles;

fn sample_config() -> hive_core::SimulationConfig {
    let yaml = r#"
simulation:
  count: 2
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: true
  boundary: periodic
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "ff5533", radius: 1.5, mass: 2.0, distribution: 1 }
  B: { color: "3388ff", radius: 0.8, mass: 0.5, distribution: 1 }
"#;
    parse_yaml_config(yaml).expect("valid yaml")
}

#[test]
fn pack_snapshot_particles_preserves_fields_and_next_orig_id() {
    let cfg = sample_config();
    let snap = ParticleSnapshot {
        positions: vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        velocities: vec![[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]],
        forces: vec![[10.0, 20.0, 30.0], [-1.0, -2.0, -3.0]],
        potential_energies: vec![-2.5, 1.25],
        unwrapped_positions: vec![[21.0, 2.0, 3.0], [4.0, -15.0, 6.0]],
        types: vec![0, 1],
        orig_ids: vec![7, 2],
        local_counts: vec![3.0, 5.0],
        cluster_ids: Some(vec![4, u32::MAX]),
        step: 42,
        sim_time: 0.084,
        box_size: [20.0, 20.0, 20.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![2.0, 0.5].into(),
        species_radii: vec![1.5, 0.8].into(),
    };

    let (particles, aux, next_orig_id) = pack_snapshot_particles(&cfg, &snap);
    assert_eq!(particles.len(), 2);
    assert_eq!(aux.len(), 2);
    assert_eq!(next_orig_id, 8);
    assert_eq!(particles[0].pos_radius, [1.0, 2.0, 3.0, 1.5]);
    assert_eq!(particles[0].vel_inv_mass, [0.1, 0.2, 0.3, 0.5]);
    assert_eq!(particles[0].force_pot, [10.0, 20.0, 30.0, -2.5]);
    assert_eq!(particles[0].meta, [0, 7, 4, 0]);
    assert_eq!(aux[0].unwrapped_local, [21.0, 2.0, 3.0, 3.0]);
    assert_eq!(particles[1].pos_radius, [4.0, 5.0, 6.0, 0.8]);
    assert_eq!(particles[1].vel_inv_mass, [-0.4, -0.5, -0.6, 2.0]);
    assert_eq!(particles[1].force_pot, [-1.0, -2.0, -3.0, 1.25]);
    assert_eq!(particles[1].meta, [1, 2, u32::MAX, 0]);
    assert_eq!(aux[1].unwrapped_local, [4.0, -15.0, 6.0, 5.0]);
}

#[test]
fn pack_snapshot_particles_handles_empty_missing_and_near_zero_values() {
    let cfg = sample_config();
    let empty = ParticleSnapshot {
        positions: vec![],
        velocities: vec![],
        forces: vec![],
        potential_energies: vec![],
        unwrapped_positions: vec![],
        types: vec![],
        orig_ids: vec![],
        local_counts: vec![],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size: [20.0, 20.0, 20.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: Vec::new().into(),
        species_masses: Vec::new().into(),
        species_radii: Vec::new().into(),
    };
    let (p_empty, a_empty, next_empty) = pack_snapshot_particles(&cfg, &empty);
    assert!(p_empty.is_empty());
    assert!(a_empty.is_empty());
    assert_eq!(next_empty, 0);

    let edge = ParticleSnapshot {
        positions: vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        velocities: vec![],
        forces: vec![],
        potential_energies: vec![],
        unwrapped_positions: vec![],
        types: vec![0, 1, 99],
        orig_ids: vec![],
        local_counts: vec![],
        cluster_ids: None,
        step: 5,
        sim_time: 0.01,
        box_size: [20.0, 20.0, 20.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![0.0, f32::NAN].into(),
        species_radii: vec![-3.0, f32::INFINITY].into(),
    };
    let (p_edge, a_edge, next_edge) = pack_snapshot_particles(&cfg, &edge);
    assert_eq!(p_edge.len(), 3);
    assert_eq!(next_edge, 3);
    assert_eq!(p_edge[0].pos_radius[3], 0.0);
    assert!((p_edge[0].vel_inv_mass[3] - 1e4).abs() < 1e-1);
    assert_eq!(p_edge[1].pos_radius[3], 1.0);
    assert_eq!(p_edge[1].vel_inv_mass[3], 1.0);
    assert_eq!(p_edge[2].pos_radius[3], 1.0);
    assert_eq!(p_edge[2].vel_inv_mass[3], 1.0);
    assert_eq!(p_edge[2].meta, [99, 2, u32::MAX, 0]);
    assert_eq!(a_edge[2].unwrapped_local, [7.0, 8.0, 9.0, 0.0]);
}

#[test]
fn pack_snapshot_particles_sanitizes_non_finite_fields_to_zero() {
    let cfg = sample_config();
    let snap = ParticleSnapshot {
        positions: vec![
            [f32::NAN, 2.0, f32::INFINITY],
            [f32::NEG_INFINITY, -1.5, f32::NAN],
        ],
        velocities: vec![
            [f32::INFINITY, f32::NAN, 0.5],
            [-0.25, f32::NEG_INFINITY, 0.75],
        ],
        forces: vec![
            [1.0, f32::NEG_INFINITY, f32::NAN],
            [f32::NAN, f32::INFINITY, -2.0],
        ],
        potential_energies: vec![f32::NAN, f32::NEG_INFINITY],
        unwrapped_positions: vec![
            [f32::INFINITY, 4.0, f32::NAN],
            [f32::NAN, f32::NEG_INFINITY, 6.0],
        ],
        types: vec![0, 99],
        orig_ids: vec![1, 2],
        local_counts: vec![f32::INFINITY, f32::NAN],
        cluster_ids: None,
        step: 10,
        sim_time: 0.02,
        box_size: [20.0, 20.0, 20.0],
        is_3d: true,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["A".into(), "B".into()].into(),
        species_masses: vec![2.0, 0.5].into(),
        species_radii: vec![1.5, 0.8].into(),
    };

    let (particles, aux, next_orig_id) = pack_snapshot_particles(&cfg, &snap);
    assert_eq!(particles.len(), 2);
    assert_eq!(aux.len(), 2);
    assert_eq!(next_orig_id, 3);
    assert_eq!(particles[0].pos_radius, [0.0, 2.0, 0.0, 1.5]);
    assert_eq!(particles[0].vel_inv_mass, [0.0, 0.0, 0.5, 0.5]);
    assert_eq!(particles[0].force_pot, [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(particles[0].meta, [0, 1, u32::MAX, 0]);
    assert_eq!(aux[0].unwrapped_local, [0.0, 4.0, 0.0, 0.0]);
    assert_eq!(particles[1].pos_radius, [0.0, -1.5, 0.0, 1.0]);
    assert_eq!(particles[1].vel_inv_mass, [-0.25, 0.0, 0.75, 1.0]);
    assert_eq!(particles[1].force_pot, [0.0, 0.0, -2.0, 0.0]);
    assert_eq!(particles[1].meta, [99, 2, u32::MAX, 0]);
    assert_eq!(aux[1].unwrapped_local, [0.0, 0.0, 6.0, 0.0]);
}

fn count_batch_reductions(
    integrator: IntegratorMode,
    thermostat: ThermostatMode,
    passes: u32,
) -> (u32, u32, u32) {
    let need_thermostat = integrator == IntegratorMode::VelocityVerlet
        && matches!(
            thermostat,
            ThermostatMode::Berendsen | ThermostatMode::NoseHoover | ThermostatMode::Langevin
        );
    let need_thermostat_stats = integrator == IntegratorMode::VelocityVerlet
        && matches!(
            thermostat,
            ThermostatMode::Berendsen | ThermostatMode::NoseHoover
        );

    let mut pre_reductions = 0u32;
    let mut scale_dispatches = 0u32;
    let mut post_reductions = 0u32;
    let mut remaining = passes;
    while remaining > 0 {
        let chunk = remaining.min(BATCH_UNIFORM_SLOTS as u32);
        for i in 0..chunk {
            let schedule = substep_stats_schedule(
                need_thermostat,
                need_thermostat_stats,
                is_final_substep(remaining, chunk, i),
            );
            if schedule.reduce_before_thermostat {
                pre_reductions += 1;
            }
            if need_thermostat && schedule.compute_thermostat_scale {
                scale_dispatches += 1;
            }
            if need_thermostat && schedule.reduce_after_thermostat {
                post_reductions += 1;
            }
        }
        remaining -= chunk;
    }
    (pre_reductions, scale_dispatches, post_reductions)
}

#[test]
fn stats_reduction_schedule_counts_across_modes_and_chunks() {
    let batch_slots = BATCH_UNIFORM_SLOTS as u32;
    let pass_counts = [0, 1, 8, batch_slots, batch_slots + 1, batch_slots * 2 + 5];

    for &passes in &pass_counts {
        let expected_final = u32::from(passes > 0);
        assert_eq!(
            count_batch_reductions(IntegratorMode::VelocityVerlet, ThermostatMode::None, passes),
            (expected_final, 0, 0),
            "NVE passes={passes}"
        );
        assert_eq!(
            count_batch_reductions(
                IntegratorMode::VelocityVerlet,
                ThermostatMode::Berendsen,
                passes
            ),
            (passes, passes, expected_final),
            "Berendsen passes={passes}"
        );
        assert_eq!(
            count_batch_reductions(
                IntegratorMode::VelocityVerlet,
                ThermostatMode::NoseHoover,
                passes
            ),
            (passes, passes, expected_final),
            "NoseHoover passes={passes}"
        );
        assert_eq!(
            count_batch_reductions(
                IntegratorMode::VelocityVerlet,
                ThermostatMode::Langevin,
                passes
            ),
            (0, 0, expected_final),
            "Langevin passes={passes}"
        );
        for thermostat in [
            ThermostatMode::None,
            ThermostatMode::Berendsen,
            ThermostatMode::NoseHoover,
            ThermostatMode::Langevin,
        ] {
            assert_eq!(
                count_batch_reductions(IntegratorMode::Langevin, thermostat, passes),
                (expected_final, 0, 0),
                "LangevinBAOAB ({thermostat:?}) passes={passes}"
            );
            assert_eq!(
                count_batch_reductions(IntegratorMode::Minimize, thermostat, passes),
                (expected_final, 0, 0),
                "Minimize ({thermostat:?}) passes={passes}"
            );
        }
    }
}

#[test]
fn forces_dirty_coalesces_burst_spawns_and_survives_grid_refresh() {
    let cfg = sample_config();
    let Ok(mut sim) = super::GpuSimulation::new_headless(&cfg, 7) else {
        eprintln!("Skipping forces_dirty GPU test: no wgpu adapter available");
        return;
    };
    assert!(!sim.forces_dirty);
    assert!(!sim.grid_dirty);
    assert_eq!(sim.pre_step_force_refreshes, 0);

    // Multiple consecutive spawn_particle calls before step trigger at most one refresh.
    sim.spawn_particle(0, [3.0, 3.0, 3.0], [0.0; 3]);
    sim.spawn_particle(0, [4.5, 3.0, 3.0], [0.0; 3]);
    sim.spawn_particle(1, [6.0, 3.0, 3.0], [0.0; 3]);
    assert!(sim.forces_dirty);
    assert!(sim.grid_dirty);
    assert_eq!(sim.pre_step_force_refreshes, 0);

    sim.step(1);
    assert!(!sim.forces_dirty);
    assert!(!sim.grid_dirty);
    assert_eq!(sim.pre_step_force_refreshes, 1);

    // Subsequent stepping does not trigger another pre-step force refresh.
    sim.step(2);
    assert!(!sim.forces_dirty);
    assert_eq!(sim.pre_step_force_refreshes, 1);

    // Clearing grid_dirty via ensure_local_count must not clear forces_dirty.
    let snap = sim.readback_snapshot().expect("snapshot");
    sim.upload_snapshot(&snap).expect("upload_snapshot");
    assert!(sim.grid_dirty);
    assert!(sim.forces_dirty);

    sim.ensure_local_count();
    assert!(!sim.grid_dirty, "ensure_local_count refreshes the grid");
    assert!(
        sim.forces_dirty,
        "ensure_local_count must preserve forces_dirty until step runs"
    );

    sim.step(1);
    assert!(!sim.forces_dirty);
    assert_eq!(sim.pre_step_force_refreshes, 2);
}

#[test]
fn a_long_run_waits_for_its_older_batches() {
    let mut cfg = sample_config();
    cfg.simulation.count = 20_000;
    let Ok(mut sim) = super::GpuSimulation::new_headless(&cfg, 7) else {
        eprintln!("Skipping batch queue GPU test: no wgpu adapter available");
        return;
    };
    assert_eq!(sim.pacer.steps(), 1, "the cost per step is not known yet");
    sim.step(1);
    let first_done = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&first_done);
    sim.queue()
        .on_submitted_work_done(move || seen.store(true, Ordering::Release));
    // Submitting these takes far less time than running the first one.
    sim.step(6);
    assert!(first_done.load(Ordering::Acquire));

    sim.reload_config(&cfg, 8).expect("reload");
    assert_eq!(
        sim.pacer.steps(),
        1,
        "another system may cost more per step"
    );
}
