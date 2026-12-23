use super::{compute_thermo, compute_thermo_from_stats, ThermoHistory, ThermoPoint};
use hive_core::{parse_yaml_config, CpuSimulation, GpuStatsOut, RuntimeOverrides};

fn point_at(step: u64, time: f64, temperature: f32) -> ThermoPoint {
    ThermoPoint {
        step,
        time,
        kinetic_energy: temperature,
        potential_energy: -temperature,
        total_energy: 0.0,
        temperature,
        msqv: temperature * 2.0,
        pressure: 0.5,
        per_species_msqv: Vec::new(),
        per_species_counts: Vec::new(),
        volume: None,
    }
}

#[test]
fn thermo_history_at_time_handles_empty_matches_ties_bounds_and_non_finite() {
    let mut history = ThermoHistory::new(4);
    assert_eq!(history.at_time(0.0), None);
    assert_eq!(history.at_time(f64::NAN), None);

    history.push(point_at(1, 1.0, 1.0));
    assert_eq!(history.at_time(0.0).map(|p| p.step), Some(1));
    assert_eq!(history.at_time(1.0).map(|p| p.step), Some(1));
    assert_eq!(history.at_time(5.0).map(|p| p.step), Some(1));

    history.push(point_at(2, 2.0, 2.0));
    history.push(point_at(3, 4.0, 3.0));
    history.push(point_at(4, 10.0, 4.0));

    // Exact matches
    assert_eq!(history.at_time(1.0).map(|p| p.step), Some(1));
    assert_eq!(history.at_time(2.0).map(|p| p.step), Some(2));
    assert_eq!(history.at_time(4.0).map(|p| p.step), Some(3));
    assert_eq!(history.at_time(10.0).map(|p| p.step), Some(4));

    // Nearest neighbor
    assert_eq!(history.at_time(1.4).map(|p| p.step), Some(1));
    assert_eq!(history.at_time(1.6).map(|p| p.step), Some(2));
    assert_eq!(history.at_time(6.9).map(|p| p.step), Some(3));
    assert_eq!(history.at_time(7.1).map(|p| p.step), Some(4));

    // Exact midpoint tie picks the earlier sample deterministically
    assert_eq!(history.at_time(1.5).map(|p| p.step), Some(1));
    assert_eq!(history.at_time(3.0).map(|p| p.step), Some(2));
    assert_eq!(history.at_time(7.0).map(|p| p.step), Some(3));

    // Out-of-range clamping
    assert_eq!(history.at_time(-10.0).map(|p| p.step), Some(1));
    assert_eq!(history.at_time(99.0).map(|p| p.step), Some(4));

    // Ring-buffer eviction clamps earlier times to the oldest retained sample
    history.push(point_at(5, 12.0, 5.0));
    assert_eq!(history.at_time(1.0).map(|p| p.step), Some(2));

    // Non-finite inputs return None
    assert_eq!(history.at_time(f64::NAN), None);
    assert_eq!(history.at_time(f64::INFINITY), None);
    assert_eq!(history.at_time(f64::NEG_INFINITY), None);
}

#[test]
fn compute_thermo_matches_cpu_stats_after_live_mass_override() {
    let yaml = r#"
simulation:
  count: 24
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: true
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.2
  size: { width: 30, height: 30, depth: 30 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
  B: { color: "f97316", radius: 1.0, mass: 2.0, distribution: 1 }
interactions:
  lennardJones:
    A-A: { sigma: 2.0, epsilon: 0.5 }
    A-B: { sigma: 2.0, epsilon: 0.5 }
    B-B: { sigma: 2.0, epsilon: 0.5 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let mut sim = CpuSimulation::new(&cfg, 99);
    sim.step(5);

    let mut overrides = RuntimeOverrides::default();
    overrides
        .params
        .insert("particles.A.mass".into(), 2_000_000.0);
    sim.update_overrides(&overrides).expect("valid overrides");

    let snap = sim.snapshot();
    let stats = sim.stats();
    let thermo = compute_thermo(&snap, sim.config(), stats.sum_virial);
    assert!(
        (thermo.kinetic_energy - stats.sum_ke).abs() <= 1e-4 * thermo.kinetic_energy.max(1.0),
        "thermo KE {} != cpu stats KE {}",
        thermo.kinetic_energy,
        stats.sum_ke
    );
}

#[test]
fn compute_thermo_from_stats_matches_compute_thermo_single_species_2d_and_3d() {
    for three_d in [false, true] {
        let yaml = format!(
            r#"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 20.0
  maxForce: 5000.0
  threeDimensions: {three_d}
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  initTemperature: 1.5
  size: {{ width: 32, height: 28, depth: 24 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, mass: 1.75, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 0.6 }}
"#
        );
        let cfg = parse_yaml_config(&yaml).unwrap();
        let mut sim = CpuSimulation::new(&cfg, 77);
        sim.step(12);

        let snap = sim.snapshot();
        let stats = sim.stats();
        let from_snap = compute_thermo(&snap, sim.config(), stats.sum_virial);
        let from_stats = compute_thermo_from_stats(
            stats,
            sim.step_count(),
            sim.sim_time(),
            sim.particle_count() as usize,
            sim.config(),
        );

        assert_eq!(from_stats.step, from_snap.step);
        assert_eq!(from_stats.time, from_snap.time);
        assert_eq!(
            from_stats.per_species_msqv.len(),
            from_snap.per_species_msqv.len()
        );

        let approx = |a: f32, b: f32, name: &str| {
            let tol = 1e-5 * a.abs().max(b.abs()).max(1.0);
            assert!(
                (a - b).abs() <= tol,
                "three_d={three_d} {name}: stats={a} vs snap={b} (tol={tol})"
            );
        };
        approx(
            from_stats.kinetic_energy,
            from_snap.kinetic_energy,
            "kinetic_energy",
        );
        approx(
            from_stats.potential_energy,
            from_snap.potential_energy,
            "potential_energy",
        );
        approx(
            from_stats.total_energy,
            from_snap.total_energy,
            "total_energy",
        );
        approx(from_stats.temperature, from_snap.temperature, "temperature");
        approx(from_stats.msqv, from_snap.msqv, "msqv");
        approx(from_stats.pressure, from_snap.pressure, "pressure");
        approx(
            from_stats.per_species_msqv[0],
            from_snap.per_species_msqv[0],
            "per_species_msqv[0]",
        );
    }
}

#[test]
fn compute_thermo_from_stats_handles_empty_and_non_finite_stats() {
    let yaml = r#"
simulation:
  count: 0
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 20, height: 20, depth: 20 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
    let cfg = parse_yaml_config(yaml).unwrap();
    let sim = CpuSimulation::new(&cfg, 1);
    let snap = sim.snapshot();
    let from_snap = compute_thermo(&snap, &cfg, 0.0);
    let from_stats = compute_thermo_from_stats(GpuStatsOut::default(), 0, 0.0, 0, &cfg);
    assert_eq!(from_stats, from_snap);

    let nan_stats = GpuStatsOut {
        sum_v2: f32::NAN,
        sum_ke: f32::INFINITY,
        sum_pe: f32::NEG_INFINITY,
        sum_virial: f32::NAN,
    };
    let sanitized = compute_thermo_from_stats(nan_stats, 5, 0.01, 10, &cfg);
    assert_eq!(sanitized.kinetic_energy, 0.0);
    assert_eq!(sanitized.potential_energy, 0.0);
    assert_eq!(sanitized.total_energy, 0.0);
    assert_eq!(sanitized.temperature, 0.0);
    assert_eq!(sanitized.msqv, 0.0);
    assert_eq!(sanitized.pressure, 0.0);
    assert_eq!(sanitized.per_species_msqv, vec![0.0]);
}
