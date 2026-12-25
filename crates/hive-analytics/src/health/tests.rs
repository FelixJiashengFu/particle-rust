use super::*;
use crate::test_support::make_snap;
use hive_core::BoundaryMode;

fn config(integrator: IntegratorMode, thermostat: ThermostatMode) -> SimulationConfig {
    let mut config = SimulationConfig::default();
    let s = &mut config.simulation;
    s.three_dimensions = true;
    s.integrator = integrator;
    s.thermostat = thermostat;
    s.target_velocity = 3.0;
    s.target_velocity_strength = 1.0;
    s.max_velocity = 10.0;
    s.max_force = 500.0;
    config
}

fn langevin() -> SimulationConfig {
    config(IntegratorMode::Langevin, ThermostatMode::None)
}

fn frame(particles: usize, step: u64) -> ParticleSnapshot {
    let mut snap = make_snap(
        vec![[1.0; 3]; particles],
        true,
        BoundaryMode::Periodic,
        [9.0; 3],
    );
    snap.step = step;
    snap
}

/// A history of `samples` equal states over `time` whose last frame was checked.
fn steady(
    config: &SimulationConfig,
    particles: usize,
    time: f64,
    samples: usize,
    temperature: f32,
    msqv: f32,
) -> ThermoHistory {
    let last = frame(particles, samples as u64 - 1);
    let mut history = ThermoHistory::new(samples);
    for step in 0..=last.step {
        history.push(ThermoPoint {
            step,
            time: time * step as f64 / last.step as f64,
            temperature,
            msqv,
            kinetic_energy: 0.0,
            potential_energy: 0.0,
            total_energy: 0.0,
            pressure: 0.0,
            per_species_msqv: Vec::new(),
            per_species_counts: Vec::new(),
            volume: None,
        });
    }
    history.record_health(&last, config);
    history
}

fn off_target(history: &ThermoHistory, config: &SimulationConfig) -> bool {
    RunHealth::of(history, config, false, 0.0).temperature_off_target
}

#[test]
fn particles_at_a_cap_or_not_finite_are_counted_once() {
    let mut snap = frame(8, 40);
    snap.velocities[0] = [6.0, 0.0, 8.0];
    snap.velocities[1] = [0.0, 9.98, 0.0];
    snap.forces[0] = [500.0, 0.0, 0.0];
    snap.forces[2] = [0.0, -499.9, 0.0];
    snap.velocities[3] = [f32::NAN, 0.0, 0.0];
    snap.positions[4] = [f32::INFINITY, 0.0, 0.0];
    snap.potential_energies[5] = f32::NEG_INFINITY;
    let found = FrameHealth::of(&snap, &langevin());
    let expected = FrameHealth {
        step: 40,
        particles: 8,
        capped: 2,
        non_finite: 3,
    };
    assert_eq!(found, expected);
}

/// Frames of 100 particles, ten steps apart, with so many of them at the velocity cap.
fn log(capped: &[usize]) -> HealthLog {
    let mut log = HealthLog::default();
    for (i, &capped) in capped.iter().enumerate() {
        let mut snap = frame(100, 10 * i as u64);
        snap.velocities[..capped].fill([10.0, 0.0, 0.0]);
        log.record(&snap, &langevin());
    }
    log
}

#[test]
fn a_run_is_unstable_from_one_percent_at_the_caps_after_the_equilibration() {
    let config = langevin();
    // The first two frames are equilibration: 7 and 8 of the other 800 particles are at a cap.
    assert_eq!(
        log(&[90, 40, 0, 7, 0, 0, 0, 0, 0, 0]).instability(0.2),
        None
    );
    let found = log(&[90, 40, 0, 7, 0, 0, 0, 0, 0, 1]).instability(0.2);
    let expected = Instability {
        checked: 800,
        capped: 8,
        non_finite: 0,
        first_step: 30,
    };
    assert_eq!(found, Some(expected));

    let mut broken = log(&[0; 10]);
    let mut snap = frame(100, 100);
    snap.forces[7] = [0.0, f32::NAN, 0.0];
    broken.record(&snap, &config);
    let found = broken.instability(0.2).expect("a NaN is never healthy");
    assert_eq!((found.non_finite, found.first_step), (1, 100));

    let mut minimized = HealthLog::default();
    let minimize = self::config(IntegratorMode::Minimize, ThermostatMode::Berendsen);
    minimized.record(&snap, &minimize);
    assert!(minimized.is_empty());
}

/// The mean over the run still looks healthy when it explodes in its last frames.
#[test]
fn a_run_that_ends_in_an_explosion_is_unstable() {
    let ending = |last: usize| {
        let mut capped = [0; 20];
        capped[19] = last;
        log(&capped).instability(0.2)
    };
    assert_eq!(ending(9), None);
    let found = ending(10).expect("a tenth of the particles at the end");
    assert_eq!((found.checked, found.capped), (1600, 10));
    assert_eq!(found.first_step, 190);
    // The same burst in the middle has healed, which no explosion does.
    let mut burst = [0; 20];
    burst[12] = 10;
    assert_eq!(log(&burst).instability(0.2), None);
}

/// Free particles in a Langevin bath: the kinetic energy is an exact AR(1) series with the
/// correlation `e^(−2γΔt)` from step to step, so the variance of its mean is known.
#[test]
fn error_of_the_mean_matches_a_free_langevin_gas() {
    let (rate, dt, degrees) = (0.8f64, 0.01, 1500.0);
    for steps in [100usize, 500, 2500, 12_500, 60_000] {
        let decay = (-2.0 * rate * dt).exp();
        let n = steps as f64;
        let mut correlation = 1.0;
        let mut sum = 1.0;
        for lag in 1..steps {
            correlation *= decay;
            sum += 2.0 * (1.0 - lag as f64 / n) * correlation;
        }
        let exact = (2.0 / degrees * sum / n).sqrt();
        let x = rate * dt * n;
        let ratio = error_of_mean(degrees, x, steps) / exact;
        let most = if x > 20.0 { 1.11 } else { 1.9 };
        assert!((1.0..most).contains(&ratio), "x = {x}: {ratio}");
    }
    // One state, or a time much shorter than the coupling, scatters like the canonical ensemble.
    assert_eq!(error_of_mean(200.0, 0.0, 1), 0.1);
    assert_eq!(error_of_mean(200.0, 0.3, 400), 0.1);
}

#[test]
fn only_a_mean_beyond_chance_and_time_step_error_is_off_target() {
    let config = langevin();
    let run = |particles, time, temperature| {
        let history = steady(&config, particles, time, 401, temperature, 3.0);
        off_target(&history, &config)
    };
    // Three standard errors of a small and short run, then the same 4 % in a long one.
    assert!(!run(200, 20.0, 1.04));
    assert!(run(200, 2000.0, 1.04));
    assert!(run(200, 2000.0, 0.96));
    // A few tenths of a percent below the target is an ordinary time step, however long the run.
    assert!(!run(100_000, 5000.0, 0.993));
    assert!(run(100_000, 5000.0, 0.985));
    // Still melting: 18 % too hot is beyond the scatter of a single state of 2000 particles.
    assert!(run(2000, 0.1, 1.18));
}

#[test]
fn every_thermostat_is_judged_by_what_it_controls() {
    use IntegratorMode::VelocityVerlet;
    let judge = |config: &SimulationConfig, temperature, msqv| {
        let history = steady(config, 1000, 500.0, 401, temperature, msqv);
        off_target(&history, config)
    };
    let berendsen = config(VelocityVerlet, ThermostatMode::Berendsen);
    assert!(!judge(&berendsen, 1.7, 3.0));
    assert!(judge(&berendsen, 1.0, 3.6));
    for thermostat in [ThermostatMode::Langevin, ThermostatMode::NoseHoover] {
        let config = config(VelocityVerlet, thermostat);
        assert!(!judge(&config, 1.0, 5.0));
        assert!(judge(&config, 1.2, 3.0));
    }
    // Nothing to compare with: constant energy, no friction, no target.
    assert!(!judge(
        &config(VelocityVerlet, ThermostatMode::None),
        9.0,
        27.0
    ));
    let mut idle = langevin();
    idle.simulation.langevin_gamma = 0.0;
    assert!(!judge(&idle, 9.0, 27.0));
    let mut cold = langevin();
    cold.simulation.target_velocity = 0.0;
    assert!(!judge(&cold, 9.0, 27.0));
}

#[test]
fn schedules_and_unchecked_histories_have_no_target() {
    let config = langevin();
    let hot = steady(&config, 1000, 500.0, 401, 2.0, 6.0);
    assert!(off_target(&hot, &config));
    assert_eq!(
        RunHealth::of(&hot, &config, true, 0.2),
        RunHealth::default()
    );
    let mut unchecked = ThermoHistory::new(hot.len());
    for point in hot.points() {
        unchecked.push(point.clone());
    }
    assert!(!off_target(&unchecked, &config));
    let mut resumed = unchecked;
    resumed.restore_health(hot.health().frames().to_vec());
    assert_eq!(resumed, hot);
    let mut rewound = hot.clone();
    rewound.truncate_after_step(399);
    assert!(rewound.health().is_empty());
    let mut cleared = hot;
    cleared.clear();
    assert!(cleared.health().is_empty());
}

#[test]
fn warnings_name_the_cap_and_the_target() {
    let config = langevin();
    let mut history = steady(&config, 100, 500.0, 101, 1.5, 4.5);
    assert_eq!(
        health_warnings(&history, &config, false, 0.2),
        ["the mean temperature 1.5000 misses the thermostat target 1.0000 by +50.0 %. The run is still relaxing, is driven, or has a time step that is too large"]
    );
    let mut snap = frame(100, 900);
    snap.velocities[..25].fill([0.0, 0.0, 10.0]);
    for _ in 0..4 {
        history.record_health(&snap, &config);
    }
    let warnings = health_warnings(&history, &config, false, 0.2);
    assert_eq!(warnings.len(), 2);
    assert!(
        warnings[0].starts_with(
            "the run is unstable: on average 25.00 % of the particles are held at maxVelocity or maxForce (first at step 900)"
        ),
        "{}",
        warnings[0]
    );
}

#[test]
fn healthy_runs_leave_no_trace_in_the_json() {
    assert_eq!(
        serde_json::to_string(&RunHealth::default()).expect("serialize"),
        "{}"
    );
    let found = RunHealth {
        instability: Some(Instability {
            checked: 800,
            capped: 8,
            non_finite: 0,
            first_step: 30,
        }),
        temperature_off_target: true,
    };
    let json = serde_json::to_string(&found).expect("serialize");
    assert_eq!(
        json,
        r#"{"instability":{"checked":800,"capped":8,"non_finite":0,"first_step":30},"temperature_off_target":true}"#
    );
    assert_eq!(
        serde_json::from_str::<RunHealth>(&json).expect("deserialize"),
        found
    );
}
