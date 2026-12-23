use hive_core::{
    parse_yaml_config, BarostatMode, CpuSimulation, RuntimeOverrides, SimulationConfig,
    ValidatedConfig,
};
use hive_gpu::GpuSimulation;

fn config(simulation: &str, interactions: &str) -> SimulationConfig {
    let yaml = format!(
        "simulation:\n  dT: 0.004\n  boundary: Periodic\n  integrator: Langevin\n  langevinGamma: 1.0\n  barostat: CellRescale\n{simulation}particles:\n  A: {{ mass: 1.0, distribution: 1.0 }}\n{interactions}"
    );
    ValidatedConfig::try_new(parse_yaml_config(&yaml).expect("yaml"))
        .expect("valid")
        .into_inner()
}

/// Three cells per edge at the start, squeezed below that by the target pressure.
fn compressed_fluid() -> SimulationConfig {
    config(
        "  count: 256\n  threeDimensions: true\n  targetVelocity: 3.0\n  initTemperature: 1.0\n  minGridSize: 2.5\n  size: { width: 7.51, height: 7.51, depth: 7.51 }\n  initialCell: { repeat: [4, 4, 4], sites: [{ at: [0, 0, 0] }, { at: [0.5, 0.5, 0] }, { at: [0.5, 0, 0.5] }, { at: [0, 0.5, 0.5] }] }\n  targetPressure: 4.0\n  compressibility: 0.2\n  barostatTau: 0.5\n  barostatEvery: 5\n",
        "interactions:\n  lennardJones:\n    A-A: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }\n",
    )
}

fn volume(cfg: &SimulationConfig) -> f64 {
    let s = &cfg.simulation;
    s.size.volume_f64(s.three_dimensions)
}

#[test]
fn gpu_moves_the_box_like_the_cpu() {
    let cfg = compressed_fluid();
    let mut cpu = CpuSimulation::new(&cfg, 11);
    let mut gpu = GpuSimulation::new_headless(&cfg, 11).expect("GPU");
    let cells = gpu.total_cells();
    let mut previous = volume(&cfg);
    // Batches that end before, on and after a due step.
    for steps in [3, 2, 7, 13, 25, 10] {
        cpu.step(steps);
        gpu.step(steps);
        let (a, b) = (volume(cpu.config()), volume(gpu.config()));
        assert!((a - b).abs() < 2e-4 * a, "after {steps} more: {a} and {b}");
        previous = a;
    }
    assert!(previous < 0.99 * volume(&cfg), "{previous}");
    assert!(gpu.total_cells() < cells);
    assert_eq!(cpu.barostat_counts(), gpu.barostat_counts());
    assert_eq!(gpu.barostat_counts().attempted, 12);

    // Samples at the steps of a volume move belong to the box before the move.
    let (mut on_cpu, mut on_gpu) = (Vec::new(), Vec::new());
    let mut start = CpuSimulation::new(&cfg, 11);
    start.step_recording_stress(20, 5, &mut on_cpu);
    let mut start = GpuSimulation::new_headless(&cfg, 11).expect("GPU");
    start
        .step_recording_stress(20, 5, &mut on_gpu)
        .expect("series");
    assert_eq!((on_cpu.len(), on_gpu.len()), (4, 4));
    for (a, b) in on_cpu.iter().zip(&on_gpu) {
        let (a, b) = (a.mean(true), b.mean(true));
        assert!((a - b).abs() < 1e-3 * a.abs().max(1.0), "{a} and {b}");
    }

    let (cpu_snap, gpu_snap) = (cpu.snapshot(), gpu.readback_snapshot().expect("snapshot"));
    assert_eq!(gpu_snap.box_size[0], gpu.config().simulation.size.width);
    let mut by_id = vec![0; cpu_snap.len()];
    for (index, &id) in cpu_snap.orig_ids.iter().enumerate() {
        by_id[id as usize] = index;
    }
    for (index, &id) in gpu_snap.orig_ids.iter().enumerate() {
        let c = by_id[id as usize];
        let d = cpu_snap.min_image_delta(cpu_snap.positions[c], gpu_snap.positions[index]);
        let u = [0, 1, 2]
            .map(|k| cpu_snap.unwrapped_positions[c][k] - gpu_snap.unwrapped_positions[index][k]);
        for value in d.into_iter().chain(u) {
            assert!(value.abs() < 5e-3, "particle {id}: {d:?} {u:?}");
        }
    }
}

/// Without interactions nothing amplifies rounding, so hundreds of moves stay comparable.
#[test]
fn ideal_gas_volumes_agree_over_many_moves() {
    for (three_dimensions, dims) in [(false, 2.0), (true, 3.0)] {
        let cfg = config(
            &format!(
                "  count: 64\n  threeDimensions: {three_dimensions}\n  targetVelocity: {dims}\n  initTemperature: 1.0\n  minGridSize: 2.0\n  size: {{ width: 9, height: 8, depth: 7 }}\n  targetPressure: 0.2\n  compressibility: 5.0\n  barostatTau: 0.1\n  barostatEvery: 3\n"
            ),
            "",
        );
        let mut cpu = CpuSimulation::new(&cfg, 3);
        let mut gpu = GpuSimulation::new_headless(&cfg, 3).expect("GPU");
        cpu.step(600);
        gpu.step(600);
        let (a, b) = (volume(cpu.config()), volume(gpu.config()));
        assert!(
            (a - b).abs() < 1e-3 * a,
            "3D {three_dimensions}: {a} and {b}"
        );
        assert!((a - volume(&cfg)).abs() > 1e-2 * a, "the box never moved");
        assert_eq!(cpu.barostat_counts(), gpu.barostat_counts());
        let counts = gpu.barostat_counts();
        assert!(
            counts.attempted == 200 && counts.accepted > 40,
            "{counts:?}"
        );
        if !three_dimensions {
            assert_eq!(gpu.config().simulation.size.depth, 7.0);
        }
    }
}

#[test]
fn the_live_box_survives_settings_changes_and_follows_uploaded_frames() {
    let cfg = compressed_fluid();
    let mut gpu = GpuSimulation::new_headless(&cfg, 2).expect("GPU");
    let initial = gpu.readback_snapshot().expect("snapshot");
    assert!(gpu.request_snapshot_readback());
    gpu.step(60);
    let live = gpu.config().simulation.size;
    assert_ne!(live, cfg.simulation.size);
    assert_eq!(gpu.base_config().simulation.size, cfg.simulation.size);

    // A copy requested earlier belongs to the box of that moment.
    let mut early = None;
    for _ in 0..2000 {
        early = gpu.poll_snapshot_readback();
        if early.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let early = early
        .expect("asynchronous readback")
        .into_snapshot(gpu.config());
    assert_eq!(early.box_size, initial.box_size);
    assert_eq!(early.positions, initial.positions);

    let mut overrides = RuntimeOverrides::default();
    overrides.sim.target_pressure = Some(2.0);
    gpu.update_overrides(&overrides).expect("pressure");
    assert_eq!(gpu.config().simulation.size, live);
    overrides.sim.barostat = Some(BarostatMode::None);
    gpu.update_overrides(&overrides).expect("fixed volume");
    let moves = gpu.barostat_counts();
    gpu.step(40);
    assert_eq!(gpu.config().simulation.size, live);
    assert_eq!(gpu.barostat_counts(), moves);

    gpu.upload_snapshot(&initial).expect("upload");
    assert_eq!(gpu.config().simulation.size, cfg.simulation.size);
    assert_eq!(gpu.readback_snapshot().unwrap().box_size, initial.box_size);

    gpu.reload_config(&cfg, 2).expect("reload");
    assert_eq!(gpu.config().simulation.size, cfg.simulation.size);
    assert_eq!(gpu.barostat_counts().attempted, 0);
}

/// The default center of a trap is the middle of the box, which comes with the frame.
#[test]
fn a_trap_follows_the_box_of_an_uploaded_frame() {
    let yaml = |edge: f32| {
        format!(
            "simulation:\n  count: 1\n  dT: 0.01\n  boundary: Periodic\n  integrator: VelocityVerlet\n  thermostat: None\n  initTemperature: 0.0\n  minGridSize: 2.0\n  threeDimensions: true\n  size: {{ width: {edge}, height: {edge}, depth: {edge} }}\nparticles:\n  A: {{ mass: 1.0, distribution: 1.0 }}\ninteractions:\n  harmonic_trap:\n    global: {{ k: 1.0 }}\n"
        )
    };
    let read = |edge| parse_yaml_config(&yaml(edge)).expect("yaml");
    let mut frame = CpuSimulation::new(&read(8.0), 1).snapshot();
    frame.positions[0] = [4.0; 3];
    let mut gpu = GpuSimulation::new_headless(&read(12.0), 1).expect("GPU");
    gpu.upload_snapshot(&frame).expect("upload");
    gpu.step(50);
    let after = gpu.readback_snapshot().expect("snapshot");
    assert_eq!(after.box_size, [8.0; 3]);
    let still = after.positions[0].iter().all(|x| (x - 4.0).abs() < 1e-4);
    assert!(still, "{:?}", after.positions[0]);
}

/// Both ways of running, compared between a straight run and one that goes through a saved frame.
#[test]
fn a_restarted_run_continues_the_same_trajectory() {
    let cfg = compressed_fluid();
    let seed = 21;
    let mut gpu = GpuSimulation::new_headless(&cfg, seed).expect("GPU");
    let mut cpu = CpuSimulation::new(&cfg, seed);
    gpu.step(30);
    cpu.step(30);
    let (gpu_frame, cpu_frame) = (gpu.readback_snapshot().expect("snapshot"), cpu.snapshot());
    gpu.step(33);
    cpu.step(33);

    let mut again = GpuSimulation::new_headless(&cfg, 1).expect("GPU");
    again
        .restart_from_snapshot(&cfg, &gpu_frame, seed)
        .expect("restart");
    let start = again.readback_stats().expect("stats");
    assert!(start.sum_virial != 0.0, "the first sample needs a virial");
    again.step(33);
    let mut cpu_again = CpuSimulation::from_snapshot(&cfg, &cpu_frame, seed).expect("restart");
    assert_eq!(cpu_again.base_config().simulation.size, cfg.simulation.size);
    cpu_again.step(33);

    for (label, straight, restarted) in [
        (
            "gpu",
            gpu.readback_snapshot().expect("snapshot"),
            again.readback_snapshot().expect("snapshot"),
        ),
        ("cpu", cpu.snapshot(), cpu_again.snapshot()),
    ] {
        assert_eq!((restarted.step, straight.step), (63, 63), "{label}");
        assert!((restarted.sim_time - straight.sim_time).abs() < 1e-9);
        assert!((restarted.box_size[0] / straight.box_size[0] - 1.0).abs() < 1e-5);
        assert_ne!(restarted.box_size[0], cfg.simulation.size.width);
        let mut by_id = vec![0; straight.len()];
        for (index, &id) in straight.orig_ids.iter().enumerate() {
            by_id[id as usize] = index;
        }
        for (index, &id) in restarted.orig_ids.iter().enumerate() {
            let s = by_id[id as usize];
            let d = straight.min_image_delta(straight.positions[s], restarted.positions[index]);
            assert!(
                d.iter().all(|v| v.abs() < 1e-3),
                "{label} particle {id}: {d:?}"
            );
            for k in 0..3 {
                let u =
                    straight.unwrapped_positions[s][k] - restarted.unwrapped_positions[index][k];
                assert!(u.abs() < 1e-3, "{label} particle {id}: {u}");
            }
        }
    }
}
