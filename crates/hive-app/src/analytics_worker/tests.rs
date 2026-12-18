use std::time::{Duration, Instant};

use super::*;
use crate::ui::analytics_tab::DistributionTarget;
use hive_core::{
    init_particles, parse_yaml_config, AuxParticleGpu, GpuStatsOut, ParticleGpu, SimulationConfig,
};
use hive_gpu::build_particle_snapshot;

pub(super) fn test_config(count: u32) -> SimulationConfig {
    let yaml = format!(
        r#"
simulation:
  count: {count}
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: {{ width: 40, height: 40, depth: 40 }}
particles:
  A: {{ color: "38bdf8", radius: 1.0, distribution: 1 }}
interactions:
  lennardJones:
    A-A: {{ sigma: 2.0, epsilon: 1.0 }}
"#
    );
    parse_yaml_config(&yaml).expect("valid yaml")
}

pub(super) fn default_options() -> AnalyticsJobOptions {
    AnalyticsJobOptions {
        analytics_visible: true,
        velocity_bins: 24,
        rdf_r_max: 12.0,
        rdf_bins: 48,
        density_axis: 0,
        density_bins: 20,
        need_order: true,
        dbscan_auto: true,
        dbscan_species: None,
        dbscan_radius: 3.6,
        dbscan_min_points: 3,
        order_cutoff: None,
        order_cutoff_override: None,
        order_species: None,
        order_min_neighbors: hive_analytics::DEFAULT_MIN_NEIGHBORS,
    }
}

#[test]
fn debouncer_coalesces_drags_and_flushes_on_expiry_or_release() {
    let mut deb = DistributionDebouncer::new(Duration::from_millis(80));
    let t0 = Instant::now();
    deb.schedule(DistributionTarget::Velocity, None, t0);
    assert!(deb.has_pending());
    assert!(deb.poll_ready(t0 + Duration::from_millis(40)).is_none());

    // Another drag extends the window and merges targets.
    let t1 = t0 + Duration::from_millis(50);
    deb.schedule(DistributionTarget::Rdf, None, t1);
    assert!(deb.poll_ready(t0 + Duration::from_millis(100)).is_none());

    let ready = deb
        .poll_ready(t1 + Duration::from_millis(85))
        .expect("should flush after debounce window");
    assert!(ready.velocity && ready.rdf);
    assert!(!ready.density && !ready.order && !ready.clusters);
    assert!(!deb.has_pending());

    // Drag release flushes immediately.
    deb.schedule(DistributionTarget::Density, None, t1);
    let flushed = deb.flush_now(DistributionTarget::Density, None);
    assert!(flushed.density && !flushed.velocity && !flushed.rdf);
    assert!(!deb.has_pending());
}

#[test]
fn targeted_slider_job_only_computes_requested_distribution() {
    let cfg = test_config(64);
    let init = init_particles(&cfg, 42);
    let snap = Arc::new(build_particle_snapshot(
        init.particles,
        init.aux,
        &cfg,
        10,
        0.02,
    ));

    let worker = AnalyticsWorker::new();
    worker.reset_for_epoch(1, 1, Arc::clone(&snap));
    worker.submit(AnalyticsJob::Targeted {
        sim_epoch: 1,
        snapshot: Arc::clone(&snap),
        config: cfg.clone(),
        options: default_options(),
        targets: TargetedFlags::from_distribution(DistributionTarget::Velocity, None),
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let res = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for worker");
        thread::sleep(Duration::from_millis(2));
    };

    assert_eq!(res.sim_epoch, 1);
    assert!(res.velocity_hist.is_some());
    assert!(res.rdf.is_none(), "RDF must not run for velocity_bins drag");
    assert!(res.density.is_none());
    assert!(
        res.order.is_none(),
        "Order metrics must not run for slider drag"
    );
    assert!(
        res.clusters.is_none(),
        "DBSCAN must not run for slider drag"
    );
}

#[test]
fn worker_discards_stale_generation_and_coalesces_pending_jobs() {
    let cfg = test_config(32);
    let init = init_particles(&cfg, 7);
    let snap = Arc::new(build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        &cfg,
        0,
        0.0,
    ));

    let worker = AnalyticsWorker::new();
    // Submit stale epoch 1, then immediately bump to epoch 2.
    worker.submit(AnalyticsJob::FullSnapshot {
        sim_epoch: 1,
        step: 1,
        sim_time: 0.002,
        stats: GpuStatsOut::default(),
        particles: init.particles.clone(),
        aux: init.aux.clone(),
        config: cfg.clone(),
        options: default_options(),
        extra_targets: TargetedFlags::default(),
    });
    worker.reset_for_epoch(2, 1, Arc::clone(&snap));

    // Burst 20 jobs for epoch 2; single-slot coalescing keeps memory bounded.
    for step in 1..=20u64 {
        worker.submit(AnalyticsJob::FullSnapshot {
            sim_epoch: 2,
            step,
            sim_time: step as f64 * 0.002,
            stats: GpuStatsOut::default(),
            particles: init.particles.clone(),
            aux: init.aux.clone(),
            config: cfg.clone(),
            options: default_options(),
            extra_targets: TargetedFlags::default(),
        });
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut results = Vec::new();
    while Instant::now() < deadline {
        while let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            results.push(*r);
        }
        if !worker.is_busy() && !results.is_empty() {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }

    assert!(!results.is_empty());
    assert!(
        results.iter().all(|r| r.sim_epoch == 2),
        "stale epoch 1 results must be discarded"
    );
    let last = results.last().unwrap();
    assert_eq!(last.thermo.as_ref().map(|t| t.1), Some(20));
}

#[test]
fn large_snapshot_respects_12k_guard_for_periodic_and_slider_jobs() {
    let cfg = test_config(HEAVY_ANALYTICS_PARTICLE_GUARD as u32 + 100);
    let init = init_particles(&cfg, 11);

    let worker = AnalyticsWorker::new();
    let mut opts = default_options();
    opts.dbscan_auto = true;
    worker.submit(AnalyticsJob::FullSnapshot {
        sim_epoch: 1,
        step: 5,
        sim_time: 0.01,
        stats: GpuStatsOut::default(),
        particles: init.particles,
        aux: init.aux,
        config: cfg.clone(),
        options: opts.clone(),
        extra_targets: TargetedFlags::default(),
    });

    let deadline = Instant::now() + Duration::from_secs(10);
    let res = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for 12k+ job");
        thread::sleep(Duration::from_millis(2));
    };

    assert!(res.thermo.is_some());
    assert!(res.msd_point.is_some());
    assert!(res.velocity_hist.is_some());
    assert!(res.density.is_some());
    assert!(
        res.rdf.is_none(),
        "periodic poll above 12,000 particles must skip heavy RDF"
    );
    assert!(
        res.order.is_none(),
        "periodic poll above 12,000 particles must skip heavy order metrics"
    );
    assert!(
        res.clusters.is_none(),
        "periodic poll above 12,000 particles must skip automatic DBSCAN clusters"
    );

    // Now drag density_bins on that 12k+ cached snapshot: must only compute density,
    // never bypassing the 12,000-particle guard for order or DBSCAN.
    let snap = res.snapshot.expect("cached snapshot");
    worker.submit(AnalyticsJob::Targeted {
        sim_epoch: 1,
        snapshot: Arc::clone(&snap),
        config: cfg.clone(),
        options: opts.clone(),
        targets: TargetedFlags::from_distribution(DistributionTarget::Density, None),
    });
    let res2 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(2));
    };
    assert!(res2.density.is_some());
    assert!(res2.velocity_hist.is_none());
    assert!(res2.rdf.is_none());
    assert!(res2.order.is_none());
    assert!(res2.clusters.is_none());

    // Explicit manual Calculate (Targeted with clusters: true) must still run above 12k.
    worker.submit(AnalyticsJob::Targeted {
        sim_epoch: 1,
        snapshot: snap,
        config: cfg,
        options: opts,
        targets: TargetedFlags {
            clusters: true,
            ..Default::default()
        },
    });
    let res3 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for targeted 12k+ DBSCAN job"
        );
        thread::sleep(Duration::from_millis(2));
    };
    assert!(
        res3.clusters.is_some(),
        "explicit targeted clusters request must still run above 12,000 particles"
    );
}

#[test]
fn worker_isolates_job_panic_and_keeps_msd_reference_for_subsequent_jobs() {
    let cfg = test_config(32);
    let mut init = init_particles(&cfg, 99);
    let snap = Arc::new(build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        &cfg,
        10,
        0.02,
    ));

    let mut panicked_once = false;
    let worker = AnalyticsWorker::with_executor_for_test(move |job| {
        if !panicked_once {
            panicked_once = true;
            panic!("synthetic analytics panic");
        }
        execute_job(job)
    });

    worker.reset_for_epoch(1, 1, Arc::clone(&snap));
    worker.submit(AnalyticsJob::Targeted {
        sim_epoch: 1,
        snapshot: Arc::clone(&snap),
        config: cfg.clone(),
        options: default_options(),
        targets: TargetedFlags {
            materials: Some(hive_analytics::MaterialsOptions::default()),
            ..Default::default()
        },
    });

    let deadline = Instant::now() + Duration::from_secs(5);
    let fault = loop {
        match worker.try_recv() {
            AnalyticsWorkerPoll::JobPanicked(fault) => break fault,
            AnalyticsWorkerPoll::Empty => {
                assert!(Instant::now() < deadline, "timed out waiting for fault");
                thread::sleep(Duration::from_millis(2));
            }
            other => panic!("expected JobPanicked, got {other:?}"),
        }
    };
    assert_eq!(fault.sim_epoch, 1);
    assert_eq!(fault.panic_summary, "synthetic analytics panic");
    assert!(fault.materials_requested);
    assert!(
        !worker.is_busy(),
        "RAII busy guard must clear busy flag immediately after a caught panic"
    );
    assert!(!worker.is_disconnected());

    // A later frame with a known displacement must still use the pre-panic reference.
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 2.0;
    }
    worker.submit(AnalyticsJob::FullSnapshot {
        sim_epoch: 1,
        step: 12,
        sim_time: 0.024,
        stats: GpuStatsOut::default(),
        particles: init.particles,
        aux: init.aux,
        config: cfg,
        options: default_options(),
        extra_targets: TargetedFlags::default(),
    });

    let res = loop {
        match worker.try_recv() {
            AnalyticsWorkerPoll::Result(res) => break *res,
            AnalyticsWorkerPoll::Empty => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for recovery job"
                );
                thread::sleep(Duration::from_millis(2));
            }
            other => panic!("expected Result after recovery, got {other:?}"),
        }
    };
    assert_eq!(res.sim_epoch, 1);
    assert!(res.thermo.is_some());
    assert!((res.msd_point.unwrap().msd - 4.0).abs() < 1e-5);
    assert!(!worker.is_busy());
}

#[test]
fn disconnected_worker_reports_not_busy_and_disconnected_poll() {
    let worker = AnalyticsWorker::disconnected_for_test();
    assert!(worker.is_disconnected());
    assert!(
        !worker.is_busy(),
        "disconnected worker must never report busy"
    );
    assert!(matches!(
        worker.try_recv(),
        AnalyticsWorkerPoll::Disconnected
    ));
}

#[test]
fn worker_preserves_msd_reference_across_particle_spawn_in_same_epoch() {
    let cfg = test_config(96);
    let mut init = init_particles(&cfg, 123);
    let snap0 = Arc::new(build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        &cfg,
        0,
        0.0,
    ));

    let worker = AnalyticsWorker::new();
    worker.reset_for_epoch(1, 1, Arc::clone(&snap0));

    // Frame 1: all 96 original particles displace by +1.0 along X (MSD = 1.0).
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 1.0;
    }
    worker.submit(AnalyticsJob::FullSnapshot {
        sim_epoch: 1,
        step: 10,
        sim_time: 0.02,
        stats: GpuStatsOut::default(),
        particles: init.particles.clone(),
        aux: init.aux.clone(),
        config: cfg.clone(),
        options: default_options(),
        extra_targets: TargetedFlags::default(),
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let res1 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for frame 1");
        thread::sleep(Duration::from_millis(2));
    };
    let msd1 = res1.msd_point.expect("msd point 1").msd;
    assert!((msd1 - 1.0).abs() < 1e-5, "expected MSD 1.0, got {msd1}");

    // Frame 2: spawn a new particle (orig_id = 96) and displace original particles by another +1.0 (total +2.0 => MSD = 4.0).
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 1.0;
    }
    init.particles.push(ParticleGpu {
        pos_radius: [5.0, 5.0, 5.0, 1.0],
        vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
        force_pot: [0.0; 4],
        meta: [0, 96, u32::MAX, 0],
    });
    init.aux.push(AuxParticleGpu {
        unwrapped_local: [5.0, 5.0, 5.0, 0.0],
    });
    worker.submit(AnalyticsJob::FullSnapshot {
        sim_epoch: 1,
        step: 20,
        sim_time: 0.04,
        stats: GpuStatsOut::default(),
        particles: init.particles,
        aux: init.aux,
        config: cfg,
        options: default_options(),
        extra_targets: TargetedFlags::default(),
    });
    let res2 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for frame 2");
        thread::sleep(Duration::from_millis(2));
    };
    let msd2 = res2.msd_point.expect("msd point 2").msd;
    assert!(
        (msd2 - 4.0).abs() < 1e-5,
        "spawning a particle in the same epoch must preserve MSD origin (expected 4.0, got {msd2})"
    );
}
