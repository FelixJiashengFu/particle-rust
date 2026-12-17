use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::tests::{default_options, test_config};
use super::*;
use hive_core::{init_particles, AuxParticleGpu, GpuStatsOut, ParticleGpu, SimulationConfig};
use hive_gpu::build_particle_snapshot;

fn make_full_snapshot_job(
    sim_epoch: u64,
    step: u64,
    sim_time: f64,
    cfg: &SimulationConfig,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    extra_targets: TargetedFlags,
) -> AnalyticsJob {
    AnalyticsJob::FullSnapshot {
        sim_epoch,
        step,
        sim_time,
        stats: GpuStatsOut::default(),
        particles,
        aux,
        config: cfg.clone(),
        options: default_options(),
        extra_targets,
    }
}

fn make_targeted_job(
    sim_epoch: u64,
    step: u64,
    sim_time: f64,
    cfg: &SimulationConfig,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    targets: TargetedFlags,
) -> AnalyticsJob {
    let snapshot = Arc::new(build_particle_snapshot(particles, aux, cfg, step, sim_time));
    AnalyticsJob::Targeted {
        sim_epoch,
        snapshot,
        config: cfg.clone(),
        options: default_options(),
        targets,
    }
}

#[test]
fn coalesce_jobs_keeps_newer_targeted_over_older_full_snapshot_in_both_orders() {
    let cfg = test_config(16);
    let init = init_particles(&cfg, 7);

    let full_targets = TargetedFlags {
        materials: Some(hive_analytics::MaterialsOptions::default()),
        ..Default::default()
    };
    let targeted_flags = TargetedFlags {
        velocity: true,
        order: true,
        ..Default::default()
    };

    // Order 1: step S FullSnapshot arrives first, then step S+1 Targeted arrives.
    let full_s = make_full_snapshot_job(
        1,
        10,
        0.02,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        full_targets,
    );
    let targeted_s1 = make_targeted_job(
        1,
        11,
        0.022,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        targeted_flags,
    );
    let merged_1 = coalesce_jobs(full_s, targeted_s1);
    match merged_1 {
        AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            targets,
            ..
        } => {
            assert_eq!(sim_epoch, 1);
            assert_eq!(snapshot.step, 11);
            assert!(targets.velocity && targets.order && targets.materials.is_some());
        }
        AnalyticsJob::FullSnapshot { .. } => {
            panic!("step S FullSnapshot must not survive a newer step S+1 Targeted job");
        }
    }

    // Order 2: step S+1 Targeted arrives first, then stale step S FullSnapshot arrives.
    let targeted_s1 = make_targeted_job(
        1,
        11,
        0.022,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        targeted_flags,
    );
    let full_s = make_full_snapshot_job(
        1,
        10,
        0.02,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        full_targets,
    );
    let merged_2 = coalesce_jobs(targeted_s1, full_s);
    match merged_2 {
        AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            targets,
            ..
        } => {
            assert_eq!(sim_epoch, 1);
            assert_eq!(snapshot.step, 11);
            assert!(targets.velocity && targets.order && targets.materials.is_some());
        }
        AnalyticsJob::FullSnapshot { .. } => {
            panic!("stale step S FullSnapshot must not supersede step S+1 Targeted job");
        }
    }
}

#[test]
fn coalesce_jobs_keeps_newer_full_snapshot_over_older_full_snapshot() {
    let cfg = test_config(16);
    let init = init_particles(&cfg, 9);

    let full_new = make_full_snapshot_job(
        1,
        20,
        0.04,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        TargetedFlags {
            rdf: true,
            ..Default::default()
        },
    );
    let full_old = make_full_snapshot_job(
        1,
        15,
        0.03,
        &cfg,
        init.particles,
        init.aux,
        TargetedFlags {
            clusters: true,
            ..Default::default()
        },
    );
    let merged = coalesce_jobs(full_new, full_old);
    match merged {
        AnalyticsJob::FullSnapshot {
            step,
            extra_targets,
            ..
        } => {
            assert_eq!(step, 20);
            assert!(extra_targets.rdf && extra_targets.clusters);
        }
        AnalyticsJob::Targeted { .. } => panic!("expected FullSnapshot"),
    }
}

#[test]
fn worker_omits_msd_point_when_msd_reset_races_inflight_job_or_time_precedes_origin() {
    let cfg = test_config(24);
    let mut init = init_particles(&cfg, 5);
    let snap0 = Arc::new(build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        &cfg,
        0,
        0.0,
    ));

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let worker = AnalyticsWorker::with_executor_for_test(move |job| {
        if let AnalyticsJob::FullSnapshot { step: 10, .. } = &job {
            let _ = started_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        }
        execute_job(job)
    });

    worker.reset_for_epoch(1, 1, Arc::clone(&snap0));
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 1.0;
    }
    worker.submit(make_full_snapshot_job(
        1,
        10,
        0.10,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        TargetedFlags::default(),
    ));
    started_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("step 10 job started");

    // Reset MSD to gen=2 at t0=0.20 while step 10 (gen=1) is in flight.
    let reset_snap = Arc::new(build_particle_snapshot(
        init.particles.clone(),
        init.aux.clone(),
        &cfg,
        20,
        0.20,
    ));
    worker.reset_msd(1, 2, reset_snap);
    release_tx.send(()).unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let res10 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for step 10");
        thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(res10.thermo.as_ref().map(|t| t.1), Some(10));
    assert!(
        res10.msd_point.is_none() && res10.msd_gen.is_none(),
        "stale msd_gen < min_msd_gen must omit msd_point while preserving other observables"
    );

    // A subsequent job whose sim_time precedes the new origin_time (0.20) must also omit msd_point.
    worker.submit(make_full_snapshot_job(
        1,
        15,
        0.15,
        &cfg,
        init.particles.clone(),
        init.aux.clone(),
        TargetedFlags::default(),
    ));
    let res15 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for step 15");
        thread::sleep(Duration::from_millis(2));
    };
    assert!(
        res15.msd_point.is_none() && res15.msd_gen.is_none(),
        "snapshot.sim_time < origin_time must omit msd_point"
    );

    // A post-reset job at t=0.30 must emit msd_point tagged with msd_gen=Some(2).
    for aux in &mut init.aux {
        aux.unwrapped_local[0] += 2.0;
    }
    worker.submit(make_full_snapshot_job(
        1,
        30,
        0.30,
        &cfg,
        init.particles,
        init.aux,
        TargetedFlags::default(),
    ));
    let res30 = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for step 30");
        thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(res30.msd_gen, Some(2));
    let pt = res30.msd_point.expect("post-reset msd_point");
    assert!(
        (pt.msd - 4.0).abs() < 1e-4,
        "expected MSD 4.0, got {}",
        pt.msd
    );
}
