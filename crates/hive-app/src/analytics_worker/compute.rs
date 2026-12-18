use std::sync::Arc;

use hive_analytics::{
    compute_order_metrics_with_options, compute_rdf, compute_thermo, compute_velocity_histogram,
    dbscan_clusters, density_profile, number_density, pair_rdf_shells, pair_structure_factors,
    rdf_shells, structure_factor, ClusterOptions, ClusterResult, OrderOptions,
};
use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu, ParticleSnapshot, SimulationConfig};
use hive_gpu::build_particle_snapshot;

use super::types::{
    analyze_materials, AnalyticsJob, AnalyticsJobOptions, AnalyticsWorkerResult, OrderUploadResult,
    RdfBundle, TargetedFlags, HEAVY_ANALYTICS_PARTICLE_GUARD,
};

struct FullSnapshotJob {
    sim_epoch: u64,
    step: u64,
    sim_time: f64,
    stats: GpuStatsOut,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
    config: SimulationConfig,
    options: AnalyticsJobOptions,
    extra_targets: TargetedFlags,
}

pub(super) fn coalesce_jobs(existing: AnalyticsJob, incoming: AnalyticsJob) -> AnalyticsJob {
    // Newer epoch always replaces older epoch completely.
    if existing.sim_epoch() != incoming.sim_epoch() {
        return if incoming.sim_epoch() >= existing.sim_epoch() {
            incoming
        } else {
            existing
        };
    }

    match incoming {
        AnalyticsJob::FullSnapshot { .. } => coalesce_incoming_full_snapshot(existing, incoming),
        AnalyticsJob::Targeted { .. } => coalesce_incoming_targeted(existing, incoming),
    }
}

fn coalesce_incoming_full_snapshot(existing: AnalyticsJob, incoming: AnalyticsJob) -> AnalyticsJob {
    let AnalyticsJob::FullSnapshot {
        sim_epoch,
        step,
        sim_time,
        stats,
        particles,
        aux,
        config,
        options,
        extra_targets,
    } = incoming
    else {
        return incoming;
    };
    // An older FullSnapshot must never supersede a newer FullSnapshot or Targeted job.
    if step < existing.step() {
        return match existing {
            AnalyticsJob::FullSnapshot {
                sim_epoch,
                step,
                sim_time,
                stats,
                particles,
                aux,
                config,
                options,
                extra_targets: old_targets,
            } => AnalyticsJob::FullSnapshot {
                sim_epoch,
                step,
                sim_time,
                stats,
                particles,
                aux,
                config,
                options,
                extra_targets: old_targets.merge(extra_targets),
            },
            AnalyticsJob::Targeted {
                sim_epoch,
                snapshot,
                config,
                options,
                targets,
            } => AnalyticsJob::Targeted {
                sim_epoch,
                snapshot,
                config,
                options,
                targets: targets.merge(extra_targets),
            },
        };
    }
    let old_targets = match existing {
        AnalyticsJob::FullSnapshot { extra_targets, .. } => extra_targets,
        AnalyticsJob::Targeted { targets, .. } => targets,
    };
    AnalyticsJob::FullSnapshot {
        sim_epoch,
        step,
        sim_time,
        stats,
        particles,
        aux,
        config,
        options,
        extra_targets: old_targets.merge(extra_targets),
    }
}

fn coalesce_incoming_targeted(existing: AnalyticsJob, incoming: AnalyticsJob) -> AnalyticsJob {
    let AnalyticsJob::Targeted {
        sim_epoch,
        snapshot,
        config,
        options,
        targets,
    } = incoming
    else {
        return incoming;
    };
    match existing {
        // Newer Targeted job (e.g. step_once at S+1) supersedes an older queued FullSnapshot (S).
        AnalyticsJob::FullSnapshot {
            step,
            extra_targets,
            ..
        } if snapshot.step > step => AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config,
            options,
            targets: extra_targets.merge(targets),
        },
        // Targeted job at the same or older step than a queued FullSnapshot: keep the FullSnapshot
        // and fold the targeted request + updated slider options into it.
        AnalyticsJob::FullSnapshot {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            extra_targets,
            ..
        } => AnalyticsJob::FullSnapshot {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            config,
            options,
            extra_targets: extra_targets.merge(targets),
        },
        // Two targeted jobs for the same epoch: merge their target flags and keep the newer snapshot.
        AnalyticsJob::Targeted {
            snapshot: old_snap,
            config: old_cfg,
            options: old_opts,
            targets: old_targets,
            ..
        } if snapshot.step < old_snap.step => AnalyticsJob::Targeted {
            sim_epoch,
            snapshot: old_snap,
            config: old_cfg,
            options: old_opts,
            targets: old_targets.merge(targets),
        },
        AnalyticsJob::Targeted {
            targets: old_targets,
            ..
        } => AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config,
            options,
            targets: old_targets.merge(targets),
        },
    }
}

pub(crate) fn execute_job(job: AnalyticsJob) -> AnalyticsWorkerResult {
    match job {
        AnalyticsJob::FullSnapshot {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            config,
            options,
            extra_targets,
        } => execute_full_snapshot_job(FullSnapshotJob {
            sim_epoch,
            step,
            sim_time,
            stats,
            particles,
            aux,
            config,
            options,
            extra_targets,
        }),
        AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config,
            options,
            targets,
        } => execute_targeted_job(sim_epoch, &snapshot, &config, &options, targets),
    }
}

fn execute_full_snapshot_job(job: FullSnapshotJob) -> AnalyticsWorkerResult {
    let FullSnapshotJob {
        sim_epoch,
        step,
        sim_time,
        stats,
        particles,
        aux,
        config,
        options,
        extra_targets,
    } = job;
    let snap = Arc::new(build_particle_snapshot(
        particles, aux, &config, step, sim_time,
    ));
    let point = compute_thermo(&snap, &config, stats.sum_virial);
    let within_guard = snap.len() <= HEAVY_ANALYTICS_PARTICLE_GUARD;

    let effective_targets = TargetedFlags {
        velocity: options.analytics_visible || extra_targets.velocity,
        rdf: (options.analytics_visible && within_guard) || extra_targets.rdf,
        density: options.analytics_visible || extra_targets.density,
        order: (options.need_order && within_guard) || extra_targets.order,
        clusters: (options.dbscan_auto && options.analytics_visible && within_guard)
            || extra_targets.clusters,
        materials: extra_targets.materials,
    };

    let mut result = execute_targeted_job(sim_epoch, &snap, &config, &options, effective_targets);
    result.snapshot = Some(snap);
    result.thermo = Some((point, step, result.snapshot.as_ref().map_or(0, |s| s.len())));
    result
}

fn execute_targeted_job(
    sim_epoch: u64,
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    options: &AnalyticsJobOptions,
    targets: TargetedFlags,
) -> AnalyticsWorkerResult {
    let velocity_hist = targets
        .velocity
        .then(|| compute_velocity_histogram(snapshot, options.velocity_bins.max(8)));
    let rdf = targets
        .rdf
        .then(|| compute_rdf_bundle(snapshot, config, options.rdf_r_max, options.rdf_bins));
    let density = targets
        .density
        .then(|| density_profile(snapshot, options.density_axis, options.density_bins));
    let order = targets.order.then(|| {
        let cutoff = options.order_cutoff_override.or_else(|| {
            options.order_species.is_none().then(|| {
                rdf.as_ref()
                    .and_then(RdfBundle::order_cutoff)
                    .or(options.order_cutoff)
            })?
        });
        compute_order_bundle(snapshot, options, cutoff)
    });
    let clusters = targets
        .clusters
        .then(|| compute_clusters_bundle(snapshot, options));

    AnalyticsWorkerResult {
        sim_epoch,
        msd_gen: None,
        materials: targets
            .materials
            .map(|mat_opts| analyze_materials(snapshot, mat_opts)),
        snapshot: None,
        thermo: None,
        msd_point: None,
        velocity_hist,
        rdf,
        density,
        order,
        clusters,
    }
}

fn compute_rdf_bundle(
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    r_max: f32,
    bins: usize,
) -> RdfBundle {
    let rdf = compute_rdf(snap, cfg, r_max, bins);
    let rho = number_density(snap);
    let shells = rdf_shells(&rdf.r_bins, &rdf.total_gr, rho, snap.is_3d);
    let pair_shells = pair_rdf_shells(&rdf, snap, Some(cfg));
    let structure = structure_factor(&rdf.r_bins, &rdf.total_gr, rho, snap.is_3d, 140);
    let pair_structure = pair_structure_factors(&rdf, snap, Some(cfg), 140);
    RdfBundle {
        rdf,
        shells,
        pair_shells,
        structure,
        pair_structure,
    }
}

fn compute_order_bundle(
    snap: &ParticleSnapshot,
    options: &AnalyticsJobOptions,
    cutoff: Option<f32>,
) -> OrderUploadResult {
    let order = compute_order_metrics_with_options(
        snap,
        &OrderOptions {
            cutoff,
            species_filter: options.order_species.map(|idx| vec![idx as u32]),
            min_neighbors: options.order_min_neighbors.max(1),
        },
    );
    let primary_by_orig_id = order.primary_by_orig_id(snap);
    OrderUploadResult {
        order,
        orig_ids: snap.orig_ids.clone(),
        primary_by_orig_id,
        sim_time: snap.sim_time,
        is_3d: snap.is_3d,
    }
}

fn compute_clusters_bundle(
    snap: &ParticleSnapshot,
    options: &AnalyticsJobOptions,
) -> ClusterResult {
    let filter = options.dbscan_species.map(|idx| vec![idx as u32]);
    dbscan_clusters(
        snap,
        &ClusterOptions {
            species_filter: filter,
            radius: options.dbscan_radius,
            min_points: options.dbscan_min_points,
        },
    )
}
