use std::path::PathBuf;
use std::sync::Arc;

use hive_analytics::{
    AnalyticsExportBundle, AnalyticsExportInput, AnalyticsExportPipeline, AnalyticsParams,
    CachedObservables, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::ParticleSnapshot;

use crate::export_helpers::selection::ExportSelectionContext;
use crate::export_helpers::{
    export_config_from_ui, provenance_from_studio, save_trajectory_xyz, save_xyz,
};
use crate::studio::io_worker::DialogKind;

use super::{
    simple_outcome, BundleExportContext, ExportError, ExportOutcome, ExportSnapshotSource,
    ExportSuccess, RefreshedBundleCache,
};

pub(super) fn run_xyz_export(
    kind: DialogKind,
    sim_epoch: u64,
    path: PathBuf,
    source: ExportSnapshotSource,
    selection: &ExportSelectionContext,
    include_order: bool,
    include_clusters: bool,
) -> ExportOutcome {
    let (snap, stats) = source.into_snapshot(&selection.config);
    if selection.exceeds_heavy_limit(snap.len()) {
        return simple_outcome(
            kind,
            sim_epoch,
            path,
            Err(ExportError::SelectionLimitExceeded),
        );
    }
    let within_guard = snap.len() <= DEFAULT_MAX_HEAVY_PARTICLES;
    let mut empty_selection_warning = false;
    let export_snap: Arc<ParticleSnapshot> = if selection.use_selection {
        let filtered = selection.filtered_snapshot(&snap);
        empty_selection_warning = filtered.is_empty();
        Arc::new(filtered)
    } else {
        snap
    };
    let export_order = (within_guard && include_order)
        .then(|| hive_analytics::compute_order_metrics(&export_snap, None));
    let clusters = (within_guard && include_clusters).then(|| selection.clusters(&export_snap));
    let result = save_xyz(
        &path,
        &export_snap,
        &selection.config,
        export_order.as_ref(),
        clusters.as_ref(),
        false,
    )
    .map(|()| ExportSuccess::ExportedFile)
    .map_err(|e| ExportError::Message(e.to_string()));
    ExportOutcome {
        kind,
        sim_epoch,
        path,
        empty_selection_warning,
        stats,
        refreshed_bundle: None,
        result,
    }
}

pub(super) fn run_trajectory_export(
    kind: DialogKind,
    sim_epoch: u64,
    path: PathBuf,
    mut frames: Vec<Arc<ParticleSnapshot>>,
    tip: Option<ExportSnapshotSource>,
    is_live: bool,
    selection: &ExportSelectionContext,
) -> ExportOutcome {
    let mut stats = None;
    if let Some(tip_src) = tip {
        let (tip_snap, tip_stats) = tip_src.into_snapshot(&selection.config);
        stats = tip_stats;
        let extends_history = frames.last().is_some_and(|last| {
            is_live && tip_snap.step > last.step && tip_snap.len() == last.len()
        });
        if frames.is_empty() || extends_history {
            frames.push(tip_snap);
        }
    }
    let mut empty_selection_warning = false;
    if selection.use_selection {
        let max_len = frames.iter().map(|f| f.len()).max().unwrap_or(0);
        if selection.exceeds_heavy_limit(max_len) {
            return simple_outcome(
                kind,
                sim_epoch,
                path,
                Err(ExportError::SelectionLimitExceeded),
            );
        }
        frames = frames
            .into_iter()
            .map(|frame| Arc::new(selection.filtered_snapshot(&frame)))
            .collect();
        empty_selection_warning = frames.iter().all(|f| f.is_empty());
    }
    let frame_count = frames.len();
    let result = save_trajectory_xyz(&path, &frames, &selection.config)
        .map(|()| ExportSuccess::ExportedTrajectory {
            frames: frame_count,
        })
        .map_err(|e| ExportError::Message(e.to_string()));
    ExportOutcome {
        kind,
        sim_epoch,
        path,
        empty_selection_warning,
        stats,
        refreshed_bundle: None,
        result,
    }
}

pub(super) fn run_summary_or_bundle_export(
    kind: DialogKind,
    sim_epoch: u64,
    path: PathBuf,
    source: ExportSnapshotSource,
    ctx: BundleExportContext,
) -> ExportOutcome {
    let (snap, stats) = source.into_snapshot(&ctx.selection.config);
    if ctx.selection.exceeds_heavy_limit(snap.len()) {
        return simple_outcome(
            kind,
            sim_epoch,
            path,
            Err(ExportError::SelectionLimitExceeded),
        );
    }
    let virial = stats.map_or(ctx.fallback_virial, |s| s.sum_virial);
    let bundle = build_bundle_owned(&ctx, &snap, virial);
    let empty_selection_warning = bundle
        .provenance
        .selection
        .as_ref()
        .is_some_and(|s| s.matched_particles == 0);
    let result = if kind == DialogKind::ExportJson {
        bundle
            .write_summary_json(&path)
            .map(|()| ExportSuccess::ExportedFile)
            .map_err(|e| ExportError::Message(e.to_string()))
    } else {
        bundle
            .write_bundle_dir(&path)
            .map(|manifest| ExportSuccess::ExportedBundle {
                files: manifest.files.len(),
            })
            .map_err(|e| ExportError::Message(e.to_string()))
    };
    let refreshed_bundle =
        (ctx.sim_state.is_live() && !ctx.selection.use_selection).then(|| RefreshedBundleCache {
            snapshot: Arc::clone(&snap),
            velocity_hist: bundle.velocity_hist,
            rdf: bundle.rdf,
            density_profile: bundle.density_profile,
            order: bundle.order,
            clusters: bundle.clusters,
            materials: bundle.materials,
        });
    ExportOutcome {
        kind,
        sim_epoch,
        path,
        empty_selection_warning,
        stats,
        refreshed_bundle,
        result,
    }
}

fn build_bundle_owned(
    ctx: &BundleExportContext,
    snapshot: &ParticleSnapshot,
    virial: f32,
) -> AnalyticsExportBundle {
    let mut export_config =
        export_config_from_ui(&ctx.analytics_ui, &ctx.selection.analytics_sim, false);
    export_config.params.materials_pairs = AnalyticsParams::default_materials_pairs(
        &ctx.selection.config,
        ctx.selection.analytics_sim.materials,
    );
    export_config.params = export_config.params.sanitized();
    let mut provenance = provenance_from_studio(
        &ctx.sim_state,
        &export_config,
        "gpu",
        ctx.cache.kinetic_only_pressure_through_step,
    );
    if ctx.selection.use_selection {
        let filtered_snap = ctx.selection.filtered_snapshot(snapshot);
        provenance.kinetic_only_pressure_through_step = Some(snapshot.step);
        provenance.selection = Some(
            ctx.selection
                .selection_provenance(filtered_snap.len(), snapshot.len()),
        );
        return AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &ctx.selection.config,
            snapshot: &filtered_snap,
            thermo_history: None,
            virial: None,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: true,
        });
    }
    let mut thermo = ctx.cache.thermo_history.clone();
    thermo.truncate_after_step(snapshot.step);
    if !thermo
        .latest()
        .is_some_and(|p| p.step == snapshot.step && p.time == snapshot.sim_time)
    {
        let frame_virial = if ctx.sim_state.is_live() {
            virial
        } else {
            provenance.kinetic_only_pressure_through_step = Some(snapshot.step);
            0.0
        };
        thermo.push(hive_analytics::compute_thermo(
            snapshot,
            &ctx.selection.config,
            frame_virial,
        ));
    }
    provenance.kinetic_only_pressure_through_step = provenance
        .kinetic_only_pressure_through_step
        .map(|step| step.min(snapshot.step));
    let msd = &ctx.cache.msd_history;
    let order = &ctx.cache.order_history;
    let cached = CachedObservables {
        step: ctx.cache.last_heavy_step,
        velocity_hist: ctx.cache.velocity_hist.as_ref(),
        rdf: ctx.cache.rdf.as_ref(),
        structure_factor: ctx.cache.structure.as_ref(),
        density_profile: ctx.cache.density.as_ref(),
        order: ctx.cache.order.as_ref(),
        clusters: ctx.cache.clusters.as_ref(),
        materials: ctx
            .cache
            .materials
            .as_ref()
            .filter(|m| m.step == snapshot.step),
        mixing: ctx
            .cache
            .mixing
            .as_ref()
            .filter(|f| f.step == snapshot.step),
        bonds: None,
    };
    AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &ctx.selection.config,
        snapshot,
        thermo_history: Some(&thermo),
        virial: Some(virial),
        msd_history: Some(&msd[..msd.partition_point(|pt| pt.time <= snapshot.sim_time)]),
        msd_origin_time: Some(ctx.cache.msd_origin_time),
        order_history: Some(&order[..order.partition_point(|pt| pt[0] <= snapshot.sim_time)]),
        wall_secs: None,
        export_config,
        provenance,
        cached,
        force_recompute: false,
    })
}
