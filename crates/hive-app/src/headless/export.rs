use std::collections::BTreeMap;

use hive_analytics::mixing::{mixing_snapshot, MixingFrame};
use hive_analytics::{
    compute_order_metrics_with_options, compute_rdf, compute_thermo, compute_velocity_histogram,
    dbscan_clusters, density_profile, number_density, pair_structure_factors, structure_factor,
    AnalyticsExportConfig, ClusterOptions, ClusterResult, DensityProfile, OrderMetrics,
    OrderOptions, RdfResult, RunProvenance, StartFrameProvenance, StructureFactor,
    VelocityHistogram, DEFAULT_MIN_NEIGHBORS,
};
use hive_core::{ParticleSnapshot, RuntimeOverrides, SimulationConfig};

use crate::cli::RunArgs;
use crate::config_io::LoadedConfig;
use crate::export_helpers::{
    save_xyz, ExportFanoutInput, ExportTargets, PrecomputedExportObservables, APP_VERSION,
};
use crate::orchestration::rdf_first_shell_cutoff;

use super::driver::HeadlessDriverOutput;
use super::outputs::Failures;

/// Snapshot observables computed once during `cmd_run` and reused across standalone CSV exports
/// and [`AnalyticsExportPipeline::build`].
#[derive(Default)]
pub(crate) struct ComputedObservables {
    pub rdf: Option<RdfResult>,
    pub order: Option<OrderMetrics>,
    pub clusters: Option<ClusterResult>,
    pub velocity_hist: Option<VelocityHistogram>,
    pub structure_factor: Option<StructureFactor>,
    pub pair_structure_factors: Option<BTreeMap<String, StructureFactor>>,
    pub density_profile: Option<DensityProfile>,
    pub mixing: Option<MixingFrame>,
}

impl ComputedObservables {
    /// Computes each snapshot observable requested by `args` at most once under `export_cfg.params`.
    pub(crate) fn compute_for_run(
        args: &RunArgs,
        cfg: &SimulationConfig,
        snap: &ParticleSnapshot,
        export_cfg: &AnalyticsExportConfig,
        xyz_stride: Option<u64>,
    ) -> Self {
        let params = &export_cfg.params;
        let need_bundle = args.out_json.is_some() || args.out_dir.is_some();
        let heavy_allowed = snap.len() <= params.max_heavy_particles;

        let need_order =
            args.out_xyz.is_some() && (xyz_stride.is_none() || args.xyz_include_analytics);
        let need_rdf = args.out_rdf.is_some()
            || args.out_sq.is_some()
            || (need_order && need_bundle && heavy_allowed);
        let need_clusters = args.out_clusters.is_some() || need_order;

        let rdf = need_rdf.then(|| compute_rdf(snap, cfg, params.rdf_r_max, params.rdf_bins));
        let order = need_order.then(|| {
            let cutoff = if params.order_species_filter.is_some() {
                None
            } else {
                rdf_first_shell_cutoff(snap, cfg, rdf.as_ref())
            };
            compute_order_metrics_with_options(
                snap,
                &OrderOptions {
                    cutoff,
                    species_filter: params.order_species_filter.clone(),
                    min_neighbors: params.order_min_neighbors.unwrap_or(DEFAULT_MIN_NEIGHBORS),
                },
            )
        });
        let cluster_opts = ClusterOptions {
            species_filter: params.dbscan_species_filter.clone(),
            radius: params.dbscan_radius,
            min_points: params.dbscan_min_points,
        };
        let clusters = need_clusters.then(|| dbscan_clusters(snap, &cluster_opts));

        let velocity_hist = args
            .out_speeds
            .is_some()
            .then(|| compute_velocity_histogram(snap, params.velocity_bins));

        let structure_factor = if args.out_sq.is_some() {
            let rho = number_density(snap);
            rdf.as_ref().and_then(|r| {
                structure_factor(&r.r_bins, &r.total_gr, rho, snap.is_3d, params.sq_q_points)
            })
        } else {
            None
        };

        let pair_structure_factors = if args.out_sq.is_some() {
            rdf.as_ref()
                .map(|r| pair_structure_factors(r, snap, Some(cfg), params.sq_q_points))
        } else {
            None
        };

        let density_profile = if args.out_density.is_some() {
            density_profile(snap, params.density_axis, params.density_bins)
        } else {
            None
        };

        let mixing = if args.out_mixing.is_some() {
            params
                .materials
                .and_then(|opts| mixing_snapshot(snap, opts.cutoff).ok())
        } else {
            None
        };

        Self {
            rdf,
            order,
            clusters,
            velocity_hist,
            structure_factor,
            pair_structure_factors,
            density_profile,
            mixing,
        }
    }

    /// Builds a [`CachedObservables`] view for [`AnalyticsExportPipeline::build`], withholding
    /// heavy observables when `particle_count > max_heavy_particles` so oversized runs respect
    /// the pipeline's heavy-observable guard.
    #[cfg(test)]
    pub(crate) fn as_cached(
        &self,
        step: u64,
        particle_count: usize,
        max_heavy_particles: usize,
    ) -> hive_analytics::CachedObservables<'_> {
        let heavy_allowed = particle_count <= max_heavy_particles;
        hive_analytics::CachedObservables {
            step: Some(step),
            velocity_hist: self.velocity_hist.as_ref(),
            density_profile: self.density_profile.as_ref(),
            rdf: heavy_allowed.then_some(self.rdf.as_ref()).flatten(),
            structure_factor: heavy_allowed
                .then_some(self.structure_factor.as_ref())
                .flatten(),
            order: heavy_allowed.then_some(self.order.as_ref()).flatten(),
            clusters: heavy_allowed.then_some(self.clusters.as_ref()).flatten(),
            materials: None,
            mixing: heavy_allowed.then_some(self.mixing.as_ref()).flatten(),
            bonds: None,
        }
    }

    pub(crate) fn as_precomputed(&self) -> PrecomputedExportObservables<'_> {
        PrecomputedExportObservables {
            velocity_hist: self.velocity_hist.as_ref(),
            rdf: self.rdf.as_ref(),
            structure_factor: self.structure_factor.as_ref(),
            pair_structure_factors: self.pair_structure_factors.as_ref(),
            density_profile: self.density_profile.as_ref(),
            order: self.order.as_ref(),
            clusters: self.clusters.as_ref(),
            mixing: self.mixing.as_ref(),
        }
    }
}

/// Writes `--out-xyz` (if requested) and delegates all shared CSV, JSON, materials, and bundle
/// directory exports to [`ExportTargets::write_all`]. A failed one does not stop the others.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_run_exports(
    args: &RunArgs,
    loaded: &LoadedConfig,
    cfg: &SimulationConfig,
    overrides: &RuntimeOverrides,
    backend_label: &str,
    export_cfg: &AnalyticsExportConfig,
    xyz_stride: Option<u64>,
    start_frame: Option<StartFrameProvenance>,
    run: &mut HeadlessDriverOutput,
    computed: &ComputedObservables,
) -> Failures {
    let mut failures = Failures::default();
    if let Some(err) = run.xyz_error.take() {
        failures.record(Err(err));
    } else if let Some(xyz_path) = &args.out_xyz {
        let mut written = Ok(());
        if run.last_xyz_step != Some(run.final_snap.step) {
            let (ord_ref, cl_ref) = if xyz_stride.is_none() || args.xyz_include_analytics {
                (computed.order.as_ref(), computed.clusters.as_ref())
            } else {
                (None, None)
            };
            written = save_xyz(
                xyz_path,
                &run.final_snap,
                cfg,
                ord_ref,
                cl_ref,
                run.last_xyz_step.is_some(),
            );
        }
        failures.finish("Extended XYZ", xyz_path, written);
    }

    if args.out_csv.is_some() && run.history.is_empty() {
        run.history
            .push(compute_thermo(&run.final_snap, cfg, run.final_virial));
    }
    if args.out_msd.is_some() && run.msd.history().is_empty() {
        run.msd.sample(&run.final_snap);
    }

    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: args.seed,
        preset_id: loaded.preset_id.clone(),
        config_path: loaded.file_path.as_ref().map(|p| p.display().to_string()),
        dt: cfg.simulation.dt,
        backend: backend_label.to_string(),
        annealing: !cfg.annealing.is_empty(),
        overrides: overrides.clone(),
        analytics_params: export_cfg.params.clone(),
    });
    provenance.start_frame = start_frame;

    failures.record(
        ExportTargets::from_run_args(args).write_all(ExportFanoutInput {
            config: cfg,
            snapshot: &run.final_snap,
            thermo_history: &run.history,
            virial: run.final_virial,
            msd_history: run.msd.history(),
            msd_origin_time: Some(run.msd.origin_time()),
            order_history: &run.order_history,
            wall_secs: Some(run.wall_secs),
            export_config: export_cfg,
            provenance,
            precomputed: computed.as_precomputed(),
        }),
    );
    failures
}
