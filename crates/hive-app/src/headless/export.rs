use anyhow::Result;
use hive_analytics::{
    compute_order_metrics, compute_rdf, compute_thermo, compute_velocity_histogram,
    dbscan_clusters, density_profile, number_density, structure_factor, AnalyticsExportConfig,
    AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables, ClusterOptions,
    ClusterResult, DensityProfile, MaterialMorphology, MaterialsOptions, OrderMetrics, RdfResult,
    RunProvenance, StructureFactor, VelocityHistogram,
};
use hive_core::{ParticleSnapshot, RuntimeOverrides, SimulationConfig};

use crate::cli::RunArgs;
use crate::config_io::LoadedConfig;
use crate::export_helpers::{
    resolve_and_save_materials_csv, save_clusters_csv, save_density_profile_csv, save_msd_csv,
    save_rdf_csv, save_structure_factor_csv, save_thermo_csv, save_velocity_csv, save_xyz,
    APP_VERSION,
};
use crate::orchestration::rdf_first_shell_cutoff;

use super::driver::HeadlessDriverOutput;

/// Snapshot observables computed once during `cmd_run` and reused across standalone CSV exports
/// and [`AnalyticsExportPipeline::build`].
#[derive(Default)]
pub(crate) struct ComputedObservables {
    pub rdf: Option<RdfResult>,
    pub order: Option<OrderMetrics>,
    pub clusters: Option<ClusterResult>,
    pub velocity_hist: Option<VelocityHistogram>,
    pub structure_factor: Option<StructureFactor>,
    pub density_profile: Option<DensityProfile>,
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
            let cutoff = rdf_first_shell_cutoff(snap, cfg, rdf.as_ref());
            compute_order_metrics(snap, cutoff)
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

        let density_profile = if args.out_density.is_some() {
            density_profile(snap, params.density_axis, params.density_bins)
        } else {
            None
        };

        Self {
            rdf,
            order,
            clusters,
            velocity_hist,
            structure_factor,
            density_profile,
        }
    }

    /// Builds a [`CachedObservables`] view for [`AnalyticsExportPipeline::build`], withholding
    /// heavy observables when `particle_count > max_heavy_particles` so oversized runs respect
    /// the pipeline's heavy-observable guard.
    pub(crate) fn as_cached(
        &self,
        step: u64,
        particle_count: usize,
        max_heavy_particles: usize,
    ) -> CachedObservables<'_> {
        let heavy_allowed = particle_count <= max_heavy_particles;
        CachedObservables {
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
            bonds: None,
        }
    }
}

/// Writes all requested standalone per-observable files (`--out-xyz`, `--out-csv`, `--out-speeds`,
/// `--out-rdf`, `--out-msd`, `--out-clusters`, `--out-sq`, `--out-density`).
pub(crate) fn write_standalone_exports(
    args: &RunArgs,
    cfg: &SimulationConfig,
    export_cfg: &AnalyticsExportConfig,
    xyz_stride: Option<u64>,
    run: &mut HeadlessDriverOutput,
    computed: &ComputedObservables,
) -> Result<()> {
    if let Some(xyz_path) = &args.out_xyz {
        if run.last_xyz_step != Some(run.final_snap.step) {
            let (ord_ref, cl_ref) = if xyz_stride.is_none() || args.xyz_include_analytics {
                (computed.order.as_ref(), computed.clusters.as_ref())
            } else {
                (None, None)
            };
            save_xyz(
                xyz_path,
                &run.final_snap,
                cfg,
                ord_ref,
                cl_ref,
                run.last_xyz_step.is_some(),
            )?;
        }
        println!("Wrote Extended XYZ: {}", xyz_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        if run.history.is_empty() {
            run.history
                .push(compute_thermo(&run.final_snap, cfg, run.final_virial));
        }
        save_thermo_csv(csv_path, &run.history, &cfg.species_names())?;
        println!("Wrote Thermodynamics CSV: {}", csv_path.display());
    }

    if let Some(speeds_path) = &args.out_speeds {
        if let Some(vh) = &computed.velocity_hist {
            save_velocity_csv(speeds_path, vh)?;
            println!("Wrote Speed Distribution CSV: {}", speeds_path.display());
        }
    }

    if let Some(rdf_path) = &args.out_rdf {
        if let Some(rdf) = &computed.rdf {
            save_rdf_csv(rdf_path, rdf)?;
            println!("Wrote RDF CSV: {}", rdf_path.display());
        }
    }

    if let Some(msd_path) = &args.out_msd {
        if run.msd.history().is_empty() {
            run.msd.sample(&run.final_snap);
        }
        save_msd_csv(msd_path, run.msd.history(), &cfg.species_names())?;
        println!("Wrote MSD CSV: {}", msd_path.display());
    }

    if let Some(clusters_path) = &args.out_clusters {
        if let Some(cl) = &computed.clusters {
            save_clusters_csv(clusters_path, cl)?;
            println!("Wrote Clusters CSV: {}", clusters_path.display());
        }
    }

    if let Some(sq_path) = &args.out_sq {
        let empty = StructureFactor {
            q: Vec::new(),
            s: Vec::new(),
            peak: None,
        };
        let sq = computed.structure_factor.as_ref().unwrap_or(&empty);
        save_structure_factor_csv(sq_path, sq)?;
        println!("Wrote Structure Factor CSV: {}", sq_path.display());
    }

    if let Some(density_path) = &args.out_density {
        let empty = DensityProfile {
            axis: export_cfg.params.density_axis,
            centers: Vec::new(),
            total: Vec::new(),
            per_species: Vec::new(),
            segregation: 0.0,
        };
        let prof = computed.density_profile.as_ref().unwrap_or(&empty);
        save_density_profile_csv(density_path, prof)?;
        println!("Wrote Density Profile CSV: {}", density_path.display());
    }

    Ok(())
}

/// Builds and writes the analytics summary JSON (`--out-json`) and/or bundle directory (`--out-dir`),
/// reusing any snapshot observables cached in `computed`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_analytics_bundle(
    args: &RunArgs,
    loaded: &LoadedConfig,
    cfg: &SimulationConfig,
    overrides: &RuntimeOverrides,
    backend_label: &str,
    export_cfg: &AnalyticsExportConfig,
    run: &HeadlessDriverOutput,
    computed: &ComputedObservables,
) -> Result<Option<MaterialMorphology>> {
    if args.out_json.is_none() && args.out_dir.is_none() {
        return Ok(None);
    }

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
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
    let cached = computed.as_cached(
        run.final_snap.step,
        run.final_snap.len(),
        export_cfg.params.max_heavy_particles,
    );
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: cfg,
        snapshot: &run.final_snap,
        thermo_history: &run.history,
        virial: run.final_virial,
        msd_history: Some(run.msd.history()),
        msd_origin_time: Some(run.msd.origin_time()),
        order_history: Some(&run.order_history),
        wall_secs: Some(run.wall_secs),
        export_config: export_cfg.clone(),
        provenance,
        cached,
        force_recompute: false,
    });

    write_bundle_outputs(&bundle, args.out_json.as_deref(), args.out_dir.as_deref())?;
    Ok(bundle.materials)
}

/// Writes standalone `--out-materials` CSV, reusing `bundle_materials` when already computed.
pub(crate) fn write_materials_export(
    args: &RunArgs,
    final_snap: &ParticleSnapshot,
    materials_opts: Option<MaterialsOptions>,
    bundle_materials: Option<MaterialMorphology>,
) -> Result<()> {
    let Some(materials_path) = &args.out_materials else {
        return Ok(());
    };
    resolve_and_save_materials_csv(
        materials_path,
        bundle_materials.as_ref(),
        final_snap,
        materials_opts,
    )?;
    println!("Wrote Materials CSV: {}", materials_path.display());
    Ok(())
}

pub(super) fn write_bundle_outputs(
    bundle: &hive_analytics::AnalyticsExportBundle,
    json: Option<&std::path::Path>,
    dir: Option<&std::path::Path>,
) -> Result<()> {
    if let Some(json_path) = json {
        bundle.write_summary_json(json_path)?;
        println!("Wrote Summary JSON: {}", json_path.display());
    }
    if let Some(out_dir) = dir {
        let manifest = bundle.write_bundle_dir(out_dir)?;
        println!(
            "Wrote Analytics Bundle ({} files): {}",
            manifest.files.len(),
            out_dir.display()
        );
    }

    Ok(())
}
