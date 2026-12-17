//! Unified analytics export pipeline shared between GUI and headless CLI.

mod bundle;
mod compute;
mod config;
mod guard;
mod markdown;
mod summary;

pub use bundle::AnalyticsExportBundle;
pub use compute::AnalyticsExportPipeline;
pub use config::{
    ensemble_of, is_drift_significant, non_canonical_reason, AnalyticsExportConfig,
    AnalyticsExportInput, AnalyticsParams, BundleManifest, CachedObservables, DriftSignificance,
    ExportCaveats, ManifestFileEntry, PlotBrushProvenance, RunProvenance, RunProvenanceInit,
    ScalarFilterProvenance, SelectionProvenance, SlabSliceProvenance, ANALYTICS_SCHEMA_VERSION,
    DEFAULT_MAX_HEAVY_PARTICLES,
};
pub use markdown::format_thermo_markdown_table;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bonds::summarize_bonds;
    use crate::clustering::{dbscan_clusters, ClusterOptions};
    use crate::materials::{materials_morphology, MaterialsOptions};
    use crate::order::compute_order_metrics;
    use crate::rdf::compute_rdf;
    use crate::thermo::{compute_thermo, ThermoHistory};
    use hive_core::{
        builtin_presets, parse_yaml_config, CpuSimulation, ParticleSnapshot, RuntimeOverrides,
        SimulationConfig,
    };

    fn make_test_fixture() -> (SimulationConfig, ParticleSnapshot, ThermoHistory, f32) {
        let preset = &builtin_presets()[0];
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        cfg.simulation.count = 32;
        let mut sim = CpuSimulation::new(&cfg, 42);
        let mut history = ThermoHistory::new(32);
        for i in 0..6 {
            if i > 0 {
                sim.step(3);
            }
            let snap = sim.snapshot();
            history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        }
        let snap = sim.snapshot();
        let virial = sim.stats().sum_virial;
        (cfg, snap, history, virial)
    }

    fn make_provenance(cfg: &SimulationConfig, params: &AnalyticsParams) -> RunProvenance {
        RunProvenance::new(RunProvenanceInit {
            app_version: "0.6.0".to_string(),
            seed: 42,
            preset_id: Some("test_preset".to_string()),
            config_path: None,
            dt: cfg.simulation.dt,
            backend: "cpu".to_string(),
            annealing: false,
            overrides: RuntimeOverrides::default(),
            analytics_params: params.clone(),
        })
    }

    #[test]
    fn fresh_cache_reuses_heavy_observables_even_above_particle_guard() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let mat_opts = export_cfg.params.materials.expect("default materials");

        // Build sentinel cached values with unmistakable fields so we can prove reuse.
        let mut cached_rdf = compute_rdf(&snap, &cfg, export_cfg.params.rdf_r_max, 12);
        cached_rdf.total_gr[0] = 999.25;
        let mut cached_order = compute_order_metrics(&snap, None);
        cached_order.psi6_global = 0.777;
        let mut cached_clusters = dbscan_clusters(
            &snap,
            &ClusterOptions {
                species_filter: None,
                radius: export_cfg.params.dbscan_radius,
                min_points: export_cfg.params.dbscan_min_points,
            },
        );
        cached_clusters.num_clusters = 1234;
        let mut cached_materials = materials_morphology(&snap, mat_opts).expect("materials");
        cached_materials.pair_count = 98765;
        let mut cached_bonds = summarize_bonds(&snap, &cfg);
        cached_bonds.total_bonds = 54321;

        // Set particle guard smaller than snap.len() to prove cache hits bypass recomputation.
        export_cfg.params.max_heavy_particles = 4;
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: Some(0.1),
            export_config: export_cfg,
            provenance,
            cached: CachedObservables {
                step: Some(snap.step),
                velocity_hist: None,
                rdf: Some(&cached_rdf),
                structure_factor: None,
                density_profile: None,
                order: Some(&cached_order),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                bonds: Some(&cached_bonds),
            },
            force_recompute: false,
        });

        assert_eq!(bundle.rdf.as_ref().unwrap().total_gr[0], 999.25);
        assert_eq!(bundle.order.as_ref().unwrap().psi6_global, 0.777);
        assert_eq!(bundle.clusters.as_ref().unwrap().num_clusters, 1234);
        assert_eq!(bundle.bonds.as_ref().unwrap().total_bonds, 54321);
        assert_eq!(bundle.materials.as_ref().unwrap().pair_count, 98765);
        assert!(bundle.caveats.omitted_observables.is_empty());
        assert!(bundle.caveats.omitted_reason.is_none());
    }

    #[test]
    fn stale_cache_and_mismatched_materials_options_recompute() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let mat_opts = export_cfg.params.materials.expect("default materials");

        let mut cached_clusters = dbscan_clusters(
            &snap,
            &ClusterOptions {
                species_filter: None,
                radius: export_cfg.params.dbscan_radius,
                min_points: export_cfg.params.dbscan_min_points,
            },
        );
        cached_clusters.num_clusters = 1234;
        let mut cached_materials = materials_morphology(&snap, mat_opts).expect("materials");
        cached_materials.pair_count = 98765;

        // 1. Stale step triggers recomputation of both clusters and materials.
        let provenance = make_provenance(&cfg, &export_cfg.params);
        let stale_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: export_cfg.clone(),
            provenance: provenance.clone(),
            cached: CachedObservables {
                step: Some(snap.step.saturating_add(1)),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                ..Default::default()
            },
            force_recompute: false,
        });
        assert_ne!(stale_bundle.clusters.as_ref().unwrap().num_clusters, 1234);
        assert_ne!(stale_bundle.materials.as_ref().unwrap().pair_count, 98765);

        // Per-observable steps must agree even when the shared cache step is fresh.
        cached_materials.step = snap.step.saturating_add(1);
        let stale_material_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: export_cfg.clone(),
            provenance: provenance.clone(),
            cached: CachedObservables {
                step: Some(snap.step),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                ..Default::default()
            },
            force_recompute: false,
        });
        assert_eq!(
            stale_material_bundle
                .clusters
                .as_ref()
                .unwrap()
                .num_clusters,
            1234
        );
        assert_ne!(
            stale_material_bundle.materials.as_ref().unwrap().pair_count,
            98765
        );

        cached_materials.step = snap.step;

        // 2. Fresh step with different materials options recomputes materials only.
        let mut alt_cfg = export_cfg;
        let mut alt_mat = mat_opts;
        alt_mat.bins = 12;
        alt_cfg.params.materials = Some(alt_mat);
        let alt_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: alt_cfg,
            provenance,
            cached: CachedObservables {
                step: Some(snap.step),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                ..Default::default()
            },
            force_recompute: false,
        });
        assert_eq!(alt_bundle.clusters.as_ref().unwrap().num_clusters, 1234);
        assert_eq!(alt_bundle.materials.as_ref().unwrap().options.bins, 12);
        assert_ne!(alt_bundle.materials.as_ref().unwrap().pair_count, 98765);
    }

    #[test]
    fn particle_guard_omits_all_heavy_observables_including_materials() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
        export_cfg.params.max_heavy_particles = 4;
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: export_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        assert!(bundle.rdf.is_none());
        assert!(bundle.structure_factor.is_none());
        assert!(bundle.order.is_none());
        assert!(bundle.clusters.is_none());
        assert!(bundle.bonds.is_none());
        assert!(bundle.materials.is_none());
        assert!(bundle.materials_pairs.is_empty());
        assert!(bundle.density_profile.is_some());
        assert_eq!(
            bundle.caveats.omitted_observables,
            vec![
                "rdf",
                "structure_factor",
                "order_metrics",
                "clusters",
                "bonds",
                "materials_morphology",
                "materials_pairs"
            ]
        );
        assert!(bundle
            .caveats
            .omitted_reason
            .as_deref()
            .is_some_and(|r| r.contains("max_heavy_particles")));
        assert!(bundle.summary_json.get("materials").is_none());
    }

    #[test]
    fn materials_integration_writes_csv_manifest_and_handles_invalid_selection_as_caveat() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
        export_cfg.include_curves = true;
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: Some(0.2),
            export_config: export_cfg.clone(),
            provenance: provenance.clone(),
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        assert!(bundle.materials.is_some());
        assert!(bundle.summary_json["materials"]["count_a"].is_number());
        assert!(bundle.summary_json["curves"]["materials"]["bins_a"].is_array());

        let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
        let dir = _tmp_dir_1.path().to_path_buf();
        let manifest = bundle.write_bundle_dir(&dir).expect("write bundle");
        assert!(dir.join("materials.csv").exists());
        assert!(manifest
            .files
            .iter()
            .any(|f| f.dataset == "materials" && f.path == "materials.csv"));

        // Invalid species selection records a caveat without aborting the bundle.
        let mut bad_cfg = export_cfg;
        bad_cfg.params.materials = Some(MaterialsOptions {
            species_a: 0,
            species_b: 99,
            ..Default::default()
        });
        let bad_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: bad_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });
        assert!(bad_bundle.materials.is_none());
        assert!(bad_bundle
            .caveats
            .omitted_observables
            .contains(&"materials_morphology".to_string()));
        assert!(bad_bundle
            .caveats
            .omitted_reason
            .as_deref()
            .is_some_and(|r| r.contains("materials_morphology")));
    }

    #[test]
    fn typed_summary_validation_rejects_non_finite_floats() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: Some(&history),
            virial: Some(virial),
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: Some(f64::NAN),
            export_config: export_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
        let path = _tmp_dir_2.path().join(format!(
            "hive_pipeline_nan_summary_{}.json",
            std::process::id()
        ));
        let err = bundle
            .write_summary_json(&path)
            .expect_err("NaN wall_seconds must fail validation");
        assert!(err.to_string().contains("wall_seconds"));
    }

    #[test]
    fn subset_scope_isolates_full_system_histories_virial_and_records_caveats() {
        let (cfg, snap, history, _virial) = make_test_fixture();
        let subset_snap = snap.filter_by_indices(&[0, 1, 2, 3, 4, 5]);
        let export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let mut provenance = make_provenance(&cfg, &export_cfg.params);
        provenance.selection = Some(SelectionProvenance {
            scope: "active_selection".to_string(),
            matched_particles: subset_snap.len(),
            total_particles: snap.len(),
            visible_species: None,
            scalar_filter: None,
            hide_cluster_noise: None,
            isolate_cluster_id: None,
            slab_slices: None,
            plot_brush: None,
        });

        let msd_pts: Vec<crate::msd::MsdPoint> = (0..6)
            .map(|i| crate::msd::MsdPoint {
                time: i as f64 * 0.1,
                msd: i as f32 * 0.25,
                diffusion_coeff: 0.1,
                per_species_msd: vec![i as f32 * 0.25],
                per_species_diffusion: vec![0.1],
            })
            .collect();
        let order_hist: Vec<[f64; 2]> = (0..6).map(|i| [i as f64 * 0.1, 0.8]).collect();

        // Even if full-system histories and a large virial are accidentally supplied,
        // subset scope must isolate them and record caveats.
        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &subset_snap,
            thermo_history: Some(&history),
            virial: Some(500.0),
            msd_history: Some(&msd_pts),
            msd_origin_time: Some(0.0),
            order_history: Some(&order_hist),
            wall_secs: None,
            export_config: export_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        let expected_thermo = compute_thermo(&subset_snap, &cfg, 0.0);
        assert_eq!(bundle.thermo_history.len(), 1);
        assert_eq!(bundle.thermo_history.latest(), Some(&expected_thermo));
        assert!(bundle.thermo_stats.is_none());
        assert!(bundle.msd_history.is_empty());
        assert!(bundle.diffusion.is_none());
        assert!(bundle.per_species_diffusion.is_empty());
        assert!(bundle.order_history.len() <= 1);
        assert!(bundle.summary_json["order_history"]["stats"].is_null());
        assert_eq!(
            bundle.provenance.kinetic_only_pressure_through_step,
            Some(subset_snap.step)
        );
        for omitted in [
            "thermo_stats",
            "diffusion",
            "per_species_diffusion",
            "order_stats",
        ] {
            assert!(
                bundle
                    .caveats
                    .omitted_observables
                    .iter()
                    .any(|o| o == omitted),
                "expected {omitted} in caveats.omitted_observables: {:?}",
                bundle.caveats.omitted_observables
            );
        }
        let reason = bundle
            .caveats
            .omitted_reason
            .as_deref()
            .expect("subset omitted_reason");
        assert!(reason.contains("subset"));
        assert!(reason.contains("kinetic-only"));
    }
}
