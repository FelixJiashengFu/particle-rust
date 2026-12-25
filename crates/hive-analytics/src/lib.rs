#![cfg_attr(test, allow(clippy::too_many_lines))]

pub mod audit;
pub mod bonds;
pub mod caveats;
pub mod clustering;
pub mod comparison;
pub mod contacts;
mod deformation;
pub mod dynamics;
pub mod export;
pub mod fluid;
pub mod health;
pub mod hydrate;
pub mod landscape;
pub mod local;
pub mod materials;
pub mod mixing;
pub mod msd;
pub mod order;
pub mod pair_structure;
pub mod paired_report;
pub mod pipeline;
pub mod rdf;
pub mod replicates;
pub mod scattering;
pub mod silicon;
mod spatial;
pub mod stats;
pub mod sweep;
#[cfg(test)]
pub(crate) mod test_support;
pub mod thermo;
pub mod trajectory;
pub mod transport;
pub mod umbrella;
pub mod velocity;

pub use audit::{
    analytics_params_differ, audit_comparison, check_compatibility,
    check_within_ensemble_heterogeneity, extract_materials_metadata, extract_species_label,
    floats_differ, format_caveat_warnings, format_ensemble_caveat_warnings, format_float_list,
    format_reliability_warnings, unique_floats, ComparisonDiagnostics, CompatibilityWarning,
    MaterialsMetadata, RunMetadata,
};
pub use bonds::{
    detect_bonds, detect_bonds_mic, summarize_bonds, BondAnalysis, BondPairSummary, BondRecord,
    BondSegment,
};
pub use caveats::{summarize_caveats, CaveatsSummary, DriftCounts};
pub use clustering::{dbscan_clusters, default_cluster_radius, ClusterOptions, ClusterResult};
pub use comparison::{
    classify_observable_tier, compare_ensembles, extract_blocked_thermo_sems,
    extract_numeric_observables, ComparisonStats, ObservableComparison, ObservableTier, SemSource,
};
pub use export::{
    estimate_extended_xyz_frame_bytes, format_csv_field, read_extended_xyz,
    read_extended_xyz_frame, read_extended_xyz_frames, read_extended_xyz_frames_from_reader,
    read_extended_xyz_frames_from_reader_with_budget, read_extended_xyz_frames_with_budget,
    read_extended_xyz_from_reader, to_finite_json_value, write_bonds_csv,
    write_bonds_csv_with_header, write_clusters_csv, write_clusters_csv_with_header,
    write_density_profile_csv, write_density_profile_csv_with_header, write_extended_xyz,
    write_extended_xyz_trajectory, write_finite_json_pretty, write_materials_csv,
    write_materials_csv_with_header, write_materials_pairs_csv_with_header,
    write_mixing_frames_csv, write_mixing_frames_csv_with_header, write_mixing_frames_rows,
    write_mixing_pairs_csv, write_mixing_pairs_csv_with_header, write_mixing_pairs_rows,
    write_msd_csv, write_msd_csv_with_header, write_order_history_csv,
    write_order_history_csv_with_header, write_rdf_csv, write_rdf_csv_with_header,
    write_structure_factor_csv, write_structure_factor_csv_with_header,
    write_structure_factor_csv_with_pairs, write_summary_json, write_thermo_csv,
    write_thermo_csv_with_header, write_velocity_csv, write_velocity_histogram_csv_with_header,
    ExtendedXyzFrame, FiniteJsonSerializer, MAX_EXTXYZ_COLUMNS, MAX_TRAJECTORY_BYTES,
    MAX_TRAJECTORY_FRAMES, MAX_TRAJECTORY_TOTAL_PARTICLES,
};
pub use health::{health_warnings, FrameHealth, HealthLog, Instability, RunHealth};
pub use hydrate::{
    adapt_config_to_trajectory_frame, config_from_trajectory_frame, hydrate_trajectory,
    reconcile_config_to_snapshot, ConfigMismatchPolicy, HydratedTrajectory, OrderHydrationPolicy,
    TrajectoryHydrationOptions,
};
pub use materials::{materials_morphology, MaterialMorphology, MaterialsOptions};
pub use msd::{MsdOrigin, MsdPoint, MsdTracker};
pub use order::{
    compute_order_metrics, compute_order_metrics_with_options, compute_primary_global_order,
    OrderCutoffCache, OrderKind, OrderMetrics, OrderOptions, DEFAULT_MIN_NEIGHBORS,
    ORDER_CUTOFF_REFRESH_EVERY,
};
pub use pair_structure::{pair_rdf_shells, pair_structure_factors};
pub use paired_report::{
    aggregate_paired_caveats, format_paired_sweep_csv, format_paired_sweep_markdown, FlaggedRun,
    PairedCaveatsReport, PairedComparisonEntry, PairedComparisonSummary, PairedSweepV2Report,
    PowerDiagnostics, RunCaveatRecord, MIN_SEEDS_FOR_SIGN_TEST_POWER, PAIRED_SWEEP_SCHEMA_VERSION,
};
pub use pipeline::{
    ensemble_of, format_thermo_markdown_table, is_drift_significant, non_canonical_reason,
    AnalyticsExportBundle, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    AnalyticsParams, BundleManifest, CachedObservables, DriftSignificance, ExportCaveats,
    ManifestFileEntry, PlotBrushProvenance, RunProvenance, RunProvenanceInit,
    ScalarFilterProvenance, SelectionProvenance, SlabSliceProvenance, StartFrameProvenance,
    ANALYTICS_SCHEMA_VERSION, DEFAULT_MAX_HEAVY_PARTICLES,
};
pub use rdf::{compute_rdf, RdfResult};
pub use replicates::{
    aggregate_scalars, mean_finite, plateau_range, plateau_window_info, validate_replicates,
    PlateauWindow, ScalarAggregate, ValidatedReplicates,
};
pub use stats::{
    benjamini_hochberg_fdr, blocked_sem, density_profile, diffusion_fit, diffusion_fit_with_origin,
    ensemble_stats, holm_bonferroni, linear_fit, number_density, paired_t_ci95,
    per_species_diffusion_fits, rdf_shells, regularized_incomplete_beta, rhat_limit, series_stats,
    sign_test, split_rhat, strict_ensemble_stats, structure_factor, student_t_two_sided_p_value,
    t_critical_95, thermo_summary, typical_effective_samples, welch_satterthwaite_df,
    DensityProfile, DiffusionFit, Ensemble, EnsembleStats, RdfShells, SeriesStats, SplitRhat,
    StrictEnsembleStats, StructureFactor, ThermoSummary, MIN_EFFECTIVE_SAMPLES, MIN_RHAT_SAMPLES,
};
pub use thermo::{compute_thermo, compute_thermo_from_stats, ThermoHistory, ThermoPoint};
pub use velocity::{compute_velocity_histogram, SpeciesVelocityHistogram, VelocityHistogram};
