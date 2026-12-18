//! Owned, thread-safe snapshot of Studio analytics state and cache for background
//! JSON and bundle exports.
use std::path::PathBuf;

use hive_core::RuntimeOverrides;

use super::*;
use crate::export_helpers::selection::SelectionSnapshot;

/// Immutable owned inputs captured on the UI thread before building an analytics bundle
/// on the background export worker.
#[derive(Debug, Clone)]
pub struct StudioBundleSnapshot {
    pub selection: SelectionSnapshot,
    pub analytics_ui: AnalyticsUiState,
    pub is_live: bool,
    pub seed: u64,
    pub active_preset_id: Option<String>,
    pub active_file_path: Option<PathBuf>,
    pub annealing_enabled: bool,
    pub overrides: RuntimeOverrides,
    pub kinetic_only_pressure_through_step: Option<u64>,
    pub thermo_history: ThermoHistory,
    pub msd_history: Vec<MsdPoint>,
    pub msd_origin_time: f64,
    pub order_history: Vec<[f64; 2]>,
    pub last_heavy_step: Option<u64>,
    pub velocity_hist: Option<VelocityHistogram>,
    pub rdf: Option<RdfResult>,
    pub structure: Option<StructureFactor>,
    pub density: Option<DensityProfile>,
    pub order: Option<OrderMetrics>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<MaterialMorphology>,
    pub mixing: Option<hive_analytics::mixing::MixingFrame>,
}

impl StudioBundleSnapshot {
    pub fn capture(state: &StudioState, cache: &AnalyticsCache) -> Self {
        Self {
            selection: SelectionSnapshot::from_state(state),
            analytics_ui: state.analytics.clone(),
            is_live: state.sim.is_live(),
            seed: state.sim.seed,
            active_preset_id: state.sim.active_preset_id.clone(),
            active_file_path: state.sim.active_file_path.clone(),
            annealing_enabled: state.sim.annealing_enabled,
            overrides: state.sim.overrides().clone(),
            kinetic_only_pressure_through_step: cache.kinetic_only_pressure_through_step,
            thermo_history: cache.thermo_history.clone(),
            msd_history: cache.msd_tracker.history().to_vec(),
            msd_origin_time: cache.msd_tracker.origin_time(),
            order_history: cache.order_history.clone(),
            last_heavy_step: cache.last_heavy_step,
            velocity_hist: cache.velocity_hist.clone(),
            rdf: cache.rdf.clone(),
            structure: cache.structure.clone(),
            density: cache.density.clone(),
            order: cache.order.clone(),
            clusters: cache.clusters.clone(),
            materials: cache.materials.clone(),
            mixing: cache
                .mixing
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .map(|r| r.frame.clone()),
        }
    }

    fn provenance(&self, export_config: &AnalyticsExportConfig, backend: &str) -> RunProvenance {
        let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
            app_version: APP_VERSION.to_string(),
            seed: self.seed,
            preset_id: self.active_preset_id.clone(),
            config_path: self
                .active_file_path
                .as_ref()
                .map(|p| p.display().to_string()),
            dt: self.selection.config.simulation.dt,
            backend: backend.to_string(),
            annealing: self.annealing_enabled,
            overrides: self.overrides.clone(),
            analytics_params: export_config.params.clone(),
        });
        provenance.kinetic_only_pressure_through_step = self.kinetic_only_pressure_through_step;
        provenance
    }
}

/// Builds a complete [`AnalyticsExportBundle`] from an owned [`StudioBundleSnapshot`]
/// without requiring access to the UI-thread `StudioState` or `AnalyticsCache`.
pub fn build_studio_export_bundle_from_snapshot(
    input: &StudioBundleSnapshot,
    snapshot: &ParticleSnapshot,
    virial: f32,
    backend: &str,
    include_curves: bool,
) -> AnalyticsExportBundle {
    let mut export_config = export_config_from_ui(
        &input.analytics_ui,
        &input.selection.analytics_sim,
        include_curves,
    );
    export_config.params.materials_pairs = AnalyticsParams::default_materials_pairs(
        &input.selection.config,
        input.selection.analytics_sim.materials,
    );
    export_config.params = export_config.params.sanitized();
    let mut provenance = input.provenance(&export_config, backend);
    if input.selection.use_active_selection {
        let filtered_snap = input.selection.filtered_snapshot(snapshot);
        // The cached series and interaction virial describe the entire system.
        // A changing selection has no corresponding fixed-particle MSD history.
        provenance.kinetic_only_pressure_through_step = Some(snapshot.step);
        provenance.selection = Some(
            input
                .selection
                .provenance(filtered_snap.len(), snapshot.len()),
        );
        return AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &input.selection.config,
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
    // Export through the displayed frame, without altering the replay timeline.
    let mut thermo = input.thermo_history.clone();
    thermo.truncate_after_step(snapshot.step);
    if !thermo
        .latest()
        .is_some_and(|p| p.step == snapshot.step && p.time == snapshot.sim_time)
    {
        let frame_virial = if input.is_live {
            virial
        } else {
            provenance.kinetic_only_pressure_through_step = Some(snapshot.step);
            0.0
        };
        thermo.push(hive_analytics::compute_thermo(
            snapshot,
            &input.selection.config,
            frame_virial,
        ));
    }
    provenance.kinetic_only_pressure_through_step = provenance
        .kinetic_only_pressure_through_step
        .map(|step| step.min(snapshot.step));
    let msd = &input.msd_history;
    let order = &input.order_history;
    let cached = CachedObservables {
        step: input.last_heavy_step,
        velocity_hist: input.velocity_hist.as_ref(),
        rdf: input.rdf.as_ref(),
        structure_factor: input.structure.as_ref(),
        density_profile: input.density.as_ref(),
        order: input.order.as_ref(),
        clusters: input.clusters.as_ref(),
        materials: input.materials.as_ref().filter(|m| m.step == snapshot.step),
        mixing: input.mixing.as_ref().filter(|f| f.step == snapshot.step),
        bonds: None,
    };
    AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &input.selection.config,
        snapshot,
        thermo_history: Some(&thermo),
        virial: Some(virial),
        msd_history: Some(&msd[..msd.partition_point(|pt| pt.time <= snapshot.sim_time)]),
        msd_origin_time: Some(input.msd_origin_time),
        order_history: Some(&order[..order.partition_point(|pt| pt[0] <= snapshot.sim_time)]),
        wall_secs: None,
        export_config,
        provenance,
        cached,
        force_recompute: false,
    })
}
