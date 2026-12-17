mod options_and_targets;
mod selection;
mod summary_and_parity;

use super::*;
use crate::ui::i18n::UiLang;
use hive_analytics::compute_thermo;
use hive_core::RuntimeOverrides;

pub(super) fn build_test_pipeline_bundle(
    cfg: &SimulationConfig,
    snap: &ParticleSnapshot,
    history: &ThermoHistory,
    msd: Option<&[MsdPoint]>,
    stats_discard: f64,
    msd_fit_skip: f64,
    wall_secs: Option<f64>,
) -> AnalyticsExportBundle {
    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params.stats_discard = stats_discard;
    export_cfg.params.msd_fit_skip = msd_fit_skip;
    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 42,
        preset_id: Some("01_morse_liquids".to_string()),
        config_path: None,
        dt: cfg.simulation.dt,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: cfg,
        snapshot: snap,
        thermo_history: Some(history),
        virial: Some(0.0),
        msd_history: msd,
        msd_origin_time: None,
        order_history: None,
        wall_secs,
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    })
}
