//! Unified analytics export pipeline shared between GUI and headless CLI.

mod bundle;
mod compute;
mod config;
mod guard;
mod heavy;
mod manifest;
mod markdown;
mod start_frame;
mod summary;
mod summary_types;

pub use crate::caveats::{is_drift_significant, DriftSignificance};
pub use bundle::AnalyticsExportBundle;
pub use compute::AnalyticsExportPipeline;
pub use config::{
    ensemble_of, non_canonical_reason, AnalyticsExportConfig, AnalyticsExportInput,
    AnalyticsParams, BundleManifest, CachedObservables, ExportCaveats, ManifestFileEntry,
    PlotBrushProvenance, RunProvenance, RunProvenanceInit, ScalarFilterProvenance,
    SelectionProvenance, SlabSliceProvenance, ANALYTICS_SCHEMA_VERSION,
    DEFAULT_MAX_HEAVY_PARTICLES,
};
pub use markdown::format_thermo_markdown_table;
pub use start_frame::StartFrameProvenance;

pub(super) fn reconcile_order_history(
    input_history: Option<&[[f64; 2]]>,
    order: Option<&crate::order::OrderMetrics>,
    sim_time: f64,
    is_3d: bool,
) -> Vec<[f64; 2]> {
    let mut order_history: Vec<[f64; 2]> = input_history.map(|h| h.to_vec()).unwrap_or_default();
    if let Some(ord) = order {
        let primary = if is_3d {
            ord.q6_global as f64
        } else {
            ord.psi6_global as f64
        };
        if primary.is_finite() {
            match order_history.last_mut() {
                Some(last) if (sim_time - last[0]).abs() <= 1e-12 => {
                    *last = [sim_time, primary];
                }
                Some(last) if sim_time <= last[0] + 1e-12 => {}
                _ => {
                    order_history.push([sim_time, primary]);
                }
            }
        }
    }
    order_history
}

#[cfg(test)]
mod tests;
