use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use hive_analytics::mixing::{mixing_snapshot, MixingFrame};
use hive_analytics::{
    materials_morphology, write_mixing_frames_csv, write_mixing_pairs_csv, MaterialMorphology,
    MaterialsOptions,
};
use hive_core::ParticleSnapshot;

use crate::analytics_worker::MixingReadout;
use crate::ui::analytics_tab::{AnalyticsCache, MixingHistoryPoint};

/// Frozen mixing data captured when opening the Studio mixing CSV save dialog.
#[derive(Debug, Clone)]
pub struct MixingExportSnapshot {
    pub history: Vec<MixingHistoryPoint>,
    pub snapshot: Option<(Arc<MixingReadout>, f32)>,
}

impl MixingExportSnapshot {
    pub fn from_cache(cache: &AnalyticsCache, fallback_cutoff: f32) -> Option<Self> {
        let history = cache.mixing_history.clone();
        let cutoff = cache
            .materials
            .as_ref()
            .map_or(fallback_cutoff, |m| m.options.cutoff);
        let snapshot = match &cache.mixing {
            Some(Ok(readout)) => Some((Arc::clone(readout), cutoff)),
            _ => None,
        };
        if history.is_empty() && snapshot.is_none() {
            None
        } else {
            Some(Self { history, snapshot })
        }
    }

    pub fn write_csv(&self, path: &Path) -> Result<()> {
        if !self.history.is_empty() {
            let cutoff = f64::from(self.history.last().map_or(0.0, |p| p.cutoff));
            let frames: Vec<MixingFrame> = self
                .history
                .iter()
                .map(MixingHistoryPoint::to_summary_frame)
                .collect();
            return write_mixing_frames_csv(path, cutoff, &frames);
        }
        if let Some((readout, cutoff)) = &self.snapshot {
            return write_mixing_pairs_csv(
                path,
                &readout.names,
                f64::from(*cutoff),
                &readout.frame,
            );
        }
        anyhow::bail!("No contact mixing data available to export")
    }
}

/// Resolves contact mixing from a precomputed value or computes it on demand from
/// `snapshot`, then writes the mixing pairs CSV to `path`.
pub fn resolve_and_save_mixing_csv(
    path: &Path,
    precomputed: Option<&MixingFrame>,
    snapshot: &ParticleSnapshot,
    options: Option<MaterialsOptions>,
) -> Result<()> {
    let opts = options
        .ok_or_else(|| anyhow::anyhow!("No particle species available for contact mixing"))?;
    let owned;
    let frame = match precomputed {
        Some(f) => f,
        None => {
            owned = mixing_snapshot(snapshot, opts.cutoff)?;
            &owned
        }
    };
    write_mixing_pairs_csv(path, &snapshot.species_names, f64::from(opts.cutoff), frame)
}

/// Resolves material morphology from a precomputed value or computes it on demand from
/// `snapshot`, then writes the materials CSV to `path`.
pub fn resolve_and_save_materials_csv(
    path: &Path,
    precomputed: Option<&MaterialMorphology>,
    snapshot: &ParticleSnapshot,
    options: Option<MaterialsOptions>,
) -> Result<()> {
    match precomputed {
        Some(morphology) => super::save_materials_csv(path, morphology),
        None => {
            let opts = options.ok_or_else(|| {
                anyhow::anyhow!("No particle species available for material morphology")
            })?;
            let morphology = materials_morphology(snapshot, opts)?;
            super::save_materials_csv(path, &morphology)
        }
    }
}
