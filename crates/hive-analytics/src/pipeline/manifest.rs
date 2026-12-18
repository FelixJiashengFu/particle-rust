use serde::{Deserialize, Serialize};

use super::config::{ExportCaveats, RunProvenance};

/// Entry describing a single file written by [`super::AnalyticsExportBundle::write_bundle_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFileEntry {
    pub dataset: String,
    pub path: String,
    pub format: String,
    pub rows: Option<usize>,
}

/// Versioned manifest written as `manifest.json` in bundle export mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: String,
    pub provenance: RunProvenance,
    pub caveats: ExportCaveats,
    pub files: Vec<ManifestFileEntry>,
}
