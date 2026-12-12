use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::clustering::ClusterResult;
use crate::export::{
    write_clusters_csv_with_header, write_density_profile_csv_with_header,
    write_finite_json_pretty, write_materials_csv_with_header, write_msd_csv_with_header,
    write_order_history_csv_with_header, write_rdf_csv_with_header,
    write_structure_factor_csv_with_header, write_thermo_csv_with_header,
    write_velocity_histogram_csv_with_header,
};
use crate::materials::MaterialMorphology;
use crate::msd::MsdPoint;
use crate::order::OrderMetrics;
use crate::rdf::RdfResult;
use crate::stats::{DensityProfile, DiffusionFit, RdfShells, StructureFactor, ThermoSummary};
use crate::thermo::ThermoHistory;
use crate::velocity::VelocityHistogram;

use super::config::{
    AnalyticsExportConfig, BundleManifest, ExportCaveats, ManifestFileEntry, RunProvenance,
    ANALYTICS_SCHEMA_VERSION,
};

/// Complete, self-consistent analytics export payload produced by [`crate::pipeline::AnalyticsExportPipeline`].
pub struct AnalyticsExportBundle {
    pub thermo_history: ThermoHistory,
    pub velocity_hist: VelocityHistogram,
    pub rdf: Option<RdfResult>,
    pub rdf_shells: Option<RdfShells>,
    pub structure_factor: Option<StructureFactor>,
    pub msd_history: Vec<MsdPoint>,
    pub diffusion: Option<DiffusionFit>,
    pub order: Option<OrderMetrics>,
    pub order_history: Vec<[f64; 2]>,
    pub density_profile: Option<DensityProfile>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<MaterialMorphology>,
    pub thermo_stats: Option<ThermoSummary>,
    pub provenance: RunProvenance,
    pub caveats: ExportCaveats,
    pub export_config: AnalyticsExportConfig,
    pub summary_json: Value,
    /// Configured species names, used for per-species CSV column headers.
    pub species_names: Vec<String>,
    /// Whether the exported system is three-dimensional (selects `q6` vs `psi6` columns).
    pub is_3d: bool,
    pub(super) summary_validation_error: Option<String>,
}

struct BundleManifestWriter<'a> {
    dir: &'a Path,
    comment: Option<&'a str>,
    files: Vec<ManifestFileEntry>,
}

impl<'a> BundleManifestWriter<'a> {
    fn new(dir: &'a Path, comment: Option<&'a str>) -> Self {
        Self {
            dir,
            comment,
            files: Vec::new(),
        }
    }

    fn register_file(
        &mut self,
        dataset: &str,
        file_name: &str,
        format: &str,
        rows: Option<usize>,
        write: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()> {
        let path = self.dir.join(file_name);
        write(&path)?;
        self.files.push(ManifestFileEntry {
            dataset: dataset.to_string(),
            path: file_name.to_string(),
            format: format.to_string(),
            rows,
        });
        Ok(())
    }

    fn register_csv(
        &mut self,
        dataset: &str,
        file_name: &str,
        rows: usize,
        write: impl FnOnce(&Path, Option<&str>) -> Result<()>,
    ) -> Result<()> {
        let comment = self.comment;
        self.register_file(dataset, file_name, "csv", Some(rows), |path| {
            write(path, comment)
        })
    }
}

impl AnalyticsExportBundle {
    /// Writes `summary.json` to `path`.
    pub fn write_summary_json(&self, path: &Path) -> Result<()> {
        if let Some(ref err) = self.summary_validation_error {
            bail!("{err}");
        }
        write_finite_json_pretty(path, &self.summary_json)
    }

    /// Writes a self-contained export directory containing `manifest.json`, `summary.json`,
    /// and tabular CSV files for all available observables.
    pub fn write_bundle_dir(&self, dir: &Path) -> Result<BundleManifest> {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create export directory {}", dir.display()))?;

        let comment = self
            .export_config
            .csv_comment_headers
            .then(|| self.provenance.compact_summary());
        let mut writer = BundleManifestWriter::new(dir, comment.as_deref());

        writer.register_file("summary", "summary.json", "json", None, |path| {
            self.write_summary_json(path)
        })?;
        writer.register_csv(
            "thermodynamics",
            "thermodynamics.csv",
            self.thermo_history.len(),
            |path, hdr| {
                write_thermo_csv_with_header(path, &self.thermo_history, &self.species_names, hdr)
            },
        )?;
        writer.register_csv(
            "velocity_histogram",
            "velocity_histogram.csv",
            self.velocity_hist.bin_centers.len(),
            |path, hdr| write_velocity_histogram_csv_with_header(path, &self.velocity_hist, hdr),
        )?;
        if let Some(ref rdf) = self.rdf {
            writer.register_csv("rdf", "rdf.csv", rdf.r_bins.len(), |path, hdr| {
                write_rdf_csv_with_header(path, rdf, hdr)
            })?;
        }
        if let Some(ref sq) = self.structure_factor {
            writer.register_csv(
                "structure_factor",
                "structure_factor.csv",
                sq.q.len(),
                |path, hdr| write_structure_factor_csv_with_header(path, sq, hdr),
            )?;
        }
        writer.register_csv("msd", "msd.csv", self.msd_history.len(), |path, hdr| {
            write_msd_csv_with_header(path, &self.msd_history, hdr)
        })?;
        writer.register_csv(
            "order_history",
            "order_history.csv",
            self.order_history.len(),
            |path, hdr| {
                write_order_history_csv_with_header(path, &self.order_history, self.is_3d, hdr)
            },
        )?;
        if let Some(ref density) = self.density_profile {
            writer.register_csv(
                "density_profile",
                "density_profile.csv",
                density.centers.len(),
                |path, hdr| write_density_profile_csv_with_header(path, density, hdr),
            )?;
        }
        if let Some(ref clusters) = self.clusters {
            writer.register_csv(
                "clusters",
                "clusters.csv",
                clusters.assignments_by_orig_id.len(),
                |path, hdr| write_clusters_csv_with_header(path, clusters, hdr),
            )?;
        }
        if let Some(ref materials) = self.materials {
            let rows = materials.bins_a.len().min(materials.bins_b.len());
            writer.register_csv("materials", "materials.csv", rows, |path, hdr| {
                write_materials_csv_with_header(path, materials, hdr)
            })?;
        }

        let manifest = BundleManifest {
            schema_version: ANALYTICS_SCHEMA_VERSION.to_string(),
            provenance: self.provenance.clone(),
            caveats: self.caveats.clone(),
            files: writer.files,
        };
        write_finite_json_pretty(&dir.join("manifest.json"), &manifest)?;

        Ok(manifest)
    }
}
