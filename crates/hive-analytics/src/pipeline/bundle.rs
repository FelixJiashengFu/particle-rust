use crate::bonds::BondAnalysis;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::clustering::ClusterResult;
use crate::export::{
    write_bonds_csv_with_header, write_clusters_csv_with_header,
    write_density_profile_csv_with_header, write_finite_json_pretty,
    write_materials_pairs_csv_with_header, write_mixing_pairs_csv_with_header,
    write_msd_csv_with_header, write_order_history_csv_with_header, write_rdf_csv_with_header,
    write_structure_factor_csv_with_header, write_thermo_csv_with_header,
    write_velocity_histogram_csv_with_header,
};
use crate::materials::MaterialMorphology;
use crate::mixing::MixingFrame;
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

/// Complete, self-consistent analytics export payload produced by [`super::AnalyticsExportPipeline`].
pub struct AnalyticsExportBundle {
    pub thermo_history: ThermoHistory,
    pub velocity_hist: VelocityHistogram,
    pub rdf: Option<RdfResult>,
    pub rdf_shells: Option<RdfShells>,
    pub pair_rdf_shells: BTreeMap<String, RdfShells>,
    pub structure_factor: Option<StructureFactor>,
    pub pair_structure_factors: BTreeMap<String, StructureFactor>,
    pub msd_history: Vec<MsdPoint>,
    pub diffusion: Option<DiffusionFit>,
    pub per_species_diffusion: BTreeMap<String, DiffusionFit>,
    pub order: Option<OrderMetrics>,
    pub order_history: Vec<[f64; 2]>,
    pub density_profile: Option<DensityProfile>,
    pub clusters: Option<ClusterResult>,
    pub bonds: Option<BondAnalysis>,
    pub materials: Option<MaterialMorphology>,
    pub materials_pairs: Vec<MaterialMorphology>,
    pub mixing: Option<MixingFrame>,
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

impl AnalyticsExportBundle {
    /// Writes `summary.json` to `path`.
    pub fn write_summary_json(&self, path: &Path) -> Result<()> {
        if let Some(ref err) = self.summary_validation_error {
            bail!("{err}");
        }
        write_finite_json_pretty(path, &self.summary_json)
    }

    fn write_csv_dataset(
        files: &mut Vec<ManifestFileEntry>,
        dir: &Path,
        dataset: &str,
        filename: &str,
        rows: usize,
        write: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()> {
        write(&dir.join(filename))?;
        files.push(ManifestFileEntry {
            dataset: dataset.to_string(),
            path: filename.to_string(),
            format: "csv".to_string(),
            rows: Some(rows),
        });
        Ok(())
    }

    fn write_materials_bundle_csv(
        &self,
        dir: &Path,
        comment_ref: Option<&str>,
        files: &mut Vec<ManifestFileEntry>,
    ) -> Result<()> {
        let mut all_materials: Vec<MaterialMorphology> = Vec::new();
        if let Some(ref materials) = self.materials {
            all_materials.push(materials.clone());
        }
        for pair_mat in &self.materials_pairs {
            if !all_materials.iter().any(|m| m.options == pair_mat.options) {
                all_materials.push(pair_mat.clone());
            }
        }
        if !all_materials.is_empty() {
            let total_rows: usize = all_materials
                .iter()
                .map(|m| m.bins_a.len().min(m.bins_b.len()))
                .sum();
            Self::write_csv_dataset(files, dir, "materials", "materials.csv", total_rows, |p| {
                write_materials_pairs_csv_with_header(p, &all_materials, comment_ref)
            })?;
        }
        Ok(())
    }

    fn write_structure_bundle_csvs(
        &self,
        dir: &Path,
        comment_ref: Option<&str>,
        files: &mut Vec<ManifestFileEntry>,
    ) -> Result<()> {
        if let Some(ref rdf) = self.rdf {
            Self::write_csv_dataset(files, dir, "rdf", "rdf.csv", rdf.r_bins.len(), |p| {
                write_rdf_csv_with_header(p, rdf, comment_ref)
            })?;
        }
        if let Some(ref sq) = self.structure_factor {
            Self::write_csv_dataset(
                files,
                dir,
                "structure_factor",
                "structure_factor.csv",
                sq.q.len(),
                |p| {
                    write_structure_factor_csv_with_header(
                        p,
                        sq,
                        &self.pair_structure_factors,
                        comment_ref,
                    )
                },
            )?;
        }
        Ok(())
    }

    fn write_optional_bundle_csvs(
        &self,
        dir: &Path,
        comment_ref: Option<&str>,
        files: &mut Vec<ManifestFileEntry>,
    ) -> Result<()> {
        if let Some(ref density) = self.density_profile {
            Self::write_csv_dataset(
                files,
                dir,
                "density_profile",
                "density_profile.csv",
                density.centers.len(),
                |p| write_density_profile_csv_with_header(p, density, comment_ref),
            )?;
        }
        if let Some(ref clusters) = self.clusters {
            Self::write_csv_dataset(
                files,
                dir,
                "clusters",
                "clusters.csv",
                clusters.assignments().len(),
                |p| write_clusters_csv_with_header(p, clusters, comment_ref),
            )?;
        }
        if let Some(ref bonds) = self.bonds {
            Self::write_csv_dataset(files, dir, "bonds", "bonds.csv", bonds.bonds.len(), |p| {
                write_bonds_csv_with_header(p, bonds, comment_ref)
            })?;
        }
        self.write_materials_bundle_csv(dir, comment_ref, files)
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
        let comment_ref = comment.as_deref();
        let mut files = Vec::new();

        self.write_summary_json(&dir.join("summary.json"))?;
        files.push(ManifestFileEntry {
            dataset: "summary".to_string(),
            path: "summary.json".to_string(),
            format: "json".to_string(),
            rows: None,
        });

        Self::write_csv_dataset(
            &mut files,
            dir,
            "thermodynamics",
            "thermodynamics.csv",
            self.thermo_history.len(),
            |p| {
                write_thermo_csv_with_header(
                    p,
                    &self.thermo_history,
                    &self.species_names,
                    comment_ref,
                )
            },
        )?;
        Self::write_csv_dataset(
            &mut files,
            dir,
            "velocity_histogram",
            "velocity_histogram.csv",
            self.velocity_hist.bin_centers.len(),
            |p| write_velocity_histogram_csv_with_header(p, &self.velocity_hist, comment_ref),
        )?;
        self.write_structure_bundle_csvs(dir, comment_ref, &mut files)?;
        Self::write_csv_dataset(
            &mut files,
            dir,
            "msd",
            "msd.csv",
            self.msd_history.len(),
            |p| write_msd_csv_with_header(p, &self.msd_history, &self.species_names, comment_ref),
        )?;
        Self::write_csv_dataset(
            &mut files,
            dir,
            "order_history",
            "order_history.csv",
            self.order_history.len(),
            |p| {
                write_order_history_csv_with_header(p, &self.order_history, self.is_3d, comment_ref)
            },
        )?;
        self.write_optional_bundle_csvs(dir, comment_ref, &mut files)?;

        if let Some(ref mixing) = self.mixing {
            let cutoff = self
                .export_config
                .params
                .materials
                .map_or(0.0, |o| f64::from(o.cutoff));
            let mixing_path = dir.join("mixing.csv");
            write_mixing_pairs_csv_with_header(
                &mixing_path,
                &self.species_names,
                cutoff,
                mixing,
                comment_ref,
            )?;
            files.push(ManifestFileEntry {
                dataset: "mixing".to_string(),
                path: "mixing.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(mixing.pairs.len()),
            });
        }

        let manifest = BundleManifest {
            schema_version: ANALYTICS_SCHEMA_VERSION.to_string(),
            provenance: self.provenance.clone(),
            caveats: self.caveats.clone(),
            files,
        };
        write_finite_json_pretty(&dir.join("manifest.json"), &manifest)?;

        Ok(manifest)
    }
}
