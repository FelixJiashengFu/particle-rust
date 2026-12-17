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

    /// Writes a self-contained export directory containing `manifest.json`, `summary.json`,
    /// and tabular CSV files for all available observables.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
    pub fn write_bundle_dir(&self, dir: &Path) -> Result<BundleManifest> {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create export directory {}", dir.display()))?;

        let comment = self
            .export_config
            .csv_comment_headers
            .then(|| self.provenance.compact_summary());
        let comment_ref = comment.as_deref();

        let mut files = Vec::new();

        let summary_path = dir.join("summary.json");
        self.write_summary_json(&summary_path)?;
        files.push(ManifestFileEntry {
            dataset: "summary".to_string(),
            path: "summary.json".to_string(),
            format: "json".to_string(),
            rows: None,
        });

        let thermo_path = dir.join("thermodynamics.csv");
        write_thermo_csv_with_header(
            &thermo_path,
            &self.thermo_history,
            &self.species_names,
            comment_ref,
        )?;
        files.push(ManifestFileEntry {
            dataset: "thermodynamics".to_string(),
            path: "thermodynamics.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.thermo_history.len()),
        });

        let vel_path = dir.join("velocity_histogram.csv");
        write_velocity_histogram_csv_with_header(&vel_path, &self.velocity_hist, comment_ref)?;
        files.push(ManifestFileEntry {
            dataset: "velocity_histogram".to_string(),
            path: "velocity_histogram.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.velocity_hist.bin_centers.len()),
        });

        if let Some(ref rdf) = self.rdf {
            let rdf_path = dir.join("rdf.csv");
            write_rdf_csv_with_header(&rdf_path, rdf, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "rdf".to_string(),
                path: "rdf.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(rdf.r_bins.len()),
            });
        }

        if let Some(ref sq) = self.structure_factor {
            let sq_path = dir.join("structure_factor.csv");
            write_structure_factor_csv_with_header(
                &sq_path,
                sq,
                &self.pair_structure_factors,
                comment_ref,
            )?;
            files.push(ManifestFileEntry {
                dataset: "structure_factor".to_string(),
                path: "structure_factor.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(sq.q.len()),
            });
        }

        let msd_path = dir.join("msd.csv");
        write_msd_csv_with_header(
            &msd_path,
            &self.msd_history,
            &self.species_names,
            comment_ref,
        )?;
        files.push(ManifestFileEntry {
            dataset: "msd".to_string(),
            path: "msd.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.msd_history.len()),
        });

        let order_path = dir.join("order_history.csv");
        write_order_history_csv_with_header(
            &order_path,
            &self.order_history,
            self.is_3d,
            comment_ref,
        )?;
        files.push(ManifestFileEntry {
            dataset: "order_history".to_string(),
            path: "order_history.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.order_history.len()),
        });

        if let Some(ref density) = self.density_profile {
            let density_path = dir.join("density_profile.csv");
            write_density_profile_csv_with_header(&density_path, density, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "density_profile".to_string(),
                path: "density_profile.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(density.centers.len()),
            });
        }

        if let Some(ref clusters) = self.clusters {
            let clusters_path = dir.join("clusters.csv");
            write_clusters_csv_with_header(&clusters_path, clusters, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "clusters".to_string(),
                path: "clusters.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(clusters.assignments().len()),
            });
        }

        if let Some(ref bonds) = self.bonds {
            let bonds_path = dir.join("bonds.csv");
            write_bonds_csv_with_header(&bonds_path, bonds, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "bonds".to_string(),
                path: "bonds.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(bonds.bonds.len()),
            });
        }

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
            let materials_path = dir.join("materials.csv");
            write_materials_pairs_csv_with_header(&materials_path, &all_materials, comment_ref)?;
            let total_rows: usize = all_materials
                .iter()
                .map(|m| m.bins_a.len().min(m.bins_b.len()))
                .sum();
            files.push(ManifestFileEntry {
                dataset: "materials".to_string(),
                path: "materials.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(total_rows),
            });
        }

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
