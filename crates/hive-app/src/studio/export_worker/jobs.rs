//! Background export job definitions, pure CPU execution, and completion outcomes.
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use hive_analytics::{
    ClusterResult, DensityProfile, MaterialMorphology, MsdPoint, OrderMetrics, RdfResult,
    StructureFactor, ThermoHistory, VelocityHistogram, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::ParticleSnapshot;
use hive_gpu::{build_particle_snapshot, RawSnapshotReadback};

use crate::export_helpers::{
    build_studio_export_bundle_from_snapshot, save_clusters_csv, save_density_profile_csv,
    save_materials_csv, save_msd_csv, save_order_history_csv, save_rdf_csv,
    save_structure_factor_csv, save_thermo_csv, save_trajectory_xyz, save_velocity_csv, save_xyz,
    SelectionSnapshot, StudioBundleSnapshot,
};
use crate::studio::replay::assemble_trajectory_frames_for_export;
use crate::ui::i18n::Msg;

/// Owned export work item executed off the UI thread.
pub(super) enum ExportJob {
    SaveYaml {
        path: PathBuf,
        text: String,
    },
    SavePng {
        path: PathBuf,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    ExportXyz {
        path: PathBuf,
        raw: RawSnapshotReadback,
        selection: SelectionSnapshot,
        had_cached_order: bool,
        had_cached_clusters: bool,
    },
    ExportTrajectoryXyz {
        path: PathBuf,
        raw: RawSnapshotReadback,
        frames: Vec<Arc<ParticleSnapshot>>,
        is_live: bool,
        selection: SelectionSnapshot,
    },
    ExportJson {
        path: PathBuf,
        sim_epoch: u64,
        raw: RawSnapshotReadback,
        bundle_input: Box<StudioBundleSnapshot>,
    },
    ExportBundle {
        path: PathBuf,
        sim_epoch: u64,
        raw: RawSnapshotReadback,
        bundle_input: Box<StudioBundleSnapshot>,
    },
    ExportCsv {
        path: PathBuf,
        history: ThermoHistory,
        species_names: Vec<String>,
    },
    ExportClustersCsv {
        path: PathBuf,
        clusters: ClusterResult,
    },
    ExportSpeedsCsv {
        path: PathBuf,
        hist: VelocityHistogram,
    },
    ExportRdfCsv {
        path: PathBuf,
        rdf: RdfResult,
    },
    ExportMsdCsv {
        path: PathBuf,
        history: Vec<MsdPoint>,
        species_names: Vec<String>,
    },
    ExportOrderHistoryCsv {
        path: PathBuf,
        history: Vec<[f64; 2]>,
        is_3d: bool,
    },
    ExportStructureFactorCsv {
        path: PathBuf,
        sq: StructureFactor,
    },
    ExportDensityProfileCsv {
        path: PathBuf,
        profile: DensityProfile,
    },
    ExportMaterialsCsv {
        path: PathBuf,
        morphology: MaterialMorphology,
    },
    ExportMixingCsv {
        path: PathBuf,
        mixing: crate::export_helpers::MixingExportSnapshot,
    },
}

pub(super) struct ExportJobEnvelope {
    pub job: ExportJob,
    pub ctx: egui::Context,
}

/// Refreshed full-system observables produced by a JSON/bundle export, guarded by
/// `(sim_epoch, step)` before syncing back into `AnalyticsController::cache`.
pub struct BundleCacheSync {
    pub sim_epoch: u64,
    pub step: u64,
    pub snapshot: Arc<ParticleSnapshot>,
    pub velocity_hist: VelocityHistogram,
    pub rdf: Option<RdfResult>,
    pub density_profile: Option<DensityProfile>,
    pub order: Option<OrderMetrics>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<MaterialMorphology>,
}

pub enum ExportSuccess {
    SavedYaml,
    SavedPng,
    ExportedFile,
    ExportedTrajectory { frame_count: usize },
    ExportedBundle { file_count: usize },
}

pub enum ExportError {
    SelectionLimit(usize),
    Io { fail_msg: Msg, detail: String },
}

pub struct ExportOutcome {
    pub path: PathBuf,
    pub result: std::result::Result<ExportSuccess, ExportError>,
    pub empty_selection_warning: bool,
    pub cache_sync: Option<BundleCacheSync>,
}

impl ExportOutcome {
    pub(super) fn ok(path: PathBuf, success: ExportSuccess) -> Self {
        Self {
            path,
            result: Ok(success),
            empty_selection_warning: false,
            cache_sync: None,
        }
    }

    pub(super) fn io_err(path: PathBuf, fail_msg: Msg, detail: impl Into<String>) -> Self {
        Self {
            path,
            result: Err(ExportError::Io {
                fail_msg,
                detail: detail.into(),
            }),
            empty_selection_warning: false,
            cache_sync: None,
        }
    }

    fn from_io(path: PathBuf, res: Result<()>, success: ExportSuccess, fail_msg: Msg) -> Self {
        match res {
            Ok(()) => Self::ok(path, success),
            Err(err) => Self::io_err(path, fail_msg, err.to_string()),
        }
    }
}

pub(super) fn execute_export_job(job: ExportJob) -> ExportOutcome {
    match job {
        ExportJob::SaveYaml { path, text } => ExportOutcome::from_io(
            path.clone(),
            std::fs::write(&path, text).map_err(anyhow::Error::from),
            ExportSuccess::SavedYaml,
            Msg::SaveFailed,
        ),
        ExportJob::SavePng {
            path,
            width,
            height,
            pixels,
        } => ExportOutcome::from_io(
            path.clone(),
            encode_rgba_png(&path, width, height, pixels),
            ExportSuccess::SavedPng,
            Msg::PngSaveFailed,
        ),
        ExportJob::ExportXyz {
            path,
            raw,
            selection,
            had_cached_order,
            had_cached_clusters,
        } => execute_xyz_export(path, raw, selection, had_cached_order, had_cached_clusters),
        ExportJob::ExportTrajectoryXyz {
            path,
            raw,
            frames,
            is_live,
            selection,
        } => execute_trajectory_export(path, raw, frames, is_live, selection),
        ExportJob::ExportJson {
            path,
            sim_epoch,
            raw,
            bundle_input,
        } => execute_bundle_export(path, sim_epoch, raw, *bundle_input, true),
        ExportJob::ExportBundle {
            path,
            sim_epoch,
            raw,
            bundle_input,
        } => execute_bundle_export(path, sim_epoch, raw, *bundle_input, false),
        csv_job => execute_csv_export_job(csv_job),
    }
}

fn execute_csv_export_job(job: ExportJob) -> ExportOutcome {
    let (path, result, fail_msg) = match job {
        ExportJob::ExportCsv {
            path,
            history,
            species_names,
        } => {
            let r = save_thermo_csv(&path, &history, &species_names);
            (path, r, Msg::CsvExportFailed)
        }
        ExportJob::ExportClustersCsv { path, clusters } => {
            let r = save_clusters_csv(&path, &clusters);
            (path, r, Msg::ClustersCsvFailed)
        }
        ExportJob::ExportSpeedsCsv { path, hist } => {
            let r = save_velocity_csv(&path, &hist);
            (path, r, Msg::SpeedsCsvFailed)
        }
        ExportJob::ExportRdfCsv { path, rdf } => {
            let r = save_rdf_csv(&path, &rdf);
            (path, r, Msg::RdfCsvFailed)
        }
        ExportJob::ExportMsdCsv {
            path,
            history,
            species_names,
        } => {
            let r = save_msd_csv(&path, &history, &species_names);
            (path, r, Msg::MsdCsvFailed)
        }
        ExportJob::ExportOrderHistoryCsv {
            path,
            history,
            is_3d,
        } => {
            let r = save_order_history_csv(&path, &history, is_3d);
            (path, r, Msg::OrderHistoryCsvFailed)
        }
        ExportJob::ExportStructureFactorCsv { path, sq } => {
            let r = save_structure_factor_csv(&path, &sq);
            (path, r, Msg::SQCsvFailed)
        }
        ExportJob::ExportDensityProfileCsv { path, profile } => {
            let r = save_density_profile_csv(&path, &profile);
            (path, r, Msg::DensityCsvFailed)
        }
        ExportJob::ExportMaterialsCsv { path, morphology } => {
            let r = save_materials_csv(&path, &morphology);
            (path, r, Msg::MaterialsCsvFailed)
        }
        ExportJob::ExportMixingCsv { path, mixing } => {
            let r = mixing.write_csv(&path);
            (path, r, Msg::MixingCsvFailed)
        }
        _ => unreachable!("non-CSV ExportJob dispatched to execute_csv_export_job"),
    };
    ExportOutcome::from_io(path, result, ExportSuccess::ExportedFile, fail_msg)
}

fn encode_rgba_png(path: &Path, width: u32, height: u32, pixels: Vec<u8>) -> Result<()> {
    if width == 0 || height == 0 {
        anyhow::bail!("Cannot encode PNG with zero dimensions ({width}x{height})");
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let img = image::RgbaImage::from_raw(width, height, pixels)
        .context("Failed to construct RgbaImage from scene pixels")?;
    img.save(path)
        .with_context(|| format!("Failed to save PNG to {}", path.display()))?;
    Ok(())
}

fn execute_xyz_export(
    path: PathBuf,
    raw: RawSnapshotReadback,
    selection: SelectionSnapshot,
    had_cached_order: bool,
    had_cached_clusters: bool,
) -> ExportOutcome {
    let snap = build_particle_snapshot(
        raw.particles,
        raw.aux,
        &selection.config,
        raw.step,
        raw.sim_time,
    );
    if selection.exceeds_heavy_limit(snap.len()) {
        return ExportOutcome {
            path,
            result: Err(ExportError::SelectionLimit(DEFAULT_MAX_HEAVY_PARTICLES)),
            empty_selection_warning: false,
            cache_sync: None,
        };
    }
    let within_guard = snap.len() <= DEFAULT_MAX_HEAVY_PARTICLES;
    let use_selection = selection.use_active_selection;
    let mut empty_selection_warning = false;
    let export_snap = if use_selection {
        let filtered = selection.filtered_snapshot(&snap);
        empty_selection_warning = filtered.is_empty();
        filtered
    } else {
        snap
    };
    let req = selection.requirements();
    // Both the scalar header and per-particle columns describe the saved coordinates.
    let export_order = (within_guard && (had_cached_order || (use_selection && req.need_order)))
        .then(|| hive_analytics::compute_order_metrics(&export_snap, None));
    let clusters = (within_guard && (had_cached_clusters || (use_selection && req.need_clusters)))
        .then(|| selection.clusters(&export_snap));
    let mut outcome = ExportOutcome::from_io(
        path.clone(),
        save_xyz(
            &path,
            &export_snap,
            &selection.config,
            export_order.as_ref(),
            clusters.as_ref(),
            false,
        ),
        ExportSuccess::ExportedFile,
        Msg::XyzExportFailed,
    );
    outcome.empty_selection_warning = empty_selection_warning;
    outcome
}

fn execute_trajectory_export(
    path: PathBuf,
    raw: RawSnapshotReadback,
    frames: Vec<Arc<ParticleSnapshot>>,
    is_live: bool,
    selection: SelectionSnapshot,
) -> ExportOutcome {
    let tip = build_particle_snapshot(
        raw.particles,
        raw.aux,
        &selection.config,
        raw.step,
        raw.sim_time,
    );
    let frames = match assemble_trajectory_frames_for_export(frames, Some(tip), is_live, &selection)
    {
        Ok(frames) => frames,
        Err(limit) => {
            return ExportOutcome {
                path,
                result: Err(ExportError::SelectionLimit(limit)),
                empty_selection_warning: false,
                cache_sync: None,
            };
        }
    };
    let empty_selection_warning =
        selection.use_active_selection && frames.iter().all(|f| f.is_empty());
    let frame_count = frames.len();
    let mut outcome = ExportOutcome::from_io(
        path.clone(),
        save_trajectory_xyz(&path, &frames, &selection.config),
        ExportSuccess::ExportedTrajectory { frame_count },
        Msg::TrajectoryExportFailed,
    );
    outcome.empty_selection_warning = empty_selection_warning;
    outcome
}

fn execute_bundle_export(
    path: PathBuf,
    sim_epoch: u64,
    raw: RawSnapshotReadback,
    bundle_input: StudioBundleSnapshot,
    summary_only: bool,
) -> ExportOutcome {
    let virial = raw.stats.sum_virial;
    let snap = build_particle_snapshot(
        raw.particles,
        raw.aux,
        &bundle_input.selection.config,
        raw.step,
        raw.sim_time,
    );
    if bundle_input.selection.exceeds_heavy_limit(snap.len()) {
        return ExportOutcome {
            path,
            result: Err(ExportError::SelectionLimit(DEFAULT_MAX_HEAVY_PARTICLES)),
            empty_selection_warning: false,
            cache_sync: None,
        };
    }
    let bundle =
        build_studio_export_bundle_from_snapshot(&bundle_input, &snap, virial, "gpu", false);
    let empty_selection_warning = bundle
        .provenance
        .selection
        .as_ref()
        .is_some_and(|s| s.matched_particles == 0);
    let cache_sync =
        (bundle_input.is_live && !bundle_input.selection.use_active_selection).then(|| {
            BundleCacheSync {
                sim_epoch,
                step: snap.step,
                snapshot: Arc::new(snap),
                velocity_hist: bundle.velocity_hist.clone(),
                rdf: bundle.rdf.clone(),
                density_profile: bundle.density_profile.clone(),
                order: bundle.order.clone(),
                clusters: bundle.clusters.clone(),
                materials: bundle.materials.clone(),
            }
        });
    let result = if summary_only {
        bundle
            .write_summary_json(&path)
            .map(|()| ExportSuccess::ExportedFile)
            .map_err(|e| ExportError::Io {
                fail_msg: Msg::JsonExportFailed,
                detail: e.to_string(),
            })
    } else {
        bundle
            .write_bundle_dir(&path)
            .map(|manifest| ExportSuccess::ExportedBundle {
                file_count: manifest.files.len(),
            })
            .map_err(|e| ExportError::Io {
                fail_msg: Msg::BundleExportFailed,
                detail: e.to_string(),
            })
    };
    ExportOutcome {
        path,
        result,
        empty_selection_warning,
        cache_sync,
    }
}
