mod tasks;

use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

use anyhow::Result;
use hive_analytics::{
    ClusterResult, DensityProfile, MaterialMorphology, MsdPoint, OrderMetrics, RdfResult,
    StructureFactor, ThermoHistory, VelocityHistogram,
};
use hive_core::{serialize_yaml_config, ParticleSnapshot, SimulationConfig};
use hive_gpu::{build_particle_snapshot, GpuStatsOut, RawSnapshotReadback};

use crate::app_state::{AnalyticsUiState, SimConfigState, StudioState};
use crate::export_helpers::selection::ExportSelectionContext;
use crate::export_helpers::{
    save_clusters_csv, save_density_profile_csv, save_msd_csv, save_order_history_csv,
    save_rdf_csv, save_structure_factor_csv, save_thermo_csv, save_velocity_csv,
    MixingExportSnapshot,
};
use crate::png_worker::{encode_and_write_png, PngEncodeJob};
use crate::studio::io_worker::DialogKind;
use crate::ui::analytics_tab::AnalyticsCache;

use tasks::{run_summary_or_bundle_export, run_trajectory_export, run_xyz_export};

/// Snapshot source passed to the background export worker.
/// Paused/replay exports reuse an existing `Arc<ParticleSnapshot>`; live exports pass
/// the raw GPU readback so `build_particle_snapshot` runs off the UI thread.
pub enum ExportSnapshotSource {
    Snapshot(Arc<ParticleSnapshot>),
    Raw(RawSnapshotReadback),
}

impl ExportSnapshotSource {
    fn into_snapshot(self, cfg: &SimulationConfig) -> (Arc<ParticleSnapshot>, Option<GpuStatsOut>) {
        match self {
            Self::Snapshot(snap) => (snap, None),
            Self::Raw(raw) => {
                let stats = raw.stats;
                let snap =
                    build_particle_snapshot(raw.particles, raw.aux, cfg, raw.step, raw.sim_time);
                (Arc::new(snap), Some(stats))
            }
        }
    }
}

/// Owned clone of cached analytics series and observables needed for `ExportJson` / `ExportBundle`.
pub struct BundleCacheSnapshot {
    pub thermo_history: ThermoHistory,
    pub kinetic_only_pressure_through_step: Option<u64>,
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

impl BundleCacheSnapshot {
    pub fn from_cache(cache: &AnalyticsCache) -> Self {
        Self {
            thermo_history: cache.thermo_history.clone(),
            kinetic_only_pressure_through_step: cache.kinetic_only_pressure_through_step,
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
}

/// Owned inputs for building an [`AnalyticsExportBundle`] on the background export thread.
pub struct BundleExportContext {
    pub sim_state: SimConfigState,
    pub analytics_ui: AnalyticsUiState,
    pub selection: ExportSelectionContext,
    pub cache: BundleCacheSnapshot,
    pub fallback_virial: f32,
}

impl BundleExportContext {
    pub fn from_studio(state: &StudioState, cache: &AnalyticsCache, last_virial: f32) -> Self {
        Self {
            sim_state: state.sim.clone(),
            analytics_ui: state.analytics.clone(),
            selection: ExportSelectionContext::from_state(state),
            cache: BundleCacheSnapshot::from_cache(cache),
            fallback_virial: last_virial,
        }
    }
}

/// Refreshed observables produced by `ExportJson` / `ExportBundle` for live cache sync.
pub struct RefreshedBundleCache {
    pub snapshot: Arc<ParticleSnapshot>,
    pub velocity_hist: VelocityHistogram,
    pub rdf: Option<RdfResult>,
    pub density_profile: Option<DensityProfile>,
    pub order: Option<OrderMetrics>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<MaterialMorphology>,
}

/// All Studio export tasks executed on the dedicated background export worker thread.
pub enum ExportTask {
    SaveYaml {
        path: PathBuf,
        dirty: bool,
        yaml_text: String,
        config: Box<SimulationConfig>,
    },
    SavePng {
        path: PathBuf,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    ExportXyz {
        path: PathBuf,
        source: ExportSnapshotSource,
        selection: Box<ExportSelectionContext>,
        include_order: bool,
        include_clusters: bool,
    },
    ExportTrajectoryXyz {
        path: PathBuf,
        frames: Vec<Arc<ParticleSnapshot>>,
        tip: Option<ExportSnapshotSource>,
        is_live: bool,
        selection: Box<ExportSelectionContext>,
    },
    ExportSummaryOrBundle {
        kind: DialogKind,
        path: PathBuf,
        source: ExportSnapshotSource,
        bundle_ctx: Box<BundleExportContext>,
    },
    ExportThermoCsv {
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
        velocity_hist: VelocityHistogram,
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
        structure: StructureFactor,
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
        snapshot: MixingExportSnapshot,
    },
}

pub struct ExportJob {
    pub kind: DialogKind,
    pub sim_epoch: u64,
    pub ctx: egui::Context,
    pub task: ExportTask,
}

/// Typed success payload for formatting localized Studio toasts on the UI thread.
pub enum ExportSuccess {
    SavedYaml,
    SavedPng,
    ExportedFile,
    ExportedTrajectory { frames: usize },
    ExportedBundle { files: usize },
}

/// Failure classification so the UI thread formats the exact localized error message.
pub enum ExportError {
    Message(String),
    SelectionLimitExceeded,
}

/// Completed background export outcome polled on the UI thread.
pub struct ExportOutcome {
    pub kind: DialogKind,
    pub sim_epoch: u64,
    pub path: PathBuf,
    pub empty_selection_warning: bool,
    pub stats: Option<GpuStatsOut>,
    pub refreshed_bundle: Option<RefreshedBundleCache>,
    pub result: std::result::Result<ExportSuccess, ExportError>,
}

/// Dedicated background thread (`hive-export-worker`) executing snapshot conversion,
/// analytics export computation, PNG compression, and disk writes off the Studio UI thread.
pub struct ExportWorker {
    req_tx: Option<mpsc::Sender<ExportJob>>,
    out_tx: mpsc::Sender<ExportOutcome>,
    out_rx: mpsc::Receiver<ExportOutcome>,
    handle: Option<JoinHandle<()>>,
}

impl Default for ExportWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl ExportWorker {
    pub fn new() -> Self {
        let (out_tx, out_rx) = mpsc::channel();
        Self {
            req_tx: None,
            out_tx,
            out_rx,
            handle: None,
        }
    }

    /// Lazily spawns the background export worker thread and submits `job` without blocking.
    pub fn submit(&mut self, job: ExportJob) -> Result<()> {
        if self.req_tx.is_none() {
            let (req_tx, req_rx) = mpsc::channel::<ExportJob>();
            let out_tx = self.out_tx.clone();
            let handle = std::thread::Builder::new()
                .name("hive-export-worker".to_string())
                .spawn(move || {
                    while let Ok(job) = req_rx.recv() {
                        let ctx = job.ctx.clone();
                        let outcome = run_export_job(job);
                        let _ = out_tx.send(outcome);
                        ctx.request_repaint();
                    }
                })?;
            self.req_tx = Some(req_tx);
            self.handle = Some(handle);
        }
        let tx = self.req_tx.as_ref().expect("export worker initialized");
        if let Err(err) = tx.send(job) {
            self.req_tx = None;
            return Err(anyhow::Error::from(err));
        }
        Ok(())
    }

    /// Non-blocking drain of all completed export outcomes.
    pub fn poll_outcomes(&mut self) -> Vec<ExportOutcome> {
        let mut ready = Vec::new();
        while let Ok(outcome) = self.out_rx.try_recv() {
            ready.push(outcome);
        }
        ready
    }

    /// Closes the job channel and blocks until all queued exports finish writing to disk.
    /// Intended for `StudioApp::on_exit` shutdown flushing.
    pub fn flush_and_shutdown(&mut self) {
        self.req_tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ExportWorker {
    fn drop(&mut self) {
        self.flush_and_shutdown();
    }
}

#[allow(clippy::too_many_lines)]
fn run_export_job(job: ExportJob) -> ExportOutcome {
    let kind = job.kind;
    let sim_epoch = job.sim_epoch;
    match job.task {
        ExportTask::SaveYaml {
            path,
            dirty,
            yaml_text,
            config,
        } => {
            let text = if dirty {
                yaml_text
            } else {
                serialize_yaml_config(&config).unwrap_or(yaml_text)
            };
            let result = std::fs::write(&path, text)
                .map(|()| ExportSuccess::SavedYaml)
                .map_err(|e| ExportError::Message(e.to_string()));
            simple_outcome(kind, sim_epoch, path, result)
        }
        ExportTask::SavePng {
            path,
            width,
            height,
            pixels,
        } => {
            let result = encode_and_write_png(PngEncodeJob {
                path: path.clone(),
                width,
                height,
                pixels,
            })
            .map(|()| ExportSuccess::SavedPng)
            .map_err(|e| ExportError::Message(e.to_string()));
            simple_outcome(kind, sim_epoch, path, result)
        }
        ExportTask::ExportXyz {
            path,
            source,
            selection,
            include_order,
            include_clusters,
        } => run_xyz_export(
            kind,
            sim_epoch,
            path,
            source,
            &selection,
            include_order,
            include_clusters,
        ),
        ExportTask::ExportTrajectoryXyz {
            path,
            frames,
            tip,
            is_live,
            selection,
        } => run_trajectory_export(kind, sim_epoch, path, frames, tip, is_live, &selection),
        ExportTask::ExportSummaryOrBundle {
            kind,
            path,
            source,
            bundle_ctx,
        } => run_summary_or_bundle_export(kind, sim_epoch, path, source, *bundle_ctx),
        ExportTask::ExportThermoCsv {
            path,
            history,
            species_names,
        } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_thermo_csv(&path, &history, &species_names),
        ),
        ExportTask::ExportClustersCsv { path, clusters } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_clusters_csv(&path, &clusters),
        ),
        ExportTask::ExportSpeedsCsv {
            path,
            velocity_hist,
        } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_velocity_csv(&path, &velocity_hist),
        ),
        ExportTask::ExportRdfCsv { path, rdf } => {
            simple_file_outcome(kind, sim_epoch, path.clone(), save_rdf_csv(&path, &rdf))
        }
        ExportTask::ExportMsdCsv {
            path,
            history,
            species_names,
        } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_msd_csv(&path, &history, &species_names),
        ),
        ExportTask::ExportOrderHistoryCsv {
            path,
            history,
            is_3d,
        } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_order_history_csv(&path, &history, is_3d),
        ),
        ExportTask::ExportStructureFactorCsv { path, structure } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_structure_factor_csv(&path, &structure),
        ),
        ExportTask::ExportDensityProfileCsv { path, profile } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            save_density_profile_csv(&path, &profile),
        ),
        ExportTask::ExportMaterialsCsv { path, morphology } => simple_file_outcome(
            kind,
            sim_epoch,
            path.clone(),
            hive_analytics::export::write_materials_csv(&path, &morphology),
        ),
        ExportTask::ExportMixingCsv { path, snapshot } => {
            simple_file_outcome(kind, sim_epoch, path.clone(), snapshot.write_csv(&path))
        }
    }
}

pub(super) fn simple_outcome(
    kind: DialogKind,
    sim_epoch: u64,
    path: PathBuf,
    result: std::result::Result<ExportSuccess, ExportError>,
) -> ExportOutcome {
    ExportOutcome {
        kind,
        sim_epoch,
        path,
        empty_selection_warning: false,
        stats: None,
        refreshed_bundle: None,
        result,
    }
}

fn simple_file_outcome(
    kind: DialogKind,
    sim_epoch: u64,
    path: PathBuf,
    res: Result<()>,
) -> ExportOutcome {
    simple_outcome(
        kind,
        sim_epoch,
        path,
        res.map(|()| ExportSuccess::ExportedFile)
            .map_err(|e| ExportError::Message(e.to_string())),
    )
}
