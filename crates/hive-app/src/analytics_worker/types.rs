use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hive_analytics::{
    ClusterResult, DensityProfile, MsdPoint, OrderMetrics, RdfResult, RdfShells, StructureFactor,
    ThermoPoint, VelocityHistogram,
};
use hive_core::{AuxParticleGpu, GpuStatsOut, ParticleGpu, ParticleSnapshot, SimulationConfig};

use crate::ui::analytics_tab::DistributionTarget;

/// Particle count threshold above which heavy automatic analytics (RDF, order metrics)
/// are skipped during periodic polls unless explicitly requested.
pub const HEAVY_ANALYTICS_PARTICLE_GUARD: usize = 12_000;

/// Debounce window for continuous slider drags on analytics controls.
pub const SLIDER_DEBOUNCE_WINDOW: Duration = Duration::from_millis(80);

/// Parameters controlling what the worker computes for a snapshot or targeted job.
#[derive(Debug, Clone)]
pub struct AnalyticsJobOptions {
    pub analytics_visible: bool,
    pub velocity_bins: usize,
    pub rdf_r_max: f32,
    pub rdf_bins: usize,
    pub density_axis: usize,
    pub density_bins: usize,
    pub need_order: bool,
    pub dbscan_auto: bool,
    pub dbscan_species: Option<usize>,
    pub dbscan_radius: f32,
    pub dbscan_min_points: usize,
    /// RDF first-shell minimum used as the order-parameter neighbour cutoff (#39).
    pub order_cutoff: Option<f32>,
    /// Explicit user-configured order cutoff radius overriding automatic/RDF estimation.
    pub order_cutoff_override: Option<f32>,
    /// Optional single-species filter for order-parameter computation.
    pub order_species: Option<usize>,
    /// Minimum neighbor count required for a particle to qualify for order metrics.
    pub order_min_neighbors: usize,
}

/// Bitmask of targeted computations requested on an already-cached `ParticleSnapshot`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TargetedFlags {
    pub velocity: bool,
    pub rdf: bool,
    pub density: bool,
    pub order: bool,
    pub clusters: bool,
    pub materials: Option<hive_analytics::MaterialsOptions>,
}

impl TargetedFlags {
    pub fn from_distribution(
        target: DistributionTarget,
        materials: Option<hive_analytics::MaterialsOptions>,
    ) -> Self {
        match target {
            DistributionTarget::Velocity => Self {
                velocity: true,
                ..Default::default()
            },
            DistributionTarget::Rdf => Self {
                rdf: true,
                ..Default::default()
            },
            DistributionTarget::Density => Self {
                density: true,
                ..Default::default()
            },
            DistributionTarget::Materials => Self {
                materials,
                ..Default::default()
            },
            DistributionTarget::All => Self {
                velocity: true,
                rdf: true,
                density: true,
                materials,
                ..Default::default()
            },
        }
    }

    pub fn is_empty(self) -> bool {
        !(self.velocity
            || self.rdf
            || self.density
            || self.order
            || self.clusters
            || self.materials.is_some())
    }

    pub fn merge(self, other: Self) -> Self {
        Self {
            velocity: self.velocity || other.velocity,
            rdf: self.rdf || other.rdf,
            density: self.density || other.density,
            order: self.order || other.order,
            clusters: self.clusters || other.clusters,
            materials: other.materials.or(self.materials),
        }
    }
}

/// Work unit submitted to the background analytics worker.
pub enum AnalyticsJob {
    /// Raw unsorted GPU readback buffers from a periodic poll.
    FullSnapshot {
        sim_epoch: u64,
        step: u64,
        sim_time: f64,
        stats: GpuStatsOut,
        particles: Vec<ParticleGpu>,
        aux: Vec<AuxParticleGpu>,
        config: SimulationConfig,
        options: AnalyticsJobOptions,
        /// Extra targeted work coalesced onto this snapshot (e.g., slider change).
        extra_targets: TargetedFlags,
    },
    /// Targeted recomputation on the latest cached `ParticleSnapshot` (e.g. slider drag,
    /// Compute Order button, Compute Clusters button, or color mode switch).
    Targeted {
        sim_epoch: u64,
        snapshot: Arc<ParticleSnapshot>,
        config: SimulationConfig,
        options: AnalyticsJobOptions,
        targets: TargetedFlags,
    },
}

impl AnalyticsJob {
    pub(super) fn sim_epoch(&self) -> u64 {
        match self {
            Self::FullSnapshot { sim_epoch, .. } | Self::Targeted { sim_epoch, .. } => *sim_epoch,
        }
    }

    pub(super) fn step(&self) -> u64 {
        match self {
            Self::FullSnapshot { step, .. } => *step,
            Self::Targeted { snapshot, .. } => snapshot.step,
        }
    }

    pub(super) fn materials_requested(&self) -> bool {
        match self {
            Self::FullSnapshot { extra_targets, .. } => extra_targets.materials.is_some(),
            Self::Targeted { targets, .. } => targets.materials.is_some(),
        }
    }
}

/// Precomputed order metrics ready for GPU upload and UI display.
#[derive(Debug, Clone)]
pub struct OrderUploadResult {
    pub order: OrderMetrics,
    pub orig_ids: Vec<u32>,
    pub primary_by_orig_id: Vec<f32>,
    pub sim_time: f64,
    pub is_3d: bool,
}

/// Precomputed RDF + derived coordination shells and structure factor `S(q)`.
#[derive(Debug, Clone)]
pub struct RdfBundle {
    pub rdf: RdfResult,
    pub shells: Option<RdfShells>,
    pub pair_shells: BTreeMap<String, RdfShells>,
    pub structure: Option<StructureFactor>,
    pub pair_structure: BTreeMap<String, StructureFactor>,
}

impl RdfBundle {
    /// First-shell minimum radius, if this RDF has a clean first shell.
    pub(super) fn order_cutoff(&self) -> Option<f32> {
        self.shells
            .and_then(|sh| sh.first_min_r)
            .map(|r| r as f32)
            .filter(|r| r.is_finite() && *r > 0.0)
    }
}

/// A single snapshot and cutoff underpin both readouts. A failed all-species
/// analysis must not hide a valid, cheaper two-species measurement.
#[derive(Debug, Clone)]
pub struct MixingReadout {
    pub names: Arc<[String]>,
    pub frame: hive_analytics::mixing::MixingFrame,
}

pub type MixingResult = Result<Arc<MixingReadout>, String>;

#[derive(Debug, Clone)]
pub struct MaterialsReadout {
    pub morphology: hive_analytics::MaterialMorphology,
    pub mixing: Option<MixingResult>,
}

pub fn analyze_materials(
    snap: &ParticleSnapshot,
    options: hive_analytics::MaterialsOptions,
) -> Result<MaterialsReadout, String> {
    let morphology =
        hive_analytics::materials_morphology(snap, options).map_err(|e| e.to_string())?;
    let mixing = (snap.species_names.len() > 1).then(|| {
        hive_analytics::mixing::mixing_snapshot(snap, options.cutoff)
            .map(|frame| {
                Arc::new(MixingReadout {
                    names: Arc::clone(&snap.species_names),
                    frame,
                })
            })
            .map_err(|e| e.to_string())
    });
    Ok(MaterialsReadout { morphology, mixing })
}

/// Result emitted by the background analytics worker back to the GUI thread.
#[derive(Debug, Clone)]
pub struct AnalyticsWorkerResult {
    pub sim_epoch: u64,
    pub msd_gen: Option<u64>,
    pub snapshot: Option<Arc<ParticleSnapshot>>,
    pub thermo: Option<(ThermoPoint, u64, usize)>,
    pub msd_point: Option<MsdPoint>,
    pub velocity_hist: Option<VelocityHistogram>,
    pub rdf: Option<RdfBundle>,
    pub density: Option<Option<DensityProfile>>,
    pub order: Option<OrderUploadResult>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<Result<MaterialsReadout, String>>,
}

/// Typed fault emitted when a single analytics job panics inside `worker_loop`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyticsJobFault {
    pub sim_epoch: u64,
    pub panic_summary: String,
    pub materials_requested: bool,
}

/// Non-blocking poll outcome returned by [`super::AnalyticsWorker::try_recv`].
#[derive(Debug, Clone)]
pub enum AnalyticsWorkerPoll {
    /// A job completed normally.
    Result(Box<AnalyticsWorkerResult>),
    /// A job panicked and was isolated; the worker thread remains alive for future jobs.
    JobPanicked(AnalyticsJobFault),
    /// No completed event is currently queued.
    Empty,
    /// The worker channel disconnected because the background thread exited.
    Disconnected,
}

/// Coalesces rapid analytics slider drags and flushes them after `SLIDER_DEBOUNCE_WINDOW`
/// or immediately on drag release.
#[derive(Debug, Default)]
pub struct DistributionDebouncer {
    pending: TargetedFlags,
    last_edit: Option<Instant>,
    window: Duration,
}

impl DistributionDebouncer {
    pub fn new(window: Duration) -> Self {
        Self {
            pending: TargetedFlags::default(),
            last_edit: None,
            window,
        }
    }

    /// Records a debounced slider edit at `now`.
    pub fn schedule(
        &mut self,
        target: DistributionTarget,
        materials: Option<hive_analytics::MaterialsOptions>,
        now: Instant,
    ) {
        self.pending = self
            .pending
            .merge(TargetedFlags::from_distribution(target, materials));
        self.last_edit = Some(now);
    }

    /// Immediately merges `target` with any pending debounced targets and clears the debouncer.
    pub fn flush_now(
        &mut self,
        target: DistributionTarget,
        materials: Option<hive_analytics::MaterialsOptions>,
    ) -> TargetedFlags {
        let out = self
            .pending
            .merge(TargetedFlags::from_distribution(target, materials));
        self.clear();
        out
    }

    /// Returns pending targets if `window` has elapsed since the last edit, clearing them.
    pub fn poll_ready(&mut self, now: Instant) -> Option<TargetedFlags> {
        let last = self.last_edit?;
        if self.pending.is_empty() {
            self.last_edit = None;
            return None;
        }
        if now.saturating_duration_since(last) >= self.window {
            let out = self.pending;
            self.clear();
            Some(out)
        } else {
            None
        }
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty() && self.last_edit.is_some()
    }

    pub fn clear(&mut self) {
        self.pending = TargetedFlags::default();
        self.last_edit = None;
    }
}
