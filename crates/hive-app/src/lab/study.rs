use super::provenance::StudyProvenance;
use super::reading::{estimate_with_counts, Estimate, Metric, MetricSummary, Trial};
use crate::config_io::{apply_param_mutation, validate_finite_values, validate_unique_seeds};
use anyhow::{ensure, Context, Result};
use hive_analytics::{
    local::{local_map, LocalMap, Probe, MAX_LAB_PARTICLES},
    scattering::{reciprocal_plane, ReciprocalPlane},
};
use hive_core::{
    ensure_valid_config, find_preset_lab_defaults, BoundaryMode, LabMetricDefault,
    ParticleSnapshot, SimulationConfig,
};
use serde::Serialize;
use std::collections::BTreeMap;

mod analysis;
mod runner;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub use runner::run;
pub use runner::run_with_provenance;

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub parameter: Option<String>,
    pub values: Vec<f32>,
    pub baseline: usize,
    pub seeds: Vec<u64>,
    pub steps: u32,
    /// Discard steps 0..=discard. Samples are equally spaced after this boundary.
    pub discard: u32,
    pub samples: u32,
    pub probe: Probe,
    pub axes: [usize; 2],
    pub order: i32,
    pub scatter_species: Option<usize>,
}

impl Plan {
    pub fn new(cfg: &SimulationConfig) -> Self {
        Self {
            parameter: None,
            values: vec![],
            baseline: 0,
            seeds: vec![17, 42, 73],
            steps: 600,
            discard: 300,
            samples: 8,
            probe: defaults(cfg).0,
            axes: [0, 1],
            order: 32,
            scatter_species: None,
        }
    }

    pub(super) fn validate(&self, cfg: &SimulationConfig) -> Result<()> {
        let n = cfg.simulation.count as usize;
        ensure!(
            (1..=MAX_LAB_PARTICLES).contains(&n),
            "The laboratory supports 1–{MAX_LAB_PARTICLES} particles"
        );
        ensure!(
            self.parameter.is_some() != self.values.is_empty(),
            "Specify both parameter and values for a scan"
        );
        let condition_count = self.values.len().max(1);
        ensure!(
            self.baseline < condition_count,
            "Baseline condition index {} is out of range (0..{})",
            self.baseline,
            condition_count
        );
        ensure!(
            self.values.len() <= 12 && (1..=16).contains(&self.seeds.len()),
            "Use up to 12 conditions and 1–16 seeds"
        );
        validate_finite_values(&self.values, true, "scan values")?;
        validate_unique_seeds(&self.seeds, 16, "seeds")?;
        ensure!(
            (1..=64).contains(&self.samples)
                && self.steps <= 100_000
                && self.discard < self.steps
                && self.steps - self.discard >= self.samples,
            "Choose 1–64 frames after discard and at most 100000 steps"
        );
        let work = n as u64
            * self.steps as u64
            * self.seeds.len() as u64
            * self.values.len().max(1) as u64;
        ensure!(
            work <= 500_000_000,
            "Reduce the number of steps, conditions or seeds (500 million particle steps maximum)"
        );
        ensure!(
            self.axes[0] < 3
                && self.axes[1] < 3
                && self.axes[0] != self.axes[1]
                && (1..=64).contains(&self.order),
            "Invalid projection"
        );
        ensure!(
            cfg.simulation.three_dimensions || self.axes == [0, 1],
            "Use XY for a 2D system"
        );
        ensure!(
            cfg.reactions.is_empty() && cfg.particles.iter().all(|p| p.def.convert_to.is_none()),
            "Select a fixed-species model for paired comparison"
        );
        ensure_valid_config(cfg)
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ThermoSample {
    pub(super) time: f64,
    pub(super) temperature: f64,
    pub(super) potential_per_site: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SeedEquilibration {
    pub seed: u64,
    pub n: usize,
    pub drift: f64,
    pub drift_err: Option<f64>,
    pub drift_significant: bool,
    pub g: f64,
    pub n_eff: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ObservableEquilibration {
    pub seeds: Vec<SeedEquilibration>,
    pub max_abs_drift_z: Option<f64>,
    pub any_drift_significant: bool,
    pub mean_g: Option<f64>,
    pub min_n_eff: Option<f64>,
    pub rhat_bulk: Option<f64>,
    pub rhat_folded: Option<f64>,
    pub rhat: Option<f64>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConditionEquilibration {
    pub samples_per_seed: usize,
    pub temperature: ObservableEquilibration,
    pub potential_per_site: ObservableEquilibration,
    pub equilibrated: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExampleOutlier {
    pub checked_metrics: usize,
    pub max_abs_z: Option<f64>,
    pub worst_metric: Option<Metric>,
    pub threshold: f64,
    pub is_outlier: bool,
    pub per_metric_z: BTreeMap<String, Option<f64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PowerDiagnostics {
    pub seed_count: usize,
    pub min_sign_test_p: Option<f64>,
    pub low_seed_power: bool,
    pub comparisons_tested: usize,
    pub multiple_testing: bool,
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Observation {
    pub map: LocalMap,
    pub plane: Option<ReciprocalPlane>,
}

impl Observation {
    pub fn from_snapshot(
        now: &ParticleSnapshot,
        reference: Option<&ParticleSnapshot>,
        plan: &Plan,
    ) -> Result<Self> {
        let map = local_map(now, reference, plan.probe)?;
        Self::with_plane(map, now, plan)
    }

    pub(super) fn with_plane(map: LocalMap, now: &ParticleSnapshot, plan: &Plan) -> Result<Self> {
        let plane = if now.boundary == BoundaryMode::Periodic {
            Some(reciprocal_plane(
                now,
                plan.axes,
                plan.order,
                plan.scatter_species,
            )?)
        } else {
            None
        };
        Ok(Self { map, plane })
    }
}

#[derive(Debug, Serialize)]
pub struct Condition {
    pub value: Option<f32>,
    pub yaml: String,
    pub trials: Vec<Trial>,
    /// First seed at the last sampled step, never a fictitious averaged structure.
    pub example: Observation,
    pub equilibration: ConditionEquilibration,
    pub example_outlier: ExampleOutlier,
    pub metrics: BTreeMap<String, MetricSummary>,
}

impl Condition {
    pub fn frame_counts(&self, metric: Metric) -> (usize, usize) {
        let valid: usize = self.trials.iter().map(|t| t.valid_frames_for(metric)).sum();
        let total: usize = self.trials.iter().map(Trial::total_frames).sum();
        (valid, total)
    }

    pub fn valid_seed_count(&self, metric: Metric) -> usize {
        self.trials
            .iter()
            .filter(|t| t.mean(metric).is_some_and(f64::is_finite))
            .count()
    }

    pub fn stats(&self, metric: Metric) -> Option<Estimate> {
        let (valid_frames, total_frames) = self.frame_counts(metric);
        estimate_with_counts(
            self.trials.iter().map(|t| t.mean(metric)),
            valid_frames,
            total_frames,
        )
    }

    pub fn paired(&self, baseline: &Condition, metric: Metric) -> Option<Estimate> {
        analysis::pair_trials(&self.trials, &baseline.trials, metric).estimate
    }

    pub fn metric_summary(&self, metric: Metric) -> Option<&MetricSummary> {
        self.metrics.get(metric.key())
    }
}

#[derive(Debug, Serialize)]
pub struct Study {
    pub version: &'static str,
    pub name: String,
    pub provenance: StudyProvenance,
    pub power: PowerDiagnostics,
    pub plan: Plan,
    pub conditions: Vec<Condition>,
}

impl Study {
    /// Maximum of the per-condition seed means, not the largest individual frame.
    pub fn peak_mismatch(&self) -> Option<f64> {
        self.conditions
            .iter()
            .filter_map(|c| c.stats(Metric::MismatchPercent))
            .map(|s| s.mean)
            .filter(|&x| x > 0.)
            .max_by(f64::total_cmp)
    }

    pub fn baseline_condition(&self) -> &Condition {
        &self.conditions[self.plan.baseline]
    }
}

pub fn defaults(cfg: &SimulationConfig) -> (Probe, Metric) {
    let mut probe = Probe {
        center: None,
        neighbor: None,
        cutoff: cfg.bond_rules.first().map_or(1.5, |r| r.cutoff),
        target: None,
        angle_deg: None,
    };
    let Some(preset) = find_preset_lab_defaults(cfg) else {
        return (probe, Metric::Coordination);
    };
    probe.center = cfg.species_index(preset.center);
    probe.neighbor = cfg.species_index(preset.neighbor);
    probe.cutoff = preset.cutoff;
    probe.target = preset.target;
    probe.angle_deg = preset.angle_deg;
    let metric = match preset.metric {
        LabMetricDefault::Coordination => Metric::Coordination,
        LabMetricDefault::Distance => Metric::Distance,
        LabMetricDefault::DistanceSd => Metric::DistanceSd,
        LabMetricDefault::AngleRms => Metric::AngleRms,
    };
    (probe, metric)
}

pub fn scan_config(
    source: &SimulationConfig,
    plan: &Plan,
    index: usize,
) -> Result<SimulationConfig> {
    let mut cfg = source.clone();
    if let Some(path) = &plan.parameter {
        let &val = plan.values.get(index).context("Missing scan value")?;
        let spec = cfg
            .live_params
            .iter()
            .find(|p| p.path == *path)
            .context("Choose an exposed !param path")?;
        ensure!(
            (spec.min..=spec.max).contains(&val),
            "Value outside {}..{} for {path}",
            spec.min,
            spec.max
        );
        apply_param_mutation(&mut cfg, path, val, true, path)?;
    }
    ensure_valid_config(&cfg)?;
    Ok(cfg)
}
