use super::reading::{estimate, Estimate, Metric, Reading, Trial};
use crate::experiment::{apply_param_mutation, validate_finite_values, validate_unique_seeds};
use crate::orchestration::{step_cpu_cancellable, CANCELLABLE_STEP_CHUNK};
use anyhow::{ensure, Context, Result};
use hive_analytics::{
    local::{local_map, LocalMap, Probe, MAX_LAB_PARTICLES},
    scattering::{reciprocal_plane, ReciprocalPlane},
};
use hive_core::{
    ensure_valid_config, find_preset_lab_defaults, serialize_yaml_config, BoundaryMode,
    CpuSimulation, LabMetricDefault, ParticleSnapshot, SimulationConfig, MAX_YAML_BYTES,
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub parameter: Option<String>,
    pub values: Vec<f32>,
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
            seeds: vec![17, 42, 73],
            steps: 600,
            discard: 300,
            samples: 6,
            probe: defaults(cfg).0,
            axes: [0, 1],
            order: 32,
            scatter_species: None,
        }
    }

    fn validate(&self, cfg: &SimulationConfig) -> Result<()> {
        let n = cfg.simulation.count as usize;
        ensure!(
            (1..=MAX_LAB_PARTICLES).contains(&n),
            "The laboratory supports 1–{MAX_LAB_PARTICLES} particles"
        );
        ensure!(
            self.parameter.is_some() != self.values.is_empty(),
            "Specify both parameter and values for a scan"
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
    fn with_plane(map: LocalMap, now: &ParticleSnapshot, plan: &Plan) -> Result<Self> {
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
}

impl Condition {
    pub fn stats(&self, metric: Metric) -> Option<Estimate> {
        estimate(self.trials.iter().map(|t| t.mean(metric)))
    }
    pub fn paired(&self, baseline: &Condition, metric: Metric) -> Option<Estimate> {
        if baseline.trials.len() != self.trials.len() {
            return None;
        }
        estimate(self.trials.iter().zip(&baseline.trials).map(|(a, b)| {
            if a.seed != b.seed {
                return None;
            }
            Some(a.mean(metric)? - b.mean(metric)?)
        }))
    }
}

#[derive(Debug, Serialize)]
pub struct Study {
    pub version: &'static str,
    pub name: String,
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

/// Each condition starts from its own configuration with the same seed list.
/// Return false from progress to cancel between small integration batches.
pub fn run(
    source: &SimulationConfig,
    plan: Plan,
    mut progress: impl FnMut(u64, u64) -> bool,
) -> Result<Study> {
    plan.validate(source)?;
    let count = plan.values.len().max(1);
    let total = count as u64 * plan.seeds.len() as u64 * plan.steps as u64;
    let mut done = 0;
    let mut conditions = Vec::with_capacity(count);
    for index in 0..count {
        let cfg = scan_config(source, &plan, index)?;
        let yaml = serialize_yaml_config(&cfg)?;
        ensure!(yaml.len() <= MAX_YAML_BYTES, "Condition YAML is too large");
        let mut trials = Vec::new();
        let mut example = None;
        for (replica, &seed) in plan.seeds.iter().enumerate() {
            ensure!(progress(done, total), "Cancelled");
            let mut sim = CpuSimulation::try_new(&cfg, seed)?;
            let start = sim.snapshot();
            let mut readings = Vec::new();
            for sample in 1..=plan.samples {
                let target = plan.discard + (plan.steps - plan.discard) * sample / plan.samples;
                let remaining = u64::from(target).saturating_sub(sim.step_count());
                step_cpu_cancellable(
                    &mut sim,
                    remaining,
                    CANCELLABLE_STEP_CHUNK,
                    &mut done,
                    total,
                    &mut progress,
                )?;
                let frame = sim.snapshot();
                let stats = sim.stats();
                let thermo = hive_analytics::compute_thermo(&frame, &cfg, stats.sum_virial);
                ensure!(
                    thermo.temperature.is_finite()
                        && thermo.potential_energy.is_finite()
                        && stats.sum_ke.is_finite()
                        && stats.sum_pe.is_finite()
                        && frame.sim_time.is_finite(),
                    "Non-finite observable at step {target}"
                );
                let map = local_map(&frame, Some(&start), plan.probe)?;
                readings.push(Reading {
                    step: frame.step,
                    time: frame.sim_time,
                    temperature: thermo.temperature as f64,
                    potential_per_site: thermo.potential_energy as f64 / frame.len() as f64,
                    shell: map.stats.clone(),
                });
                if replica == 0 && sample == plan.samples {
                    example = Some(Observation::with_plane(map, &frame, &plan)?);
                }
            }
            trials.push(Trial { seed, readings });
        }
        conditions.push(Condition {
            value: plan.values.get(index).copied(),
            yaml,
            trials,
            example: example.context("Missing final frame")?,
        });
    }
    Ok(Study {
        version: env!("CARGO_PKG_VERSION"),
        name: source.name.clone(),
        plan,
        conditions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{find_preset, parse_yaml_config};
    fn setup() -> (SimulationConfig, Plan) {
        let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
        let mut p = Plan::new(&cfg);
        p.parameter = Some(cfg.live_params[0].path.clone());
        p.values = vec![4., 65.];
        p.seeds = vec![17, 42];
        p.steps = 8;
        p.discard = 2;
        p.samples = 3;
        p.order = 8;
        (cfg, p)
    }
    #[test]
    fn paired_scan_records_real_sample_steps_and_roundtrips_settings() {
        let (cfg, p) = setup();
        let mut done = 0;
        let result = run(&cfg, p.clone(), |n, total| {
            assert_eq!(total, 32);
            assert!(n >= done);
            done = n;
            true
        })
        .unwrap();
        assert_eq!(done, 32);
        let a = &result.conditions[0];
        let b = &result.conditions[1];
        assert_eq!(
            a.trials[0]
                .readings
                .iter()
                .map(|r| r.step)
                .collect::<Vec<_>>(),
            [4, 6, 8]
        );
        assert_eq!(a.stats(Metric::Coordination).unwrap().mean, 3.);
        assert_eq!(a.example.map.step, 8);
        assert!(a.example.plane.is_some());
        let delta = b.paired(a, Metric::AngleRms).unwrap();
        assert_eq!(delta.seeds, 2);
        assert!(delta.sem.is_some());
        let cfg2 = parse_yaml_config(&b.yaml).unwrap();
        assert_eq!(
            cfg2.get_param_by_path(p.parameter.as_ref().unwrap()),
            Some(65.)
        );
    }
    #[test]
    fn cancellation_duplicates_and_out_of_range_seeds_fail_cleanly() {
        let (cfg, mut p) = setup();
        assert!(run(&cfg, p.clone(), |_, _| false).is_err());
        p.seeds = vec![17, 17];
        assert!(p.validate(&cfg).is_err());
        p.seeds = vec![42];
        p.values = vec![4., 4.];
        assert!(p.validate(&cfg).is_err());
        p.values = vec![10000.];
        assert!(run(&cfg, p, |_, _| true).is_err());
    }

    #[test]
    fn defaults_resolve_preset_metadata_and_custom_bond_fallback() {
        let cases = [
            ("15", "Cation", "Anion", 1.65, None, Metric::Coordination),
            ("16", "Cation", "Anion", 1.65, None, Metric::Coordination),
            ("17", "Li", "Site", 2.6, None, Metric::Coordination),
            ("21", "C", "C", 1.85, Some(3), Metric::AngleRms),
            ("22", "Mo", "S", 2.22, Some(6), Metric::DistanceSd),
            ("23", "Pb", "Br", 2.08, Some(6), Metric::DistanceSd),
            ("24", "Cr", "Ni", 2.04, None, Metric::Distance),
            ("25", "Guest", "Link", 1.55, None, Metric::Coordination),
            ("26", "Joint", "Joint", 2.42, Some(4), Metric::DistanceSd),
            ("27", "B", "N", 1.85, Some(3), Metric::AngleRms),
            ("28", "C", "C", 1.85, Some(4), Metric::AngleRms),
            ("29", "Ca", "F", 1.85, Some(8), Metric::DistanceSd),
            ("30", "Ni", "Al", 1.87, Some(8), Metric::DistanceSd),
        ];
        for (id, center, neighbor, cutoff, target, metric) in cases {
            let cfg = parse_yaml_config(find_preset(id).unwrap().yaml).unwrap();
            let (probe, got_metric) = defaults(&cfg);
            assert_eq!(probe.center, cfg.species_index(center), "preset {id}");
            assert_eq!(probe.neighbor, cfg.species_index(neighbor), "preset {id}");
            assert_eq!(probe.cutoff, cutoff, "preset {id}");
            assert_eq!(probe.target, target, "preset {id}");
            assert_eq!(got_metric, metric, "preset {id}");
        }

        // Custom YAML without preset match falls back to bond-rule cutoff and Coordination.
        let custom_yaml = r#"
simulation:
  count: 8
  size:
    width: 10.0
    height: 10.0
particles:
  X:
    mass: 1.0
bond_rules:
  - { pair: "X-X", cutoff: 2.35 }
"#;
        let custom_cfg = parse_yaml_config(custom_yaml).unwrap();
        let (probe, metric) = defaults(&custom_cfg);
        assert_eq!(probe.center, None);
        assert_eq!(probe.neighbor, None);
        assert_eq!(probe.cutoff, 2.35);
        assert_eq!(probe.target, None);
        assert_eq!(probe.angle_deg, None);
        assert_eq!(metric, Metric::Coordination);
    }
}
