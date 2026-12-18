//! Unified sweep axis covering live `!param` sliders and deterministic `CrystalEdit` sweeps.
use super::study::Plan;
use crate::config_io::apply_param_mutation;
use anyhow::{anyhow, ensure, Context, Result};
use hive_analytics::local::MAX_LAB_PARTICLES;
use hive_core::{crystal::CrystalEdit, ensure_valid_config, BoundaryMode, SimulationConfig};
use serde::{Deserialize, Serialize};

pub const MAX_STRAIN_PERCENT: f32 = 15.0;
pub const MAX_DEFECT_EDITS: u32 = 4095;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "target", rename_all = "snake_case")]
pub enum SweepAxis {
    LiveParam(String),
    StrainAxis(usize),
    IsotropicStrain,
    DefectCount,
}

impl SweepAxis {
    pub fn key(&self) -> String {
        match self {
            Self::LiveParam(path) => path.clone(),
            Self::StrainAxis(0) => "crystal.strain_x".to_owned(),
            Self::StrainAxis(1) => "crystal.strain_y".to_owned(),
            Self::StrainAxis(2) => "crystal.strain_z".to_owned(),
            Self::StrainAxis(axis) => format!("crystal.strain_{axis}"),
            Self::IsotropicStrain => "crystal.strain_isotropic".to_owned(),
            Self::DefectCount => "crystal.defect_count".to_owned(),
        }
    }

    pub fn is_crystal(&self) -> bool {
        !matches!(self, Self::LiveParam(_))
    }

    pub fn from_cli(name: &str) -> Result<Self> {
        match name {
            "strain-x" | "strain_x" => Ok(Self::StrainAxis(0)),
            "strain-y" | "strain_y" => Ok(Self::StrainAxis(1)),
            "strain-z" | "strain_z" => Ok(Self::StrainAxis(2)),
            "strain-iso" | "strain_iso" | "isotropic-strain" | "strain-isotropic" => {
                Ok(Self::IsotropicStrain)
            }
            "defect-count" | "defect_count" | "defects" => Ok(Self::DefectCount),
            other => Err(anyhow!(
                "Unknown --sweep axis `{other}` (expected strain-x, strain-y, strain-z, strain-iso, or defect-count)"
            )),
        }
    }
}

impl Plan {
    pub fn effective_axis(&self) -> Option<SweepAxis> {
        self.sweep_axis
            .clone()
            .or_else(|| self.parameter.clone().map(SweepAxis::LiveParam))
    }

    pub fn set_sweep_axis(&mut self, axis: Option<SweepAxis>) {
        self.parameter = axis.as_ref().map(SweepAxis::key);
        self.sweep_axis = axis;
    }
}

fn normalized_edit(edit: &CrystalEdit) -> CrystalEdit {
    let mut out = edit.clone();
    if out.edits == 0 {
        out.from = None;
        out.to = None;
    }
    out
}

pub fn validate_axis_values(
    source: &SimulationConfig,
    axis: &SweepAxis,
    values: &[f32],
    base_edit: Option<&CrystalEdit>,
) -> Result<()> {
    match axis {
        SweepAxis::LiveParam(path) => {
            let spec = source
                .live_params
                .iter()
                .find(|p| p.path == *path)
                .context("Choose an exposed !param path")?;
            for &val in values {
                ensure!(
                    (spec.min..=spec.max).contains(&val),
                    "Value outside {}..{} for {path}",
                    spec.min,
                    spec.max
                );
            }
        }
        SweepAxis::StrainAxis(ax) => {
            ensure!(
                source.simulation.initial_cell.is_some()
                    && source.simulation.boundary == BoundaryMode::Periodic,
                "Crystal strain sweeps require a periodic simulation.initialCell"
            );
            ensure!(*ax < 3, "Strain axis index out of range");
            ensure!(
                source.simulation.three_dimensions || *ax < 2,
                "A 2D sheet has no z strain"
            );
            for &val in values {
                ensure!(
                    (-MAX_STRAIN_PERCENT..=MAX_STRAIN_PERCENT).contains(&val),
                    "Strain value {val}% must be within ±{MAX_STRAIN_PERCENT}%"
                );
            }
        }
        SweepAxis::IsotropicStrain => {
            ensure!(
                source.simulation.initial_cell.is_some()
                    && source.simulation.boundary == BoundaryMode::Periodic,
                "Crystal strain sweeps require a periodic simulation.initialCell"
            );
            for &val in values {
                ensure!(
                    (-MAX_STRAIN_PERCENT..=MAX_STRAIN_PERCENT).contains(&val),
                    "Strain value {val}% must be within ±{MAX_STRAIN_PERCENT}%"
                );
            }
        }
        SweepAxis::DefectCount => {
            ensure!(
                source.simulation.initial_cell.is_some()
                    && source.simulation.boundary == BoundaryMode::Periodic,
                "Defect-count sweeps require a periodic simulation.initialCell"
            );
            for &val in values {
                ensure!(
                    val >= 0.0 && val.fract() == 0.0 && val <= MAX_DEFECT_EDITS as f32,
                    "Defect count {val} must be a whole number in 0..={MAX_DEFECT_EDITS}"
                );
            }
            if values.iter().any(|&v| v > 0.0) {
                let has_from = base_edit.and_then(|e| e.from.as_deref()).is_some();
                ensure!(
                    has_from || source.particles.len() == 1,
                    "Select the species to edit for a defect-count sweep"
                );
            }
        }
    }
    Ok(())
}

pub fn scan_config(
    source: &SimulationConfig,
    plan: &Plan,
    index: usize,
) -> Result<SimulationConfig> {
    let axis = plan.effective_axis();
    let cfg = match axis {
        None => {
            if let Some(edit) = &plan.base_edit {
                normalized_edit(edit).apply(source)?
            } else {
                source.clone()
            }
        }
        Some(SweepAxis::LiveParam(path)) => {
            let mut cfg = if let Some(edit) = &plan.base_edit {
                normalized_edit(edit).apply(source)?
            } else {
                source.clone()
            };
            let &val = plan.values.get(index).context("Missing scan value")?;
            let spec = cfg
                .live_params
                .iter()
                .find(|p| p.path == path)
                .context("Choose an exposed !param path")?;
            ensure!(
                (spec.min..=spec.max).contains(&val),
                "Value outside {}..{} for {path}",
                spec.min,
                spec.max
            );
            apply_param_mutation(&mut cfg, &path, val, true, &path)?;
            cfg
        }
        Some(SweepAxis::StrainAxis(ax)) => {
            let &val = plan.values.get(index).context("Missing scan value")?;
            ensure!(
                ax < 3 && (source.simulation.three_dimensions || ax < 2),
                "Invalid strain axis {ax}"
            );
            ensure!(
                (-MAX_STRAIN_PERCENT..=MAX_STRAIN_PERCENT).contains(&val),
                "Strain value {val}% must be within ±{MAX_STRAIN_PERCENT}%"
            );
            let mut edit = plan.base_edit.clone().unwrap_or_default();
            edit.strain_percent[ax] = val;
            normalized_edit(&edit).apply(source)?
        }
        Some(SweepAxis::IsotropicStrain) => {
            let &val = plan.values.get(index).context("Missing scan value")?;
            ensure!(
                (-MAX_STRAIN_PERCENT..=MAX_STRAIN_PERCENT).contains(&val),
                "Strain value {val}% must be within ±{MAX_STRAIN_PERCENT}%"
            );
            let mut edit = plan.base_edit.clone().unwrap_or_default();
            edit.strain_percent[0] = val;
            edit.strain_percent[1] = val;
            edit.strain_percent[2] = if source.simulation.three_dimensions {
                val
            } else {
                0.0
            };
            normalized_edit(&edit).apply(source)?
        }
        Some(SweepAxis::DefectCount) => {
            let &val = plan.values.get(index).context("Missing scan value")?;
            ensure!(
                val >= 0.0 && val.fract() == 0.0 && val <= MAX_DEFECT_EDITS as f32,
                "Defect count {val} must be a whole number in 0..={MAX_DEFECT_EDITS}"
            );
            let mut edit = plan.base_edit.clone().unwrap_or_default();
            edit.edits = val as u32;
            if edit.edits == 0 {
                edit.from = None;
                edit.to = None;
            } else if edit.from.is_none() && source.particles.len() == 1 {
                edit.from = Some(source.particles[0].name.clone());
            }
            edit.apply(source)?
        }
    };
    let n = cfg.simulation.count as usize;
    ensure!(
        (1..=MAX_LAB_PARTICLES).contains(&n),
        "The laboratory supports 1–{MAX_LAB_PARTICLES} particles"
    );
    ensure_valid_config(&cfg)?;
    Ok(cfg)
}

pub fn validate_plan_conditions(source: &SimulationConfig, plan: &Plan) -> Result<()> {
    if let Some(axis) = plan.effective_axis() {
        validate_axis_values(source, &axis, &plan.values, plan.base_edit.as_ref())?;
    }
    let condition_count = plan.values.len().max(1);
    let mut total_particles: u64 = 0;
    for index in 0..condition_count {
        let cfg = scan_config(source, plan, index)?;
        total_particles = total_particles.saturating_add(u64::from(cfg.simulation.count));
    }
    let work = total_particles
        .saturating_mul(u64::from(plan.steps))
        .saturating_mul(plan.seeds.len() as u64);
    ensure!(
        work <= 500_000_000,
        "Reduce the number of steps, conditions or seeds (500 million particle steps maximum)"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::reading::Metric;
    use crate::lab::study::run;
    use hive_core::{find_preset, parse_yaml_config};

    fn graphene() -> SimulationConfig {
        parse_yaml_config(find_preset("21").unwrap().yaml).unwrap()
    }

    fn diamond_3d() -> SimulationConfig {
        parse_yaml_config(find_preset("28").unwrap().yaml).unwrap()
    }

    #[test]
    fn strain_sweeps_cover_x_y_z_and_isotropic_with_paired_statistics() {
        let cfg2d = graphene();
        for axis in [
            SweepAxis::StrainAxis(0),
            SweepAxis::StrainAxis(1),
            SweepAxis::IsotropicStrain,
        ] {
            let mut plan = Plan::new(&cfg2d);
            plan.set_sweep_axis(Some(axis.clone()));
            plan.values = vec![-2.0, 0.0, 2.0];
            plan.seeds = vec![17, 42];
            plan.steps = 6;
            plan.discard = 2;
            plan.samples = 2;
            plan.order = 4;

            let study = run(&cfg2d, plan, |_, _| true).expect("strain sweep should succeed");
            assert_eq!(study.conditions.len(), 3);
            let c0 = parse_yaml_config(&study.conditions[0].yaml).unwrap();
            let c2 = parse_yaml_config(&study.conditions[2].yaml).unwrap();
            match axis {
                SweepAxis::StrainAxis(0) => {
                    assert!(c2.simulation.size.width > c0.simulation.size.width);
                    assert!((c2.simulation.size.height - c0.simulation.size.height).abs() < 1e-5);
                }
                SweepAxis::StrainAxis(1) => {
                    assert!(c2.simulation.size.height > c0.simulation.size.height);
                    assert!((c2.simulation.size.width - c0.simulation.size.width).abs() < 1e-5);
                }
                SweepAxis::IsotropicStrain => {
                    assert!(c2.simulation.size.width > c0.simulation.size.width);
                    assert!(c2.simulation.size.height > c0.simulation.size.height);
                }
                _ => unreachable!(),
            }
            let delta = study.conditions[2]
                .paired(&study.conditions[0], Metric::Distance)
                .expect("paired distance delta");
            assert_eq!(delta.seeds, 2);
            assert!(delta.mean > 0.0);
        }

        // 3D Z-strain sweep works on 3D crystal.
        let cfg3d = diamond_3d();
        let mut plan3d = Plan::new(&cfg3d);
        plan3d.set_sweep_axis(Some(SweepAxis::StrainAxis(2)));
        plan3d.values = vec![0.0, 3.0];
        plan3d.seeds = vec![17, 42];
        plan3d.steps = 4;
        plan3d.discard = 2;
        plan3d.samples = 2;
        plan3d.order = 4;
        let study3d = run(&cfg3d, plan3d, |_, _| true).expect("3D z-strain sweep");
        let z0 = parse_yaml_config(&study3d.conditions[0].yaml)
            .unwrap()
            .simulation
            .size
            .depth;
        let z1 = parse_yaml_config(&study3d.conditions[1].yaml)
            .unwrap()
            .simulation
            .size
            .depth;
        assert!(z1 > z0);
    }

    #[test]
    fn defect_count_sweep_produces_expected_site_counts_and_rejects_invalid_values() {
        let cfg = graphene();
        let base_n = cfg.simulation.count;
        let mut plan = Plan::new(&cfg);
        plan.set_sweep_axis(Some(SweepAxis::DefectCount));
        plan.values = vec![0.0, 1.0, 3.0];
        plan.base_edit = Some(CrystalEdit {
            from: Some("C".to_owned()),
            seed: 99,
            ..Default::default()
        });
        plan.seeds = vec![17, 42];
        plan.steps = 4;
        plan.discard = 2;
        plan.samples = 2;
        plan.order = 4;

        let study = run(&cfg, plan, |_, _| true).expect("defect sweep should succeed");
        let counts: Vec<u32> = study
            .conditions
            .iter()
            .map(|c| parse_yaml_config(&c.yaml).unwrap().simulation.count)
            .collect();
        assert_eq!(counts, vec![base_n, base_n - 1, base_n - 3]);
        assert!(study.conditions[2]
            .paired(&study.conditions[0], Metric::MismatchPercent)
            .is_some());

        // Non-integer defect count must fail early.
        let mut bad_defect = Plan::new(&cfg);
        bad_defect.set_sweep_axis(Some(SweepAxis::DefectCount));
        bad_defect.values = vec![0.0, 1.5];
        assert!(run(&cfg, bad_defect, |_, _| true).is_err());

        // Out-of-range strain (> 15%) must fail early.
        let mut bad_strain = Plan::new(&cfg);
        bad_strain.set_sweep_axis(Some(SweepAxis::StrainAxis(0)));
        bad_strain.values = vec![0.0, 16.0];
        assert!(run(&cfg, bad_strain, |_, _| true).is_err());

        // Z-strain on 2D sheet must fail early.
        let mut bad_2d_z = Plan::new(&cfg);
        bad_2d_z.set_sweep_axis(Some(SweepAxis::StrainAxis(2)));
        bad_2d_z.values = vec![0.0, 2.0];
        assert!(run(&cfg, bad_2d_z, |_, _| true).is_err());
    }
}
