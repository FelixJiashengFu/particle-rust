//! Tables and report of the viscosity study.

mod notes;

use anyhow::Result;
use hive_analytics::fluid::diffusion::Diffusion;
use hive_analytics::fluid::viscosity::running_integral;
use hive_analytics::fluid::Estimate;
use serde::Serialize;

use super::super::export::{text, Chart, Line, Quantity, Report, Stage, Table, Text};
use super::super::setup::{dimensions, target_temperature};
use super::{Run, Study, DIFFUSION_LAGS};

#[derive(Serialize)]
pub(super) struct RunSummary {
    seed: u64,
    temperature: f64,
    pressure: f64,
    energy_drift_per_kt: f64,
    viscosity: f64,
}

#[derive(Serialize)]
pub(super) struct Summary<'a> {
    schema: &'static str,
    version: &'static str,
    name: &'a str,
    particles: usize,
    dimensions: usize,
    density: f64,
    volume: f64,
    target_temperature: f64,
    temperature: Estimate,
    pressure: Estimate,
    equilibration_steps: u32,
    energy_averaging_steps: u32,
    sampled_steps: u32,
    sample_every: u32,
    backend: &'static str,
    viscosity: Estimate,
    correlation_window: f64,
    /// Change of the integral over the second half of the window.
    late_change: Estimate,
    diffusion: &'a [Diffusion],
    runs: Vec<RunSummary>,
    warnings: Vec<&'a str>,
}

fn average(curves: &[Vec<f64>]) -> Vec<f64> {
    (0..curves[0].len())
        .map(|k| curves.iter().map(|c| c[k]).sum::<f64>() / curves.len() as f64)
        .collect()
}

fn curve(label: &str, x: &[f64], y: Vec<f64>) -> Line {
    Line {
        label: label.into(),
        x: x.to_vec(),
        y,
        band: None,
        faint: false,
    }
}

impl Study<'_> {
    /// `η(t)` of every run.
    fn integrals(&self) -> Vec<Vec<f64>> {
        let integral = |run: &Run| {
            let correlation = average(&run.correlations);
            running_integral(
                &correlation,
                self.plan.stress_time,
                self.volume,
                run.temperature,
            )
        };
        self.runs.iter().map(integral).collect()
    }

    fn displacement_times(&self) -> Vec<f64> {
        let frame = self.plan.frame_time();
        (0..=DIFFUSION_LAGS).map(|k| k as f64 * frame).collect()
    }

    /// Mean squared displacement of every species, averaged over the runs.
    fn displacements(&self) -> Vec<(&str, Vec<f64>)> {
        let of_species = |species: &'_ Diffusion| {
            let index = self.cfg.species_index(&species.species).unwrap_or(0);
            let total = |run: &Run| -> Vec<f64> {
                let axes = run.displacements[index].iter();
                axes.map(|squares| squares.iter().sum()).collect()
            };
            average(&self.runs.iter().map(total).collect::<Vec<_>>())
        };
        self.diffusion
            .iter()
            .map(|species| (species.species.as_str(), of_species(species)))
            .collect()
    }

    pub(super) fn write_tables(&self, stage: &Stage) -> Result<()> {
        let eta = &self.viscosity;
        let integrals = self.integrals();
        let mut header = ["time", "stress_correlation", "viscosity", "error"]
            .map(String::from)
            .to_vec();
        header.extend(self.runs.iter().map(|r| format!("seed_{}", r.seed)));
        let rows = (0..eta.times.len()).map(|k| {
            let mean = eta.running[k];
            let mut row = vec![eta.times[k], eta.correlation[k], mean.value, mean.sem];
            row.extend(integrals.iter().map(|run| run[k]));
            row
        });
        stage.table("viscosity.csv", &header, rows)?;

        let (times, curves) = (self.displacement_times(), self.displacements());
        let mut header = vec!["time".to_string()];
        header.extend(curves.iter().map(|(name, _)| format!("msd_{name}")));
        let rows = times.iter().enumerate().map(|(k, &time)| {
            let mut row = vec![time];
            row.extend(curves.iter().map(|(_, c)| c[k]));
            row
        });
        stage.table("displacement.csv", &header, rows)
    }

    fn window(&self) -> f64 {
        self.plan.lags as f64 * self.plan.stress_time
    }

    fn quantities(&self) -> Vec<Quantity> {
        let item = |symbol: String, name: Text, estimate: Estimate, note: Option<Text>| Quantity {
            symbol,
            name,
            estimate,
            note,
        };
        let window = self.window();
        let mut list = vec![item(
            "η".into(),
            text("Shear viscosity", "剪切黏度"),
            self.viscosity.value,
            Some(text(
                format!("(integrated to t = {window:.3})"),
                format!("（积分至 t = {window:.3}）"),
            )),
        )];
        for species in &self.diffusion {
            let suffix = if self.diffusion.len() > 1 {
                format!(" ({})", species.species)
            } else {
                String::new()
            };
            list.push(item(
                format!("D{suffix}"),
                text("Self-diffusion, this box", "自扩散系数（当前盒子）"),
                species.periodic,
                None,
            ));
            if let Some(infinite) = species.infinite {
                list.push(item(
                    format!("D∞{suffix}"),
                    text("Self-diffusion, infinite size", "自扩散系数（无限体系）"),
                    infinite,
                    Some(text("(Yeh–Hummer correction)", "（Yeh–Hummer 修正）")),
                ));
            }
        }
        list.push(item(
            "T".into(),
            text("Temperature", "温度"),
            self.temperature,
            None,
        ));
        list.push(item(
            "P".into(),
            text("Pressure", "压强"),
            self.pressure,
            None,
        ));
        list
    }

    fn charts(&self) -> Vec<Chart> {
        let eta = &self.viscosity;
        let mut integrals: Vec<Line> = self
            .runs
            .iter()
            .zip(self.integrals())
            .map(|(run, y)| Line {
                faint: true,
                ..curve(&format!("seed {}", run.seed), &eta.times, y)
            })
            .collect();
        integrals.push(Line {
            band: Some(eta.running.iter().map(|e| e.sem).collect()),
            ..curve(
                "mean",
                &eta.times,
                eta.running.iter().map(|e| e.value).collect(),
            )
        });
        let start = eta.correlation[0];
        let normalized = eta.correlation.iter().map(|c| c / start).collect();
        let times = self.displacement_times();
        let displacements = self
            .displacements()
            .into_iter()
            .map(|(name, y)| curve(name, &times, y))
            .collect();
        vec![
            Chart {
                title: text("Running Green–Kubo integral", "Green–Kubo 累积积分"),
                x: text("upper limit t", "积分上限 t"),
                y: text("η(t)", "η(t)"),
                lines: integrals,
                mark: None,
            },
            Chart {
                title: text("Stress correlation", "应力关联函数"),
                x: text("t", "t"),
                y: text("C(t)/C(0)", "C(t)/C(0)"),
                lines: vec![curve("C(t)/C(0)", &eta.times, normalized)],
                mark: None,
            },
            Chart {
                title: text("Mean squared displacement", "均方位移"),
                x: text("t", "t"),
                y: text("MSD", "均方位移"),
                lines: displacements,
                mark: Some((
                    times[DIFFUSION_LAGS.div_ceil(2)],
                    text("fitted from", "拟合起点"),
                )),
            },
        ]
    }

    fn run_summaries(&self) -> Vec<RunSummary> {
        self.runs
            .iter()
            .zip(&self.viscosity.per_run)
            .map(|(run, &viscosity)| RunSummary {
                seed: run.seed,
                temperature: run.temperature,
                pressure: run.pressure,
                energy_drift_per_kt: run.energy_drift,
                viscosity,
            })
            .collect()
    }

    fn run_table(&self) -> Table {
        let row = |s: &RunSummary| {
            let values = vec![
                s.viscosity,
                s.temperature,
                s.pressure,
                s.energy_drift_per_kt,
            ];
            (s.seed.to_string(), values)
        };
        Table {
            columns: vec![
                text("Seed", "种子"),
                text("η", "η"),
                text("T", "T"),
                text("P", "P"),
                text("Energy drift / kT", "能量漂移 / kT"),
            ],
            rows: self.run_summaries().iter().map(row).collect(),
        }
    }

    fn density(&self) -> f64 {
        f64::from(self.cfg.simulation.count) / self.volume
    }

    pub(super) fn report(&self) -> Report {
        Report {
            title: text("Viscosity and self-diffusion", "黏度与自扩散"),
            subtitle: format!(
                "{} · N = {} · ρ = {:.5} · T = {:.4} · {} × {} steps · {}",
                self.cfg.name,
                self.cfg.simulation.count,
                self.density(),
                self.temperature.value,
                self.runs.len(),
                self.args.common.steps,
                self.backend
            ),
            quantities: self.quantities(),
            warnings: notes::warnings(self),
            charts: self.charts(),
            runs: self.run_table(),
            method: text(
                "Independent runs at constant energy. Each starts from Langevin equilibrium with the center of mass at rest and the mean energy of the thermostatted run. The viscosity averages all equivalent components of the traceless pressure tensor. The integral runs over the whole correlation window. Errors: spread between runs and between independent components of the tensor or axes of motion. Reduced units, k_B = 1.",
                "每次运行从 Langevin 平衡态出发，消除质心运动并取恒温段的平均能量，再在恒能条件下采样。黏度对无迹压强张量的所有等价分量取平均，积分覆盖整个关联窗口。误差来自各次运行及张量独立分量（或运动方向）之间的离散。约化单位，k_B = 1。",
            ),
        }
    }

    pub(super) fn summary<'a>(&'a self, report: &'a Report) -> Summary<'a> {
        Summary {
            schema: "particle-fluid-viscosity/1",
            version: env!("CARGO_PKG_VERSION"),
            name: &self.cfg.name,
            particles: self.cfg.simulation.count as usize,
            dimensions: dimensions(self.cfg),
            density: self.density(),
            volume: self.volume,
            target_temperature: target_temperature(self.cfg),
            temperature: self.temperature,
            pressure: self.pressure,
            equilibration_steps: self.args.common.equilibrate,
            energy_averaging_steps: self.plan.energy_steps,
            sampled_steps: self.args.common.steps,
            sample_every: self.args.sample_every,
            backend: self.backend,
            viscosity: self.viscosity.value,
            correlation_window: self.window(),
            late_change: self.viscosity.late_change,
            diffusion: &self.diffusion,
            runs: self.run_summaries(),
            warnings: report.warnings.iter().map(|w| w.en.as_str()).collect(),
        }
    }
}
