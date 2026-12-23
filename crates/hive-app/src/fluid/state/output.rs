//! Tables, report and warnings of the constant-pressure study.

mod notes;

use anyhow::Result;
use hive_analytics::fluid::response::{Response, State};
use hive_analytics::fluid::Estimate;
use serde::Serialize;

use super::super::export::{text, thinned, Chart, Line, Quantity, Report, Stage, Table, Text};
use super::{Run, RunSummary, Study};

#[derive(Serialize)]
pub(super) struct Summary<'a> {
    schema: &'static str,
    version: &'static str,
    name: &'a str,
    #[serde(flatten)]
    state: State,
    equilibration_steps: u32,
    sampled_steps: u32,
    sample_every: u32,
    backend: &'static str,
    response: &'a Response,
    runs: &'a [RunSummary],
    warnings: Vec<&'a str>,
}

fn quantities(r: &Response, state: &State) -> Vec<Quantity> {
    let item = |symbol: &str, name: Text, estimate: Estimate, note: Option<Text>| Quantity {
        symbol: symbol.into(),
        name,
        estimate,
        note,
    };
    vec![
        item("ρ", text("Number density", "数密度"), r.density, None),
        item(
            "U/N",
            text("Potential energy", "势能"),
            r.potential_per_particle,
            None,
        ),
        item("H/N", text("Enthalpy", "焓"), r.enthalpy_per_particle, None),
        item(
            "κ_T",
            text("Isothermal compressibility", "等温压缩率"),
            r.compressibility,
            None,
        ),
        item(
            "α_P",
            text("Thermal expansion", "热膨胀系数"),
            r.expansion,
            None,
        ),
        item(
            "C_P/Nk",
            text("Isobaric heat capacity", "定压热容"),
            r.heat_capacity,
            None,
        ),
        item(
            "⟨P⟩",
            text("Internal pressure", "平均内压"),
            r.internal_pressure,
            Some(text(
                format!("(imposed: {})", state.pressure),
                format!("（设定值 {}）", state.pressure),
            )),
        ),
        item(
            "T",
            text("Kinetic temperature", "动能温度"),
            r.kinetic_temperature,
            Some(text(
                format!("(imposed: {:.4})", state.temperature),
                format!("（设定值 {:.4}）", state.temperature),
            )),
        ),
    ]
}

impl Study<'_> {
    fn step(&self, run: &Run, index: usize) -> u64 {
        run.first_step + (index as u64 + 1) * u64::from(self.args.sample_every)
    }

    fn time(&self, run: &Run, index: usize) -> f64 {
        self.step(run, index) as f64 * f64::from(self.cfg.simulation.dt)
    }

    pub(super) fn write_samples(&self, stage: &Stage) -> Result<()> {
        let header = [
            "seed",
            "step",
            "time",
            "volume",
            "density",
            "temperature",
            "potential_energy",
            "pressure",
        ];
        let (n, d) = (self.state.particles as f64, self.state.dimensions as f64);
        let rows = self.runs.iter().flat_map(|run| {
            run.samples.iter().enumerate().map(move |(index, s)| {
                (
                    run.seed,
                    self.step(run, index),
                    self.time(run, index),
                    s.volume,
                    n / s.volume,
                    2.0 * s.kinetic / (d * n),
                    s.potential,
                    (2.0 * s.kinetic + s.virial) / (d * s.volume),
                )
            })
        });
        stage.table("samples.csv", &header.map(String::from), rows)
    }

    fn density_chart(&self) -> Chart {
        let line = |run: &Run| {
            let times: Vec<f64> = (0..run.samples.len()).map(|i| self.time(run, i)).collect();
            let (x, y) = thinned(&times, &run.densities(&self.state), 300);
            Line {
                label: format!("seed {}", run.seed),
                x,
                y,
                band: None,
                faint: self.runs.len() > 4,
            }
        };
        Chart {
            title: text("Density during sampling", "采样期间的密度"),
            x: text("time", "时间"),
            y: text("density", "密度"),
            lines: self.runs.iter().map(line).collect(),
            mark: None,
        }
    }

    fn run_table(&self) -> Table {
        let row = |s: &RunSummary| {
            let drift = s.drift.unwrap_or(f64::NAN);
            let acceptance = s.moves.acceptance().unwrap_or(f64::NAN);
            (s.seed.to_string(), vec![s.density, drift, acceptance])
        };
        Table {
            columns: vec![
                text("Seed", "种子"),
                text("Density", "密度"),
                text("Drift / error", "漂移 / 误差"),
                text("Acceptance", "接受率"),
            ],
            rows: self.summaries.iter().map(row).collect(),
        }
    }

    pub(super) fn report(&self) -> Report {
        let state = &self.state;
        let blocks = self.response.blocks;
        Report {
            title: text("Equation of state at constant pressure", "恒压物态方程"),
            subtitle: format!(
                "{} · N = {} · T = {:.4} · P = {} · {} × {} steps · {}",
                self.cfg.name,
                state.particles,
                state.temperature,
                state.pressure,
                self.runs.len(),
                self.args.common.steps,
                self.backend
            ),
            quantities: quantities(&self.response, state),
            warnings: notes::warnings(
                &self.response,
                state,
                &self.summaries,
                self.cfg.simulation.compressibility,
            ),
            charts: vec![self.density_chart()],
            runs: self.run_table(),
            method: text(
                format!("Stochastic cell rescaling with Metropolis–Hastings acceptance and a Langevin thermostat. Response functions follow from the fluctuations of volume and enthalpy. Errors: jackknife over {blocks} blocks. Reduced units, k_B = 1."),
                format!("采用带 Metropolis–Hastings 接受判据的随机盒子缩放和 Langevin 恒温。响应函数由体积与焓的涨落得到，误差为 {blocks} 个数据块的刀切法估计。约化单位，k_B = 1。"),
            ),
        }
    }

    pub(super) fn summary<'a>(&'a self, report: &'a Report) -> Summary<'a> {
        Summary {
            schema: "particle-fluid-state/1",
            version: env!("CARGO_PKG_VERSION"),
            name: &self.cfg.name,
            state: self.state,
            equilibration_steps: self.args.common.equilibrate,
            sampled_steps: self.args.common.steps,
            sample_every: self.args.sample_every,
            backend: self.backend,
            response: &self.response,
            runs: &self.summaries,
            warnings: report.warnings.iter().map(|w| w.en.as_str()).collect(),
        }
    }
}
