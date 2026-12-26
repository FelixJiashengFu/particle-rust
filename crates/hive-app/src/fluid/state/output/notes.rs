//! Checks of a finished constant-pressure study.

use hive_analytics::fluid::response::{Response, State};

use super::super::super::export::{few_runs, text, with_error, Text};
use super::RunSummary;

/// Independent volumes per run below which errors are unreliable. The estimate rarely falls below
/// ten, even for runs that hold fewer.
const FEWEST_VOLUMES: f64 = 20.0;

/// Reasons to distrust the numbers. `estimate` is the configured compressibility.
pub(super) fn warnings(
    r: &Response,
    state: &State,
    runs: &[RunSummary],
    estimate: f32,
) -> Vec<Text> {
    let mut notes = Vec::new();
    let few = r.independent_per_run < FEWEST_VOLUMES;
    // The error of a drift is itself uncertain when it rests on few independent volumes.
    let limit = 3.0 * (1.0 + 8.0 / r.independent_per_run).sqrt();
    let drifting: Vec<String> = runs
        .iter()
        .filter(|run| run.drift.is_some_and(|z| z.abs() > limit))
        .map(|run| run.seed.to_string())
        .collect();
    if !drifting.is_empty() && !few {
        let seeds = drifting.join(", ");
        notes.push(text(
            format!("The density still drifts for seed {seeds}. Increase --equilibrate."),
            format!("种子 {seeds} 的密度仍在漂移，请增大 --equilibrate。"),
        ));
    }
    if let Some(rhat) = r.volume_rhat.filter(|_| !r.runs_agree()) {
        notes.push(text(
            format!("The runs disagree about the volume (R-hat = {rhat:.2}). Equilibrate and sample longer."),
            format!("各次运行的体积分布不一致（R-hat = {rhat:.2}），请延长平衡和采样。"),
        ));
    } else if runs.len() > 1 && r.volume_rhat.is_none() {
        notes.push(text(
            "Volume R-hat is unavailable. Check for constant or identical volume traces and sample longer. The reported fluctuations and errors may be unreliable.",
            "无法计算体积 R-hat。请检查体积序列是否保持不变或彼此完全相同，并延长采样。报告中的涨落和误差可能不可靠。",
        ));
    }
    if runs.len() < 4 {
        notes.push(few_runs());
    }
    if few {
        let count = r.independent_per_run;
        notes.push(text(
            format!("Each run holds only about {count:.0} independent volumes. Errors may be underestimated, and a drift cannot be told from slow fluctuations. Increase --equilibrate and --steps."),
            format!("每次运行只有约 {count:.0} 个独立体积样本，误差可能被低估，也无法区分漂移与缓慢涨落。请增大 --equilibrate 和 --steps。"),
        ));
        let measured = r.compressibility.value;
        if measured > 3.0 * f64::from(estimate) {
            notes.push(text(
                format!("The box moves slowly because simulation.compressibility = {estimate} is far below the measured {measured:.2}. Raise it towards that value."),
                format!("simulation.compressibility = {estimate} 远小于测得的 {measured:.2}，盒子移动过慢，请向该值调大。"),
            ));
        }
    }
    if r.internal_pressure.deviation(state.pressure).abs() > 4.0 {
        notes.push(text(
            format!(
                "The mean internal pressure {} differs from the imposed {}. Check the time step, the cutoffs and the equilibration.",
                with_error(&r.internal_pressure),
                state.pressure
            ),
            format!(
                "平均内压 {} 与设定压强 {} 不符，请检查时间步长、截断方式和平衡时间。",
                with_error(&r.internal_pressure),
                state.pressure
            ),
        ));
    }
    let heating = r.kinetic_temperature.value / state.temperature - 1.0;
    if heating.abs() > 0.01 && r.kinetic_temperature.deviation(state.temperature).abs() > 4.0 {
        notes.push(text(
            format!(
                "The kinetic temperature is off by {:.1} %. Equilibrate longer, or reduce the time step.",
                100.0 * heating
            ),
            format!(
                "动能温度偏离设定值 {:.1} %，请延长平衡或减小时间步长。",
                100.0 * heating
            ),
        ));
    }
    let acceptance = runs
        .iter()
        .filter_map(|run| run.moves.acceptance())
        .fold(f64::INFINITY, f64::min);
    if acceptance < 0.2 {
        notes.push(text(
            format!("Only {:.0} % of the volume moves were accepted in one run. Lower compressibility/barostatTau.", 100.0 * acceptance),
            format!("有一次运行只接受了 {:.0} % 的体积移动，请减小 compressibility/barostatTau。", 100.0 * acceptance),
        ));
    }
    if runs.iter().any(|run| run.moves.too_small > 0) {
        notes.push(text(
            "Some moves were refused because the box would become smaller than twice the interaction range. Use more particles.",
            "部分移动因盒子将小于作用距离的两倍而被拒绝，请增加粒子数。",
        ));
    }
    notes
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_analytics::fluid::Estimate;

    #[test]
    fn drift_is_judged_only_with_enough_independent_volumes() {
        let state = State {
            particles: 100,
            dimensions: 3,
            temperature: 1.0,
            pressure: 1.0,
        };
        let one = Estimate {
            value: 1.0,
            sem: 0.01,
        };
        let notes = |independent_per_run: f64, drifts: &[f64]| {
            let response = Response {
                density: one,
                potential_per_particle: one,
                enthalpy_per_particle: one,
                compressibility: one,
                expansion: one,
                heat_capacity: one,
                internal_pressure: one,
                kinetic_temperature: one,
                samples: 1000,
                blocks: 20,
                inefficiency: 1.0,
                independent_per_run,
                volume_rhat: Some(1.0),
            };
            let run = |&drift: &f64| RunSummary {
                seed: 7,
                density: 1.0,
                drift: Some(drift),
                moves: Default::default(),
            };
            let runs: Vec<RunSummary> = drifts.iter().map(run).collect();
            let notes = warnings(&response, &state, &runs, 1.0);
            notes.into_iter().map(|n| n.en).collect::<String>()
        };
        assert_eq!(notes(100.0, &[1.0, -2.0, 0.5, 3.05]), "");
        assert!(notes(100.0, &[1.0, -2.0, 0.5, 3.4]).contains("still drifts for seed 7."));
        assert_eq!(notes(25.0, &[1.0, -2.0, 0.5, 3.4]), "");
        let few = notes(12.0, &[1.0, -2.0, 0.5, 9.0]);
        assert!(few.contains("about 12 independent volumes") && !few.contains("still drifts"));
        assert!(notes(100.0, &[1.0]).starts_with("Fewer than four runs"));
    }
}
