//! Checks of a finished viscosity study.

use super::super::super::export::{few_runs, text, with_error, Text};
use super::super::super::setup::target_temperature;
use super::Study;

pub(super) fn warnings(study: &Study<'_>) -> Vec<Text> {
    let (eta, runs, cfg) = (&study.viscosity, &study.runs, study.cfg);
    let target = target_temperature(cfg);
    let mut notes = Vec::new();
    if !eta.is_settled() {
        notes.push(text(
            format!(
                "The integral still changed by {} in the second half of the window. Increase --window. A solid or glass has no viscosity on this time scale.",
                with_error(&eta.late_change)
            ),
            format!(
                "积分在窗口后半段仍变化了 {}，请增大 --window。固体或玻璃在此时间尺度内没有黏度。",
                with_error(&eta.late_change)
            ),
        ));
    }
    if eta.value.sem > 0.1 * eta.value.value.abs() {
        notes.push(text(
            "The error exceeds 10 % of the viscosity. Use more seeds or more steps.",
            "误差超过黏度的 10 %，请增加种子或步数。",
        ));
    }
    if runs.len() < 4 {
        notes.push(few_runs());
    }
    let drift = runs
        .iter()
        .map(|r| r.energy_drift.abs())
        .fold(0.0, f64::max);
    if drift.is_nan() || drift > 0.01 {
        notes.push(text(
            format!("The energy drifted by up to {drift:.3} kT per particle. Reduce the time step, or use a potential whose force vanishes at the cutoff."),
            format!("能量漂移最高达每粒子 {drift:.3} kT，请减小时间步长，或改用在截断处力为零的势。"),
        ));
    }
    let mean = runs.iter().map(|r| r.temperature).sum::<f64>() / runs.len() as f64;
    if (mean / target - 1.0).abs() > 0.02 {
        notes.push(text(
            format!("The mean temperature {mean:.4} is more than 2 % off the target {target:.4}. Equilibrate longer."),
            format!("平均温度 {mean:.4} 偏离目标 {target:.4} 超过 2 %，请延长平衡。"),
        ));
    }
    for species in study.diffusion.iter().filter(|d| !d.is_diffusive()) {
        let percent = 100.0 * species.late_change.value / species.periodic.value;
        let name = &species.species;
        notes.push(text(
            format!("The motion of {name} is not diffusive yet: the slope of its displacement curve still changed by {percent:.0} % in the second half of the window. Increase --diffusion-window, and --steps with it."),
            format!("{name} 的运动尚未进入扩散区：位移曲线的斜率在窗口后半段仍变化了 {percent:.0} %。请增大 --diffusion-window，并相应增大 --steps。"),
        ));
    }
    if !super::super::has_cutoffs(cfg).unwrap_or(false) {
        notes.push(text(
            "Some interactions have no cutoff. They reach as far as the cell grid does, so the pressure and the viscosity depend on minGridSize. Check that the results stay the same with a larger one.",
            "部分相互作用没有截断，作用范围由网格决定，压强和黏度因此依赖 minGridSize。请增大该值，确认结果不变。",
        ));
    }
    if !cfg.simulation.three_dimensions {
        notes.push(text(
            "In two dimensions the stress correlation decays too slowly for the integral to converge. The value depends on the system size and the window.",
            "二维体系的应力关联衰减过慢，积分并不收敛，结果依赖体系大小和窗口长度。",
        ));
    }
    notes
}
