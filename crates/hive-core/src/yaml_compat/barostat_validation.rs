use crate::barostat::{box_fits_range, interaction_range};
use crate::config::{BoundaryMode, ForceKind, IntegratorMode, SimulationConfig, ThermostatMode};
use crate::potentials::PairCutoff;

use super::validation::{ValidationLevel, ValidationMessage};

fn push(msgs: &mut Vec<ValidationMessage>, level: ValidationLevel, message: impl Into<String>) {
    msgs.push(ValidationMessage {
        level,
        message: message.into(),
    });
}

/// Whether the configured dynamics hold a temperature at all.
fn thermostat_is_active(cfg: &SimulationConfig) -> bool {
    let s = &cfg.simulation;
    match (s.integrator, s.thermostat) {
        (IntegratorMode::Minimize, _) => false,
        (IntegratorMode::Langevin, _) | (_, ThermostatMode::Langevin) => s.langevin_gamma > 0.0,
        (_, ThermostatMode::NoseHoover) => true,
        (_, ThermostatMode::Berendsen) => {
            s.target_velocity_strength > 0.0
                || cfg
                    .annealing
                    .iter()
                    .any(|stage| stage.enabled && stage.strength > 0.0)
        }
        (_, ThermostatMode::None) => false,
    }
}

fn target_stays_positive(cfg: &SimulationConfig) -> bool {
    let mut stages = cfg
        .annealing
        .iter()
        .filter(|stage| stage.enabled && stage.duration_steps > 0)
        .peekable();
    if stages.peek().is_some() {
        stages.all(|stage| stage.start_target_v2 > 0.0 && stage.end_target_v2 > 0.0)
    } else {
        cfg.simulation.target_velocity > 0.0
    }
}

fn check_settings(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    use ValidationLevel::{Error, Warning};
    let s = &cfg.simulation;
    if s.boundary != BoundaryMode::Periodic {
        push(
            msgs,
            Error,
            "`simulation.barostat` needs `boundary: Periodic`; walls do not move with the box.",
        );
    }
    if !(s.barostat_tau > 0.0 && s.compressibility > 0.0 && s.barostat_every >= 1) {
        push(
            msgs,
            Error,
            "`simulation.barostatTau` and `compressibility` must be > 0 and `barostatEvery` >= 1.",
        );
    }
    if !thermostat_is_active(cfg) {
        push(
            msgs,
            Error,
            "`simulation.barostat` needs an active thermostat; use `integrator: Langevin` with `langevinGamma` > 0.",
        );
    } else if s.integrator != IntegratorMode::Langevin && s.thermostat != ThermostatMode::Langevin {
        push(
            msgs,
            Warning,
            format!(
                "The {} thermostat does not sample the canonical ensemble here, so volume fluctuations are unreliable; use Langevin dynamics.",
                s.thermostat.label()
            ),
        );
    }
    if !target_stays_positive(cfg) {
        push(
            msgs,
            Error,
            "`simulation.barostat` needs a target temperature above zero (`targetVelocity` = d*T, and every annealing target).",
        );
    }
    if s.target_pressure <= 0.0 {
        push(
            msgs,
            Warning,
            format!(
                "`targetPressure` is {}: a fluid without a positive pressure can evaporate and expand without limit.",
                s.target_pressure
            ),
        );
    }
}

fn check_forces(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    use ValidationLevel::{Error, Warning};
    for rule in &cfg.individual {
        if rule.kind != ForceKind::MagneticField {
            push(
                msgs,
                Error,
                format!(
                    "`simulation.barostat` cannot be combined with the external force `{}`: its energy or work depends on the position in the box.",
                    rule.kind.canonical_name()
                ),
            );
        }
    }
    for rule in &cfg.pairwise {
        match rule.kind {
            ForceKind::TersoffSimple => push(
                msgs,
                Error,
                "`simulation.barostat` needs forces that are the full gradient of the energy; `tersoff_simple` leaves out the coordination derivative.",
            ),
            ForceKind::Harmonic => push(
                msgs,
                Warning,
                "`harmonic` pairs jump in energy at their cutoff, which the pressure does not include.",
            ),
            _ => {}
        }
    }
}

/// Why pairs would be missed inside their cutoff, if they are. The text completes a sentence that
/// starts with what needs the full range. Interactions without a cutoff are left out.
pub fn cutoff_problem(cfg: &SimulationConfig) -> Option<String> {
    let s = &cfg.simulation;
    // A failure to build the table is reported by the rule checks.
    let table = cfg.try_to_gpu_pair_table().ok()?;
    let longest = table
        .iter()
        .filter_map(PairCutoff::longest_finite)
        .reduce(f32::max)?;
    if longest > s.min_grid_size {
        return Some(format!(
            "needs `minGridSize` of at least the longest interaction range ({longest}), got {}.",
            s.min_grid_size
        ));
    }
    let fits = box_fits_range(&s.size, s.three_dimensions, PairCutoff::Finite(longest));
    (!fits).then(|| {
        format!("needs every box edge to exceed twice the longest interaction range ({longest}).")
    })
}

fn check_range(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let unbounded = cfg
        .try_to_gpu_pair_table()
        .is_ok_and(|table| interaction_range(&table) == PairCutoff::Unbounded);
    if unbounded {
        push(
            msgs,
            ValidationLevel::Error,
            "`simulation.barostat` needs a finite cutoff on every interaction, otherwise the energy depends on the cell grid; use `shiftedForceCutoff` for Lennard-Jones or `cutoff` for Yukawa and harmonic pairs.",
        );
    }
    if let Some(problem) = cutoff_problem(cfg) {
        push(
            msgs,
            ValidationLevel::Error,
            format!("`simulation.barostat` {problem}"),
        );
    }
}

/// Checks everything a constant-pressure run relies on. Fixed-volume configurations pass.
pub(super) fn validate_barostat(cfg: &SimulationConfig, msgs: &mut Vec<ValidationMessage>) {
    let s = &cfg.simulation;
    for (name, value) in [
        ("targetPressure", s.target_pressure),
        ("barostatTau", s.barostat_tau),
        ("compressibility", s.compressibility),
    ] {
        super::validation::check_finite(msgs, &format!("simulation.{name}"), value);
    }
    if s.barostat.is_none() {
        return;
    }
    check_settings(cfg, msgs);
    check_forces(cfg, msgs);
    check_range(cfg, msgs);
}
