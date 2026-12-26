use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;

/// Three seeds of an observable. `value` gives the sample `i` of a seed from noise in ±0.5.
fn seeds(n: usize, value: impl Fn(u64, usize, f64) -> f64) -> Vec<DiagnosticSeriesInput> {
    study(0, n, value)
}

fn study(
    number: u64,
    n: usize,
    value: impl Fn(u64, usize, f64) -> f64,
) -> Vec<DiagnosticSeriesInput> {
    (0..3u64)
        .map(|seed| {
            let mut noise = ChaCha8Rng::seed_from_u64(3 * number + seed);
            DiagnosticSeriesInput {
                seed,
                file: format!("run_c000_s{seed}_thermo.csv"),
                steps: (0..n as u64).collect(),
                times: (0..n).map(|i| i as f64 * 0.1).collect(),
                values: (0..n)
                    .map(|i| value(seed, i, noise.gen::<f64>() - 0.5))
                    .collect(),
                discard: 0.0,
            }
        })
        .collect()
}

fn condition(observables: &[(&str, Vec<DiagnosticSeriesInput>)]) -> ConditionDiagnosticsV2 {
    let input = ConditionDiagnosticInput {
        condition_index: 0,
        params: BTreeMap::new(),
        series: observables[0].1.clone(),
        observables: observables
            .iter()
            .map(|(name, series)| (name.to_string(), series.clone()))
            .collect(),
    };
    build_native_diagnostics(StudyKind::Sweep, observables[0].0, &[input])
        .conditions
        .remove(0)
}

#[test]
fn duplicated_fluctuating_replicas_cannot_establish_agreement() {
    let mut copied = seeds(256, |_, _, x| x);
    copied[1].values = copied[0].values.clone();
    let single = vec![copied[0].clone()];
    let report = condition(&[("copied", copied), ("single", single)]);
    let replicas = report.replicas.as_ref().unwrap();
    assert_eq!(replicas.warnings, ["identical_series"]);
    assert!(replicas.rhat.is_none());
    assert!(report
        .runs
        .iter()
        .all(|run| run.n_eff.unwrap() >= MIN_EFFECTIVE_SAMPLES));
    assert_eq!(unconverged_observables(&report, false), ["copied"]);
    // Cross-seed agreement is deliberately not required for constant-energy runs.
    assert!(unconverged_observables(&report, true).is_empty());
}

#[test]
fn observables_with_few_samples_or_disagreeing_seeds_are_unconverged() {
    let slow = |seed: u64, i: usize, x: f64| x + 3.0 * (0.02 * i as f64 + seed as f64).sin();
    let mut condition = condition(&[
        ("settled", seeds(200, |_, _, x| x)),
        ("shifted", seeds(200, |seed, _, x| x + 0.5 * seed as f64)),
        ("slow", seeds(200, slow)),
        ("short", seeds(6, |_, _, x| x)),
        (
            "frozen",
            seeds(200, |_, i, x| if i < 100 { x } else { 0.0 }),
        ),
        ("fixed", seeds(200, |_, _, _| 1.5)),
        ("stuck", seeds(200, |seed, _, _| seed as f64)),
    ]);
    assert_eq!(
        unconverged_observables(&condition, false),
        ["frozen", "shifted", "short", "slow", "stuck"]
    );
    assert_eq!(
        unconverged_observables(&condition, true),
        ["frozen", "short", "slow"]
    );
    condition.observables = None;
    assert!(unconverged_observables(&condition, false).is_empty());
}

/// With fifty independent samples per run, chance alone often exceeds the screen of 1.01.
#[test]
fn an_rhat_that_chance_explains_is_no_disagreement() {
    let studies: Vec<ConditionDiagnosticsV2> = (0..40)
        .map(|number| condition(&[("temperature", study(number, 50, |_, _, x| x))]))
        .collect();
    let screened = studies.iter().filter(|condition| {
        let replicas = condition.replicas.as_ref().unwrap();
        replicas.warnings == ["check_replica_agreement"]
    });
    let screened = screened.count();
    assert!(screened >= 8, "{screened}");
    let unconverged = studies
        .iter()
        .filter(|condition| !unconverged_observables(condition, false).is_empty());
    assert!(unconverged.count() <= 1);
}
