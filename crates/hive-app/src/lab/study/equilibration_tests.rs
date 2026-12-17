use super::super::equilibration::EquilibrationStatus;
use super::*;
use hive_core::{find_preset, parse_yaml_config};

#[test]
fn short_and_single_seed_runs_are_inconclusive_and_traces_are_uniform() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();

    // Short three-seed run: steps=100, discard=50, samples=6 -> inconclusive.
    let mut short_plan = Plan::new(&cfg);
    short_plan.seeds = vec![17, 42, 73];
    short_plan.steps = 100;
    short_plan.discard = 50;
    short_plan.samples = 6;
    short_plan.order = 6;
    let short_study = run(&cfg, short_plan, |_, _| true).unwrap();
    let short_eq = &short_study.conditions[0].equilibration;
    assert!(!short_eq.equilibrated);
    assert_eq!(short_eq.status, EquilibrationStatus::Inconclusive);

    // Single-seed run: steps=600, discard=300, samples=6 -> inconclusive with single_seed.
    let mut single_plan = Plan::new(&cfg);
    single_plan.seeds = vec![17];
    single_plan.steps = 600;
    single_plan.discard = 300;
    single_plan.samples = 6;
    single_plan.order = 6;
    let single_study = run(&cfg, single_plan, |_, _| true).unwrap();
    let single_eq = &single_study.conditions[0].equilibration;
    assert!(!single_eq.equilibrated);
    assert_eq!(single_eq.status, EquilibrationStatus::Inconclusive);
    assert!(single_eq.warnings.iter().any(|w| w == "single_seed"));

    // Strictly uniform step intervals in post-discard thermo_trace.
    for trial in &single_study.conditions[0].trials {
        assert!(trial.thermo_trace.len() >= 8);
        let gaps: Vec<u64> = trial
            .thermo_trace
            .windows(2)
            .map(|w| w[1].step - w[0].step)
            .collect();
        assert!(gaps.iter().all(|&g| g == gaps[0] && g > 0), "gaps={gaps:?}");
        assert!(trial.thermo_trace[0].step > 300);
    }
}
