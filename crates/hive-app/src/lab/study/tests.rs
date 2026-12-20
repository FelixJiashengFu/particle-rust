use super::super::equilibration::EquilibrationStatus;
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
fn sample_schedule_uses_constant_stride_and_respects_bounds() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let cases = [
        // Default 600/300/8 parameters (300 % 8 == 4 -> start 304, stride 37).
        (600, 300, 8, 304, 37),
        // Other non-divisible combinations.
        (10, 0, 3, 1, 3),
        (50, 17, 6, 20, 5),
        (100, 33, 7, 37, 9),
        (25, 10, 4, 13, 3),
        // Divisible and boundary edge cases.
        (24, 8, 8, 8, 2),
        (10, 3, 1, 3, 7),
        (10, 6, 4, 6, 1),
    ];

    for (steps, discard, samples, expected_start, expected_stride) in cases {
        let mut plan = Plan::new(&cfg);
        plan.steps = steps;
        plan.discard = discard;
        plan.samples = samples;
        plan.validate(&cfg).unwrap();

        let (start, stride) = sample_schedule(&plan);
        assert_eq!(
            (start, stride),
            (expected_start, expected_stride),
            "case ({steps}, {discard}, {samples})"
        );
        let targets: Vec<u32> = (1..=samples)
            .map(|sample| start + stride * sample)
            .collect();
        assert_eq!(targets.len(), samples as usize);
        assert!(
            targets[0] > discard,
            "first reading {} must exceed discard {discard}",
            targets[0]
        );
        assert_eq!(*targets.last().unwrap(), steps);
        for pair in targets.windows(2) {
            assert_eq!(pair[1] - pair[0], stride);
        }
    }
}

#[test]
fn non_divisible_and_default_schedules_record_uniform_step_deltas() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    for (steps, discard, samples, expected_stride) in [
        (600, 300, 8, 37),
        (50, 17, 6, 5),
        (1000, 300, 32, 21),
        (1000, 300, 36, 19),
    ] {
        let mut plan = Plan::new(&cfg);
        plan.seeds = vec![17];
        plan.steps = steps;
        plan.discard = discard;
        plan.samples = samples;
        plan.order = 4;

        let (schedule_start, stride) = sample_schedule(&plan);
        assert_eq!(u64::from(stride), expected_stride);
        let expected_steps: Vec<u64> = (1..=samples)
            .map(|s| u64::from(schedule_start + stride * s))
            .collect();
        let expected_total = u64::from(steps);
        let mut done = 0;
        let study = run(&cfg, plan, |n, total| {
            assert_eq!(total, expected_total);
            assert!(n >= done && n <= total);
            done = n;
            true
        })
        .unwrap();

        assert_eq!(done, expected_total);
        let trial = &study.conditions[0].trials[0];
        let recorded: Vec<u64> = trial.readings.iter().map(|r| r.step).collect();
        assert_eq!(recorded, expected_steps);
        assert_eq!(*recorded.last().unwrap(), expected_total);
        let trace = &trial.thermo_trace;
        assert!(!trace.is_empty() && trace[0].step > u64::from(schedule_start));
        assert!(trace.last().unwrap().step <= expected_total);
        let gaps: Vec<u64> = trace.windows(2).map(|w| w[1].step - w[0].step).collect();
        assert!(gaps.iter().all(|&g| g == gaps[0] && g > 0));
        assert_eq!(study.conditions[0].example.map.step, expected_total);
    }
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
    assert!(run(&cfg, p.clone(), |_, _| true).is_err());
    p.values = vec![4., 65.];
    p.baseline = 2;
    assert!(p.validate(&cfg).is_err());
}

#[test]
fn three_seed_study_sets_low_seed_power_and_baseline_shifts_deltas() {
    let (cfg, mut p) = setup();
    p.values = vec![4., 28., 65.];
    p.seeds = vec![17, 42, 73];
    p.baseline = 1;
    p.steps = 96;
    p.discard = 32;
    p.samples = 4;
    let study = run(&cfg, p, |_, _| true).unwrap();
    assert!(study.power.low_seed_power);
    assert_eq!(study.power.min_sign_test_p, Some(0.25));
    assert!(study.power.warnings.iter().any(|w| w == "low_seed_power"));
    assert!(study.power.multiple_testing);
    assert_eq!(study.provenance.input_config_sha256.len(), 64);

    // Baseline condition (index 1) has zero paired delta and no sign_test_p.
    let base_m = study.conditions[1]
        .metric_summary(Metric::AngleRms)
        .unwrap();
    assert_eq!(base_m.paired.baseline, 1);
    assert_eq!(base_m.paired.estimate.unwrap().mean, 0.0);
    assert_eq!(base_m.paired.sign_test_p, None);

    // Non-baseline conditions compare against condition 1.
    let c0_m = study.conditions[0]
        .metric_summary(Metric::AngleRms)
        .unwrap();
    let expected_delta = study.conditions[0]
        .paired(&study.conditions[1], Metric::AngleRms)
        .unwrap()
        .mean;
    assert!((c0_m.paired.estimate.unwrap().mean - expected_delta).abs() < 1e-12);
    assert!(c0_m.paired.ci95.is_some());
    assert!(c0_m.paired.sign_test_p.is_some());
    assert!(c0_m.paired.holm_p.is_some());
    assert!(study.conditions[0].equilibration.samples_per_seed >= 4);
}

#[test]
fn partial_missing_d2_min_fits_report_exact_frame_counts_without_imputation() {
    let (cfg, p) = setup();
    let mut study = run(&cfg, p, |_, _| true).unwrap();
    // Simulate a missing d2_min fit on one frame of seed 0 in condition 0.
    study.conditions[0].trials[0].readings[0].shell.mean_d2_min = None;
    let readings = study.conditions[0].trials[0].readings.clone();
    let seed = study.conditions[0].trials[0].seed;
    study.conditions[0].trials[0] = Trial::new(seed, readings);
    populate_metrics_and_power(&mut study.conditions, &study.plan);

    let d2 = study.conditions[0].metric_summary(Metric::D2Min).unwrap();
    assert!(
        d2.stats.is_none(),
        "strict no-imputation must preserve None"
    );
    assert!(d2.valid_frames < d2.total_frames);
    assert_eq!(d2.total_frames, 6);
    assert_eq!(d2.valid_frames, 5);
    assert_eq!(d2.valid_seeds, 1);
    assert_eq!(d2.total_seeds, 2);
    assert!(d2.collapse_reason.is_some());
}

#[test]
fn example_outlier_flags_large_deviation_from_seed_mean() {
    let (cfg, mut p) = setup();
    p.seeds = vec![17, 42, 73];
    let mut study = run(&cfg, p, |_, _| true).unwrap();
    // Force seed 0's final reading temperature far away from the ensemble.
    let last = study.conditions[0].trials[0].readings.last_mut().unwrap();
    last.temperature += 500.0;
    let outlier = compute_example_outlier(&study.conditions[0].trials);
    assert!(outlier.is_outlier);
    assert!(outlier.max_abs_z.unwrap() > 2.0);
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

fn run_sequential_single_thread_reference(source: &SimulationConfig, plan: &Plan) -> Study {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        plan.validate(source).unwrap();
        let count = plan.values.len().max(1);
        let done = AtomicU64::new(0);
        let stop = AtomicBool::new(false);
        let signal = ProgressSignal::new();
        let ctx = TrialContext {
            plan,
            done: &done,
            stop: &stop,
            signal: &signal,
        };
        let mut conditions = Vec::with_capacity(count);
        for index in 0..count {
            let cfg = scan_config(source, plan, index).unwrap();
            let yaml = serialize_yaml_config(&cfg).unwrap();
            let mut trials = Vec::with_capacity(plan.seeds.len());
            let mut example = None;
            for (replica, &seed) in plan.seeds.iter().enumerate() {
                let out = execute_trial(&cfg, &ctx, index, replica, seed)
                    .ok()
                    .unwrap();
                if replica == 0 {
                    example = out.example;
                }
                trials.push(out.trial);
            }
            let trace_refs: Vec<&[ThermoSample]> =
                trials.iter().map(|t| t.thermo_trace.as_slice()).collect();
            conditions.push(Condition {
                equilibration: compute_equilibration(&plan.seeds, &trace_refs),
                example_outlier: compute_example_outlier(&trials),
                metrics: BTreeMap::new(),
                value: plan.values.get(index).copied(),
                yaml,
                trials,
                example: example.unwrap(),
            });
        }
        Study {
            power: populate_metrics_and_power(&mut conditions, plan),
            provenance: StudyProvenance::build(
                ProvenanceInput::default(),
                &serialize_yaml_config(source).unwrap(),
            ),
            version: env!("CARGO_PKG_VERSION").into(),
            name: source.name.clone(),
            plan: plan.clone(),
            conditions,
        }
    })
}

fn assert_opt_approx(a: Option<f64>, b: Option<f64>, tol: f64, label: &str) {
    match (a, b) {
        (Some(x), Some(y)) => {
            assert!(
                (x - y).abs() <= tol,
                "{label}: parallel={x} vs sequential={y} (diff={})",
                (x - y).abs()
            );
        }
        (None, None) => {}
        _ => panic!("{label}: option mismatch parallel={a:?} vs sequential={b:?}"),
    }
}

#[test]
fn parallel_study_matches_single_threaded_reference() {
    let (cfg, mut p) = setup();
    p.values = vec![4., 25., 50., 65.];
    p.seeds = vec![17, 42, 73];
    p.steps = 32;
    p.discard = 8;
    p.samples = 4;

    let parallel = run(&cfg, p.clone(), |_, _| true).unwrap();
    let sequential = run_sequential_single_thread_reference(&cfg, &p);

    assert_eq!(parallel.conditions.len(), sequential.conditions.len());
    for (ci, (pc, sc)) in parallel
        .conditions
        .iter()
        .zip(&sequential.conditions)
        .enumerate()
    {
        assert_eq!(pc.value, sc.value, "condition {ci} value");
        assert_eq!(pc.yaml, sc.yaml, "condition {ci} yaml");
        assert_eq!(pc.trials.len(), sc.trials.len(), "condition {ci} trials");
        assert_eq!(pc.equilibration.samples_per_seed, p.samples as usize);
        assert_eq!(pc.metrics.len(), sc.metrics.len());
        assert_eq!(pc.example.map.step, sc.example.map.step);
        assert_eq!(pc.example.map.sites.len(), sc.example.map.sites.len());
        assert_eq!(pc.example.plane.is_some(), sc.example.plane.is_some());
        if let (Some(pp), Some(sp)) = (&pc.example.plane, &sc.example.plane) {
            assert_eq!(pp.points.len(), sp.points.len());
            for (k, (a, b)) in pp.points.iter().zip(&sp.points).enumerate() {
                assert_eq!(a.index, b.index, "cond {ci} plane point {k}");
                assert!(
                    (a.intensity - b.intensity).abs() <= 1e-4,
                    "cond {ci} plane point {k}: {} vs {}",
                    a.intensity,
                    b.intensity
                );
            }
        }
        for (ti, (pt, st)) in pc.trials.iter().zip(&sc.trials).enumerate() {
            assert_eq!(pt.seed, st.seed, "cond {ci} trial {ti} seed");
            assert_eq!(pt.readings.len(), st.readings.len());
            for (ri, (pr, sr)) in pt.readings.iter().zip(&st.readings).enumerate() {
                assert_eq!(pr.step, sr.step, "cond {ci} trial {ti} reading {ri} step");
                assert!((pr.time - sr.time).abs() <= 1e-9);
                assert_eq!(pr.shell.centers, sr.shell.centers);
                assert_eq!(pr.shell.fitted, sr.shell.fitted);
                for metric in Metric::ALL {
                    assert_opt_approx(
                        metric.value(pr),
                        metric.value(sr),
                        1e-4,
                        &format!("cond {ci} trial {ti} reading {ri} {}", metric.key()),
                    );
                }
            }
        }
    }
}

#[test]
fn nested_study_keeps_progress_on_the_caller_and_skips_discarded_samples() {
    let (cfg, mut plan) = setup();
    plan.steps = 55;
    plan.discard = 17;
    plan.samples = 2;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let caller = std::thread::current().id();
        let mut last = 0;
        let study = run(&cfg, plan, |done, total| {
            assert_eq!(std::thread::current().id(), caller);
            assert!(done >= last && done <= total);
            last = done;
            true
        })
        .unwrap();
        assert_eq!(last, 55 * 2 * 2);
        for condition in study.conditions {
            // Uniform 16-step trace stride across (17, 55] records at steps 33 and 49.
            assert_eq!(condition.equilibration.samples_per_seed, 2);
            assert_eq!(
                condition.equilibration.status,
                EquilibrationStatus::Inconclusive
            );
            assert!(!condition.equilibration.equilibrated);
            for trial in condition.trials {
                assert_eq!(
                    trial
                        .thermo_trace
                        .iter()
                        .map(|s| s.step)
                        .collect::<Vec<_>>(),
                    [33, 49]
                );
                assert_eq!(
                    trial.readings.iter().map(|r| r.step).collect::<Vec<_>>(),
                    [36, 55]
                );
            }
        }
    });
}

#[test]
fn mid_study_cancellation_stops_promptly_and_returns_cancelled() {
    let (cfg, mut p) = setup();
    p.values = vec![4., 25., 50., 65.];
    p.seeds = vec![17, 42, 73, 99];
    p.steps = 160;
    p.discard = 32;
    p.samples = 4;

    let expected_total = 4u64 * 4u64 * 160u64;
    let mut last_done = 0u64;
    let mut callbacks = 0usize;
    let err = run(&cfg, p, |done, total| {
        assert_eq!(total, expected_total);
        assert!(
            done >= last_done,
            "progress regressed: {done} < {last_done}"
        );
        last_done = done;
        callbacks += 1;
        done < 64
    })
    .unwrap_err();

    assert!(
        err.to_string().contains("Cancelled"),
        "unexpected error: {err}"
    );
    assert!(callbacks >= 2, "expected progress updates before cancel");
    assert!(
        last_done < expected_total,
        "cancellation should stop before completing all {expected_total} steps (stopped at {last_done})"
    );
}
